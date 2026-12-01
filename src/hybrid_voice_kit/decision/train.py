"""Train the v0 decision model: a frozen backbone and a linear decision head (B3).

The model is a frozen-backbone decision head: a frozen backbone turns a fixed
prompt plus the transcript into one mean-pooled hidden state, and a linear head
writes one probability per intent of the closed list. The backbone is never
fine-tuned, so the whole trained artifact is the head, a few kilobytes of numpy
arrays.

Training has three parts, and each one only sees the split it is allowed to:

* the head is fitted on the train split;
* the temperature of the calibration and the routing threshold tau are chosen
  on the validation split;
* the test set is scored once, with the T and the tau that validation chose,
  so no parameter is ever tuned on the numbers that are reported (principle 6
  of the plan).

:func:`train_head` is plain numpy multinomial logistic regression with an L2
penalty, so the module needs no dependency beyond the default one. Torch and
transformers are imported inside the loaders of the backbone and inside
:func:`embed`, never at import time, so the light tests import this module
without loading a heavy library.

Run it on Colab (T16), never on the local machine::

    python -m hybrid_voice_kit.decision.train --backbone qwen2.5-0.5b-instruct

It writes ``artifacts/decision_v0/head.npz`` and ``config.json``, plus
``benchmarks/results/decision_v0.json`` with every metric of T14 and the run
record.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

from hybrid_voice_kit.decision.intents import INTENT_IDS, index_of
from hybrid_voice_kit.decision.metrics import (
    NO_THRESHOLD,
    TEMPERATURE_BOUNDS,
    accuracy,
    confusion,
    ece,
    fit_temperature,
    macro_f1,
    pick_threshold,
    reliability_bins,
    route_stats,
    softmax,
)
from hybrid_voice_kit.runinfo import run_record

POOLING = "mean_last_hidden_state"
"""How the hidden states of the backbone become one feature vector per row."""

PROMPT_TEMPLATE = (
    "Classifique o pedido do usuário em uma destas intenções: {intents}.\n"
    "Pedido: {text}\n"
    "Intenção:"
)
"""The one prompt format of the model; the text only ever fills ``{text}``."""

DEFAULT_ARTIFACT_DIR = Path("artifacts") / "decision_v0"
DEFAULT_RESULT_PATH = Path("benchmarks") / "results" / "decision_v0.json"
DEFAULT_DATA_DIR = Path("data") / "decision_v0"
DEFAULT_TEST_PATH = Path("eval") / "decision_v0_test.jsonl"

HEAD_FILE = "head.npz"
CONFIG_FILE = "config.json"

TRAIN_PACKAGES = ("numpy", "torch", "transformers")

WORST_ERRORS = 10
"""How many misclassified test rows the result JSON keeps for the report."""

_MIN_PROBABILITY = 1e-12
"""Floor of the picked probability before the log, so a loss stays finite."""

BACKBONES = {
    "qwen2.5-0.5b-instruct": {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "revision": "7ae557604adf67be50417f59c2c2f167def9a775",
    },
}
"""The backbones confirmed in ``THIRD_PARTY.md``, with their pinned revision."""

_ARMIJO = 1e-4
_MAX_SHRINKS = 80
_STEP_SHRINK = 0.5
_STEP_GROW = 1.5

_BOUND_TOLERANCE = 1e-6
"""Relative distance from a temperature bound that still counts as on the bound.

It is wider than the ``1e-9`` bracket of :func:`fit_temperature` on ``log T``
and far narrower than any real difference between two fitted temperatures.
"""


def build_prompt(text):
    """Return the fixed prompt of ``text``: the same prefix and suffix for every row."""
    return PROMPT_TEMPLATE.format(intents=", ".join(INTENT_IDS), text=text)


def build_prompts(texts):
    """Return the fixed prompt of each text, in order."""
    return [build_prompt(text) for text in texts]


def load_backbone(model_id, revision=None, *, local_files_only=False, device=None):
    """Load a frozen backbone and return the ``(tokenizer, model)`` pair.

    ``revision`` pins the weights to the commit recorded in the model config,
    so the head of a run can never be read as the head of another revision.

    The weights are loaded in ``float32``, whatever ``torch_dtype`` the model
    config declares: transformers 5 defaults to the dtype of the config, the
    pinned ``Qwen/Qwen2.5-0.5B-Instruct`` asks for ``bfloat16``, and NumPy has
    no ``bfloat16``, so the pooled feature could never leave the tensor. A 0.5B
    backbone in ``float32`` is a couple of gigabytes, which fits a GPU of the
    free tier, and it keeps the accumulations of the head exact.

    ``device`` defaults to CUDA when it is available, else to the CPU; the
    model is moved there before it is handed back, so a Colab run never scores
    the hidden states of 0.5B on the CPU by accident.

    Torch and transformers are imported here, inside the function.
    """
    import torch
    import transformers

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id, revision=revision, local_files_only=local_files_only
    )
    model = transformers.AutoModel.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=local_files_only,
        dtype=torch.float32,
    )
    model.eval()
    model.to(device)
    return tokenizer, model


def embed(texts, backbone, *, batch_size=16, max_length=128):
    """Return the mean-pooled last hidden state of each text.

    The pooling divides the sum of the token vectors by the number of real
    tokens of the row, so the padding of a batch never reaches the feature
    vector. ``backbone`` is the ``(tokenizer, model)`` pair of
    :func:`load_backbone`, which is also what keeps this function free of any
    download.

    The encoded batch is moved to the device of the model, because the
    tokenizer always returns CPU tensors and a CUDA model would refuse them.
    The hidden states are widened to ``float32`` before the pooling: a backbone
    that comes back in ``bfloat16`` or ``float16`` would lose precision while
    summing a batch, and NumPy rejects ``bfloat16`` at ``.numpy()``. The forward
    pass asks for ``use_cache=False``, since the model config of the pinned
    backbone enables the key/value cache and nothing here decodes.

    Torch is imported here, inside the function.
    """
    import torch

    texts = list(texts)
    if not texts:
        raise ValueError("embed needs at least one text")
    tokenizer, model = backbone
    parameters = getattr(model, "parameters", None)
    first = next(parameters(), None) if parameters is not None else None
    device = getattr(first, "device", None)
    if device is None:
        device = getattr(model, "device", None)
    if device is None:
        device = "cpu"
    features = []
    for start in range(0, len(texts), batch_size):
        batch = build_prompts(texts[start : start + batch_size])
        encoded = tokenizer(
            batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        with torch.no_grad():
            hidden = model(**encoded, use_cache=False).last_hidden_state.float()
            mask = encoded["attention_mask"].unsqueeze(-1).to(
                device=hidden.device, dtype=torch.float32
            )
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        features.append(pooled.cpu().numpy())
    return np.concatenate(features, axis=0)


def train_head(features, labels, *, l2=1e-4, max_iter=500, tol=1e-7, classes=None):
    """Fit ``multinomial logistic regression`` on ``features`` and return the head.

    The loss is the mean cross-entropy plus ``l2 / 2 * ||weights||^2``; the bias
    is not penalised. The optimiser is full-batch gradient descent with a
    backtracking line search, which needs no learning rate tuned to the scale
    of the features, plus a step growth after each success.

    The search runs on the standardised features, because a frozen backbone
    hands out columns whose scales differ by orders of magnitude and the plain
    problem is then badly conditioned. The mean and the standard deviation are
    folded back into ``weights`` and ``bias`` before returning, so the head is
    still one linear map of the raw features: :func:`predict_proba` needs no
    statistics saved next to it and a reloaded head gives the same numbers.

    The start is the zero head, so two calls on the same input give exactly the
    same weights. The head is a dict of ``weights`` ``(n_features, n_classes)``
    and ``bias`` ``(n_classes,)``, the two arrays the artifact stores.
    """
    features = _as_features(features, "features")
    labels = _as_labels(labels, features.shape[0])
    if l2 < 0.0:
        raise ValueError("l2 must be zero or positive")
    n_rows, n_features = features.shape
    n_classes = classes if classes is not None else int(labels.max()) + 1
    if n_classes < 2:
        raise ValueError("train_head needs at least two classes")
    if labels.max() >= n_classes:
        raise ValueError(f"labels reach {labels.max()} but there are {n_classes} classes")

    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    standardised = (features - mean) / scale

    one_hot = np.zeros((n_rows, n_classes))
    one_hot[np.arange(n_rows), labels] = 1.0
    weights = np.zeros((n_features, n_classes))
    bias = np.zeros(n_classes)

    def objective(candidate_weights, candidate_bias):
        logits = standardised @ candidate_weights + candidate_bias
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_normaliser = np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        picked = shifted[np.arange(n_rows), labels] - log_normaliser[:, 0]
        return -picked.mean() + 0.5 * l2 * float(np.sum(candidate_weights**2))

    loss = objective(weights, bias)
    step = 1.0
    for _iteration in range(max_iter):
        difference = (softmax(standardised @ weights + bias) - one_hot) / n_rows
        weight_gradient = standardised.T @ difference + l2 * weights
        bias_gradient = difference.sum(axis=0)
        gradient_square = float(
            np.sum(weight_gradient**2) + np.sum(bias_gradient**2)
        )
        if gradient_square < tol**2:
            break
        accepted = False
        for _try in range(_MAX_SHRINKS):
            candidate_weights = weights - step * weight_gradient
            candidate_bias = bias - step * bias_gradient
            candidate_loss = objective(candidate_weights, candidate_bias)
            if candidate_loss <= loss - _ARMIJO * step * gradient_square:
                accepted = True
                break
            step *= _STEP_SHRINK
        if not accepted:
            break
        weights = candidate_weights
        bias = candidate_bias
        loss = candidate_loss
        step *= _STEP_GROW

    raw_weights = weights / scale[:, None]
    raw_bias = bias - mean @ raw_weights
    return {"weights": raw_weights, "bias": raw_bias}


def predict_proba(features, head):
    """Return one probability row per feature row, in the order of ``INTENT_IDS``."""
    features = _as_features(features, "features")
    logits = predict_logits(features, head)
    return softmax(logits)


def predict_logits(features, head):
    """Return the raw logits of ``features`` under ``head``, before any temperature."""
    features = _as_features(features, "features")
    weights, bias = _as_head(head)
    if features.shape[1] != weights.shape[0]:
        raise ValueError(
            f"features have {features.shape[1]} columns but the head has {weights.shape[0]}"
        )
    return features @ weights + bias


def save_head(path, head):
    """Write the two arrays of ``head`` to ``path`` as an uncompressed ``.npz``."""
    weights, bias = _as_head(head)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        np.savez(handle, weights=weights, bias=bias)


def load_head(path):
    """Read a head written by :func:`save_head`."""
    with np.load(Path(path)) as data:
        return {"weights": data["weights"], "bias": data["bias"]}


def temperature_hit_bound(temperature):
    """Return ``"lower"``, ``"upper"`` or ``None`` for a fitted temperature.

    :func:`fit_temperature` clamps its answer to :data:`TEMPERATURE_BOUNDS`, so
    a value on a bound means the optimum of the search sat outside the interval.
    That is a signal of a near-perfect separation (the logits are much more
    confident than their accuracy, or the other way round) or of an anomalous
    scale of the logits, and the result JSON carries it so a reader never takes
    a clamped T as a fitted one.

    The comparison is relative, not exact: the search runs on ``log T`` and
    stops when the bracket is narrower than ``1e-9`` in that space, so an
    optimum outside the interval comes back a hair inside the bound rather than
    on it (``0.0500000000225`` for a lower bound of ``0.05``).
    """
    low, high = TEMPERATURE_BOUNDS
    if math.isclose(temperature, low, rel_tol=_BOUND_TOLERANCE):
        return "lower"
    if math.isclose(temperature, high, rel_tol=_BOUND_TOLERANCE):
        return "upper"
    return None


def run(
    train_rows,
    valid_rows,
    test_rows,
    *,
    backbone_id,
    embedder=None,
    backbone=None,
    model_id=None,
    revision=None,
    out_dir=DEFAULT_ARTIFACT_DIR,
    result_path=DEFAULT_RESULT_PATH,
    target_precision=0.95,
    bins=15,
    l2=1e-4,
    limit=None,
):
    """Train the head, choose T and tau, score the test split and write the artifacts.

    ``embedder(texts, backbone) -> features`` replaces :func:`embed`, so the
    tests measure the whole path with a stub. ``backbone`` is passed through to
    the embedder and is only needed when the real :func:`embed` runs.

    ``limit`` keeps the first N rows of each split, for the smoke pass of T16.
    The temperature and tau come from the validation split only; the test split
    is scored once, after both are fixed.
    """
    train_rows = _limited(train_rows, limit)
    valid_rows = _limited(valid_rows, limit)
    test_rows = _limited(test_rows, limit)
    for name, rows in (
        ("train", train_rows),
        ("validation", valid_rows),
        ("test", test_rows),
    ):
        if not rows:
            raise ValueError(f"the {name} split is empty")

    model_id, revision = _resolve_backbone(backbone_id, model_id, revision)
    embedder = embedder if embedder is not None else embed
    train_features = _split_features(embedder, train_rows, backbone, "train")
    valid_features = _split_features(embedder, valid_rows, backbone, "validation")
    test_features = _split_features(embedder, test_rows, backbone, "test")
    if valid_features.shape[1] != train_features.shape[1]:
        raise ValueError(
            "the validation features have a different width from the train ones"
        )
    if test_features.shape[1] != train_features.shape[1]:
        raise ValueError("the test features have a different width from the train ones")

    train_labels = _split_labels(train_rows)
    valid_labels = _split_labels(valid_rows)
    test_labels = _split_labels(test_rows)

    head = train_head(
        train_features, train_labels, l2=l2, classes=len(INTENT_IDS)
    )

    valid_logits = predict_logits(valid_features, head)
    temperature = fit_temperature(valid_logits, valid_labels)
    temperature_bound = temperature_hit_bound(temperature)
    valid_probs = softmax(valid_logits / temperature)
    tau = pick_threshold(valid_probs, valid_labels, target_precision=target_precision)

    test_logits = predict_logits(test_features, head)
    test_probs_before = softmax(test_logits)
    test_probs_after = softmax(test_logits / temperature)
    routing = route_stats(test_probs_after, test_labels, tau)

    out_dir = Path(out_dir)
    head_path = out_dir / HEAD_FILE
    config_path = out_dir / CONFIG_FILE
    save_head(head_path, head)

    config = {
        "model": "decision_v0",
        "backbone_id": backbone_id,
        "model_id": model_id,
        "revision": revision,
        "pooling": POOLING,
        "prompt": PROMPT_TEMPLATE,
        "labels": list(INTENT_IDS),
        "feature_size": int(train_features.shape[1]),
        "temperature": temperature,
        "tau": tau,
        "target_precision": target_precision,
        "l2": l2,
        "head": HEAD_FILE,
    }
    write_json(config_path, config)

    warnings = _warnings(temperature_bound, tau)
    document = {
        "model": "decision_v0",
        "backbone": {
            "id": backbone_id,
            "model_id": model_id,
            "revision": revision,
            "pooling": POOLING,
            "prompt": PROMPT_TEMPLATE,
        },
        "labels": list(INTENT_IDS),
        "feature_size": int(train_features.shape[1]),
        "head": {
            "l2": l2,
            "path": _display_path(head_path),
            "config": _display_path(config_path),
        },
        "splits": {
            "train": len(train_rows),
            "valid": len(valid_rows),
            "test": len(test_rows),
        },
        "temperature": {
            "value": temperature,
            "bounds": list(TEMPERATURE_BOUNDS),
            "hit": temperature_bound,
        },
        "routing": {
            "tau": tau,
            "target_precision": target_precision,
            "no_threshold": tau == NO_THRESHOLD,
            **routing,
        },
        "test": {
            "n": len(test_rows),
            "accuracy": accuracy(test_probs_after, test_labels),
            "macro_f1": macro_f1(test_probs_after, test_labels),
            "ece_before": ece(test_probs_before, test_labels, bins),
            "ece_after": ece(test_probs_after, test_labels, bins),
            "confusion": confusion(test_probs_after, test_labels).tolist(),
            "reliability_bins": reliability_bins(test_probs_after, test_labels, bins),
            "reliability_bins_before": reliability_bins(
                test_probs_before, test_labels, bins
            ),
            "worst_errors": _worst_errors(
                [row["text"] for row in test_rows],
                [row["intent"] for row in test_rows],
                test_probs_after,
                test_labels,
            ),
        },
        "warnings": warnings,
        "run": run_record(TRAIN_PACKAGES),
    }
    write_json(result_path, document)
    return document


def read_rows(path):
    """Read a JSONL split: one ``{"text", "intent", ...}`` object per line."""
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if "text" not in row or "intent" not in row:
            raise ValueError(f"{path}:{number}: row needs both text and intent")
        rows.append(row)
    return rows


def write_json(path, document):
    """Write ``document`` as indented JSON, creating its directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv=None, embedder=None, backbone=None):
    parser = argparse.ArgumentParser(
        prog="python -m hybrid_voice_kit.decision.train",
        description="Train the decision head of the v0 model and score the test set.",
    )
    parser.add_argument(
        "--backbone", required=True, help="a backbone id of BACKBONES, or a label of your own"
    )
    parser.add_argument(
        "--model-id", default=None, help="Hugging Face model id; overrides the registry"
    )
    parser.add_argument(
        "--revision", default=None, help="pinned revision; overrides the registry"
    )
    parser.add_argument(
        "--data", default=str(DEFAULT_DATA_DIR), help="directory with train and valid JSONL"
    )
    parser.add_argument("--test", default=str(DEFAULT_TEST_PATH), help="test JSONL path")
    parser.add_argument(
        "--out-dir", default=str(DEFAULT_ARTIFACT_DIR), help="directory of head and config"
    )
    parser.add_argument(
        "--result", default=str(DEFAULT_RESULT_PATH), help="result JSON path"
    )
    parser.add_argument(
        "--target-precision",
        type=float,
        default=0.95,
        help="precision the kept on-phone turns must reach on validation",
    )
    parser.add_argument("--bins", type=int, default=15, help="ECE and reliability bins")
    parser.add_argument("--l2", type=float, default=1e-4, help="L2 penalty of the head")
    parser.add_argument(
        "--limit", type=int, default=None, help="first N rows of each split; smoke run"
    )
    args = parser.parse_args(argv)

    data_dir = Path(args.data)
    backbone_id = args.backbone
    model_id = args.model_id
    revision = args.revision
    loaded = backbone
    if embedder is None and loaded is None:
        model_id, revision = _resolve_backbone(backbone_id, model_id, revision)
        loaded = load_backbone(model_id, revision)

    document = run(
        read_rows(data_dir / "train.jsonl"),
        read_rows(data_dir / "valid.jsonl"),
        read_rows(args.test),
        backbone_id=backbone_id,
        embedder=embedder,
        backbone=loaded,
        model_id=model_id,
        revision=revision,
        out_dir=args.out_dir,
        result_path=args.result,
        target_precision=args.target_precision,
        bins=args.bins,
        l2=args.l2,
        limit=args.limit,
    )
    print(
        f"wrote {args.result}: accuracy {document['test']['accuracy']:.4f}, "
        f"ECE {document['test']['ece_before']:.4f} -> "
        f"{document['test']['ece_after']:.4f}, "
        f"T {document['temperature']['value']:.4f}, "
        f"tau {document['routing']['tau']:.4f}, "
        f"server share {document['routing']['server_share']:.4f}"
    )
    return document


def _resolve_backbone(backbone_id, model_id, revision):
    info = BACKBONES.get(backbone_id, {})
    model_id = model_id if model_id is not None else info.get("model_id")
    revision = revision if revision is not None else info.get("revision")
    if model_id is None:
        valid = ", ".join(sorted(BACKBONES))
        raise ValueError(
            f"unknown backbone {backbone_id!r}; valid ids: {valid}, or pass a model id"
        )
    return model_id, revision


def _limited(rows, limit):
    rows = list(rows)
    if limit is None:
        return rows
    if limit < 1:
        raise ValueError("limit must be one or more")
    return rows[:limit]


def _split_features(embedder, rows, backbone, name):
    features = embedder([row["text"] for row in rows], backbone)
    features = _as_features(features, f"{name} features")
    if features.shape[0] != len(rows):
        raise ValueError(
            f"{name} has {len(rows)} rows but its embedder returned {features.shape[0]}"
        )
    return features


def _split_labels(rows):
    labels = []
    for row in rows:
        if "intent" not in row:
            raise ValueError(f"a row without intent: {row!r}")
        labels.append(index_of(row["intent"]))
    return np.asarray(labels, dtype=np.int64)


def _worst_errors(texts, intents, probs, labels, count=WORST_ERRORS):
    """Return up to ``count`` test rows whose top intent is wrong, worst first.

    The loss of a row is ``-log`` of the probability it gives to the true
    intent, so a confident mistake comes before a hesitant one; the text, both
    intent names and the confidence travel with it, because the report of T17
    has nothing else to read. Ties keep the order of the test split.
    """
    top = probs.argmax(axis=1)
    confidence = probs.max(axis=1)
    picked = np.clip(probs[np.arange(labels.shape[0]), labels], _MIN_PROBABILITY, None)
    losses = -np.log(picked)
    wrong = np.flatnonzero(top != labels)
    order = wrong[np.argsort(-losses[wrong], kind="stable")]
    return [
        {
            "text": texts[int(row)],
            "intent": intents[int(row)],
            "predicted": INTENT_IDS[int(top[row])],
            "confidence": float(confidence[row]),
            "loss": float(losses[row]),
        }
        for row in order[:count]
    ]


def _display_path(path):
    """Return ``path`` without the machine prefix, for a JSON that gets committed.

    A path inside the working directory is written relative to it, which is
    what the default artifact and result paths already are. Anything else
    (an absolute ``--out-dir``, a temporary directory in a test) keeps only
    its name, so no home directory can reach a result file.
    """
    path = Path(path)
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def _warnings(temperature_bound, tau):
    warnings = []
    low, high = TEMPERATURE_BOUNDS
    if temperature_bound == "lower":
        warnings.append(
            f"the fitted temperature reached the lower bound {low}: the validation "
            "logits are far less confident than their accuracy, or their scale is anomalous"
        )
    elif temperature_bound == "upper":
        warnings.append(
            f"the fitted temperature reached the upper bound {high}: the validation "
            "logits are far more confident than their accuracy, or their scale is anomalous"
        )
    if tau == NO_THRESHOLD:
        warnings.append(
            "no threshold reached the target precision on validation: "
            "every turn goes to the server"
        )
    return warnings


def _as_head(head):
    try:
        weights = np.asarray(head["weights"], dtype=np.float64)
        bias = np.asarray(head["bias"], dtype=np.float64)
    except KeyError as error:
        raise ValueError("a head needs both weights and bias") from error
    if weights.ndim != 2:
        raise ValueError("the head weights must be a 2-D array")
    if bias.ndim != 1:
        raise ValueError("the head bias must be a 1-D array")
    if weights.shape[1] != bias.shape[0]:
        raise ValueError("the head weights and bias disagree on the number of classes")
    if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(bias))):
        raise ValueError("the head has a non-finite value")
    return weights, bias


def _as_features(features, name):
    array = np.asarray(features, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array, got {array.ndim} dimension(s)")
    if array.shape[0] == 0:
        raise ValueError(f"{name} has no row")
    if array.shape[1] == 0:
        raise ValueError(f"{name} has no column")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} has a non-finite value")
    return array


def _as_labels(labels, n_rows):
    array = np.asarray(labels)
    if array.ndim != 1:
        raise ValueError("labels must be a 1-D array")
    if array.shape[0] != n_rows:
        raise ValueError(f"labels has {array.shape[0]} rows but the features have {n_rows}")
    if not np.issubdtype(array.dtype, np.integer):
        raise ValueError("labels must be label indices from the closed intent list")
    if array.min() < 0:
        raise ValueError("labels must be zero or positive")
    return array.astype(np.int64)


if __name__ == "__main__":
    main()
