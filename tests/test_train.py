import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hybrid_voice_kit.decision import train
from hybrid_voice_kit.decision.intents import INTENT_IDS, OTHER, index_of
from hybrid_voice_kit.decision.metrics import NO_THRESHOLD, TEMPERATURE_BOUNDS
from hybrid_voice_kit.decision.train import (
    CONFIG_FILE,
    HEAD_FILE,
    build_prompt,
    build_prompts,
    load_backbone,
    load_head,
    predict_proba,
    save_head,
    temperature_hit_bound,
    train_head,
)

HEAVY_MODULES = (
    "ctranslate2",
    "datasets",
    "faster_whisper",
    "kokoro_onnx",
    "librosa",
    "onnxruntime",
    "pandas",
    "piper",
    "pyarrow",
    "sherpa_onnx",
    "soundfile",
    "torch",
    "transformers",
)

RESULT_TOP_LEVEL = {
    "model",
    "backbone",
    "labels",
    "feature_size",
    "head",
    "splits",
    "temperature",
    "routing",
    "test",
    "warnings",
    "run",
}

RUN_FIELDS = {
    "utc",
    "command",
    "git_sha",
    "git_dirty",
    "python",
    "platform",
    "cpu",
    "cores",
    "ram_mb",
    "gpu",
    "packages",
}

CONFIG_FIELDS = {
    "model",
    "backbone_id",
    "model_id",
    "revision",
    "pooling",
    "prompt",
    "labels",
    "feature_size",
    "temperature",
    "tau",
    "target_precision",
    "l2",
    "head",
}

MARKERS = (
    ("timer", "set_timer"),
    ("musica", "play_music"),
    ("pedido", "order_status"),
    ("atendente", "talk_to_support"),
)
"""Words that tell the stub embedder which intent a text belongs to."""

def _stub_embedder(texts, _backbone=None):
    """Return one feature row per text, grouped by the marker word it contains.

    Each known intent gets its own direction in a five-dimensional space and
    ``other`` gets a fifth one, so a linear head can separate the classes the
    test writes. The tiny offset comes from the text itself, so the same text
    always gives the same row.
    """
    rows = []
    for text in texts:
        vector = np.full(len(INTENT_IDS), 0.01)
        intent = next((name for word, name in MARKERS if word in text), OTHER)
        vector[index_of(intent)] = 2.0
        vector += (len(text) % 7) * 1e-3
        rows.append(vector)
    return np.asarray(rows)


def _rows(intent, prefix, n):
    return [{"text": f"{prefix} numero {i}", "intent": intent} for i in range(n)]


def _dataset():
    train_rows = []
    valid_rows = []
    test_rows = []
    for word, intent in MARKERS:
        train_rows += _rows(intent, f"{word} treino", 12)
        valid_rows += _rows(intent, f"{word} validacao", 6)
        test_rows += _rows(intent, f"{word} teste", 6)
    train_rows += _rows(OTHER, "conversa treino", 12)
    valid_rows += _rows(OTHER, "conversa validacao", 6)
    test_rows += _rows(OTHER, "conversa teste", 6)
    return train_rows, valid_rows, test_rows


def _run(tmp_path, **overrides):
    train_rows, valid_rows, test_rows = _dataset()
    kwargs = {
        "backbone_id": "qwen2.5-0.5b-instruct",
        "embedder": _stub_embedder,
        "out_dir": tmp_path / "artifacts",
        "result_path": tmp_path / "results" / "decision_v0.json",
    }
    kwargs.update(overrides)
    return train.run(train_rows, valid_rows, test_rows, **kwargs)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _separable_toy(n_per_class=30, features=5, seed=0):
    rng = np.random.default_rng(seed)
    centres = np.eye(features)[: len(INTENT_IDS)] * 3.0
    labels = np.repeat(np.arange(len(INTENT_IDS)), n_per_class)
    rows = np.concatenate(
        [centres[c] + rng.normal(0.0, 0.2, (n_per_class, features)) for c in range(len(INTENT_IDS))]
    )
    return rows, labels


def test_train_head_reaches_full_accuracy_on_separable_features():
    features, labels = _separable_toy()

    head = train_head(features, labels)

    assert (predict_proba(features, head).argmax(axis=1) == labels).mean() == 1.0


def test_train_head_is_deterministic():
    features, labels = _separable_toy()

    first = train_head(features, labels)
    second = train_head(features, labels)

    assert np.array_equal(first["weights"], second["weights"])
    assert np.array_equal(first["bias"], second["bias"])


def test_train_head_survives_a_feature_scale_change():
    features, labels = _separable_toy()

    head = train_head(features * 1_000.0, labels)

    assert (predict_proba(features * 1_000.0, head).argmax(axis=1) == labels).mean() == 1.0


def test_saving_then_loading_the_head_gives_the_same_probabilities(tmp_path):
    features, labels = _separable_toy()
    head = train_head(features, labels)

    save_head(tmp_path / HEAD_FILE, head)
    reloaded = load_head(tmp_path / HEAD_FILE)

    assert np.allclose(predict_proba(features, reloaded), predict_proba(features, head))


def test_predict_proba_rejects_features_of_another_width():
    features, labels = _separable_toy()
    head = train_head(features, labels)

    with pytest.raises(ValueError, match="columns"):
        predict_proba(features[:, :2], head)


def test_train_head_rejects_a_label_outside_the_declared_classes():
    features, labels = _separable_toy()

    with pytest.raises(ValueError, match="classes"):
        train_head(features, labels, classes=3)


def test_the_prompt_is_the_same_prefix_for_every_text():
    first = build_prompt("coloca um timer")
    second = build_prompt("toca jazz")

    assert first.startswith(second.split("Pedido:")[0])
    assert first.endswith("Intenção:")
    assert "coloca um timer" in first
    assert build_prompts(["a", "b"]) == [build_prompt("a"), build_prompt("b")]


def test_temperature_hit_bound_only_reports_a_value_on_a_bound():
    low, high = TEMPERATURE_BOUNDS

    assert temperature_hit_bound(low) == "lower"
    assert temperature_hit_bound(high) == "upper"
    assert temperature_hit_bound(1.0) is None


def test_temperature_hit_bound_sees_an_optimum_the_search_returns_inside_the_bound():
    low, high = TEMPERATURE_BOUNDS

    assert temperature_hit_bound(low * (1.0 + 1e-9)) == "lower"
    assert temperature_hit_bound(high * (1.0 - 1e-9)) == "upper"
    assert temperature_hit_bound(0.06) is None


def test_a_perfectly_separated_stub_reports_the_temperature_bound(tmp_path):
    document = _run(tmp_path)

    low, high = TEMPERATURE_BOUNDS
    value = document["temperature"]["value"]
    assert value == pytest.approx(low, rel=1e-6) or value == pytest.approx(high, rel=1e-6)
    assert document["temperature"]["hit"] == temperature_hit_bound(value)
    assert any("bound" in warning for warning in document["warnings"])


def test_run_writes_the_result_and_the_artifacts(tmp_path):
    document = _run(tmp_path)

    assert (tmp_path / "artifacts" / HEAD_FILE).is_file()
    assert (tmp_path / "artifacts" / CONFIG_FILE).is_file()
    written = _read(tmp_path / "results" / "decision_v0.json")
    assert written == json.loads(json.dumps(document))


def test_the_result_has_every_field_and_the_run_record(tmp_path):
    document = _run(tmp_path)

    assert set(document) == RESULT_TOP_LEVEL
    assert set(document["run"]) == RUN_FIELDS
    for key in ("value", "bounds", "hit"):
        assert key in document["temperature"]
    for key in ("tau", "target_precision", "no_threshold", "n", "kept", "coverage", "server_share"):
        assert key in document["routing"]
    for key in (
        "n",
        "accuracy",
        "macro_f1",
        "ece_before",
        "ece_after",
        "confusion",
        "reliability_bins",
        "reliability_bins_before",
        "worst_errors",
    ):
        assert key in document["test"]
    assert document["labels"] == list(INTENT_IDS)
    assert document["backbone"]["id"] == "qwen2.5-0.5b-instruct"


def test_the_config_keeps_every_fact_the_head_needs(tmp_path):
    document = _run(tmp_path)

    config = _read(tmp_path / "artifacts" / CONFIG_FILE)

    assert set(config) >= CONFIG_FIELDS
    assert config["labels"] == list(INTENT_IDS)
    assert config["pooling"] == "mean_last_hidden_state"
    assert config["temperature"] == document["temperature"]["value"]
    assert config["tau"] == document["routing"]["tau"]
    assert config["feature_size"] == document["feature_size"]
    assert config["backbone_id"] == "qwen2.5-0.5b-instruct"
    assert config["revision"]


def test_the_confusion_matrix_has_one_row_per_intent(tmp_path):
    document = _run(tmp_path)

    matrix = np.asarray(document["test"]["confusion"])
    assert matrix.shape == (len(INTENT_IDS), len(INTENT_IDS))
    assert matrix.sum() == document["test"]["n"]


def test_the_temperature_and_tau_come_from_validation_only(tmp_path):
    first = _run(tmp_path)
    train_rows, valid_rows, test_rows = _dataset()
    flipped = [
        {"text": row["text"], "intent": OTHER if row["intent"] != OTHER else "set_timer"}
        for row in test_rows
    ]

    second = train.run(
        train_rows,
        valid_rows,
        flipped,
        backbone_id="qwen2.5-0.5b-instruct",
        embedder=_stub_embedder,
        out_dir=tmp_path / "shuffled",
        result_path=tmp_path / "shuffled.json",
    )

    assert first["temperature"]["value"] == second["temperature"]["value"]
    assert first["routing"]["tau"] == second["routing"]["tau"]
    assert first["test"]["accuracy"] != second["test"]["accuracy"]


def test_the_stub_run_sends_the_unconfident_turns_to_the_server(tmp_path):
    document = _run(tmp_path)

    assert document["routing"]["n"] == document["test"]["n"]
    assert document["routing"]["server_share"] == pytest.approx(
        1.0 - document["routing"]["coverage"]
    )


def test_a_fitted_temperature_inside_the_bounds_raises_no_bound_warning(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "fit_temperature", lambda _logits, _labels: 1.7)

    document = _run(tmp_path)

    assert document["temperature"]["hit"] is None
    assert not any("bound" in warning for warning in document["warnings"])


def test_the_warning_names_the_bound_when_the_temperature_clamps(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "fit_temperature", lambda _logits, _labels: TEMPERATURE_BOUNDS[1])

    document = _run(tmp_path)

    assert document["temperature"]["hit"] == "upper"
    warning = next(item for item in document["warnings"] if "upper bound" in item)
    assert "more confident" in warning


def test_the_lower_bound_warning_says_the_logits_are_less_confident(monkeypatch, tmp_path):
    monkeypatch.setattr(train, "fit_temperature", lambda _logits, _labels: TEMPERATURE_BOUNDS[0])

    document = _run(tmp_path)

    assert document["temperature"]["hit"] == "lower"
    warning = next(item for item in document["warnings"] if "lower bound" in item)
    assert "less confident" in warning
    assert "more confident" not in warning


def _noisy_embedder(texts, _backbone=None):
    """Return rows whose classes overlap, so no threshold reaches a target of 1.0."""
    rows = np.zeros((len(texts), len(INTENT_IDS)))
    for number, _text in enumerate(texts):
        rows[number] = (number % 3) * 0.1
        rows[number, 0] = 1.0
    return rows


def test_the_warning_says_every_turn_goes_to_the_server_without_a_threshold(tmp_path):
    document = _run(tmp_path, target_precision=1.0, embedder=_noisy_embedder)

    assert document["routing"]["tau"] == NO_THRESHOLD
    assert document["routing"]["no_threshold"] is True
    assert document["routing"]["server_share"] == pytest.approx(1.0)
    assert any("every turn goes to the server" in warning for warning in document["warnings"])


def test_an_empty_split_is_rejected(tmp_path):
    _train_rows, valid_rows, test_rows = _dataset()

    with pytest.raises(ValueError, match="train split is empty"):
        train.run(
            [],
            valid_rows,
            test_rows,
            backbone_id="qwen2.5-0.5b-instruct",
            embedder=_stub_embedder,
            out_dir=tmp_path / "a",
            result_path=tmp_path / "r.json",
        )


def test_an_embedder_that_drops_a_row_is_rejected(tmp_path):
    train_rows, valid_rows, test_rows = _dataset()

    def short_embedder(texts, _backbone=None):
        return _stub_embedder(texts, _backbone)[:-1]

    with pytest.raises(ValueError, match="embedder returned"):
        train.run(
            train_rows,
            valid_rows,
            test_rows,
            backbone_id="qwen2.5-0.5b-instruct",
            embedder=short_embedder,
            out_dir=tmp_path / "a",
            result_path=tmp_path / "r.json",
        )


def test_an_unknown_backbone_without_a_model_id_is_rejected(tmp_path):
    train_rows, valid_rows, test_rows = _dataset()

    with pytest.raises(ValueError, match="unknown backbone"):
        train.run(
            train_rows,
            valid_rows,
            test_rows,
            backbone_id="not-a-model",
            embedder=_stub_embedder,
            out_dir=tmp_path / "a",
            result_path=tmp_path / "r.json",
        )


def test_limit_keeps_the_first_rows_of_each_split(tmp_path):
    document = _run(tmp_path, limit=4)

    assert document["splits"] == {"train": 4, "valid": 4, "test": 4}


def test_main_runs_with_a_stub_embedder(tmp_path, capsys):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    train_rows, valid_rows, test_rows = _dataset()
    _write_jsonl(data_dir / "train.jsonl", train_rows)
    _write_jsonl(data_dir / "valid.jsonl", valid_rows)
    _write_jsonl(tmp_path / "test.jsonl", test_rows)

    train.main(
        [
            "--backbone",
            "qwen2.5-0.5b-instruct",
            "--data",
            str(data_dir),
            "--test",
            str(tmp_path / "test.jsonl"),
            "--out-dir",
            str(tmp_path / "artifacts"),
            "--result",
            str(tmp_path / "result.json"),
        ],
        embedder=_stub_embedder,
    )

    assert (tmp_path / "artifacts" / HEAD_FILE).is_file()
    assert "accuracy" in capsys.readouterr().out


def _write_jsonl(path, rows):
    Path(path).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
    )


def test_read_rows_rejects_a_row_without_an_intent(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"text": "oi"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="text and intent"):
        train.read_rows(path)


def test_importing_train_loads_no_heavy_library():
    code = (
        "import sys\n"
        "import hybrid_voice_kit.decision.train\n"
        f"heavy = [name for name in {HEAVY_MODULES!r} if name in sys.modules]\n"
        "print(','.join(heavy))\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == ""


def _run_with_wrong_test_rows(tmp_path):
    """Run on the stub dataset with three test labels flipped, so errors exist."""
    train_rows, valid_rows, test_rows = _dataset()
    wrong = [
        {"text": row["text"], "intent": "play_music" if row["intent"] != "play_music" else OTHER}
        for row in test_rows[:3]
    ]
    return train.run(
        train_rows,
        valid_rows,
        wrong + test_rows[3:],
        backbone_id="qwen2.5-0.5b-instruct",
        embedder=_stub_embedder,
        out_dir=tmp_path / "artifacts",
        result_path=tmp_path / "results" / "decision_v0.json",
    )


def _wrong_rows(document):
    matrix = np.asarray(document["test"]["confusion"])
    return int(matrix.sum() - np.trace(matrix))


def test_the_worst_errors_are_the_confident_mistakes_in_order(tmp_path):
    document = _run_with_wrong_test_rows(tmp_path)

    errors = document["test"]["worst_errors"]
    assert 0 < len(errors) <= train.WORST_ERRORS
    assert [row["loss"] for row in errors] == sorted(
        (row["loss"] for row in errors), reverse=True
    )
    for row in errors:
        assert set(row) == {"text", "intent", "predicted", "confidence", "loss"}
        assert row["intent"] in INTENT_IDS
        assert row["predicted"] in INTENT_IDS
        assert row["predicted"] != row["intent"]
        assert 0.0 <= row["confidence"] <= 1.0
        assert row["loss"] > 0.0
    assert len(errors) == min(train.WORST_ERRORS, _wrong_rows(document))


def test_the_worst_errors_come_from_the_test_split(tmp_path):
    document = _run_with_wrong_test_rows(tmp_path)

    errors = document["test"]["worst_errors"]
    _train_rows, _valid_rows, test_rows = _dataset()
    texts = {row["text"] for row in test_rows}
    assert {row["text"] for row in errors} <= texts


def test_the_worst_errors_keep_at_most_ten_rows():
    probs = np.full((25, len(INTENT_IDS)), 0.01)
    probs[:, 0] = 0.9
    labels = np.ones(25, dtype=np.int64)

    errors = train._worst_errors(
        [f"texto {i}" for i in range(25)], [INTENT_IDS[1]] * 25, probs, labels
    )

    assert len(errors) == train.WORST_ERRORS == 10


def test_a_perfect_test_set_has_no_worst_errors(tmp_path):
    document = _run(tmp_path)

    assert document["test"]["worst_errors"] == []


def test_the_head_paths_in_the_result_never_hold_a_machine_path(tmp_path):
    document = _run(tmp_path)

    assert document["head"]["path"] == HEAD_FILE
    assert document["head"]["config"] == CONFIG_FILE


def test_a_relative_out_dir_is_written_as_a_relative_path(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    train_rows, valid_rows, test_rows = _dataset()

    document = train.run(
        train_rows,
        valid_rows,
        test_rows,
        backbone_id="qwen2.5-0.5b-instruct",
        embedder=_stub_embedder,
        out_dir="artifacts",
        result_path="results/decision_v0.json",
    )

    assert document["head"]["path"] == "artifacts/head.npz"
    assert document["head"]["config"] == "artifacts/config.json"


class _BareTensor:
    """A numpy array with the handful of torch tensor methods ``embed`` calls.

    The arithmetic keeps the class of the left operand, so a half-precision
    tensor stays half-precision through the pooling, as it would in torch.
    """

    def __init__(self, values, device="cpu"):
        self.values = np.asarray(values, dtype=np.float32)
        self.device = device

    def _wrap(self, values, device=None):
        return type(self)(values, device or self.device)

    def to(self, device=None, dtype=None):
        return self._wrap(self.values, device)

    def float(self):
        return _BareTensor(self.values, self.device)

    def unsqueeze(self, axis):
        return self._wrap(np.expand_dims(self.values, axis))

    def __mul__(self, other):
        return self._wrap(self.values * other.values)

    def sum(self, dim):
        return self._wrap(self.values.sum(axis=dim))

    def clamp(self, min=0.0):
        return self._wrap(np.clip(self.values, min, None))

    def __truediv__(self, other):
        return self._wrap(self.values / other.values)

    def cpu(self):
        return self._wrap(self.values, "cpu")

    def numpy(self):
        return self.values


class _BfloatTensor(_BareTensor):
    """A half-precision tensor: ``.float()`` is the only way to widen it.

    ``.numpy()`` raises the very ``TypeError`` of NumPy on a ``bfloat16``
    array, so the test fails if ``embed`` ever converts without widening.
    """

    def float(self):
        return _BareTensor(self.values, self.device)

    def numpy(self):
        raise TypeError("Got unsupported ScalarType BFloat16")


class _StubModule:
    def __init__(self, name):
        self.__name__ = name


class _NoGrad:
    def __init__(self, uses):
        self.uses = uses
        self.uses.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *_exception):
        return False


def _install_fake_torch(monkeypatch, device="cpu", *, no_grad_uses=None):
    """Put a ``torch`` module with the few attributes of these paths in ``sys.modules``."""
    uses = no_grad_uses if no_grad_uses is not None else []
    fake = _StubModule("torch")
    fake.float32 = "float32"
    fake.float16 = "float16"
    fake.bfloat16 = "bfloat16"
    fake.cuda = _StubModule("torch.cuda")
    fake.cuda.is_available = lambda: device == "cuda"
    fake.no_grad = lambda: _NoGrad(uses)
    monkeypatch.setitem(sys.modules, "torch", fake)
    return fake


class _StubForwardOutput:
    def __init__(self, hidden):
        self.last_hidden_state = hidden


def _install_fake_transformers(monkeypatch, *, model=None, tokenizer=None, calls=None):
    """Put a ``transformers`` module whose two loaders return the given stubs."""
    fake = _StubModule("transformers")
    calls = calls if calls is not None else {}
    fake.AutoTokenizer = _StubModule("transformers.AutoTokenizer")
    fake.AutoModel = _StubModule("transformers.AutoModel")

    def from_pretrained(*args, **kwargs):
        calls.setdefault("tokenizer", []).append((args, kwargs))
        return tokenizer

    def model_from_pretrained(*args, **kwargs):
        calls.setdefault("model", []).append((args, kwargs))
        return model

    fake.AutoTokenizer.from_pretrained = from_pretrained
    fake.AutoModel.from_pretrained = model_from_pretrained
    monkeypatch.setitem(sys.modules, "transformers", fake)
    return calls


class _StubTokenizer:
    """Return one row per text, three tokens wide, with the mask of ``mask``."""

    def __init__(self, mask=(1, 1, 1)):
        self.mask = np.asarray(mask, dtype=np.float32)

    def __call__(self, batch, **_kwargs):
        return {
            "input_ids": _BareTensor(np.ones((len(batch), len(self.mask)))),
            "attention_mask": _BareTensor(np.tile(self.mask, (len(batch), 1))),
        }


class _StubModel:
    """Return a fixed hidden state and remember how the loader and the forward used it."""

    def __init__(self, hidden, device="cpu", dtype="bfloat16"):
        self.hidden = np.asarray(hidden, dtype=np.float32)
        self.device = device
        self.dtype = dtype
        self.eval_called = False
        self.moved_to = None
        self.seen = []

    def eval(self):
        self.eval_called = True
        return self

    def to(self, device):
        self.moved_to = device
        self.device = device
        return self

    def parameters(self):
        return iter([_BareTensor(np.zeros((1, 1)), self.device)])

    def __call__(self, **encoded):
        self.seen.append(encoded)
        values = self.hidden[: len(encoded["input_ids"].values)]
        tensor = _BfloatTensor if self.dtype == "bfloat16" else _BareTensor
        return _StubForwardOutput(tensor(values, self.device))


def test_load_backbone_pins_the_dtype_and_moves_the_model_to_the_device(monkeypatch):
    calls = {}
    model = _StubModel(np.zeros((2, 3, 4)))
    _install_fake_transformers(monkeypatch, model=model, tokenizer=_StubTokenizer(), calls=calls)
    _install_fake_torch(monkeypatch, device="cuda")

    tokenizer, loaded = load_backbone(
        "some/model", "a-revision", local_files_only=True, device="cuda"
    )

    assert isinstance(tokenizer, _StubTokenizer)
    assert loaded is model
    assert model.eval_called is True
    assert model.moved_to == "cuda"
    model_args, model_kwargs = calls["model"][0]
    assert model_args == ("some/model",)
    assert model_kwargs["revision"] == "a-revision"
    assert model_kwargs["local_files_only"] is True
    assert model_kwargs["dtype"] == "float32"
    tokenizer_args, tokenizer_kwargs = calls["tokenizer"][0]
    assert tokenizer_args == ("some/model",)
    assert tokenizer_kwargs["revision"] == "a-revision"
    assert tokenizer_kwargs["local_files_only"] is True


def test_load_backbone_picks_cuda_by_default(monkeypatch):
    model = _StubModel(np.zeros((2, 3, 4)))
    _install_fake_transformers(monkeypatch, model=model, tokenizer=_StubTokenizer())
    _install_fake_torch(monkeypatch, device="cuda")

    _tokenizer, loaded = load_backbone("some/model")

    assert loaded.moved_to == "cuda"


def test_load_backbone_falls_back_to_the_cpu_without_cuda(monkeypatch):
    model = _StubModel(np.zeros((2, 3, 4)))
    _install_fake_transformers(monkeypatch, model=model, tokenizer=_StubTokenizer())
    _install_fake_torch(monkeypatch, device="cpu")

    _tokenizer, loaded = load_backbone("some/model")

    assert loaded.moved_to == "cpu"


def test_embed_moves_the_batch_to_the_model_device(monkeypatch):
    _install_fake_torch(monkeypatch, device="cuda")
    tokenizer = _StubTokenizer()
    model = _StubModel(np.array([[[1.0, 3.0], [3.0, 5.0], [5.0, 7.0]]] * 2), device="cuda")

    features = train.embed(["a", "b"], (tokenizer, model))

    assert features.shape == (2, 2)
    for encoded in model.seen:
        assert encoded["input_ids"].device == "cuda"
        assert encoded["attention_mask"].device == "cuda"


def test_embed_asks_for_no_cache_and_runs_under_no_grad(monkeypatch):
    no_grad_uses = []
    _install_fake_torch(monkeypatch, no_grad_uses=no_grad_uses)
    model = _StubModel(np.ones((1, 3, 2)))

    train.embed(["a"], (_StubTokenizer(), model))

    assert model.seen[0]["use_cache"] is False
    assert len(no_grad_uses) == 1


def test_embed_widens_bfloat16_before_numpy(monkeypatch):
    _install_fake_torch(monkeypatch, device="cuda")
    hidden = np.array(
        [
            [[1.0, 3.0], [3.0, 5.0], [5.0, 7.0]],
            [[2.0, 4.0], [4.0, 6.0], [6.0, 8.0]],
        ],
        dtype=np.float32,
    )
    model = _StubModel(hidden, device="cuda", dtype="bfloat16")

    features = train.embed(["a", "b"], (_StubTokenizer(), model))

    assert features.dtype == np.float32
    assert np.allclose(features, hidden.mean(axis=1))


def test_embed_pools_only_the_tokens_the_mask_keeps(monkeypatch):
    _install_fake_torch(monkeypatch)
    hidden = np.array(
        [
            [[2.0, 2.0], [4.0, 4.0], [100.0, 100.0]],
            [[3.0, 3.0], [5.0, 5.0], [100.0, 100.0]],
        ],
        dtype=np.float32,
    )
    model = _StubModel(hidden, dtype="float32")

    features = train.embed(["a", "b"], (_StubTokenizer(mask=(1, 1, 0)), model))

    assert np.allclose(features, [[3.0, 3.0], [4.0, 4.0]])
