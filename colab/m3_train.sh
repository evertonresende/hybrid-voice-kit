#!/usr/bin/env bash
# Train and score the v0 decision model on Colab (T16).
#
# Run it from the root of a clone at the SHA under test, on a GPU runtime:
#
#   bash colab/m3_train.sh setup
#   bash colab/m3_train.sh smoke
#   bash colab/m3_train.sh full
#
# It never clones, commits or pushes, and it never reads a token. Every path is
# relative to the repo root, so the `command` of the run record has no machine
# path, and every output goes under data/ or out/, which git ignores, so the
# run leaves `git_dirty` false.
set -euo pipefail

BACKBONE="qwen2.5-0.5b-instruct"
DATA_DIR="data/decision_v0"
TEST_SET="eval/decision_v0_test.jsonl"

usage() {
  cat <<'EOF'
usage: bash colab/m3_train.sh <setup|smoke|full>

  setup  install the train extra and write the training set to data/decision_v0
  smoke  train on the first 50 rows of each split, into out/smoke/
  full   train on every row, into out/decision_v0/, and score out/results/
EOF
}

require_dataset() {
  for path in "$DATA_DIR/train.jsonl" "$DATA_DIR/valid.jsonl" "$TEST_SET"; do
    if [ ! -f "$path" ]; then
      echo "colab/m3_train.sh: $path is missing; run setup first" >&2
      exit 2
    fi
  done
}

if [ ! -f src/hybrid_voice_kit/decision/train.py ]; then
  echo "colab/m3_train.sh: run it from the root of the clone" >&2
  exit 2
fi

if [ "$#" -ne 1 ]; then
  usage >&2
  exit 2
fi

case "$1" in
  setup)
    echo "colab/m3_train.sh: installing the train extra"
    pip install -e '.[train]'
    # The train extra replaces the runtime's torch, and the runtime's own
    # torchaudio, torchvision and torchao are built against the old one;
    # transformers imports them when they are present, and no extra needs them.
    pip uninstall -y torchaudio torchvision torchao
    python -c 'import torch, transformers, transformers.models.qwen2.modeling_qwen2; print("import check: torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__); print("cuda check:", torch.cuda.get_device_name(0), torch.ones(1, device="cuda").add(1).item())'
    echo "colab/m3_train.sh: writing the training set to $DATA_DIR"
    python -m hybrid_voice_kit.decision.dataset --out "$DATA_DIR" --seed 0
    ;;
  smoke)
    require_dataset
    echo "colab/m3_train.sh: smoke run of $BACKBONE into out/smoke/"
    python -m hybrid_voice_kit.decision.train \
      --backbone "$BACKBONE" \
      --data "$DATA_DIR" \
      --limit 50 \
      --out-dir out/smoke/decision_v0 \
      --result out/smoke/decision_v0.json
    ;;
  full)
    require_dataset
    echo "colab/m3_train.sh: full run of $BACKBONE into out/decision_v0/"
    python -m hybrid_voice_kit.decision.train \
      --backbone "$BACKBONE" \
      --data "$DATA_DIR" \
      --out-dir out/decision_v0 \
      --result out/results/decision_v0.json
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
