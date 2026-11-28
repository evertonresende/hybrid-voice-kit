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

if [ ! -f src/hybrid_voice_kit/decision/train.py ]; then
  echo "colab/m3_train.sh: run it from the root of the clone" >&2
  exit 2
fi

case "${1:-}" in
  setup)
    echo "colab/m3_train.sh: installing the train extra"
    pip install -e '.[train]'
    echo "colab/m3_train.sh: writing the training set to $DATA_DIR"
    python -m hybrid_voice_kit.decision.dataset --out "$DATA_DIR" --seed 0
    ;;
  smoke)
    echo "colab/m3_train.sh: smoke run of $BACKBONE into out/smoke/"
    python -m hybrid_voice_kit.decision.train \
      --backbone "$BACKBONE" \
      --data "$DATA_DIR" \
      --limit 50 \
      --out-dir out/smoke/decision_v0 \
      --result out/smoke/decision_v0.json
    ;;
  full)
    echo "colab/m3_train.sh: full run of $BACKBONE into out/decision_v0/"
    python -m hybrid_voice_kit.decision.train \
      --backbone "$BACKBONE" \
      --data "$DATA_DIR" \
      --out-dir out/decision_v0 \
      --result out/results/decision_v0.json
    ;;
  *)
    cat >&2 <<'EOF'
usage: bash colab/m3_train.sh <setup|smoke|full>

  setup  install the train extra and write the training set to data/decision_v0
  smoke  train on the first 50 rows of each split, into out/smoke/
  full   train on every row, into out/decision_v0/, and score out/results/
EOF
    exit 2
    ;;
esac
