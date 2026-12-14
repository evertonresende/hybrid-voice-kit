#!/usr/bin/env bash
# Benchmark commercial direct ONNX TTS voices on Colab without GPL dependencies (R2-B2).
#
# Run from the root of a clone at the SHA under test, splitting synth (GPL-free
# environment) and score (GPU reference ASR) into two clean phases:
#
#   bash colab/r2_tts_bench.sh setup-synth
#   bash colab/r2_tts_bench.sh synth [--limit N]
#   bash colab/r2_tts_bench.sh setup-score
#   bash colab/r2_tts_bench.sh score [--limit N]
#
# It never clones, commits or pushes, and it never reads a token. Every path is
# relative to the repo root, and all outputs go under data/, models/ or out/.
set -euo pipefail

THREADS="${THREADS:-2}"
LIMIT=""

MANIFEST="data/fleurs_pt_br/manifest.jsonl"
FLEURS_OUT="data/fleurs_pt_br"

# Every download is pinned to the full revision (or release tag) in THIRD_PARTY.md.
KOKORO_RELEASE="model-files-v1.1"
PIPER_REPO="rhasspy/piper-voices"
PIPER_REV="5ec43b186ef915a195d3ddbcfd9916e76c503c3f"
ASR_REPO="openai/whisper-large-v3"
ASR_REV="06f233fe06e710322aca913c1bc4249a0d71fce1"

TTS_IDS=("kokoro-pt-pf_dora-direct" "kokoro-pt-pm_alex-direct" "piper-pt-cadu-direct")

usage() {
  cat <<'EOF'
usage: bash colab/r2_tts_bench.sh <setup-synth|synth|setup-score|score> [--limit N]

  setup-synth  install only the tts-commercial extra (zero GPL), download the
               Kokoro and Piper cadu ONNX files and write the FLEURS sample
  synth        synthesize each direct commercial voice on the CPU; --limit N
               gives the smoke run
  setup-score  install the train extra, drop stale torch extensions and download
               the reference ASR
  score        score the synthesized wavs with the reference ASR on GPU
EOF
}

cpu_model() {
  if [ -r /proc/cpuinfo ]; then
    awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo
  else
    echo unknown
  fi
}

download_hf() {
  local repo="$1" revision="$2" path="$3" dest="$4"
  mkdir -p "$(dirname "$dest")"
  curl -fL --retry 3 --retry-delay 5 -o "$dest" \
    "https://huggingface.co/$repo/resolve/$revision/$path"
}

download_url() {
  local url="$1" dest="$2"
  mkdir -p "$(dirname "$dest")"
  curl -fL --retry 3 --retry-delay 5 -o "$dest" "$url"
}

setup_synth() {
  echo "colab/r2_tts_bench.sh: installing the tts-commercial extra"
  pip install -e '.[tts-commercial]'
  python -c "import importlib.util, onnxruntime; bad = [m for m in ('kokoro_onnx', 'phonemizer', 'espeakng_loader', 'piper') if importlib.util.find_spec(m) is not None]; assert bad == [], f'unexpected GPL or wrapper packages: {bad}'; print('import check: onnxruntime', onnxruntime.__version__)"

  echo "colab/r2_tts_bench.sh: downloading the direct ONNX TTS voices"
  download_url \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/$KOKORO_RELEASE/kokoro-v1.0.onnx" \
    "models/tts/kokoro-v1.0.onnx"
  download_url \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/$KOKORO_RELEASE/voices-v1.0.bin" \
    "models/tts/voices-v1.0.bin"
  for suffix in onnx onnx.json; do
    download_hf "$PIPER_REPO" "$PIPER_REV" "pt/pt_BR/cadu/medium/pt_BR-cadu-medium.$suffix" \
      "models/tts/pt_BR-cadu-medium.$suffix"
  done

  echo "colab/r2_tts_bench.sh: writing the FLEURS sample to $FLEURS_OUT"
  python -m hybrid_voice_kit.bench.fleurs --out "$FLEURS_OUT" --n 200 --seed 0

  echo "colab/r2_tts_bench.sh: nproc $(nproc)"
  echo "colab/r2_tts_bench.sh: cpu $(cpu_model)"
}

setup_score() {
  echo "colab/r2_tts_bench.sh: installing the train extra for the reference ASR"
  pip install -e '.[train]'

  # Replace stale torch extensions built against the runtime's original torch.
  pip uninstall -y torchaudio torchvision torchao
  python -c 'import torch, transformers, transformers.models.whisper.modeling_whisper, transformers.models.whisper.processing_whisper, transformers.pipelines; print("import check: torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__); print("cuda check:", torch.cuda.get_device_name(0), torch.ones(1, device="cuda").add(1).item())'

  echo "colab/r2_tts_bench.sh: downloading the reference ASR"
  for name in config.json generation_config.json model.safetensors \
    preprocessor_config.json tokenizer.json tokenizer_config.json; do
    download_hf "$ASR_REPO" "$ASR_REV" "$name" "models/asr/whisper-large-v3/$name"
  done

  nvidia-smi -L
}

require_manifest() {
  if [ ! -f "$MANIFEST" ]; then
    echo "colab/r2_tts_bench.sh: $MANIFEST is missing; run setup-synth first" >&2
    exit 2
  fi
}

run_synth() {
  local id audio_dir result args status
  require_manifest
  for id in "${TTS_IDS[@]}"; do
    audio_dir="out/tts/$id"
    result="$OUT_DIR/tts-$id.json"
    echo "colab/r2_tts_bench.sh: tts synth $id on the CPU into $audio_dir"
    args=(
      -m hybrid_voice_kit.bench.tts synth
      --voice "$id"
      --manifest "$MANIFEST"
      --out "$audio_dir"
      --result "$result"
      --threads "$THREADS"
    )
    if [ -n "$LIMIT" ]; then
      args+=(--limit "$LIMIT")
    fi
    status=0
    python "${args[@]}" || status=$?
    if [ "$status" -ne 0 ]; then
      echo "colab/r2_tts_bench.sh: voice $id failed in synth" >&2
      exit "$status"
    fi
  done
}

run_score() {
  local id audio_dir result args status
  require_manifest
  for id in "${TTS_IDS[@]}"; do
    audio_dir="out/tts/$id"
    result="$OUT_DIR/tts-$id.json"
    echo "colab/r2_tts_bench.sh: tts score $id on the GPU"
    args=(
      -m hybrid_voice_kit.bench.tts score
      --manifest "$MANIFEST"
      --audio-dir "$audio_dir"
      --result "$result"
      --asr-device 0
    )
    if [ -n "$LIMIT" ]; then
      args+=(--limit "$LIMIT")
    fi
    status=0
    python "${args[@]}" || status=$?
    if [ "$status" -ne 0 ]; then
      echo "colab/r2_tts_bench.sh: voice $id failed in score" >&2
      exit "$status"
    fi
  done
}

if [ ! -f src/hybrid_voice_kit/bench/tts.py ]; then
  echo "colab/r2_tts_bench.sh: run it from the root of the clone" >&2
  exit 2
fi

SUBCOMMAND="${1:-}"
if [ "$#" -gt 0 ]; then
  shift
fi

case "$SUBCOMMAND" in
  setup-synth | synth | setup-score | score) ;;
  *)
    usage >&2
    exit 2
    ;;
esac

while [ "$#" -gt 0 ]; do
  case "$1" in
    --limit)
      if [ "$#" -lt 2 ]; then
        echo "colab/r2_tts_bench.sh: --limit needs a count" >&2
        usage >&2
        exit 2
      fi
      case "$2" in
        '' | *[!0-9]*)
          echo "colab/r2_tts_bench.sh: --limit needs a non-negative count, got $2" >&2
          exit 2
          ;;
      esac
      LIMIT="$2"
      shift 2
      ;;
    *)
      echo "colab/r2_tts_bench.sh: unknown argument $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if { [ "$SUBCOMMAND" = setup-synth ] || [ "$SUBCOMMAND" = setup-score ]; } && [ -n "$LIMIT" ]; then
  echo "colab/r2_tts_bench.sh: $SUBCOMMAND takes no --limit" >&2
  exit 2
fi

case "$THREADS" in
  '' | *[!0-9]*)
    echo "colab/r2_tts_bench.sh: THREADS must be a positive integer, got $THREADS" >&2
    exit 2
    ;;
esac
if [ "$THREADS" -lt 1 ]; then
  echo "colab/r2_tts_bench.sh: THREADS must be a positive integer, got $THREADS" >&2
  exit 2
fi

CORES="$(nproc)"
if [ "$CORES" -lt "$THREADS" ]; then
  echo "colab/r2_tts_bench.sh: this runtime has $CORES core(s), fewer than THREADS=$THREADS" >&2
  exit 2
fi

if [ -n "$LIMIT" ]; then
  OUT_DIR="out/smoke"
else
  OUT_DIR="out/results"
fi

case "$SUBCOMMAND" in
  setup-synth) setup_synth ;;
  synth) run_synth ;;
  setup-score) setup_score ;;
  score) run_score ;;
esac
