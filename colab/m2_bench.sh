#!/usr/bin/env bash
# Benchmark M2 on Colab: the setup, the STT run and the TTS run (T08, T09).
#
# Run it from the root of a clone at the SHA under test, on a GPU runtime:
#
#   bash colab/m2_bench.sh setup
#   bash colab/m2_bench.sh stt [--limit N]
#   bash colab/m2_bench.sh tts [--limit N]
#
# It never clones, commits or pushes, and it never reads a token. Every path is
# relative to the repo root, so the `command` of the run record has no machine
# path, and every output goes under data/, models/ or out/, which git ignores,
# so the run leaves `git_dirty` false.
set -euo pipefail

THREADS="${THREADS:-2}"
LIMIT=""

MANIFEST="data/fleurs_pt_br/manifest.jsonl"
FLEURS_OUT="data/fleurs_pt_br"

# Every download is pinned to the full revision (or the release tag, for the
# GitHub bundle) recorded in THIRD_PARTY.md.
WHISPER_SMALL_REPO="Systran/faster-whisper-small"
WHISPER_SMALL_REV="536b0662742c02347bc0e980a01041f333bce120"
PARAKEET_REPO="csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
PARAKEET_REV="ed5d745623472f97cfc2e6c2916ee248798fc5a8"
WHISPER_INT8_REPO="csukuangfj/sherpa-onnx-whisper-small"
WHISPER_INT8_REV="8f3c18b358db4d1f2fc1eae49d75cd20989e4309"
KOKORO_RELEASE="model-files-v1.1"
PIPER_REPO="rhasspy/piper-voices"
PIPER_REV="5ec43b186ef915a195d3ddbcfd9916e76c503c3f"
ASR_REPO="openai/whisper-large-v3"
ASR_REV="06f233fe06e710322aca913c1bc4249a0d71fce1"

# The ids of bench.stt.BACKENDS and bench.tts.VOICES. A new id there must be
# added here too, and tests/test_colab_scripts.py fails until it is.
STT_IDS=("parakeet-v3-int8" "whisper-small-ct2" "whisper-small-int8")
TTS_IDS=(
  "kokoro-pt-pf_dora"
  "kokoro-pt-pm_alex"
  "kokoro-pt-pf_dora-direct"
  "kokoro-pt-pm_alex-direct"
  "piper-pt-faber"
  "piper-pt-cadu"
  "piper-pt-cadu-direct"
)

usage() {
  cat <<'EOF'
usage: bash colab/m2_bench.sh <setup|stt|tts> [--limit N]

  setup  install the bench extra, download the pinned models and write the
         FLEURS sample to data/fleurs_pt_br
  stt    run every id of bench.stt.BACKENDS; --limit N gives the smoke run
  tts    run every voice of bench.tts.VOICES, synth then score; --limit N
         gives the smoke run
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

setup() {
  echo "colab/m2_bench.sh: installing the bench extra"
  pip install -e '.[bench]'

  # The bench extra replaces the runtime's torch, and the runtime's own
  # torchaudio, torchvision and torchao are built against the old one;
  # transformers imports them when they are present, and no extra needs them.
  pip uninstall -y torchaudio torchvision torchao
  python -c 'import torch, transformers, transformers.models.whisper.modeling_whisper, transformers.models.whisper.processing_whisper, transformers.pipelines; print("import check: torch", torch.__version__, "cuda", torch.version.cuda, "transformers", transformers.__version__); print("cuda check:", torch.cuda.get_device_name(0), torch.ones(1, device="cuda").add(1).item())'

  echo "colab/m2_bench.sh: downloading the STT models"
  for name in config.json model.bin tokenizer.json vocabulary.txt; do
    download_hf "$WHISPER_SMALL_REPO" "$WHISPER_SMALL_REV" "$name" \
      "models/stt/whisper-small-ct2/$name"
  done
  for name in encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt; do
    download_hf "$PARAKEET_REPO" "$PARAKEET_REV" "$name" \
      "models/stt/parakeet-v3-int8/$name"
  done
  for name in small-encoder.int8.onnx small-decoder.int8.onnx small-tokens.txt; do
    download_hf "$WHISPER_INT8_REPO" "$WHISPER_INT8_REV" "$name" \
      "models/stt/whisper-small-int8/$name"
  done

  echo "colab/m2_bench.sh: downloading the TTS voices"
  download_url \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/$KOKORO_RELEASE/kokoro-v1.0.onnx" \
    "models/tts/kokoro-v1.0.onnx"
  download_url \
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/$KOKORO_RELEASE/voices-v1.0.bin" \
    "models/tts/voices-v1.0.bin"
  for short in faber cadu; do
    voice="pt_BR-$short-medium"
    for suffix in onnx onnx.json; do
      download_hf "$PIPER_REPO" "$PIPER_REV" "pt/pt_BR/$short/medium/$voice.$suffix" \
        "models/tts/$voice.$suffix"
    done
  done

  echo "colab/m2_bench.sh: downloading the reference ASR"
  for name in config.json generation_config.json model.safetensors \
    preprocessor_config.json tokenizer.json tokenizer_config.json; do
    download_hf "$ASR_REPO" "$ASR_REV" "$name" "models/asr/whisper-large-v3/$name"
  done

  echo "colab/m2_bench.sh: writing the FLEURS sample to $FLEURS_OUT"
  python -m hybrid_voice_kit.bench.fleurs --out "$FLEURS_OUT" --n 200 --seed 0

  echo "colab/m2_bench.sh: nproc $(nproc)"
  echo "colab/m2_bench.sh: cpu $(cpu_model)"
  nvidia-smi -L
}

require_manifest() {
  if [ ! -f "$MANIFEST" ]; then
    echo "colab/m2_bench.sh: $MANIFEST is missing; run setup first" >&2
    exit 2
  fi
}

run_stt() {
  local id args status
  require_manifest
  for id in "${STT_IDS[@]}"; do
    echo "colab/m2_bench.sh: stt $id into $OUT_DIR"
    args=(
      -m hybrid_voice_kit.bench.stt
      --backend "$id"
      --manifest "$MANIFEST"
      --out "$OUT_DIR/stt-$id.json"
      --threads "$THREADS"
    )
    if [ -n "$LIMIT" ]; then
      args+=(--limit "$LIMIT")
    fi
    status=0
    python "${args[@]}" || status=$?
    if [ "$status" -ne 0 ]; then
      echo "colab/m2_bench.sh: backend $id failed" >&2
      exit "$status"
    fi
  done
}

run_tts() {
  local id audio_dir result args status
  require_manifest
  for id in "${TTS_IDS[@]}"; do
    audio_dir="out/tts/$id"
    result="$OUT_DIR/tts-$id.json"
    echo "colab/m2_bench.sh: tts synth $id on the CPU into $audio_dir"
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
      echo "colab/m2_bench.sh: voice $id failed in synth" >&2
      exit "$status"
    fi
    echo "colab/m2_bench.sh: tts score $id on the GPU"
    args=(
      -m hybrid_voice_kit.bench.tts score
      --manifest "$MANIFEST"
      --audio-dir "$audio_dir"
      --result "$result"
      --asr-device 0
    )
    status=0
    python "${args[@]}" || status=$?
    if [ "$status" -ne 0 ]; then
      echo "colab/m2_bench.sh: voice $id failed in score" >&2
      exit "$status"
    fi
  done
}

if [ ! -f src/hybrid_voice_kit/bench/stt.py ]; then
  echo "colab/m2_bench.sh: run it from the root of the clone" >&2
  exit 2
fi

SUBCOMMAND="${1:-}"
if [ "$#" -gt 0 ]; then
  shift
fi

case "$SUBCOMMAND" in
  setup | stt | tts) ;;
  *)
    usage >&2
    exit 2
    ;;
esac

while [ "$#" -gt 0 ]; do
  case "$1" in
    --limit)
      if [ "$#" -lt 2 ]; then
        echo "colab/m2_bench.sh: --limit needs a count" >&2
        usage >&2
        exit 2
      fi
      case "$2" in
        '' | *[!0-9]*)
          echo "colab/m2_bench.sh: --limit needs a non-negative count, got $2" >&2
          exit 2
          ;;
      esac
      LIMIT="$2"
      shift 2
      ;;
    *)
      echo "colab/m2_bench.sh: unknown argument $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [ "$SUBCOMMAND" = setup ] && [ -n "$LIMIT" ]; then
  echo "colab/m2_bench.sh: setup takes no --limit" >&2
  exit 2
fi

case "$THREADS" in
  '' | *[!0-9]*)
    echo "colab/m2_bench.sh: THREADS must be a positive integer, got $THREADS" >&2
    exit 2
    ;;
esac
if [ "$THREADS" -lt 1 ]; then
  echo "colab/m2_bench.sh: THREADS must be a positive integer, got $THREADS" >&2
  exit 2
fi

CORES="$(nproc)"
if [ "$CORES" -lt "$THREADS" ]; then
  echo "colab/m2_bench.sh: this runtime has $CORES core(s), fewer than THREADS=$THREADS" >&2
  exit 2
fi

if [ -n "$LIMIT" ]; then
  OUT_DIR="out/smoke"
else
  OUT_DIR="out/results"
fi

case "$SUBCOMMAND" in
  setup) setup ;;
  stt) run_stt ;;
  tts) run_tts ;;
esac
