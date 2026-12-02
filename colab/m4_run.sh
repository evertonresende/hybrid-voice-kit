#!/usr/bin/env bash
# Measure the reference loop M4 on Colab: the setup, the smoke and the full run
# (T23). The three turns are synthesized with a benchmark voice, because no
# recording of a person may be used. The default is `--wake stub` (owner
# decision D2, option 2); `--wake real` fetches the two shared feature models
# and runs the head of `artifacts/wake_v2/` (D-W1, T31).
#
# Run it from the root of a clone at the SHA under test, on a GPU runtime:
#
#   bash colab/m4_run.sh setup --stt <id> --tts <id>
#   bash colab/m4_run.sh smoke --stt <id> --tts <id>
#   bash colab/m4_run.sh full  --stt <id> --tts <id>
#
# It never clones, commits or pushes, and it never reads a token. Every path is
# relative to the repo root, so the `command` of the run record has no machine
# path, and every output goes under models/ or out/ (plus the Hugging Face cache
# under out/), which git ignores, so the run leaves `git_dirty` false.
set -euo pipefail

# The Hugging Face cache lives under out/, which git ignores, so the backbone
# download never shows up in `git status` and the run stays `git_dirty` false.
export HF_HOME="out/hf"

THREADS="${THREADS:-2}"
STT=""
TTS=""
WAKE="stub"

TURNS_DIR="out/turns"
WAKE_DIR="models/wake_v2"
SMOKE_RESULT="out/smoke/m4-run.json"
FULL_RESULT="out/results/m4-run.json"
SERVER_READY="out/server-url"
SERVER_SECONDS=3600
FAKE_SERVER_PID=""
MEASURE_PID=""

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
QWEN_REPO="Qwen/Qwen2.5-0.5B-Instruct"
QWEN_REV="7ae557604adf67be50417f59c2c2f167def9a775"
WAKE_FEATURES_RELEASE="v0.5.1"

# The ids of bench.stt.BACKENDS and bench.tts.VOICES. A new id there must be
# added here too, and tests/test_colab_scripts.py fails until it is.
STT_IDS=("parakeet-v3-int8" "whisper-small-ct2" "whisper-small-int8")
TTS_IDS=("kokoro-pt-pf_dora" "kokoro-pt-pm_alex" "piper-pt-faber" "piper-pt-cadu")

# The files the benchmark loaders check for each STT id and each voice.
STT_FILES_parakeet_v3_int8="encoder.int8.onnx decoder.int8.onnx joiner.int8.onnx tokens.txt"
STT_FILES_whisper_small_ct2="config.json model.bin tokenizer.json vocabulary.txt"
STT_FILES_whisper_small_int8="small-encoder.int8.onnx small-decoder.int8.onnx small-tokens.txt"

usage() {
  cat <<'EOF'
usage: bash colab/m4_run.sh <setup|smoke|full> --stt <id> --tts <id> [--wake real|stub]

  setup  install the benchmark, train and pipeline extras, download the chosen
         STT, the chosen voice and the decision backbone, and write the turns
  smoke  one repetition per turn, into out/smoke/
  full   5 repetitions per turn, into out/results/m4-run.json
  --wake real  install the wake runtime, fetch the two shared feature models
               and run the head of artifacts/wake_v2/ (D-W1; default stub)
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
  download_url "https://huggingface.co/$repo/resolve/$revision/$path" "$dest"
}

download_url() {
  # The bytes land in a temporary of their own, in the folder of the
  # destination, and reach it only by an atomic rename after curl reports
  # success. A copy would expose the destination while it fills, so a failed or
  # interrupted transfer would leave a prefix where a later read expects a whole
  # file; the rename either happens or leaves the old file as it was.
  #
  # The cleanup is installed before the temporary exists, so a signal that
  # arrives with the file just created still removes it: bash defers the trap
  # until the `mktemp` assignment completes, so the name is known when it fires.
  # Each child runs in the background and `wait` returns at once when a trapped
  # signal arrives; the handler kills the active child, waits for it to end and
  # only then removes the temporary, so a pending promotion never reaches the
  # old destination. The `jobs -p` loop also covers the one instruction between
  # a background launch and its `$!`, where `child` is still empty. The trap the
  # caller had is saved and restored on every normal return, so a download
  # leaves the shell as it found it.
  local url="$1" dest="$2" dir tmp="" child="" status=0 saved action
  dir="$(dirname "$dest")"
  mkdir -p "$dir" || return 1
  saved="$(trap -p 1 2 15)"
  # The hang-up, interrupt and terminate signals, by number (1, 2 and 15): a
  # name here would be a term of its own to the word list of the tree.
  action='trap "" 1 2 15; if [ -n "$child" ]; then kill -15 "$child" 2>/dev/null || true; fi; for p in $(jobs -p); do kill -15 "$p" 2>/dev/null || true; done; wait 2>/dev/null || true; if [ -n "$tmp" ]; then rm -f "$tmp"; fi; exit'
  trap "$action 129" 1
  trap "$action 130" 2
  trap "$action 143" 15
  if ! tmp="$(mktemp -p "$dir")"; then
    trap - 1 2 15
    eval "$saved"
    return 1
  fi
  curl -fL --retry 3 --retry-delay 5 -o "$tmp" "$url" &
  child="$!"
  wait "$child" || status="$?"
  child=""
  if [ "$status" -eq 0 ]; then
    python -c 'import os, sys; os.replace(sys.argv[1], sys.argv[2])' "$tmp" "$dest" &
    child="$!"
    status=0
    wait "$child" || status="$?"
    child=""
    if [ "$status" -eq 0 ]; then
      tmp=""
    fi
  fi
  if [ -n "$tmp" ]; then
    rm -f "$tmp"
  fi
  trap - 1 2 15
  eval "$saved"
  return "$status"
}

download_stt() {
  local id="$1" files var name
  var="STT_FILES_${id//-/_}"
  files="${!var}"
  if [ -z "$files" ]; then
    echo "colab/m4_run.sh: no file list for STT id $id" >&2
    exit 2
  fi
  case "$id" in
    whisper-small-ct2)
      for name in $files; do
        download_hf "$WHISPER_SMALL_REPO" "$WHISPER_SMALL_REV" "$name" "models/stt/$id/$name"
      done
      ;;
    parakeet-v3-int8)
      for name in $files; do
        download_hf "$PARAKEET_REPO" "$PARAKEET_REV" "$name" "models/stt/$id/$name"
      done
      ;;
    whisper-small-int8)
      for name in $files; do
        download_hf "$WHISPER_INT8_REPO" "$WHISPER_INT8_REV" "$name" "models/stt/$id/$name"
      done
      ;;
    *)
      echo "colab/m4_run.sh: unknown STT id $id" >&2
      exit 2
      ;;
  esac
}

download_tts() {
  local id="$1" short voice suffix
  case "$id" in
    kokoro-pt-pf_dora | kokoro-pt-pm_alex)
      download_url \
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/$KOKORO_RELEASE/kokoro-v1.0.onnx" \
        "models/tts/kokoro-v1.0.onnx"
      download_url \
        "https://github.com/thewh1teagle/kokoro-onnx/releases/download/$KOKORO_RELEASE/voices-v1.0.bin" \
        "models/tts/voices-v1.0.bin"
      ;;
    piper-pt-faber | piper-pt-cadu)
      short="${id##*-}"
      voice="pt_BR-$short-medium"
      for suffix in onnx onnx.json; do
        download_hf "$PIPER_REPO" "$PIPER_REV" "pt/pt_BR/$short/medium/$voice.$suffix" \
          "models/tts/$voice.$suffix"
      done
      ;;
    *)
      echo "colab/m4_run.sh: unknown TTS id $id" >&2
      exit 2
      ;;
  esac
}

download_backbone() {
  # The loop loads the backbone through transformers by model id and pinned
  # revision, so it has to land in the Hugging Face cache that HF_HOME names;
  # snapshot_download pins it there without a second copy under models/.
  echo "colab/m4_run.sh: downloading the decision backbone into the HF cache"
  python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='$QWEN_REPO', revision='$QWEN_REV')"
}

download_wake_features() {
  # The two shared feature models of D-W1, from the release tag the trainer
  # trained on. They stay under models/, which git ignores, and their digests
  # are the sha256 entries of wake.json: no digest is pinned here.
  echo "colab/m4_run.sh: downloading the wake feature models into $WAKE_DIR"
  download_url \
    "https://github.com/dscripka/openWakeWord/releases/download/$WAKE_FEATURES_RELEASE/melspectrogram.onnx" \
    "$WAKE_DIR/melspectrogram.onnx"
  download_url \
    "https://github.com/dscripka/openWakeWord/releases/download/$WAKE_FEATURES_RELEASE/embedding_model.onnx" \
    "$WAKE_DIR/embedding_model.onnx"
  cp artifacts/wake_v2/head.onnx "$WAKE_DIR/head.onnx"
  cp artifacts/wake_v2/wake.json "$WAKE_DIR/wake.json"
}

check_id() {
  local id="$1" kind="$2" valid
  shift 2
  for valid in "$@"; do
    if [ "$id" = "$valid" ]; then
      return 0
    fi
  done
  echo "colab/m4_run.sh: unknown $kind id $id; valid ids: ${*}" >&2
  exit 2
}

setup() {
  local args
  check_id "$STT" "STT" "${STT_IDS[@]}"
  check_id "$TTS" "TTS" "${TTS_IDS[@]}"

  echo "colab/m4_run.sh: installing the bench, train and pipeline extras"
  pip install -e '.[bench,train,pipeline]'

  if [ "$WAKE" = real ]; then
    echo "colab/m4_run.sh: installing the real wake word runtime"
    pip install --no-deps openwakeword==0.6.0
    pip install scipy scikit-learn tqdm requests
  fi

  # The bench extra replaces the runtime's torch, and the runtime's own
  # torchaudio, torchvision and torchao are built against the old one;
  # transformers imports them when they are present, and no extra needs them.
  pip uninstall -y torchaudio torchvision torchao
  python -c "import torch, transformers, transformers.models.qwen2.modeling_qwen2, silero_vad$WAKE_IMPORT; print(\"import check: torch\", torch.__version__, \"cuda\", torch.version.cuda, \"transformers\", transformers.__version__); print(\"cuda check:\", torch.cuda.get_device_name(0), torch.ones(1, device=\"cuda\").add(1).item())"

  echo "colab/m4_run.sh: downloading STT $STT"
  download_stt "$STT"
  echo "colab/m4_run.sh: downloading TTS $TTS"
  download_tts "$TTS"
  download_backbone
  if [ "$WAKE" = real ]; then
    download_wake_features
  fi

  echo "colab/m4_run.sh: synthesizing the turns into $TURNS_DIR"
  args=(
    -m hybrid_voice_kit.pipeline.measure turns
    --tts "$TTS"
    --out "$TURNS_DIR"
    --threads "$THREADS"
  )
  if [ "$WAKE" = real ]; then
    args+=(--wake real --wake-dir "$WAKE_DIR")
  fi
  python "${args[@]}"

  echo "colab/m4_run.sh: nproc $(nproc)"
  echo "colab/m4_run.sh: cpu $(cpu_model)"
  nvidia-smi -L
}

require_inputs() {
  local path="$TURNS_DIR/turns.json"
  if [ ! -f "$path" ]; then
    echo "colab/m4_run.sh: $path is missing; run setup first" >&2
    exit 2
  fi
}

stop_server() {
  # Only the process this run started, and only once: a later call finds the
  # pid cleared. The wait collects it so the shell leaves no zombie behind.
  if [ -n "$FAKE_SERVER_PID" ]; then
    kill "$FAKE_SERVER_PID" 2>/dev/null || true
    wait "$FAKE_SERVER_PID" 2>/dev/null || true
    FAKE_SERVER_PID=""
  fi
}

start_server() {
  mkdir -p "$(dirname "$SERVER_READY")"
  rm -f "$SERVER_READY"
  python tests/fake_llm.py --seconds "$SERVER_SECONDS" --ready-file "$SERVER_READY" \
    >out/fake_llm.log 2>&1 &
  FAKE_SERVER_PID="$!"
  # The measurement reads this marker and only then drops the bearer token:
  # the loopback fake keeps the headers it receives in memory, and a real
  # endpoint given through Colab Secrets needs the token instead.
  export HVK_FAKE_SERVER=1
  trap stop_server EXIT
  trap 'interrupt 130' INT
  trap 'interrupt 143' TERM
  local tries=0
  while [ ! -s "$SERVER_READY" ]; do
    tries=$((tries + 1))
    if [ "$tries" -gt 300 ]; then
      echo "colab/m4_run.sh: the fake text server did not start" >&2
      exit 1
    fi
    sleep 0.1
  done
  SERVER_URL="$(cat "$SERVER_READY")"
}

run_measure() {
  local reps="$1" result="$2" status=0 args
  # The measurement runs in the background so the INT and TERM traps can reach
  # it: a signal that only stopped the shell would let the measurement finish,
  # the fake be reaped and the script exit 0, reporting an interrupted run as a
  # success. `wait` returns at once when a trapped signal arrives, so the loop
  # keeps waiting for the child to end and collects its real status.
  args=(
    -m hybrid_voice_kit.pipeline.measure run
    --turns "$TURNS_DIR/turns.json"
    --reps "$reps"
    --result "$result"
    --stt "$STT"
    --tts "$TTS"
    --server-url "$SERVER_URL"
    --server-model "modelo-de-teste"
    --threads "$THREADS"
  )
  if [ "$WAKE" = real ]; then
    args+=(--wake real --wake-dir "$WAKE_DIR")
  fi
  python "${args[@]}" &
  MEASURE_PID="$!"
  while :; do
    status=0
    wait "$MEASURE_PID" || status="$?"
    if [ "$status" -eq 0 ] || ! kill -0 "$MEASURE_PID" 2>/dev/null; then
      break
    fi
  done
  MEASURE_PID=""
  return "$status"
}

interrupt() {
  # A signal is a cancellation, never a success: stop the measurement this run
  # started, reap it, and exit with the status the signal maps to (128 + number).
  local code="$1"
  trap '' INT TERM
  if [ -n "$MEASURE_PID" ]; then
    kill -TERM "$MEASURE_PID" 2>/dev/null || true
    wait "$MEASURE_PID" 2>/dev/null || true
    MEASURE_PID=""
  fi
  stop_server
  echo "colab/m4_run.sh: interrupted, exiting $code" >&2
  exit "$code"
}

if [ ! -f src/hybrid_voice_kit/pipeline/measure.py ]; then
  echo "colab/m4_run.sh: run it from the root of the clone" >&2
  exit 2
fi

SUBCOMMAND="${1:-}"
if [ "$#" -gt 0 ]; then
  shift
fi

case "$SUBCOMMAND" in
  setup | smoke | full) ;;
  *)
    usage >&2
    exit 2
    ;;
esac

while [ "$#" -gt 0 ]; do
  case "$1" in
    --stt)
      if [ "$#" -lt 2 ]; then
        echo "colab/m4_run.sh: --stt needs an id" >&2
        usage >&2
        exit 2
      fi
      STT="$2"
      shift 2
      ;;
    --tts)
      if [ "$#" -lt 2 ]; then
        echo "colab/m4_run.sh: --tts needs an id" >&2
        usage >&2
        exit 2
      fi
      TTS="$2"
      shift 2
      ;;
    --wake)
      if [ "$#" -lt 2 ]; then
        echo "colab/m4_run.sh: --wake needs real or stub" >&2
        usage >&2
        exit 2
      fi
      case "$2" in
        real | stub) WAKE="$2" ;;
        *)
          echo "colab/m4_run.sh: --wake must be real or stub" >&2
          usage >&2
          exit 2
          ;;
      esac
      shift 2
      ;;
    *)
      echo "colab/m4_run.sh: unknown argument $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

WAKE_IMPORT=""
if [ "$WAKE" = real ]; then
  WAKE_IMPORT=", openwakeword.model"
fi

if [ -z "$STT" ] || [ -z "$TTS" ]; then
  echo "colab/m4_run.sh: $SUBCOMMAND needs --stt and --tts" >&2
  usage >&2
  exit 2
fi

case "$THREADS" in
  '' | *[!0-9]*)
    echo "colab/m4_run.sh: THREADS must be a positive integer, got $THREADS" >&2
    exit 2
    ;;
esac
if [ "$THREADS" -lt 1 ]; then
  echo "colab/m4_run.sh: THREADS must be a positive integer, got $THREADS" >&2
  exit 2
fi

CORES="$(nproc)"
if [ "$CORES" -lt "$THREADS" ]; then
  echo "colab/m4_run.sh: this runtime has $CORES core(s), fewer than THREADS=$THREADS" >&2
  exit 2
fi

case "$SUBCOMMAND" in
  setup) setup ;;
  smoke)
    check_id "$STT" "STT" "${STT_IDS[@]}"
    check_id "$TTS" "TTS" "${TTS_IDS[@]}"
    require_inputs
    start_server
    run_measure 1 "$SMOKE_RESULT"
    ;;
  full)
    check_id "$STT" "STT" "${STT_IDS[@]}"
    check_id "$TTS" "TTS" "${TTS_IDS[@]}"
    require_inputs
    start_server
    run_measure 5 "$FULL_RESULT"
    ;;
esac
