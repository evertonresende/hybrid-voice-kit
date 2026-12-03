#!/usr/bin/env bash
# One command to see the reference loop run: bash scripts/demo.sh [out-dir]
#
# It runs the whole loop with --backends stub: no model, no download and no
# audio of a person. It writes a 1 s synthetic tone as the input wav (the stub
# voice activity gate stops a silent turn) and, beside it, the .txt transcript
# that the stub speech to text reads. A loopback fake answers the text server.
# Two turns run: a known intent that stays local (route=local, no request to
# the server) and an open question that goes to the fake (route=server). The
# trap stops the fake on every exit, and the exit status is the CLI's.
#
# PYTHON picks the interpreter (default .venv/bin/python). The output goes to
# out-dir (default out/quickstart).
set -euo pipefail

cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
OUT="${1:-out/quickstart}"

mkdir -p "$OUT"
rm -f "$OUT/server-url" "$OUT/reply.wav" "$OUT/reply-server.wav"
"$PY" -c '
import math, struct, sys, wave
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * 440 * n / 16000)))
        for n in range(16000)))
' "$OUT/in.wav"
echo "coloca um timer de cinco minutos" > "$OUT/in.txt"
cp "$OUT/in.wav" "$OUT/in-server.wav"
echo "quantos dias tem um ano" > "$OUT/in-server.txt"

"$PY" tests/fake_llm.py --seconds 120 --ready-file "$OUT/server-url" >/dev/null 2>&1 &
fake_pid=$!
trap 'kill "$fake_pid" 2>/dev/null || true; wait "$fake_pid" 2>/dev/null || true' EXIT

tries=0
while [ ! -s "$OUT/server-url" ]; do
  tries=$((tries + 1))
  if [ "$tries" -gt 300 ]; then
    echo "the fake text server did not start" >&2
    exit 1
  fi
  sleep 0.1
done

server_url="$(cat "$OUT/server-url")"

echo "turn 1, a known intent:"
"$PY" -m hybrid_voice_kit.pipeline \
  --in "$OUT/in.wav" --out "$OUT/reply.wav" \
  --server-url "$server_url" --server-model modelo-de-teste \
  --backends stub

echo "turn 2, an open question:"
"$PY" -m hybrid_voice_kit.pipeline \
  --in "$OUT/in-server.wav" --out "$OUT/reply-server.wav" \
  --server-url "$server_url" --server-model modelo-de-teste \
  --backends stub
