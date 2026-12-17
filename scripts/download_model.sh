#!/usr/bin/env bash
# Download the SenseVoiceSmall int8 ONNX model (155 MB) into models/.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="$ROOT/models"
NAME="sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
DIR="$MODELS/$NAME"

if [ -f "$DIR/model.int8.onnx" ] && [ -f "$DIR/tokens.txt" ]; then
  echo "[model] already present: $DIR"
  exit 0
fi
mkdir -p "$MODELS"

if command -v gh >/dev/null 2>&1; then
  echo "[model] downloading via gh release…"
  gh release download asr-models --repo k2-fsa/sherpa-onnx \
    --pattern "$NAME.tar.bz2" --dir "$MODELS"
else
  echo "[model] downloading via curl…"
  curl -L -o "$MODELS/$NAME.tar.bz2" \
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$NAME.tar.bz2"
fi

tar xjf "$MODELS/$NAME.tar.bz2" -C "$MODELS"
rm -f "$MODELS/$NAME.tar.bz2"
echo "[model] ready: $DIR"
