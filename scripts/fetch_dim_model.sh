#!/usr/bin/env bash
# Fetch the audeering dimensional emotion model (valence/arousal/dominance).
# Model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim
# Weights: CC BY-NC-SA 4.0 — research / personal use only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/models/audeering-w2v2-dim"
BASE="https://hf-mirror.com/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim/resolve/main"

mkdir -p "$OUT"
for f in config.json preprocessor_config.json vocab.json model.safetensors; do
  if [ -s "$OUT/$f" ]; then
    echo "[dim] exists: $f"
  else
    echo "[dim] downloading $f…"
    curl -fL --retry 3 -o "$OUT/$f" "$BASE/$f"
  fi
done
echo "[dim] ready: $OUT"
