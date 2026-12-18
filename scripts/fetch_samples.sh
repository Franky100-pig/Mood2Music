#!/usr/bin/env bash
# Fetch a handful of RAVDESS acted-speech clips into samples/ for local testing.
# Dataset: RAVDESS (Livingstone & Russo, 2018) — CC BY-NC-SA 4.0, local eval only.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/samples"
TMP="$DEST/_dl"
URL="https://hf-mirror.com/datasets/viks66/ravdess_speech/resolve/main/ravdess.zip"

mkdir -p "$TMP"
ZIP="$TMP/ravdess.zip"
if [ ! -f "$ZIP" ]; then
  echo "[samples] downloading ravdess.zip (225 MB)…"
  curl -fL -o "$ZIP" "$URL"
fi
echo "[samples] unzipping…"
unzip -q -o "$ZIP" -d "$TMP"

D="$TMP/ravdess/Actor_01"
cp "$D/03-01-01-01-01-01-01.wav" "$DEST/01_neutral.wav"
cp "$D/03-01-02-01-01-01-01.wav" "$DEST/02_calm.wav"
cp "$D/03-01-03-01-01-01-01.wav" "$DEST/03_happy.wav"
cp "$D/03-01-04-01-01-01-01.wav" "$DEST/04_sad.wav"
cp "$D/03-01-05-01-01-01-01.wav" "$DEST/05_angry.wav"
cp "$D/03-01-06-01-01-01-01.wav" "$DEST/06_fearful.wav"
cp "$D/03-01-07-01-01-01-01.wav" "$DEST/07_disgust.wav"
cp "$D/03-01-08-01-01-01-01.wav" "$DEST/08_surprised.wav"
cp "$D/03-01-03-02-01-01-01.wav" "$DEST/09_happy_strong.wav"

rm -rf "$TMP"
echo "[samples] ready: $DEST"
