# Sample audio (local testing)

Two kinds of clips for trying Mood2Music without recording yourself:

- `00_tts_happy.wav` — a macOS `say` Mandarin sentence that SenseVoice reliably
  labels **HAPPY** (use it to test the full analyze → generate flow).
- `01..09_*.wav` — RAVDESS acted speech, one clip per emotion (Actor_01).
  Useful as a benchmark; see the measured note below.

The RAVDESS `.wav` files are **not committed** (dataset license) — fetch them with:

```bash
./scripts/fetch_samples.sh
```

| File | RAVDESS truth | SenseVoice predicted |
|---|---|---|
| `00_tts_happy.wav` | (TTS, Mandarin: "我今天真的太开心了，拿到奖学金了！") | **HAPPY** |
| `01_neutral.wav` | neutral | NEUTRAL |
| `02_calm.wav` | calm | EMO_UNKNOWN |
| `03_happy.wav` | happy | EMO_UNKNOWN |
| `04_sad.wav` | sad | EMO_UNKNOWN |
| `05_angry.wav` | angry | EMO_UNKNOWN |
| `06_fearful.wav` | fearful | EMO_UNKNOWN |
| `07_disgust.wav` | disgust | EMO_UNKNOWN |
| `08_surprised.wav` | surprised | EMO_UNKNOWN |
| `09_happy_strong.wav` | happy (strong) | EMO_UNKNOWN |

Try one from the web UI (click "或上传音频文件") or:

```bash
.venv/bin/python -m m2m.cli samples/00_tts_happy.wav
```

## Measured note: SenseVoiceSmall on RAVDESS

Running the full RAVDESS speech subset (1440 clips) through SenseVoiceSmall
int8 (2024-07-17, sherpa-onnx): mapped-label accuracy **20.3%**;
1337/1440 predicted `<|EMO_UNKNOWN|>`, 95 NEUTRAL, 8 others.

Checks that rule out a pipeline bug:

- fp32 ONNX (`model.onnx`) gives the same result on Actor_01 (not quantization).
- Forcing `language="en"`, peak normalization, and manual 16k resampling do not change it.
- The model's published SER table does not include RAVDESS
  (it reports CASIA 70.0 WA, CREMA-D 74.0 WA, ESD, IEMOCAP, MELD, ...).
- The newer int8 2025-09-09 model labels even the Mandarin happy clip NEUTRAL,
  so the default stays at 2024-07-17.

Takeaway: SenseVoiceSmall's SER is not reliable on acted English speech like
RAVDESS — for the Phase 0 demo, use `00_tts_happy.wav` (or a real Mandarin
emotional recording) rather than RAVDESS when demonstrating emotion → music.

## Source & license

- `01..09`: RAVDESS — Ryerson Audio-Visual Database of Emotional Speech and Song
  (Livingstone & Russo, 2018), speech subset. License CC BY-NC-SA 4.0
  (non-commercial, share-alike) — local evaluation only, do not redistribute.
  Mirror: `hf-mirror.com/datasets/viks66/ravdess_speech`.
- `00_tts_happy.wav`: generated locally with macOS `say -v Tingting`.
