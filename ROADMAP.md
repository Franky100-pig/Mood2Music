# Mood2Music — Roadmap

## Where the gap is

Emotion → music generation exists:

- **EMusicGen / EMelodyGen** (2024–25): emotion-conditioned ABC-notation
  melody — symbolic, no audio, no voice input.
- **MEMGM** (Alexandria Eng. Journal, 2025-12): multimodal (face + voice +
  ECG) → continuous VAD → MIDI; paper only, offline.
- **SentioSynth** (Hugging Face Space, 2026-12): text/voice/face → MusicGen
  Small; cloud ZeroGPU, personal demo.
- GitHub items tagged "voice emotion music" are mostly **emotion → playlist**
  recommendation, not generation.

Untouched corner: **voice emotion → local, real-time, closed-loop music**.

## Phase 0 — baseline (current)

- [x] SenseVoiceSmall int8 (sherpa-onnx, CPU) — speech → 7 emotions
- [x] 7 emotions → `bpm` / `keyscale` / caption prompt
- [x] Generate through ACE-Step 1.5 `cli.py --config` (local, MIT)
- [x] Dry-run plan mode (no GPU / no model needed for mapping tests)
- Gate: a full run produces an audible track from a recorded phrase on an
  Apple Silicon laptop.

## Phase 1 — finer emotion

- [ ] Continuous valence / arousal instead of 7 buckets
      (e.g. `audeering/w2v2-how-to` dimensional model — **non-commercial
      weights**, keep as research option — or `emotion2vec` features).
- [ ] Confidence / margin; `NEUTRAL` fallback only with evidence.
- [ ] Temporal smoothing (EMA / hysteresis) over sliding windows, so emotion
      jumps don't flip the music.
- [ ] Optional LLM cue from the ASR text for finer labels (20–30 classes).
- Gate: mapping is a continuous function, not a lookup table.

## Phase 2 — real-time closed loop

- [ ] Microphone capture + VAD; re-evaluate every ~2–3 s.
- [ ] Pre-generate a grid of mood tracks (val × arousal), crossfade on
      emotion change instead of regenerating from scratch.
- [ ] Latency budget printed per stage.
- Gate: talk, change tone, music follows within a few seconds.

## Phase 3 — localization & evaluation

- [ ] Chinese / Cantonese prompt pools and emotion checks.
- [ ] Small eval: human ratings on "does the track match the emotion?"
      (blind listening), plus recognition accuracy on a known corpus.
- [ ] Web / desktop UI for a non-CLI user.

## Non-goals

- Singing / lyrics generation — instrumental only.
- Claiming emotion recognition is accurate — it is noisy; smoothing matters.
- Cloud service; everything stays local.

## Risks

- Speaker identity is the strongest confound in SER; per-speaker behavior may
  not generalize. Avoid overclaiming accuracy.
- RAVDESS-style acted corpora ≠ real conversation.
- License care: MusicGen weights are CC-BY-NC; audeering emotion weights are
  CC-BY-NC-SA. ACE-Step and SenseVoice are the permissive path.

## Findings

- 2026-12-18: SenseVoiceSmall (int8 2024-07-17) on the full RAVDESS speech subset
  (1440 clips): 20.3% mapped-label accuracy, 1337/1440 `<|EMO_UNKNOWN|>`.
  fp32 gives the same, so not quantization. Its published SER table doesn't list
  RAVDESS (CASIA 70.0 WA, CREMA-D 74.0 WA, ESD, IEMOCAP...). It does label a
  Mandarin happy TTS sentence HAPPY. => SER reliability is a Phase 1 topic;
  don't use RAVDESS as the Phase 0 emotion demo.
