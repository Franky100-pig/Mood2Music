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

## Phase 0 — baseline (done 2026-12-18)

- [x] SenseVoiceSmall int8 (sherpa-onnx, CPU) — speech → 7 emotions
- [x] 7 emotions → `bpm` / `keyscale` / caption prompt
- [x] Generate through ACE-Step 1.5 `cli.py --config` (local, MIT)
- [x] Dry-run plan mode (no GPU / no model needed for mapping tests)
- [x] Web app: record/upload → analyze → plan → generate → play
- [x] Full run on Apple Silicon: 30 s FLAC in ~170 s (80 s model load + 70 s DiT + 11 s VAE)
- Gate (met): audible track from a recorded phrase, fully local.
- Caveat found on the way: SenseVoiceSmall's SER is weak on RAVDESS
  (see Findings) → Phase 1 starts with the SER model, not the mapping.

## Phase 1 — a trustworthy emotion signal (next)

Phase 0 showed the weak link is **SER reliability**, not the mapping or the
generation. Goal: replace the 7-label lookup with a calibrated, continuous
valence/arousal(/dominance) signal that is actually worth driving music with.

### 1.1 SER model bake-off (speaker-independent, RAVDESS + Mandarin set)
- [x] baseline recorded: SenseVoiceSmall int8 → 20.3% mapped-label on RAVDESS,
      1337/1440 `EMO_UNKNOWN`
- [x] **audeering w2v2 dimensional** (`audeering/w2v2-how-to`, wav2vec2-large
      MSP-Podcast): 1440 RAVDESS clips. Arousal orders correctly (calm 0.35 →
      angry 0.76). Valence weak (all means 0.23–0.36, "valence gap").
      Speaker-independent nearest-centroid [A,D,V]: 8-class acc 35.7% / UAR
      36.3%; 7-class acc 38.2% / UAR 36.4% (vs SenseVoice 20.3%).
      No EMO_UNKNOWN. Weights CC BY-NC-SA 4.0 — research/personal only.
      Needs torch + transformers. Details: `experiments/README.md`.
- [x] **valence gap fix** (2026-12-20): `superb-er` zero-shot worse (AUC 0.600
      vs head 0.698). Ridge probe on the audeering hidden state (λ=100,
      RAVDESS +1/0/−1 targets, leave-one-actor-out): **AUC 0.951, sign acc
      87.5%**. Shipped `m2m/valence.py` + `valence_probe.npz`; probe valence in
      `signed()`, `VALENCE_MAJOR_MIN = 0` → sad now A Minor / somber. In-domain
      (RAVDESS) caveat; Chinese spontaneous speech not yet validated.
- [ ] **emotion2vec** (ACL 2024, 1.2k★) frozen features + linear probe
      (optionally frame-level, 50 Hz) — candidate for better categorical /
      continuous VAD, and to fix the valence gap.
- [ ] protocol: split **by actor** (speaker-independent); report UA / WA / UAR;
      map continuous valence → positive/negative for comparison with labels.
- [ ] sanity check on `samples/00_tts_happy.wav` and one real Mandarin clip per emotion
- Gate: one candidate clearly beats 20.3% UAR with ~0 `EMO_UNKNOWN`; numbers
  go into `samples/README.md`.

### 1.2 Continuous mapping (done 2026-12-18)
- [x] `map_dimensions(valence, arousal, dominance)` in `m2m/mapping.py`
      (signed inputs): `bpm = clamp(round(95 + 84·a), 60, 160)`;
      keyscale from valence (weak signal, threshold -0.40 signed);
      caption buckets from valence/arousal/dominance.
- [x] discrete label is display-only: `nearest_label()` to RAVDESS centroids;
      UI emotion chips still use `map_emotion`.
- [x] wired into the web app: `/api/analyze` returns raw `dimensions` +
      `plan.source="dimensions"` (falls back to label if the model is missing);
      `/api/generate` accepts signed VAD + `source` and rebuilds params server-side.
- Gate met: one call from continuous V alone yields a valid ACE-Step config
  (unit tests in `tests/test_dimensions.py`).
- Note: tuning these constants waits for a better valence signal (1.1 emotion2vec).

### 1.3 Evidence + smoothing (anti-jitter)
- [ ] confidence / margin from the model; below threshold → hold previous
      state instead of guessing NEUTRAL
- [ ] sliding window (2–3 s) + EMA + hysteresis on V/A
- [ ] `/api/analyze` exposes `confidence`, raw V/A and smoothed V/A

### 1.4 Optional: lexical cue
- [ ] ASR text + LLM for finer labels (20–30 classes) as an additive hint,
      never the only signal

**Phase 1 gate**: RAVDESS speaker-independent UAR beats the Phase 0 baseline
by a wide margin; V/A meters move smoothly in the web UI; a demo clip gives a
sensible non-NEUTRAL continuous signal.

**Non-goals for Phase 1**: fine-tuning a foundation model, collecting a new
dataset, multimodal (face/ECG) input, cloud inference.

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
