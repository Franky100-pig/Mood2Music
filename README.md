# Mood2Music

**Live demo (zero-backend showcase):** <https://franky100-pig.github.io/Mood2Music/>

**Speech emotion → local instrumental music generation.**

Say something; Mood2Music reads the emotion in your voice and generates an
instrumental track matching it — fully local, no cloud, no account.

```
voice.wav ──► SenseVoiceSmall (ONNX, CPU) ──► ASR text + 7-class label (display)
          └─► audeering wav2vec2 (optional) ─► continuous V / A / D
                                                      │
                                                      ▼
                                        continuous mapping (Phase 1.2)
                                        bpm=f(arousal) · keyscale=f(valence)
                                        caption=f(valence, arousal, dominance)
                                                      │
                                                      ▼
                                      ACE-Step 1.5 (local) ──► instrumental .flac
```

## Status

**Phase 0 baseline done; Phase 1.2 continuous VAD mapping wired in.**

- `SenseVoiceSmall` int8 via `sherpa-onnx`, CPU only: ~60–70 ms to decode a
  3.6 s utterance (RTF ≈ 0.02).
- `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim` (optional, 631 MB,
  torch + transformers) gives continuous valence / arousal / dominance.
  On RAVDESS, arousal is reliable (calm 0.35 → angry 0.76). The head's valence
  is weak (0.23–0.36), so valence is replaced by a ridge **probe on the hidden
  state** (`m2m/valence.py`, RAVDESS speaker-independent pos/neg AUC 0.951 vs
  0.698 for the head) — sad now maps to A Minor / somber. Probe is in-domain
  (RAVDESS); details: [experiments/README.md](experiments/README.md).
- **Both Mandarin and English speech work.** The VAD signal comes from
  acoustic features (wav2vec2 hidden states), not the transcript, so language
  does not affect it. Spot-check through `/api/analyze`: Mandarin TTS happy →
  HAPPY V+0.98 / 112 BPM C Major; English RAVDESS happy → HAPPY V+0.73,
  sad → SAD V−0.56, angry → ANGRY V−0.14 / 141 BPM. The UI has an EN/中文
  toggle (persisted); English mode renders with zero Chinese text.
- `map_dimensions(valence, arousal, dominance)` replaces the 7-way lookup:
  `bpm = clamp(round(95 + 84·arousal), 60, 160)`, keyscale from valence,
  caption from valence/arousal/dominance buckets. The 7-class label remains
  display-only (and the UI emotion chips still use `map_emotion`).
- Emotion → ACE-Step parameter mapping produces a ready-to-run `config.toml`
  (`bpm`, `keyscale`, `caption`, `[Instrumental]`).
- Generation is executed by calling ACE-Step's official
  `python cli.py --config <file>` (see [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5)).
- Measured on Apple Silicon (tier 4, no LM): 10 s → 170 s, 30 s → 171 s,
  60 s → 190–229 s, 120 s → 223 s (11 MB), 180 s → 251 s (18 MB) wall clock
  (each run includes ~80 s model load; 60 s FLAC is 4.9 MB). Tier 4 allows
  up to 10 min without the LM.

## Quick start

```bash
# 1. environment
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. SenseVoice model (155 MB, int8 ONNX)
./scripts/download_model.sh
# optional: continuous VAD model (631 MB, CC BY-NC-SA 4.0; needs torch)
./scripts/fetch_dim_model.sh

# 3. a test utterance (macOS)
say -v Tingting -o /tmp/hello.wav --data-format=LEI16@16000 "我今天真的太开心了，拿到奖学金了！"

# 4. plan only: shows emotion, mapping, and the ACE-Step config
.venv/bin/python -m m2m.cli /tmp/hello.wav

# 5. actually generate (needs ACE-Step 1.5 next to this repo)
ACE_STEP_DIR=../ACE-Step-1.5 .venv/bin/python -m m2m.cli /tmp/hello.wav --generate
```

No audio handy? Test the mapping path only:

```bash
.venv/bin/python -m m2m.cli --label ANGRY
```

## Web app (one command)

```bash
./run_web.sh
```

Opens <http://127.0.0.1:8787> — a local single-page app:

![Mood2Music web app](docs/web-app.png)

- click the big button, speak, click again (or upload an audio file)
- see the ASR text, detected emotion, valence/arousal, BPM / key and caption
- when the VAD model is installed the plan comes from continuous dimensions
  (`plan.source == "dimensions"`, labelled "连续 VAD" in the result line);
  otherwise it falls back to the 7-class lookup (`source == "label"`)
- click a different emotion chip to override the mapping (switches to label path)
- press **生成音乐** → progress bar + live log → audio player + download
- recent generations are listed underneath

Recording is converted in the browser (16 kHz mono WAV), recognition runs on
CPU via sherpa-onnx, and generation runs in a background thread through the
ACE-Step CLI. No network calls leave the machine.

API (same server):

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | which engines are ready (`sensevoice_ready`, `dimensional_ready`, `generation_ready`, plus `worker_enabled` / `worker_ready`) |
| `POST /api/analyze` | multipart wav → text + label + `dimensions` (raw 0..1) + `plan` |
| `POST /api/plan` | `{emotion}` or `{valence, arousal, dominance}` → mapping preview |
| `POST /api/generate` | `{duration, source, emotion?, valence?, arousal?, dominance?}` → job |
| `GET /api/jobs/{id}` | poll progress / result |
| `GET /media/{file}` | generated audio |

## Generation backend: resident worker

Generation runs through a **resident ACE-Step worker** by default: a long-lived
process (in ACE-Step's venv) that loads the DiT model once and reuses it for
every job. The server warms it in the background at startup, so the ~90 s model
load overlaps with recording and even the first generation does not pay it
again. Each subsequent job skips the reload entirely.

Measured on Apple Silicon (120 s track): old CLI `python cli.py --config` ≈
223–230 s end-to-end (≈90 s of that was model reload); resident worker steady
state ≈146 s, with `dit_offload_time_cost = 0`. A 30 s track through the web
API completes in ≈91 s. Output parameters mirror the CLI config path exactly
(8 steps, FLAC, `shift=3.0`, all CoT/LM paths off).

Set `MOOD2MUSIC_WORKER=0` to fall back to the old per-job CLI subprocess (also
used automatically if the worker fails). The worker is a child of the web
server and is stopped when the server/app exits.

## Desktop app (macOS)

A double-clickable `Mood2Music.app` that wraps the same web UI:

- starts the local Python server if none is running, opens a standalone
  window (1000×900) on <http://127.0.0.1:8787>
- reuses an already-running server on port 8787
- closing the app stops the server it started
- bundles the microphone permission text (`NSMicrophoneUsageDescription`)

Build it once (needs Node 22 + npm; Electron 34.5.8):

```bash
cd desktop
npm install
node build.mjs
open dist/Mood2Music-darwin-arm64/Mood2Music.app
```

The app bundle is ~230 MB. `build.mjs` writes the absolute project root into
`desktop/project-root.json` (read at runtime; override with `MOOD2MUSIC_HOME`
if you move the repo). Files: `desktop/main.js` (Electron main), `desktop/build.mjs`
(`@electron/packager`), `desktop/make_icon.py` (generates `assets/icon.icns`).

## CLI options

| Option | Meaning |
|---|---|
| `wav` | 16-bit PCM wav with speech |
| `--generate` | actually run ACE-Step generation |
| `--label X` | skip recognition, force an emotion (dry-run) |
| `--duration 60` | generated length in seconds (10–600) |
| `--seed -1` | `-1` = random seed |
| `--thinking` | let the LM rewrite/think the caption (slower) |
| `--ace-dir PATH` | ACE-Step checkout (or `ACE_STEP_DIR` env) |
| `--json` | machine-readable result summary |

## Layout

```
m2m/emotion.py     SenseVoice recognizer (sherpa-onnx, ONNX int8)
m2m/dimensional.py audeering wav2vec2 continuous V/A/D (optional; torch+transformers)
m2m/valence.py     linear valence probe on the hidden state (+ valence_probe.npz)
m2m/audio.py       shared WAV reading / 16 kHz resampling
m2m/mapping.py     map_emotion (label) + map_dimensions (continuous VAD)
m2m/ace.py         config.toml builder + ACE-Step CLI bridge
m2m/cli.py         CLI demo entry point
m2m/web.py         FastAPI local web app (job queue + media)
m2m/static/        single-page frontend (record → analyze → generate → play)
run_web.sh         one-command launcher
scripts/           model downloads (SenseVoice, audeering dim model)
experiments/       Phase 1.1 SER bake-off (scripts, README, results)
ROADMAP.md         where this goes next
```

## Roadmap

See [ROADMAP.md](ROADMAP.md). Phase 0 is the 7-label baseline; the plan moves
toward continuous valence/arousal control and a real-time closed loop.

## Related work

Emotion-conditioned generation is not new (e.g. EMusicGen for symbolic
melody, MEMGM for multimodal VAD→MIDI). What Mood2Music explores is the
**local, voice-driven, closed-loop** setting — see the Roadmap for the exact
gap and differentiation.

## Licenses

- This repo: MIT (add LICENSE file before publishing broadly).
- SenseVoiceSmall: MIT code; weights under FunASR Model Open Source License
  (commercial use allowed under its terms — check the model card).
- audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim: CC BY-NC-SA 4.0 —
  research / personal use only.
- ACE-Step 1.5: MIT.
