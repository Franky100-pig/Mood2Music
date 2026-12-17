# Mood2Music

**Speech emotion → local instrumental music generation.**

Say something; Mood2Music reads the emotion in your voice and generates an
instrumental track matching it — fully local, no cloud, no account.

```
voice.wav ──► SenseVoiceSmall (ONNX, CPU) ──► 7 emotion labels
                                              │
                                              ▼
                                    emotion → music parameter mapping
                                    (bpm / keyscale / caption prompt)
                                              │
                                              ▼
                                  ACE-Step 1.5 (local) ──► instrumental .flac
```

## Status

**Phase 0 baseline demo — working locally on Apple Silicon.**

Verified end-to-end up to the generation boundary:

- `SenseVoiceSmall` int8 via `sherpa-onnx`, CPU only: ~60–70 ms to decode a
  3.6 s utterance (RTF ≈ 0.02).
- A real Chinese test utterance returns `<|HAPPY|>`.
- Emotion → ACE-Step parameter mapping produces a ready-to-run `config.toml`
  (`bpm`, `keyscale`, `caption`, `[Instrumental]`).
- Generation is executed by calling ACE-Step's official
  `python cli.py --config <file>` (see [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5)).

## Quick start

```bash
# 1. environment
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. SenseVoice model (155 MB, int8 ONNX)
./scripts/download_model.sh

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
- click a different emotion chip to override the mapping
- press **生成音乐** → progress bar + live log → audio player + download
- recent generations are listed underneath

Recording is converted in the browser (16 kHz mono WAV), recognition runs on
CPU via sherpa-onnx, and generation runs in a background thread through the
ACE-Step CLI. No network calls leave the machine.

API (same server):

| Endpoint | Purpose |
|---|---|
| `GET /api/status` | which engines are ready |
| `POST /api/analyze` | multipart wav → text + emotion + plan |
| `POST /api/plan` | `{emotion, duration}` → mapping preview |
| `POST /api/generate` | start a generation job |
| `GET /api/jobs/{id}` | poll progress / result |
| `GET /media/{file}` | generated audio |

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
m2m/emotion.py   SenseVoice recognizer (sherpa-onnx, ONNX int8)
m2m/mapping.py   emotion → music params (edit this to tune styles)
m2m/ace.py       config.toml builder + ACE-Step CLI bridge
m2m/cli.py       CLI demo entry point
m2m/web.py       FastAPI local web app (job queue + media)
m2m/static/      single-page frontend (record → analyze → generate → play)
run_web.sh       one-command launcher
scripts/         model download
ROADMAP.md       where this goes next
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
- ACE-Step 1.5: MIT.
