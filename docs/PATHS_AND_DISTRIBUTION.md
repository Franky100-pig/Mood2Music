# Mood2Music — paths, and where to change things

This document maps **every important path** in the project and explains what
to change if you want to distribute the app to other Macs.

## 1. Runtime layout (your machine today)

```
/Users/franky100/WorkBuddy/2026-12-17-20-54-39/
├── Mood2Music/                     ← MOOD2MUSIC_HOME / project root
│   ├── .venv/                      Python 3.14 (SenseVoice, audeering, FastAPI)
│   ├── m2m/web.py                  FastAPI server, port 8787
│   ├── m2m/ace_worker.py           resident ACE-Step worker (separate process)
│   ├── models/
│   │   ├── sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/  (229 MB)
│   │   └── audeering-w2v2-dim/     (631 MB)
│   ├── m2m/valence_probe.npz       ridge probe weights (~13 KB)
│   ├── assets/wait-music/          waiting loop WAV
│   ├── out/ace/                    generated .flac tracks
│   ├── site/                       zero-backend web app (GitHub Pages)
│   └── desktop/
│       ├── main.js                 Electron shell
│       ├── build.mjs               packager + dmg build
│       ├── project-root.json       ← absolute path to MOOD2MUSIC, dev machine ONLY
│       └── dist/.../Mood2Music.app built app
└── ACE-Step-1.5/                   ← ACE_STEP_DIR (sibling of Mood2Music)
    ├── .venv/                      Python 3.12 (torch 2.10, MLX, diffusers)
    ├── cli.py
    └── checkpoints/                acestep-v15-turbo 4.5G + Qwen3-Emb 1.1G + vae 322M
```

### How the app finds its root (`desktop/main.js` → `findRoot()`)

Order of candidates (first one containing `m2m/web.py` wins):

1. `MOOD2MUSIC_HOME` env var
2. `desktop/project-root.json` → `root` (absolute path; dev machine only)
3. `process.resourcesPath/bundle` (distributed app; relative to the .app itself)
4. `path.resolve(__dirname, '..')` (dev mode: `desktop/..`)

`m2m/ace.py` → `default_ace_dir()` uses `ACE_STEP_DIR`, then `root.parent/ACE-Step-1.5`,
then `root/ACE-Step-1.5`. Inside the distributed bundle, `root` is
`Resources/bundle`, so `Resources/bundle/ACE-Step-1.5` is found automatically.

## 2. Distributed layout (new, v0.2)

```
Mood2Music.app/Contents/Resources/
├── app.asar                        Electron shell only (main.js, package.json)
└── bundle/                         ← source only, no venv / no model weights
    ├── m2m/  scripts/  assets/  requirements.txt  README.md
    └── ACE-Step-1.5/               source, checkpoints excluded
```

On first launch, `isReady(root)` checks for the venv, audeering weights and
ACE turbo weights. If missing (and no dev override is present), the app opens
a setup window and runs `scripts/bootstrap.py`, which:

1. Installs `uv` if missing
2. Creates `.venv` (Python 3.14) + `pip install -r requirements.txt`
3. Creates `ACE-Step-1.5/.venv` via `uv sync --frozen` (Python 3.12)
4. Downloads SenseVoice int8 (229 MB) from the sherpa-onnx release
5. Downloads audeering (631 MB) from `hf-mirror.com`
6. Downloads ACE-Step 2B turbo + text encoder + VAE (~5.9 GB) via ACE's own downloader

`desktop/build.mjs` explicitly **excludes** `project-root.json` from the
distributed app so your absolute path never leaks into a release.

## 3. Where to change things

| Goal | File(s) to edit |
|---|---|
| Change the default model mirror | `scripts/bootstrap.py` (`HF_MIRROR`), `scripts/fetch_dim_model.sh` |
| Change which ACE model is downloaded | `scripts/bootstrap.py` → `step_ace_models()`; `m2m/ace_worker.py` → `initialize_service(config_path=...)` |
| Add/remove Python dependencies | `requirements.txt` (Mood2Music), `ACE-Step-1.5/pyproject.toml` (ACE) |
| Change startup / path resolution | `desktop/main.js` → `findRoot()`, `isReady()`, `runBootstrap()` |
| Change what gets packaged | `desktop/build.mjs` → `skip`, `extraResource`, `ignore` |
| Change the server port or host | `desktop/main.js` (`PORT`), `m2m/web.py` (`main()`) |
| Change the web UI | `m2m/static/index.html` (local), `site/` (GitHub Pages demo) |
| Change emotion → music mapping | `m2m/mapping.py`, `site/arrange.js` |
| Change the setup UI | `desktop/main.js` → `runBootstrap()` inline HTML |

## 4. Known constraints / honest caveats

- **Two Python versions are unavoidable.** ACE-Step 1.5 requires Python
  `>=3.11,<3.13`; Mood2Music's venv uses 3.14. They cannot share one venv.
- **First-run download is ~9 GB** (2 venvs + 6.8 GB weights). GitHub cannot
  host a single file >2 GB on Free/Pro (Git LFS limit), and free LFS storage
  is 10 GiB/month. Hence: ship the ~300 MB source bundle, download the rest
  on first launch. This is the same pattern used by Stable Diffusion / ComfyUI.
- **Ad-hoc code signature.** `codesign --verify` warns about Electron's asar
  integrity; the app still launches. For public distribution, sign with an
  Apple Developer ID (`APPLE_ID` / `APPLE_APP_SPECIFIC_PASSWORD` / `AC_CERT`)
  and notarize with `xcrun notarytool`, otherwise Gatekeeper may block
  first launch on other Macs.
- **Only macOS arm64 is built today.** `desktop/build.mjs` uses `process.arch`.
  Cross-building x64 or Windows needs CI (e.g. GitHub Actions matrix).

## 5. Checking a distributed build without downloading 9 GB

```bash
# 1. Verify project-root.json is absent from the app
/Users/franky100/.workbuddy/binaries/node/platforms/darwin-arm64/versions/*/bin/npx \
  --yes @electron/asar extract-file desktop/dist/Mood2Music-darwin-arm64/Mood2Music.app/Contents/Resources/app.asar \
  project-root.json   # should fail: file not in asar

# 2. Verify Resources/bundle exists and contains both sources
ls desktop/dist/Mood2Music-darwin-arm64/Mood2Music.app/Contents/Resources/bundle

# 3. Launch from a path outside the workspace to confirm relative resolution
open /path/to/Mood2Music.app

# 4. Check bootstrap.py in isolation (dry validation of URLs / syntax)
python3 -m py_compile scripts/bootstrap.py
```
