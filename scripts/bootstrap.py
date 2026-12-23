#!/usr/bin/env python3
"""First-run bootstrap for the distributed Mood2Music desktop app.

Runs inside the bundled app's Resources/bundle directory. Creates the two
Python virtual environments (Mood2Music + ACE-Step 1.5) and downloads the
minimum model set needed for local generation. Prints progress lines to stdout
so the Electron bootstrap window can display them.

Nothing here is uploaded; all downloads are public model weights / packages.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
M2M_VENV = ROOT / ".venv"
ACE_DIR = ROOT / "ACE-Step-1.5"
ACE_VENV = ACE_DIR / ".venv"
MODELS = ROOT / "models"
CKPTS = ACE_DIR / "checkpoints"

# Mirrors reachable from mainland China; override via env if needed.
HF_MIRROR = os.environ.get("MOOD2MUSIC_HF_MIRROR", "https://hf-mirror.com")
SENSEVOICE_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
SENSEVOICE_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    f"{SENSEVOICE_NAME}.tar.bz2"
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run(cmd: list[str], *, cwd: Path | None = None, env: dict | None = None) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def ensure_uv() -> str:
    uv = shutil.which("uv")
    if uv:
        return uv
    log("uv not found; installing via official installer…")
    if sys.platform == "darwin":
        run(["/bin/zsh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    else:
        run(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
    uv = str(Path.home() / ".local" / "bin" / "uv")
    if not Path(uv).exists():
        raise RuntimeError("uv installation failed; install uv manually and retry")
    return uv


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        log(f"exists: {dst.name}")
        return
    tmp = dst.with_suffix(dst.suffix + ".part")
    log(f"downloading {dst.name} …")
    req = urllib.request.Request(url, headers={"User-Agent": "Mood2Music-bootstrap/1"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        got = 0
        last = 0
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total and got - last > max(total // 20, 20 * 1024 * 1024):
                log(f"  {dst.name}: {got / 1e6:.0f} / {total / 1e6:.0f} MB")
                last = got
    tmp.replace(dst)
    log(f"ok: {dst.name} ({dst.stat().st_size / 1e6:.0f} MB)")


def step_venvs(uv: str) -> None:
    if not (M2M_VENV / "bin" / "python").exists():
        log("Creating Mood2Music venv (Python 3.14)…")
        run([uv, "venv", "--python", "3.14", str(M2M_VENV)])
    else:
        log("Mood2Music venv present")
    # uv venv does not include pip; use `uv pip install` consistently.
    run([uv, "pip", "install", "--python", str(M2M_VENV / "bin" / "python"),
         "-r", str(ROOT / "requirements.txt")])

    if not (ACE_VENV / "bin" / "python").exists():
        log("Creating ACE-Step venv (Python 3.12, MLX/MPS)…")
        run([uv, "sync", "--frozen"], cwd=ACE_DIR)
    else:
        log("ACE-Step venv present")


def step_sensevoice() -> None:
    d = MODELS / SENSEVOICE_NAME
    if (d / "model.int8.onnx").exists() and (d / "tokens.txt").exists():
        log("SenseVoice present")
        return
    MODELS.mkdir(parents=True, exist_ok=True)
    arc = MODELS / f"{SENSEVOICE_NAME}.tar.bz2"
    download(SENSEVOICE_URL, arc)
    run(["tar", "xjf", str(arc), "-C", str(MODELS)])
    arc.unlink(missing_ok=True)
    log("SenseVoice ready")


def step_audeering() -> None:
    d = MODELS / "audeering-w2v2-dim"
    base = f"{HF_MIRROR}/audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim/resolve/main"
    for f in ("config.json", "preprocessor_config.json", "vocab.json", "model.safetensors"):
        download(f"{base}/{f}", d / f)
    log("audeering VAD ready")


def step_ace_models() -> None:
    """Download only the components needed for thinking=false / CoT-off generation."""
    base = f"{HF_MIRROR}/ACE-Step/Ace-Step1.5/resolve/main"
    # ACE-Step's own downloader resolves the exact revision/file list from its config;
    # use it when available, otherwise fall back to fetching the known tuples.
    py = ACE_VENV / "bin" / "python"
    env = {**os.environ, "ACESTEP_DOWNLOAD_SOURCE": "modelscope", "HF_ENDPOINT": HF_MIRROR}
    script = (
        "from acestep.model_downloader import ensure_main_model, get_checkpoints_dir; "
        "ok, msg = ensure_main_model(get_checkpoints_dir()); "
        "print(msg); raise SystemExit(0 if ok else 1)"
    )
    log("Ensuring ACE-Step 2B turbo / text encoder / VAE weights…")
    try:
        run([str(py), "-c", script], cwd=ACE_DIR, env=env)
        log("ACE-Step weights ready")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"ACE-Step model download failed ({e}). Check network / mirror and re-run."
        ) from e


def main() -> int:
    log(f"Mood2Music bootstrap | root = {ROOT}")
    if not (ROOT / "m2m" / "web.py").exists():
        log("ERROR: bundled source not found; expected m2m/web.py next to scripts/")
        return 2
    try:
        uv = ensure_uv()
        step_venvs(uv)
        step_sensevoice()
        step_audeering()
        step_ace_models()
    except Exception as e:  # noqa: BLE001
        log(f"ERROR: {e}")
        return 1
    log("ALL READY — you can now close this window and start generating music.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
