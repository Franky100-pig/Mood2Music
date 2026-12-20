"""Mood2Music local web app.

Run with:  python -m m2m.web        (opens http://127.0.0.1:8787)

Flow: browser records 16 kHz PCM wav -> /api/analyze (SenseVoice + optional
continuous V/A/D from audeering wav2vec2) -> /api/generate (ACE-Step in a
background thread) -> /media/<file>. Everything stays on this machine.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import dimensional
from .ace import build_ace_config, default_ace_dir
from .emotion import SenseVoiceRecognizer
from .mapping import EMOTION_TO_MUSIC, MusicParams, map_dimensions, map_emotion

ROOT = Path(__file__).resolve().parent.parent
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
WAIT_MUSIC_DIR = ROOT / "assets" / "wait-music"
OUT_DIR = ROOT / "out"
SAVE_DIR = OUT_DIR / "ace"
MAX_UPLOAD = 50 * 1024 * 1024
AUDIO_EXTS = {".mp3", ".flac", ".wav", ".opus", ".aac", ".ogg", ".m4a"}

# Bundled CC0 waiting music. Keep the filename fixed so the UI can reference it.
WAIT_MUSIC_FILE = "neutral-synthwave-55s.wav"

app = FastAPI(title="Mood2Music", docs_url="/api/docs", redoc_url=None)

_recognizer: SenseVoiceRecognizer | None = None
_rec_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_jobs_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=1)  # one generation at a time


def _sense_model_ready() -> bool:
    from .emotion import MODEL_DIR_NAME

    d = ROOT / "models" / MODEL_DIR_NAME
    return (d / "model.int8.onnx").exists() and (d / "tokens.txt").exists()


def _ace_python() -> Path | None:
    ace = default_ace_dir()
    if not ace:
        return None
    py = ace / ".venv" / "bin" / "python"
    return py if py.exists() and (ace / "cli.py").exists() else None


# ---- Resident ACE-Step worker (model loaded once, reused across jobs) ----
# MOOD2MUSIC_WORKER=0 switches back to the per-job CLI subprocess path.
_worker_proc: subprocess.Popen | None = None
_worker_lock = threading.Lock()
_worker_ready = False


def worker_enabled() -> bool:
    return os.environ.get("MOOD2MUSIC_WORKER", "1") not in {"0", "false", "False"}


def _stop_worker() -> None:
    global _worker_proc, _worker_ready
    with _worker_lock:
        proc = _worker_proc
        _worker_proc = None
        _worker_ready = False
    if proc and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:  # noqa: BLE001
            proc.kill()
    while not _worker_queue.empty():
        try:
            _worker_queue.get_nowait()
        except queue.Empty:
            break


_worker_queue: queue.Queue = queue.Queue()
_worker_reader: threading.Thread | None = None


def _worker_reader_loop(proc: subprocess.Popen) -> None:
    """One dedicated reader drains stdout into a queue. No per-read threads."""
    assert proc.stdout is not None
    for line in proc.stdout:
        try:
            _worker_queue.put(json.loads(line))
        except json.JSONDecodeError:
            _worker_queue.put({"type": "log", "text": line.rstrip()})
    _worker_queue.put({"type": "_eof"})


def _worker_line(timeout: float) -> dict | None:
    """Pull one message from the worker queue with a deadline."""
    try:
        msg = _worker_queue.get(timeout=max(0.01, timeout))
    except queue.Empty:
        return None
    if msg.get("type") == "_eof":
        return None
    return msg


def _ensure_worker(timeout: float = 180.0) -> tuple[bool, str]:
    """Start the worker if needed and wait for its ready line."""
    global _worker_proc, _worker_ready, _worker_reader
    if _worker_ready and _worker_proc and _worker_proc.poll() is None:
        return True, "ready"
    with _worker_lock:
        if _worker_ready and _worker_proc and _worker_proc.poll() is None:
            return True, "ready"
        if _worker_proc and _worker_proc.poll() is None:
            _worker_proc.terminate()
            try:
                _worker_proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                _worker_proc.kill()
        ace = default_ace_dir()
        py = _ace_python()
        if ace is None or py is None:
            return False, "ACE-Step environment not ready"
        worker_py = Path(__file__).resolve().parent / "ace_worker.py"
        proc = subprocess.Popen(
            [str(py), str(worker_py), str(ace)],
            cwd=str(ace),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,  # keep stdout a clean JSON-line channel
            text=True,
            bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        _worker_proc = proc
        _worker_ready = False
        while not _worker_queue.empty():
            try:
                _worker_queue.get_nowait()
            except queue.Empty:
                break
        _worker_reader = threading.Thread(target=_worker_reader_loop, args=(proc,), daemon=True)
        _worker_reader.start()

    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = _worker_line(max(0.1, deadline - time.time()))
        if msg is None:
            if _worker_proc and _worker_proc.poll() is not None:
                return False, "worker exited during startup"
            continue
        if msg.get("type") == "ready":
            _worker_ready = True
            return True, "ready"
        if msg.get("type") == "error":
            return False, str(msg.get("error") or "worker error")
    return False, "worker startup timed out"


def _generate_via_worker(
    params: MusicParams, duration: int, seed: int, job: dict, timeout: float = 600.0
) -> str | None:
    """Run one generation through the resident worker. Return audio filename."""
    ok, why = _ensure_worker()
    if not ok:
        raise RuntimeError(f"worker unavailable: {why}")
    proc = _worker_proc
    assert proc is not None and proc.stdin is not None
    job_id = uuid.uuid4().hex[:12]
    save_dir = SAVE_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in save_dir.iterdir()}
    request = {
        "id": job_id,
        "caption": params.caption,
        "duration": max(10, min(600, int(duration))),
        "bpm": params.bpm,
        "keyscale": params.keyscale,
        "seed": seed,
        "save_dir": str(save_dir),
    }
    proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
    proc.stdin.flush()

    logs: list[str] = []
    deadline = time.time() + timeout
    while time.time() < deadline:
        msg = _worker_line(max(0.1, deadline - time.time()))
        if msg is None:
            if proc.poll() is not None:
                raise RuntimeError("worker exited during generation")
            continue
        mtype = msg.get("type")
        if mtype == "log":
            text = str(msg.get("text") or "")
            if text:
                logs.append(text)
                job["log"] = logs[-8:]
        elif mtype == "result":
            if msg.get("ok"):
                audio_path = str(msg.get("audio") or "")
                if audio_path and Path(audio_path).exists():
                    return Path(audio_path).name
                after = {p.name for p in save_dir.iterdir()}
                new = [n for n in after - before if Path(n).suffix.lower() in AUDIO_EXTS]
                return sorted(new, key=lambda n: (save_dir / n).stat().st_mtime, reverse=True)[0] if new else None
            raise RuntimeError(str(msg.get("error") or "generation failed"))
        elif mtype == "error":
            raise RuntimeError(str(msg.get("error") or "worker error"))
    raise RuntimeError("worker generation timed out")


def _get_recognizer() -> SenseVoiceRecognizer:
    global _recognizer
    if _recognizer is None:
        with _rec_lock:
            if _recognizer is None:
                _recognizer = SenseVoiceRecognizer()
    return _recognizer


def _payload(params: MusicParams, duration: int, seed: int) -> dict:
    return {
        "emotion": params.label,
        "valence": params.valence,
        "arousal": params.arousal,
        "dominance": params.dominance,
        "bpm": params.bpm,
        "keyscale": params.keyscale,
        "caption": params.caption,
        "duration": duration,
        "seed": seed,
        "source": params.source,
        "config": build_ace_config(params, save_dir=SAVE_DIR, duration=duration, seed=seed),
    }


def _plan(emotion: str | None, caption: str | None, duration: int, seed: int) -> dict:
    """Phase 0 discrete-label plan (UI emotion chips)."""
    return _payload(map_emotion(emotion or "", caption), duration, seed)


def _plan_dims(valence: float, arousal: float, dominance: float, duration: int, seed: int) -> dict:
    """Phase 1.2 continuous-VAD plan (inputs signed -1..1)."""
    return _payload(map_dimensions(valence, arousal, dominance), duration, seed)


def _resolve_params(
    emotion: str | None,
    caption: str | None,
    valence: float | None,
    arousal: float | None,
    dominance: float | None,
    source: str,
) -> MusicParams:
    has_dims = None not in (valence, arousal, dominance)
    if has_dims and (source == "dimensions" or emotion is None):
        p = map_dimensions(float(valence), float(arousal), float(dominance))
        if caption and caption.strip():
            p = replace(p, caption=caption.strip())
        return p
    return map_emotion(emotion or "", caption)


@app.get("/")
def index():
    return FileResponse(STATIC_INDEX)


@app.get("/wait-music")
def wait_music():
    """CC0 ambient loop played while a generation job is in flight."""
    f = WAIT_MUSIC_DIR / WAIT_MUSIC_FILE
    if not f.exists():
        raise HTTPException(404, "waiting music missing")
    return FileResponse(f, media_type="audio/wav")


@app.get("/api/status")
def status():
    ace = default_ace_dir()
    return {
        "sensevoice_ready": _sense_model_ready(),
        "dimensional_ready": dimensional.is_available(),
        "generation_ready": _ace_python() is not None,
        "worker_enabled": worker_enabled(),
        "worker_ready": _worker_ready and _worker_proc is not None and _worker_proc.poll() is None,
        "ace_dir": str(ace) if ace else None,
        "emotions": [{"label": k, "valence": v["valence"], "arousal": v["arousal"],
                      "bpm": v["bpm"], "keyscale": v["keyscale"]}
                     for k, v in EMOTION_TO_MUSIC.items()],
    }


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...)):
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty audio")
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "audio too large")
    if not _sense_model_ready():
        raise HTTPException(503, "SenseVoice model missing — run scripts/download_model.sh")

    fd, tmp = tempfile.mkstemp(suffix=".wav")
    dims = None
    try:
        os.write(fd, data)
        os.close(fd)
        rec = _get_recognizer().recognize(tmp)
        if dimensional.is_available():
            try:
                dims = dimensional.predict_dimensions(tmp)
            except Exception:  # noqa: BLE001 — keep label-only path if dim fails
                dims = None
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(422, f"recognition failed: {exc}") from exc
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass

    if dims is not None:
        v, a, d = dims.signed()
        plan = _plan_dims(v, a, d, 120, -1)
        dimensions_payload = {"valence": dims.valence, "arousal": dims.arousal, "dominance": dims.dominance, "valence_probe": dims.valence_probe}
    else:
        plan = _plan(rec.label, None, 120, -1)
        dimensions_payload = None

    return {
        "text": rec.text,
        "raw_label": rec.raw_label,
        "lang": rec.lang,
        "event": rec.event,
        "latency_ms": rec.latency_ms,
        "audio_seconds": rec.audio_seconds,
        "dimensions": dimensions_payload,
        "plan": plan,
    }


class PlanBody(BaseModel):
    emotion: str | None = None
    caption: str | None = None
    duration: int = 120
    valence: float | None = None
    arousal: float | None = None
    dominance: float | None = None


@app.post("/api/plan")
def plan(body: PlanBody):
    dur = max(10, min(600, body.duration))
    if None not in (body.valence, body.arousal, body.dominance):
        return _plan_dims(float(body.valence), float(body.arousal), float(body.dominance), dur, -1)
    return _plan(body.emotion, body.caption, dur, -1)


class GenerateBody(BaseModel):
    emotion: str | None = None
    caption: str | None = None
    duration: int = 120
    valence: float | None = None
    arousal: float | None = None
    dominance: float | None = None
    source: str = "label"


def _run_job(job_id: str, body: GenerateBody) -> None:
    job = _jobs[job_id]
    t0 = time.time()
    job["status"] = "running"
    job["started"] = t0
    ace = default_ace_dir()
    py = _ace_python()
    try:
        if ace is None or py is None:
            raise RuntimeError("ACE-Step environment not ready")
        SAVE_DIR.mkdir(parents=True, exist_ok=True)
        params = _resolve_params(
            body.emotion, body.caption, body.valence, body.arousal, body.dominance, body.source
        )
        duration = max(10, min(600, body.duration))
        audio = None
        if worker_enabled():
            # Resident worker: model loaded once, reused. Falls back to CLI on failure.
            try:
                audio = _generate_via_worker(params, duration, -1, job)
            except Exception as exc:  # noqa: BLE001
                job["log"] = (job.get("log", []) + [f"worker failed ({exc}); falling back to CLI"])[-8:]
                audio = None
        if audio is None:
            cfg_path = OUT_DIR / f"job_{job_id}.toml"
            cfg_path.write_text(
                build_ace_config(params, save_dir=SAVE_DIR, duration=duration, seed=-1),
                encoding="utf-8",
            )
            before = {p.name for p in SAVE_DIR.iterdir()} if SAVE_DIR.exists() else set()
            proc = subprocess.Popen(
                [str(py), str(ace / "cli.py"), "--config", str(cfg_path)],
                cwd=str(ace), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1, env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
            lines: list[str] = []
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip()
                if line:
                    lines.append(line)
                    job["log"] = lines[-8:]
            code = proc.wait()
            after = {p.name for p in SAVE_DIR.iterdir()} if SAVE_DIR.exists() else set()
            new = [n for n in after - before]
            for name in sorted(new, key=lambda n: (SAVE_DIR / n).stat().st_mtime, reverse=True):
                if Path(name).suffix.lower() in AUDIO_EXTS:
                    audio = name
                    break
            if code != 0 and audio is None:
                raise RuntimeError(f"ACE-Step exited {code}")

        if audio:
            job["status"] = "done"
            job["result"] = {"audio_url": f"/media/{audio}", "file": audio}
        else:
            job["status"] = "error"
            job["error"] = "no audio produced (see log)"
    except Exception as exc:  # noqa: BLE001
        job["status"] = "error"
        job["error"] = str(exc)
    finally:
        job["elapsed"] = round(time.time() - t0, 1)


@app.post("/api/generate")
def generate(body: GenerateBody):
    if _ace_python() is None:
        raise HTTPException(
            503,
            "ACE-Step 1.5 environment is not ready. In ../ACE-Step-1.5 run `uv sync` "
            "(and the models download on first generation).",
        )
    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {"id": job_id, "status": "queued", "emotion": (body.emotion or "VAD").upper(),
                     "duration": body.duration, "log": [], "started": None}
    _executor.submit(_run_job, job_id, body)
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    job_ = _jobs.get(job_id)
    if not job_:
        raise HTTPException(404, "unknown job")
    if job_.get("started") and job_["status"] == "running":
        job_["elapsed"] = round(time.time() - job_["started"], 1)
    return job_


@app.get("/media/{name}")
def media(name: str):
    safe = Path(name).name
    f = SAVE_DIR / safe
    if not f.exists() or f.suffix.lower() not in AUDIO_EXTS:
        raise HTTPException(404, "not found")
    return FileResponse(f)


def main() -> None:
    import argparse
    import atexit

    import uvicorn

    atexit.register(_stop_worker)
    atexit.register(_executor.shutdown)

    # Warm the resident worker in the background so the ~90s model load overlaps
    # with recording/analysis. Generation then reuses the loaded model.
    if worker_enabled():
        threading.Thread(target=_ensure_worker, daemon=True).start()

    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
