"""Resident ACE-Step generation worker.

Run with ACE-Step's own venv (which has torch/mlx/acestep), NOT Mood2Music's:

    cd ../ACE-Step-1.5
    ACE_STEP_DIR=../ACE-Step-1.5 .venv/bin/python -m m2m.ace_worker

Actually invoked by web.py as: <ace>/.venv/bin/python <this_file> <ace_dir>

Protocol (one JSON object per line):
  stdin  request:  {"id":..., "caption":..., "duration":120, "bpm":...,
                    "keyscale":..., "seed":-1, "save_dir":...}
  stdout ready:    {"type":"ready", "model":"acestep-v15-turbo", "device":"mps"}
  stdout log:      {"type":"log", "text":"..."}
  stdout result:   {"type":"result", "id":..., "ok":true, "audio":"<abs path>",
                    "seed":..., "time_costs":{...}}
  stdout error:    {"type":"error", "id":..., "ok":false, "error":"..."}

The model is initialized exactly once at startup; every request reuses it.
Generation parameters mirror cli.py's text2music path (including shift=3.0 and
all CoT/LM paths off) so the audio matches the CLI config path.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback


PROTO = sys.stdout  # real stdout: only JSON protocol lines go here


def emit(obj: dict) -> None:
    PROTO.write(json.dumps(obj, ensure_ascii=False) + "\n")
    PROTO.flush()


class _TeeToLog:
    """Capture library print() output as protocol log lines, keep stdout clean."""

    def write(self, text: str) -> int:
        if text and text.strip():
            emit({"type": "log", "text": text.rstrip()})
        return len(text)

    def flush(self) -> None:
        pass

    def isatty(self) -> bool:
        return False


def tee_print(*args: object) -> None:
    """Our own progress notes -> protocol 'log' line."""
    emit({"type": "log", "text": " ".join(str(a) for a in args)})


def main() -> int:
    ace_dir = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("ACE_STEP_DIR")
    if not ace_dir:
        emit({"type": "error", "ok": False, "error": "ace_dir not provided"})
        return 2
    ace_dir = os.path.abspath(ace_dir)
    if not (os.path.isdir(ace_dir) and os.path.isfile(os.path.join(ace_dir, "cli.py"))):
        emit({"type": "error", "ok": False, "error": f"bad ACE-Step dir: {ace_dir}"})
        return 2

    # ACE-Step code resolves models/paths relative to its own root.
    os.chdir(ace_dir)
    sys.path.insert(0, ace_dir)

    # Keep protocol clean: library print() output becomes log lines, not raw stdout.
    # (loguru already writes to stderr, which web.py captures for the job log.)
    sys.stdout = _TeeToLog()

    import torch
    from acestep.constants import TASK_INSTRUCTIONS
    from acestep.gpu_config import get_gpu_config, set_global_gpu_config, is_mps_platform
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.model_downloader import ensure_main_model, get_checkpoints_dir

    # Route loguru (ACE's logger) into protocol log lines, mirroring cli.py's
    # filter so audio-code spam doesn't flood the job log.
    try:
        from loguru import logger

        def _log_filter(record) -> bool:
            msg = record.get("message", "")
            if "DiT TEXT ENCODER INPUT" in msg or "text_prompt:" in msg:
                return False
            if msg.strip() and set(msg.strip()) == {"="}:
                return False
            return "<|audio_code_" not in msg

        logger.remove()
        logger.add(_TeeToLog(), level="INFO", filter=_log_filter)
    except Exception:  # noqa: BLE001
        pass

    gpu_config = get_gpu_config()
    set_global_gpu_config(gpu_config)
    mps = is_mps_platform()
    device = "mps" if mps else ("cuda" if torch.cuda.is_available() else "cpu")
    # Mac unified memory: offloading adds copies and slows things down.
    offload = (not mps) and gpu_config.gpu_memory_gb > 0 and gpu_config.gpu_memory_gb < 16

    # Ensure main components present (no-op if already downloaded).
    if not AceStepHandler().get_available_acestep_v15_models():
        ok, msg = ensure_main_model(get_checkpoints_dir())
        tee_print(msg)
        if not ok:
            emit({"type": "error", "ok": False, "error": f"model download failed: {msg}"})
            return 3

    tee_print(f"Initializing resident DiT handler (device={device}, offload={offload}) ...")
    t0 = time.time()
    handler = AceStepHandler()
    handler.initialize_service(
        project_root=ace_dir,
        config_path="acestep-v15-turbo",
        device=device,
        use_flash_attention=bool(handler.is_flash_attention_available(device)),
        compile_model=False,
        offload_to_cpu=offload,
        offload_dit_to_cpu=False,
    )
    tee_print(f"Model loaded in {time.time() - t0:.1f}s; ready for requests.")
    emit({"type": "ready", "model": "acestep-v15-turbo", "device": device,
          "load_seconds": round(time.time() - t0, 1)})

    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        try:
            req = json.loads(raw)
        except json.JSONDecodeError as exc:
            emit({"type": "error", "ok": False, "error": f"bad JSON: {exc}"})
            continue
        rid = req.get("id")
        try:
            caption = str(req.get("caption") or "")
            duration = max(10, min(600, int(req.get("duration", 120))))
            bpm = int(req.get("bpm") or 100)
            keyscale = str(req.get("keyscale") or "C Major")
            seed = int(req.get("seed", -1))
            save_dir = str(req.get("save_dir") or os.path.join(ace_dir, "output"))
            os.makedirs(save_dir, exist_ok=True)

            params = GenerationParams(
                task_type="text2music",
                instruction=TASK_INSTRUCTIONS["text2music"],
                reference_audio=None,
                src_audio=None,
                audio_codes="",
                caption=caption,
                lyrics="[Instrumental]",
                instrumental=True,
                vocal_language="unknown",
                bpm=bpm,
                keyscale=keyscale,
                timesignature="",
                duration=duration,
                inference_steps=8,
                seed=seed,
                guidance_scale=7.0,
                use_adg=False,
                cfg_interval_start=0.0,
                cfg_interval_end=1.0,
                shift=3.0,  # CLI default: GenerationParams itself defaults 1.0
                timesteps=None,
                thinking=False,
                use_cot_metas=False,
                use_cot_caption=False,
                use_cot_lyrics=False,
                use_cot_language=False,
                use_constrained_decoding=False,
            )
            config = GenerationConfig(
                batch_size=1,
                allow_lm_batch=False,
                use_random_seed=(seed == -1),
                seeds=None,
                lm_batch_chunk_size=8,
                constrained_decoding_debug=False,
                audio_format="flac",
            )

            tee_print(f"Generating id={rid} duration={duration}s bpm={bpm} key={keyscale}")
            gen_t0 = time.time()
            result = generate_music(handler, None, params, config, save_dir=save_dir)
            elapsed = round(time.time() - gen_t0, 1)
            if not result.success or not result.audios:
                emit({"type": "error", "id": rid, "ok": False,
                      "error": result.error or "no audio produced", "elapsed": elapsed})
                continue
            audio_path = result.audios[0]["path"]
            used_seed = None
            try:
                used_seed = result.audios[0]["params"]["seed"]
            except (KeyError, TypeError):
                pass
            emit({
                "type": "result", "id": rid, "ok": True,
                "audio": audio_path, "seed": used_seed, "elapsed": elapsed,
                "time_costs": result.extra_outputs.get("time_costs", {}),
            })
        except Exception as exc:  # noqa: BLE001
            emit({"type": "error", "id": rid, "ok": False,
                  "error": f"{exc}", "trace": traceback.format_exc()[-800:]})
    return 0


if __name__ == "__main__":
    sys.exit(main())
