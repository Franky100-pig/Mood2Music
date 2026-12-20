"""Mood2Music command-line demo.

Usage:
    python -m m2m.cli path/to/voice.wav            # recognize + plan (no generation)
    python -m m2m.cli path/to/voice.wav --generate # also run ACE-Step locally
    python -m m2m.cli --label HAPPY                # test mapping without a model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from .ace import build_ace_config, default_ace_dir, run_ace_step
from .emotion import EmotionResult, SenseVoiceRecognizer
from .mapping import map_emotion

ROOT = Path(__file__).resolve().parent.parent


def _print_plan(
    rec: EmotionResult,
    message: str,
    config_text: str,
    save_dir: Path,
    duration: int,
) -> None:
    from .mapping import map_emotion as _map

    params = _map(rec.label)
    print(f"\nText     : {rec.text or '(empty)'}")
    print(f"Emotion  : {params.label}  (raw {rec.raw_label or 'n/a'} · lang {rec.lang or 'n/a'} · event {rec.event or 'n/a'})")
    print(
        f"Latency  : {rec.latency_ms:.1f} ms for {rec.audio_seconds:.2f} s audio"
        f"  (RTF {rec.latency_ms / 1000.0 / max(rec.audio_seconds, 1e-6):.3f})"
    )
    print(
        f"Mapping  : valence={params.valence:+.2f} arousal={params.arousal:+.2f}"
        f" -> bpm={params.bpm} key={params.keyscale}"
    )
    print(f"Caption  : {params.caption}")
    print(f"Duration : {duration}s")
    print(f"\n{message}: {save_dir}")
    print("\n--- ACE-Step config ---")
    print(config_text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Speech emotion -> local music (Mood2Music demo)")
    ap.add_argument("wav", nargs="?", help="16-bit PCM wav file containing speech")
    ap.add_argument("--label", help="skip recognition and use this emotion label (dry-run testing)")
    ap.add_argument("--generate", action="store_true", help="actually run ACE-Step generation")
    ap.add_argument("--out-dir", default=str(ROOT / "out"), help="where configs and audio go")
    ap.add_argument("--duration", type=int, default=120, help="generated audio length in seconds")
    ap.add_argument("--seed", type=int, default=-1, help="-1 = random seed")
    ap.add_argument("--thinking", action="store_true", help="let LM rewrite/think the caption (slower)")
    ap.add_argument("--model-dir", help="SenseVoice model dir (defaults to models/...)")
    ap.add_argument("--ace-dir", help="ACE-Step 1.5 checkout (default: ../ACE-Step-1.5)")
    ap.add_argument("--json", action="store_true", help="print JSON summary at the end")
    args = ap.parse_args(argv)

    if not args.wav and not args.label:
        ap.error("provide a wav path or --label")

    # Resolve to absolute: ACE-Step runs from its own cwd, so a relative
    # save_dir would land in the wrong place.
    out_dir = Path(args.out_dir).expanduser().resolve()
    save_dir = out_dir / "ace"
    save_dir.mkdir(parents=True, exist_ok=True)

    if args.label:
        rec = EmotionResult(
            label=args.label.upper(), raw_label="", text="", lang="", event="",
            audio_seconds=0.0, latency_ms=0.0,
        )
    else:
        t0 = time.perf_counter()
        recognizer = SenseVoiceRecognizer(model_dir=args.model_dir)
        print(f"[load] SenseVoice ready in {(time.perf_counter() - t0) * 1000:.0f} ms")
        rec = recognizer.recognize(args.wav)

    params = map_emotion(rec.label)
    config_text = build_ace_config(
        params, save_dir=save_dir, duration=args.duration,
        seed=args.seed, thinking=args.thinking,
    )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    config_path = out_dir / f"mood2music_{rec.label.lower()}_{stamp}.toml"
    config_path.write_text(config_text, encoding="utf-8")

    if args.generate:
        message = "Generating with ACE-Step; audio output dir"
    else:
        message = "Plan only (pass --generate to run ACE-Step); audio output dir"

    _print_plan(rec, message, config_text, save_dir, args.duration)
    print(f"Config file: {config_path}")

    result = {
        "emotion": params.label,
        "raw_label": rec.raw_label,
        "text": rec.text,
        "latency_ms": round(rec.latency_ms, 2),
        "audio_seconds": round(rec.audio_seconds, 3),
        "bpm": params.bpm,
        "keyscale": params.keyscale,
        "caption": params.caption,
        "config_path": str(config_path),
        "generated": False,
    }

    if args.generate:
        before = {p.name for p in save_dir.glob("*.*")}
        t0 = time.perf_counter()
        code = run_ace_step(config_path, ace_dir=args.ace_dir)
        print(f"\n[ace-step] exit={code} in {time.perf_counter() - t0:.1f}s")
        after = {p.name for p in save_dir.glob("*.*")}
        new = sorted(after - before)
        if new:
            print("[ace-step] new audio: " + ", ".join(new))
            result["generated"] = True
            result["audio_files"] = new
        else:
            print("[ace-step] no new audio file found — check ACE-Step logs above.")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
