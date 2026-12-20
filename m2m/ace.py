"""ACE-Step 1.5 bridge: build a config.toml and invoke the official CLI.

We deliberately reuse `python cli.py --config <file>` from ACE-Step instead of
importing its internals, so the two projects stay loosely coupled.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from .mapping import MusicParams

CONFIG_TEMPLATE = """\
# Mood2Music generated ACE-Step config
task_type = "text2music"
caption = "{caption}"
lyrics = "[Instrumental]"
instrumental = true
vocal_language = "unknown"
duration = {duration}
bpm = {bpm}
keyscale = "{keyscale}"
seed = {seed}
use_random_seed = {use_random_seed}
thinking = {thinking}
use_cot_metas = false
use_cot_caption = false
use_cot_lyrics = false
use_cot_language = false
inference_steps = 8
audio_format = "flac"
batch_size = 1
save_dir = "{save_dir}"
"""


def _toml_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def build_ace_config(
    params: MusicParams,
    save_dir: str | Path,
    duration: int = 120,
    seed: int = -1,
    thinking: bool = False,
) -> str:
    duration = max(10, min(600, int(duration)))
    return CONFIG_TEMPLATE.format(
        caption=_toml_escape(params.caption),
        duration=duration,
        bpm=params.bpm,
        keyscale=_toml_escape(params.keyscale),
        seed=int(seed),
        use_random_seed="true" if seed == -1 else "false",
        thinking="true" if thinking else "false",
        save_dir=_toml_escape(str(save_dir)),
    )


def default_ace_dir() -> Path | None:
    env = os.environ.get("ACE_STEP_DIR")
    candidates = []
    if env:
        candidates.append(Path(env))
    root = Path(__file__).resolve().parent.parent
    candidates += [root.parent / "ACE-Step-1.5", root / "ACE-Step-1.5"]
    for c in candidates:
        if (c / "cli.py").exists():
            return c
    return None


def run_ace_step(
    config_path: str | Path,
    ace_dir: str | Path | None = None,
    python: str | None = None,
) -> int:
    """Invoke ACE-Step's CLI with a generated config; returns its exit code."""
    ace = Path(ace_dir) if ace_dir else default_ace_dir()
    if ace is None or not (ace / "cli.py").exists():
        raise FileNotFoundError(
            "ACE-Step-1.5 not found. Clone it next to this repo "
            "(github.com/ACE-Music/ACE-Step-1.5) or set ACE_STEP_DIR."
        )
    py = python or os.environ.get("ACE_STEP_PYTHON") or sys.executable
    cmd = [py, str(ace / "cli.py"), "--config", str(config_path)]
    return subprocess.run(cmd, cwd=str(ace)).returncode
