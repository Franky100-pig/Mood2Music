"""Linear valence probe on the audeering wav2vec2 hidden state.

Why: the audeering head's own valence output is weak (RAVDESS pos/neg AUC 0.70,
all class means 0.23–0.36). Its 1024-d penultimate representation carries much
more valence: a ridge probe (lambda=100) on the mean-pooled hidden state,
trained on RAVDESS pos/neg/neutral pseudo-labels (+1/-1/0), reaches
speaker-independent (leave-one-actor-out) AUC 0.951 and sign accuracy 87.5%.

Weights: m2m/valence_probe.npz (w, mean, std; ~13 KB), produced by
experiments/phase1_valence_probe.py --fit-save m2m/valence_probe.npz.

Caveat: in-domain probe (RAVDESS, English acted speech); not validated on
Chinese spontaneous speech yet. Arousal / dominance still come from the head.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

PROBE_PATH = Path(__file__).resolve().parent / "valence_probe.npz"


@lru_cache(maxsize=1)
def _probe() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = np.load(PROBE_PATH)
    return (
        d["w"].astype(np.float32),
        d["mean"].astype(np.float32),
        d["std"].astype(np.float32),
    )


def score_valence(hidden: np.ndarray) -> float:
    """Pooled audeering hidden state (1024,) -> signed valence in (-1, 1)."""
    w, mean, std = _probe()
    z = (np.asarray(hidden, dtype=np.float32) - mean) / std
    return float(np.tanh(float(z @ w)))
