"""Emotion -> music parameters.

Two entry points, same output type:

- ``map_emotion(label)``      — Phase 0 discrete lookup (7 labels; used when
  only a categorical label exists, and by the UI emotion chips).
- ``map_dimensions(valence, arousal, dominance)`` — Phase 1.2 continuous
  mapping; inputs are signed -1..1 (audeering raw 0..1 -> signed = 2*raw-1).

Continuous mapping (first-cut constants, easy to re-tune):
  bpm       = clamp(round(95 + 84 * arousal), 60, 160)
  keyscale  = major if valence >= VALENCE_MAJOR_MIN else minor   (probe valence, m2m/valence.py)
  caption   = mood(valence) + energy(arousal) + instrumentation(dominance)
The discrete label is display-only for the continuous path.
"""

from __future__ import annotations

from dataclasses import dataclass

from .emotion import EMOTIONS


@dataclass(frozen=True)
class MusicParams:
    label: str
    valence: float
    arousal: float
    dominance: float
    bpm: int
    keyscale: str
    caption: str
    source: str = "label"  # "label" | "dimensions"


EMOTION_TO_MUSIC: dict[str, dict] = {
    "HAPPY": {
        "valence": 0.8,
        "arousal": 0.7,
        "dominance": 0.5,
        "bpm": 120,
        "keyscale": "C Major",
        "caption": "upbeat joyful pop instrumental, bright piano, warm synths, bouncy rhythm, intro verse chorus outro",
    },
    "SAD": {
        "valence": -0.7,
        "arousal": -0.4,
        "dominance": -0.3,
        "bpm": 72,
        "keyscale": "A Minor",
        "caption": "melancholic slow piano instrumental, soft strings, gentle rain ambience, sparse arrangement, intro chorus outro",
    },
    "ANGRY": {
        "valence": -0.6,
        "arousal": 0.9,
        "dominance": 0.6,
        "bpm": 132,
        "keyscale": "E Minor",
        "caption": "intense aggressive rock instrumental, distorted guitar, driving drums, fast energy, intro verse chorus outro",
    },
    "NEUTRAL": {
        "valence": 0.0,
        "arousal": 0.0,
        "dominance": 0.0,
        "bpm": 96,
        "keyscale": "C Major",
        "caption": "calm neutral ambient instrumental, soft pads, gentle rhythm, unobtrusive background, intro verse outro",
    },
    "FEARFUL": {
        "valence": -0.6,
        "arousal": 0.5,
        "dominance": -0.4,
        "bpm": 100,
        "keyscale": "C Minor",
        "caption": "tense suspenseful instrumental, low drones, uneasy strings, ticking percussion, intro build climax resolve",
    },
    "DISGUSTED": {
        "valence": -0.4,
        "arousal": 0.3,
        "dominance": -0.2,
        "bpm": 88,
        "keyscale": "F# Minor",
        "caption": "dark dissonant instrumental, gritty textures, off-kilter rhythm, uneasy mood, intro verse outro",
    },
    "SURPRISED": {
        "valence": 0.3,
        "arousal": 0.8,
        "dominance": 0.2,
        "bpm": 128,
        "keyscale": "D Major",
        "caption": "bright playful instrumental, lively arpeggios, sudden accents, energetic sting, intro hit chorus outro",
    },
}


def map_emotion(label: str, caption_override: str | None = None) -> MusicParams:
    """Phase 0 path: discrete label (as returned by SenseVoice) -> params."""
    key = (label or "").upper()
    if key not in EMOTION_TO_MUSIC:
        key = "NEUTRAL"
    p = EMOTION_TO_MUSIC[key]
    caption = caption_override.strip() if caption_override and caption_override.strip() else p["caption"]
    return MusicParams(
        label=key,
        valence=float(p["valence"]),
        arousal=float(p["arousal"]),
        dominance=float(p["dominance"]),
        bpm=int(p["bpm"]),
        keyscale=str(p["keyscale"]),
        caption=caption,
        source="label",
    )


def all_labels() -> tuple[str, ...]:
    return EMOTIONS


# ---------------------------------------------------------------------------
# Phase 1.2: continuous VAD -> music parameters (signed -1..1)
# ---------------------------------------------------------------------------

BPM_MIN, BPM_MAX = 60, 160
BPM_BASE, BPM_PER_AROUSAL = 95.0, 84.0

# Signed thresholds (raw audeering 0..1 in brackets for arousal/dominance).
# valence now comes from the linear probe on the hidden state (m2m/valence.py):
# LOSO AUC 0.951 vs 0.698 for the head valence, range ~ -1..1, 0 = pos/neg boundary.
VALENCE_MAJOR_MIN = 0.0            # probe valence >= 0 -> major / bright
AROUSAL_CALM_MAX = -0.10           # raw 0.45
AROUSAL_MID_MAX = 0.20             # raw 0.60
DOMINANCE_SPARSE_MAX = 0.10        # raw 0.55
DOMINANCE_FULL_MIN = 0.30          # raw 0.65

# Display-only class centroids in signed (valence, arousal, dominance) space.
# valence = tanh(probe LOSO mean per emotion); arousal/dominance from the
# audeering head (experiments/audeering_ravdess_results). CALM merged into
# NEUTRAL to match the UI's 7 labels.
DIM_CENTROIDS: dict[str, tuple[float, float, float]] = {
    "NEUTRAL": (0.427, -0.215, -0.016),
    "HAPPY": (0.567, 0.286, 0.334),
    "SAD": (-0.405, -0.064, 0.060),
    "ANGRY": (-0.569, 0.516, 0.544),
    "FEARFUL": (-0.516, 0.352, 0.352),
    "DISGUSTED": (-0.594, 0.156, 0.250),
    "SURPRISED": (0.649, 0.358, 0.396),
}


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def nearest_label(valence: float, arousal: float, dominance: float) -> str:
    """Closest RAVDESS-emotion centroid — display only (rough).

    Distances are scaled per dimension so the saturating valence probe does not
    dominate the display label.
    """
    scales = (0.5, 0.3, 0.3)  # valence, arousal, dominance
    return min(
        DIM_CENTROIDS,
        key=lambda k: sum(
            ((x - y) / s) ** 2
            for x, y, s in zip((valence, arousal, dominance), DIM_CENTROIDS[k], scales)
        ),
    )


def map_dimensions(valence: float, arousal: float, dominance: float) -> MusicParams:
    """Phase 1.2: continuous signed VAD (-1..1) -> music parameters."""
    v = _clamp(float(valence), -1.0, 1.0)
    a = _clamp(float(arousal), -1.0, 1.0)
    d = _clamp(float(dominance), -1.0, 1.0)

    bpm = int(round(_clamp(BPM_BASE + BPM_PER_AROUSAL * a, BPM_MIN, BPM_MAX)))

    major = v >= VALENCE_MAJOR_MIN
    keyscale = "C Major" if major else "A Minor"
    mood = "bright" if major else "somber"

    if a < AROUSAL_CALM_MAX:
        groove = f"slow calm {mood} ambient instrumental, soft pads, gentle pulse"
        structure = (
            "seamless flow, smooth gradual transitions between sections, "
            "continuous evolving texture, no abrupt breaks, steady atmosphere "
            "throughout, long gentle fade out"
        )
    elif a < AROUSAL_MID_MAX:
        groove = f"mid-tempo {mood} groove instrumental, warm keys, steady rhythm"
        structure = (
            "continuous flowing arrangement, seamless transitions between sections, "
            "gradual build with evolving layers, no abrupt breaks, cohesive groove "
            "throughout, smooth outro fade"
        )
    else:
        groove = f"energetic driving {mood} instrumental, punchy drums"
        structure = (
            "continuous driving arrangement, seamless transitions between sections, "
            "evolving layers, no abrupt cuts, cohesive energy throughout, smooth ending"
        )

    if d < DOMINANCE_SPARSE_MAX:
        instr = "sparse gentle instruments"
    elif d < DOMINANCE_FULL_MIN:
        instr = "warm full arrangement"
    else:
        instr = "big confident full-band arrangement"

    return MusicParams(
        label=nearest_label(v, a, d),
        valence=v,
        arousal=a,
        dominance=d,
        bpm=bpm,
        keyscale=keyscale,
        caption=f"{groove}, {instr}, {structure}",
        source="dimensions",
    )
