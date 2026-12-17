"""Phase 0 mapping: 7 discrete emotions -> music-generation parameters.

Each emotion profile carries a rough valence/arousal reading (for later
continuous control) plus concrete ACE-Step parameters: bpm, musical key and a
caption prompt that is fed to the generator. Tune these freely — they are the
part meant to be edited.
"""

from __future__ import annotations

from dataclasses import dataclass

from .emotion import EMOTIONS


@dataclass(frozen=True)
class MusicParams:
    label: str
    valence: float
    arousal: float
    bpm: int
    keyscale: str
    caption: str


EMOTION_TO_MUSIC: dict[str, dict] = {
    "HAPPY": {
        "valence": 0.8,
        "arousal": 0.7,
        "bpm": 120,
        "keyscale": "C Major",
        "caption": "upbeat joyful pop instrumental, bright piano, warm synths, bouncy rhythm, intro verse chorus outro",
    },
    "SAD": {
        "valence": -0.7,
        "arousal": -0.4,
        "bpm": 72,
        "keyscale": "A Minor",
        "caption": "melancholic slow piano instrumental, soft strings, gentle rain ambience, sparse arrangement, intro chorus outro",
    },
    "ANGRY": {
        "valence": -0.6,
        "arousal": 0.9,
        "bpm": 132,
        "keyscale": "E Minor",
        "caption": "intense aggressive rock instrumental, distorted guitar, driving drums, fast energy, intro verse chorus outro",
    },
    "NEUTRAL": {
        "valence": 0.0,
        "arousal": 0.0,
        "bpm": 96,
        "keyscale": "C Major",
        "caption": "calm neutral ambient instrumental, soft pads, gentle rhythm, unobtrusive background, intro verse outro",
    },
    "FEARFUL": {
        "valence": -0.6,
        "arousal": 0.5,
        "bpm": 100,
        "keyscale": "C Minor",
        "caption": "tense suspenseful instrumental, low drones, uneasy strings, ticking percussion, intro build climax resolve",
    },
    "DISGUSTED": {
        "valence": -0.4,
        "arousal": 0.3,
        "bpm": 88,
        "keyscale": "F# Minor",
        "caption": "dark dissonant instrumental, gritty textures, off-kilter rhythm, uneasy mood, intro verse outro",
    },
    "SURPRISED": {
        "valence": 0.3,
        "arousal": 0.8,
        "bpm": 128,
        "keyscale": "D Major",
        "caption": "bright playful instrumental, lively arpeggios, sudden accents, energetic sting, intro hit chorus outro",
    },
}


def map_emotion(label: str, caption_override: str | None = None) -> MusicParams:
    """Map an emotion label (as returned by SenseVoice) to generation params."""
    key = (label or "").upper()
    if key not in EMOTION_TO_MUSIC:
        key = "NEUTRAL"
    profile = EMOTION_TO_MUSIC[key]
    caption = caption_override.strip() if caption_override and caption_override.strip() else profile["caption"]
    return MusicParams(
        label=key,
        valence=float(profile["valence"]),
        arousal=float(profile["arousal"]),
        bpm=int(profile["bpm"]),
        keyscale=str(profile["keyscale"]),
        caption=caption,
    )


def all_labels() -> tuple[str, ...]:
    return EMOTIONS
