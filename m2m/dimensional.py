"""Continuous valence / arousal / dominance (Phase 1.2).

Model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim
  - 12-layer wav2vec2-large fine-tuned on MSP-Podcast.
  - Outputs raw [arousal, dominance, valence] in ~0..1.
  - Weights: CC BY-NC-SA 4.0 (research / personal use; commercial needs license).

torch + transformers are imported lazily so the rest of the app (recognition,
mapping, generation) keeps working when this optional path is absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .audio import load_wav16k

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR_NAME = "audeering-w2v2-dim"


@dataclass(frozen=True)
class Dimensions:
    """Raw model outputs (audeering order), each in ~0..1.

    valence_probe: signed valence (-1..1) from the linear probe on the hidden
    state (see m2m/valence.py). Used by signed() instead of the weak head
    valence when present.
    """

    arousal: float
    dominance: float
    valence: float
    valence_probe: float | None = None

    def signed(self) -> tuple[float, float, float]:
        """(valence, arousal, dominance), each in -1..1, for the mapping layer."""
        v = self.valence_probe if self.valence_probe is not None else (2.0 * self.valence - 1.0)
        return (v, 2.0 * self.arousal - 1.0, 2.0 * self.dominance - 1.0)


def model_dir() -> Path:
    return ROOT / "models" / MODEL_DIR_NAME


def is_available() -> bool:
    d = model_dir()
    return all((d / f).exists() for f in ("config.json", "model.safetensors", "preprocessor_config.json"))


@lru_cache(maxsize=1)
def _load():
    """Load feature extractor + model once (imports torch/transformers lazily)."""
    import torch  # noqa: F401
    import torch.nn as nn
    from transformers import Wav2Vec2FeatureExtractor
    from transformers.models.wav2vec2.modeling_wav2vec2 import (
        Wav2Vec2Model,
        Wav2Vec2PreTrainedModel,
    )

    class RegressionHead(nn.Module):
        def __init__(self, config):
            super().__init__()
            self.dense = nn.Linear(config.hidden_size, config.hidden_size)
            self.dropout = nn.Dropout(config.final_dropout)
            self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        def forward(self, features):
            x = self.dropout(features)
            x = self.dense(x)
            x = torch.tanh(x)
            x = self.dropout(x)
            return self.out_proj(x)

    class EmotionModel(Wav2Vec2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.config = config
            self.wav2vec2 = Wav2Vec2Model(config)
            self.classifier = RegressionHead(config)
            self.post_init()

        def forward(self, input_values):
            hidden = self.wav2vec2(input_values)[0].mean(dim=1)
            return hidden, self.classifier(hidden)

    d = model_dir()
    fe = Wav2Vec2FeatureExtractor.from_pretrained(str(d))
    model = EmotionModel.from_pretrained(str(d)).eval()
    return fe, model


def _predict_from_16k(x: np.ndarray) -> Dimensions:
    import torch

    from .valence import score_valence

    fe, model = _load()
    inputs = fe(x, sampling_rate=16000, return_tensors="pt")["input_values"]
    with torch.no_grad():
        hidden, logits = model(inputs)
    a, d, v = logits[0].tolist()  # audeering order: arousal, dominance, valence
    try:
        vp = score_valence(hidden[0].numpy())
    except Exception:  # noqa: BLE001 — probe missing -> fall back to head valence
        vp = None
    return Dimensions(arousal=float(a), dominance=float(d), valence=float(v), valence_probe=vp)


def predict_dimensions(wav_path: str | Path) -> Dimensions:
    """Run the dimensional model on a 16-bit PCM wav path."""
    return _predict_from_16k(load_wav16k(wav_path))
