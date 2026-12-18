#!/usr/bin/env python3
"""Phase 1.1 SER bake-off — audeering dimensional wav2vec2 on RAVDESS.

Model: audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim
  outputs [arousal, dominance, valence] in ~0..1 (regression).
  weights: CC BY-NC-SA 4.0 (research/personal only).

Run with a Python that has torch + transformers (+ scipy), e.g. the
ACE-Step 1.5 venv:

    ../ACE-Step-1.5/.venv/bin/python experiments/phase1_ser_audeering.py \
        --data samples/_dl/ravdess

Data: full RAVDESS speech subset (1440 clips, 24 actors) fetched by
scripts/fetch_samples.sh-style download; speaker-independent evaluation
(leave-one-actor-out nearest centroid).
"""

from __future__ import annotations

import argparse
import json
import math
import wave
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    Wav2Vec2Model,
    Wav2Vec2PreTrainedModel,
)

ROOT = Path(__file__).resolve().parent.parent

EMO8 = {
    "01": "NEUTRAL",
    "02": "CALM",
    "03": "HAPPY",
    "04": "SAD",
    "05": "ANGRY",
    "06": "FEARFUL",
    "07": "DISGUSTED",
    "08": "SURPRISED",
}
# 7-class mapping matching the Mood2Music / SenseVoice baseline
MAP7 = {**EMO8, "02": "NEUTRAL"}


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


def load_wav16k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        sr, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(frames)
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != 16000:
        g = math.gcd(sr, 16000)
        try:
            from scipy.signal import resample_poly
            x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        except Exception:
            n = int(round(len(x) * 16000 / sr))
            x = np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)
    return x


def label_of(path: Path) -> tuple[str, str]:
    parts = path.stem.split("-")
    return EMO8.get(parts[2], "?"), parts[6]  # emotion code -> label, actor id


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "samples/_dl/ravdess"))
    ap.add_argument("--model", default=str(ROOT / "models/audeering-w2v2-dim"))
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--samples-dir", default=str(ROOT / "samples"))
    args = ap.parse_args()

    fe = Wav2Vec2FeatureExtractor.from_pretrained(args.model)
    model = EmotionModel.from_pretrained(args.model).eval()
    torch.set_num_threads(4)

    def predict(x: np.ndarray) -> np.ndarray:
        inp = fe(x, sampling_rate=16000, return_tensors="pt")["input_values"]
        with torch.no_grad():
            out = model(inp)[1][0].numpy()
        return out  # [arousal, dominance, valence]

    files = sorted(Path(args.data).glob("Actor_*/*.wav"))
    if args.limit:
        files = files[: args.limit]
    print(f"files: {len(files)}")

    rows = []  # (emo8, actor, A, D, V, path)
    for i, f in enumerate(files, 1):
        emo, actor = label_of(f)
        a, d, v = predict(load_wav16k(f))
        rows.append((emo, actor, float(a), float(d), float(v), str(f)))
        if i % 120 == 0:
            print(f"  {i}/{len(files)}", flush=True)

    arr = np.array([[r[2], r[3], r[4]] for r in rows])
    emo8 = np.array([r[0] for r in rows])
    actor = np.array([r[1] for r in rows])
    emo7 = np.array(["NEUTRAL" if c == "CALM" else c for c in emo8])

    print("\n=== Per-emotion means (A, D, V) — mean ± sd ===")
    print(f"{'emotion':<10} {'n':>4}  {'arousal':>15}  {'dominance':>15}  {'valence':>15}")
    for lab in ["NEUTRAL", "CALM", "HAPPY", "SAD", "ANGRY", "FEARFUL", "DISGUSTED", "SURPRISED"]:
        m = emo8 == lab
        if not m.any():
            continue
        mu, sd = arr[m].mean(0), arr[m].std(0)
        print(f"{lab:<10} {m.sum():>4}  {mu[0]:.3f} ± {sd[0]:.3f}  {mu[1]:.3f} ± {sd[1]:.3f}  {mu[2]:.3f} ± {sd[2]:.3f}")

    # speaker-independent nearest-centroid (LOOCV by actor)
    def loao(labels):
        feats = (arr - arr.mean(0)) / arr.std(0)
        pred = np.empty_like(labels)
        for a in np.unique(actor):
            tr, te = actor != a, actor == a
            cents = {c: feats[tr & (labels == c)].mean(0) for c in np.unique(labels[tr])}
            names = list(cents)
            cmat = np.stack([cents[c] for c in names])
            d2 = ((feats[te][:, None, :] - cmat[None]) ** 2).sum(-1)
            pred[te] = np.array(names)[d2.argmin(1)]
        acc = (pred == labels).mean()
        recalls = [(pred[labels == c] == c).mean() for c in np.unique(labels)]
        return acc, float(np.mean(recalls)), pred

    for name, labels in [("8-class (RAVDESS native)", emo8), ("7-class (calm→NEUTRAL, matches baseline)", emo7)]:
        acc, uar, _ = loao(labels)
        print(f"\nSpeaker-independent nearest-centroid on [A,D,V] — {name}")
        print(f"  accuracy={acc*100:.1f}%  UAR={uar*100:.1f}%")
        print(f"  (for reference: SenseVoiceSmall zero-shot on RAVDESS 7-class = 20.3% mapped-label acc, 1337/1440 EMO_UNKNOWN)")

    print("\n=== Demo clips ===")
    for name in ["00_tts_happy.wav", "03_happy.wav", "05_angry.wav", "04_sad.wav"]:
        p = Path(args.samples_dir) / name
        if p.exists():
            a, d, v = predict(load_wav16k(p))
            print(f"  {name:<18} A={a:.3f} D={d:.3f} V={v:.3f}")

    out = ROOT / "experiments" / "audeering_ravdess_results.json"
    out.write_text(json.dumps({
        "model": "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
        "n": len(rows),
        "columns": ["arousal", "dominance", "valence"],
        "per_clip": [{"emo": r[0], "actor": r[1], "A": r[2], "D": r[3], "V": r[4]} for r in rows],
    }), encoding="utf-8")
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    main()
