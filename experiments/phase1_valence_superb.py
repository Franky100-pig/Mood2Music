#!/usr/bin/env python3
"""Valence signal test: superb/wav2vec2-base-superb-er (IEMOCAP, 4 classes) -> valence.

Zero-shot on RAVDESS (no training on RAVDESS, no RAVDESS labels used).
Valence proxy:  v = P(happy) - P(angry) - P(sad)   (neutral contributes 0)

Checks against audeering raw valence (same clips, from
experiments/audeering_ravdess_results.json):
  - per-emotion mean valence (does HAPPY > NEUTRAL > ANGRY/SAD?)
  - AUC for positive {happy, calm, surprised} vs negative {angry, sad, fearful, disgusted}

Run: .venv/bin/python experiments/phase1_valence_superb.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForSequenceClassification

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from m2m.audio import load_wav16k  # noqa: E402

EMO8 = {
    "01": "NEUTRAL", "02": "CALM", "03": "HAPPY", "04": "SAD",
    "05": "ANGRY", "06": "FEARFUL", "07": "DISGUSTED", "08": "SURPRISED",
}
POS = {"HAPPY", "CALM", "SURPRISED"}
NEG = {"ANGRY", "SAD", "FEARFUL", "DISGUSTED"}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Rank-based AUC (labels bool)."""
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(labels.sum()); n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "samples/_dl/ravdess"))
    ap.add_argument("--model", default=str(ROOT / "models/superb-er"))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    fe = Wav2Vec2FeatureExtractor.from_pretrained(args.model)
    model = Wav2Vec2ForSequenceClassification.from_pretrained(args.model).eval()
    torch.set_num_threads(4)
    id2 = {int(k): v.lower() for k, v in model.config.id2label.items()}
    idx = {name: k for k, name in id2.items()}
    hap, ang, sad = idx["hap"], idx["ang"], idx["sad"]

    files = sorted(Path(args.data).glob("Actor_*/*.wav"))
    if args.limit:
        files = files[: args.limit]
    print(f"clips: {len(files)} | labels: {model.config.id2label}")

    rows = []
    for i, f in enumerate(files, 1):
        emo = EMO8[f.stem.split("-")[2]]
        x = load_wav16k(f)
        inp = fe(x, sampling_rate=16000, return_tensors="pt")["input_values"]
        with torch.no_grad():
            p = torch.softmax(model(inp).logits[0], dim=-1).numpy()
        v = float(p[hap] - p[ang] - p[sad])
        rows.append((emo, v, p))
        if i % 120 == 0:
            print(f"  {i}/{len(files)}", flush=True)

    emos = np.array([r[0] for r in rows])
    vs = np.array([r[1] for r in rows])
    print("\n=== superb-er valence (mean±sd per RAVDESS emotion) ===")
    for lab in ["NEUTRAL", "CALM", "HAPPY", "SAD", "ANGRY", "FEARFUL", "DISGUSTED", "SURPRISED"]:
        m = emos == lab
        if m.any():
            print(f"  {lab:<10} n={m.sum():>4}  v={vs[m].mean():+.3f} ± {vs[m].std():.3f}")

    mask = np.isin(emos, list(POS | NEG))
    y = np.isin(emos[mask], list(POS))
    v_auc = auc(vs[mask], y)
    acc = float(((vs[mask] > 0) == y).mean())
    print(f"\npos {sorted(POS)} vs neg {sorted(NEG)} (n={mask.sum()}):")
    print(f"  superb-er valence AUC = {v_auc:.3f} | sign accuracy = {acc*100:.1f}%")

    # baseline: audeering raw valence from the earlier full run
    res = json.loads((ROOT / "experiments/audeering_ravdess_results.json").read_text())
    a_emo = np.array([r["emo"] for r in res["per_clip"]])
    a_v = np.array([r["V"] for r in res["per_clip"]])
    if args.limit == 0:
        am = np.isin(a_emo, list(POS | NEG)); ay = np.isin(a_emo[am], list(POS))
        print(f"\nbaseline audeering raw valence: AUC = {auc(a_v[am], ay):.3f}")
        print("  per-emotion mean:", {e: round(float(a_v[a_emo == e].mean()), 3) for e in ["HAPPY", "NEUTRAL", "SAD", "ANGRY"]})
    print("\ncorr(superb v, audeering V):", round(float(np.corrcoef(vs[: len(a_v)], a_v[: len(vs)])[0, 1]), 3))


if __name__ == "__main__":
    main()
