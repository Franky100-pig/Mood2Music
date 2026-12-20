#!/usr/bin/env python3
"""Valence probe on audeering wav2vec2 hidden states (RAVDESS, speaker-independent).

Question: the audeering head's valence output is weak (AUC 0.70 for pos vs neg).
Does its 1024-d penultimate representation carry more valence information that a
simple linear probe can read?  Evaluate leave-one-actor-out (LOSO) so each
prediction is for a speaker never seen in training.

Usage:
    .venv/bin/python experiments/phase1_valence_probe.py            # cached features if present
    .venv/bin/python experiments/phase1_valence_probe.py --recompute
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from m2m.audio import load_wav16k  # noqa: E402

CACHE = Path("/tmp/ravdess_audeering_feats.npz")
EMO8 = {
    "01": "NEUTRAL", "02": "CALM", "03": "HAPPY", "04": "SAD",
    "05": "ANGRY", "06": "FEARFUL", "07": "DISGUSTED", "08": "SURPRISED",
}
POS = {"HAPPY", "CALM", "SURPRISED"}
NEG = {"ANGRY", "SAD", "FEARFUL", "DISGUSTED"}


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    n1 = int(labels.sum()); n0 = len(labels) - n1
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def extract(data_dir: Path) -> None:
    import torch
    from m2m.dimensional import _load

    fe, model = _load()
    files = sorted(data_dir.glob("Actor_*/*.wav"))
    print("extracting", len(files), "clips ...", flush=True)
    X = np.zeros((len(files), 1024), dtype=np.float32)
    V_head = np.zeros(len(files), dtype=np.float32)
    emo = np.empty(len(files), dtype=object)
    actor = np.empty(len(files), dtype=object)
    t0 = time.time()
    for i, f in enumerate(files):
        x = load_wav16k(f)
        inp = fe(x, sampling_rate=16000, return_tensors="pt")["input_values"]
        with torch.no_grad():
            hidden, logits = model(inp)
        X[i] = hidden[0].numpy()
        V_head[i] = float(logits[0, 2])
        emo[i] = EMO8[f.stem.split("-")[2]]
        actor[i] = f.stem.split("-")[6]
        if (i + 1) % 240 == 0:
            print(f"  {i+1}/{len(files)} ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(CACHE, X=X, V_head=V_head, emo=emo.astype(str), actor=actor.astype(str))
    print("saved", CACHE)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--data", default=str(ROOT / "samples/_dl/ravdess"))
    ap.add_argument("--fit-save", default="", help="fit on all clips and save npz (w, mean, std) to PATH")
    args = ap.parse_args()

    if args.recompute or not CACHE.exists():
        extract(Path(args.data))
    d = np.load(CACHE, allow_pickle=False)
    X, V_head, emo, actor = d["X"], d["V_head"], d["emo"], d["actor"]
    print("X", X.shape)

    # targets: pos=+1, neg=-1, neutral=0 (continuous), and a pos/neg-only mask
    y = np.zeros(len(emo), dtype=np.float32)
    y[np.isin(emo, list(POS))] = 1.0
    y[np.isin(emo, list(NEG))] = -1.0
    mask = np.isin(emo, list(POS | NEG))
    ybin = np.isin(emo, list(POS))

    # reference: audeering head's valence
    print(f"\nhead valence (raw V):  AUC(pos/neg) = {auc(V_head[mask], ybin[mask]):.3f}")

    for lam in (1.0, 10.0, 100.0, 1000.0):
        preds = np.zeros(len(emo), dtype=np.float64)
        for a in np.unique(actor):
            tr, te = actor != a, actor == a
            mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6
            Xtr = (X[tr] - mu) / sd
            Xte = (X[te] - mu) / sd
            w = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(X.shape[1]), Xtr.T @ y[tr])
            preds[te] = Xte @ w
        a_ = auc(preds[mask], ybin[mask])
        acc = float(((preds[mask] > 0) == ybin[mask]).mean())
        print(f"probe ridge lam={lam:<6}: LOSO AUC(pos/neg) = {a_:.3f}  sign acc = {acc*100:.1f}%")

    # per-emotion mean of the lam=100 predictions (for reading)
    mu = X.mean(0); sd = X.std(0) + 1e-6
    # refit with LOSO is the valid number; for the table use the LOSO preds at lam=100
    preds = np.zeros(len(emo))
    for a in np.unique(actor):
        tr, te = actor != a, actor == a
        mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6
        Xtr = (X[tr] - mu) / sd; Xte = (X[te] - mu) / sd
        w = np.linalg.solve(Xtr.T @ Xtr + 100.0 * np.eye(X.shape[1]), Xtr.T @ y[tr])
        preds[te] = Xte @ w
    print("\nLOSO probe score per emotion (lam=100, z-ish units):")
    means = {}
    for lab in ["HAPPY", "CALM", "SURPRISED", "NEUTRAL", "FEARFUL", "DISGUSTED", "SAD", "ANGRY"]:
        m = emo == lab
        means[lab] = float(preds[m].mean())
        print(f"  {lab:<10} {preds[m].mean():+.3f} ± {preds[m].std():.3f}")
    print("\ntanh(mean) for display centroids:", {k: round(float(np.tanh(v)), 3) for k, v in means.items()})

    if args.fit_save:
        mu = X.mean(0)
        sd = X.std(0) + 1e-6
        Xs = (X - mu) / sd
        w = np.linalg.solve(Xs.T @ Xs + 100.0 * np.eye(X.shape[1]), Xs.T @ y)
        np.savez(args.fit_save, w=w.astype(np.float32), mean=mu.astype(np.float32), std=sd.astype(np.float32))
        print("saved probe ->", args.fit_save)


if __name__ == "__main__":
    main()
