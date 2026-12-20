# Phase 1 — Chinese validation of the valence probe (plan)

## Why this is the next honest step

The shipped probe (`m2m/valence.py`, `valence_probe.npz`) was fit and evaluated
**in-domain on RAVDESS**: English, acted, 24 actors, leave-one-actor-out AUC
0.951 / sign acc 87.5%. That number says the linear readout works for that
corpus. It says nothing about Mandarin spontaneous speech — the actual app
input. Before the valence signal can be trusted in the product (or claimed in
a portfolio), it must be tested on Chinese audio it was never fit on.

This is a **validation** step, not a retraining step. We do not touch the
shipped weights. We measure how far the RAVDESS-trained probe transfers.

## What exactly to measure

For each Chinese clip, run the existing dimensional model + frozen probe:

```
predict_dimensions(wav) -> Dimensions.signed()[0]   # probe valence, signed
```

Map each dataset's discrete label to a valence sign using the same polarity
the probe was trained with:

- positive: happy / calm / surprise (CSEMOTIONS: Happy, Surprise, Playfulness)
- negative: angry / sad / fearful / disgusted (CSEMOTIONS: Angry, Sad, Fearful)
- neutral: neutral (excluded from the pos/neg AUC)

Report, on the Chinese set:

1. **AUC(pos vs neg)** of probe valence — compare to 0.951 (RAVDESS LOSO).
2. **sign accuracy** on pos/neg — compare to 87.5%.
3. **per-emotion mean probe valence** — happy should be > 0, sad/angry < 0.
4. **head valence AUC** as a control — the raw audeering head (AUC 0.70 on
   RAVDESS), to confirm the probe still beats the head on Chinese too.
5. **grouped by speaker** if speaker ids are available (spot whether the probe
   collapses for unseen voices).

Interpretation bands (decided before running, to avoid moving goalposts):

- AUC ≥ 0.80 and sign acc ≥ 70%: probe transfers; the current mapping is
  defensible for Mandarin. Write the number into README + portfolio.
- AUC 0.65–0.80: partial transfer; keep the probe but flag valence as
  low-confidence in the UI and lean more on arousal (which is robust cross-
  lingually). Consider a small Chinese recalibration fit.
- AUC < 0.65: no transfer; valence from this model cannot be claimed for
  Chinese. Fall back to arousal-driven mapping and document the limitation.
  An emotion2vec-based probe (roadmap 1.1) would be the next candidate.

## Candidate datasets (all reachable from this machine, 2026-12-20)

| Dataset | Clips | Speakers | Style | Labels | Licence | Access | Notes |
|---|---|---|---|---|---|---|---|
| **CSEMOTIONS** (`ATH-MaaS/CSEMOTIONS`) | 4160 | 6–10 | studio acted, 48 kHz | 7 emotions incl. Happy/Angry/Sad/Fearful/Surprise/Neutral | Apache-2.0 | hf-mirror, 8 parquet shards (~380 MB each) | Best primary set: clean labels, generous licence, hf-mirror reachable. 7 classes map directly to the probe's pos/neg scheme. |
| **CASIA** | 7200 | 8 | acted, 16 kHz | 6 emotions (no disgust) | Apache-2.0 | aistudio / gitcode reachable | Falls back to a second, independent Chinese corpus. Only 8 speakers → LOSO by speaker is noisy but doable. |
| **CHEAVD 2.0** | 7030 | 527 | spontaneous TV/movie | 8 emotions incl. worried/anxious | not stated | ChineseLDC, email contact | Closest to real conversation, but licence unclear and contact-based access — not first choice. |
| **EMOVIE** | 9724 | n/a | movie speech | 5-point valence scale | not stated | Google Drive (502 here) | Has continuous-ish valence, but not reachable from this machine. |
| **CDESD** | 765 | 3 | 1 s disyllables | V/A/D 1–9 ratings ICC-tested | research | paper | Has real continuous VAD, but 1-second words / 3 speakers ≠ app input. Useful as a secondary sanity check only. |

Primary: **CSEMOTIONS**. Secondary: **CASIA**. Both are acted Mandarin, so
the result will still not prove spontaneous-speech transfer — that limitation
must be stated plainly regardless of the number.

## Execution plan

1. Download one or two CSEMOTIONS parquet shards via hf-mirror
   (`https://hf-mirror.com/datasets/ATH-MaaS/CSEMOTIONS/resolve/main/data/train-0000X-of-00008.parquet`).
   ~500 clips per shard is enough for an AUC with reasonable CI.
   Need `pyarrow` (not currently installed in either venv) — install into a
   throwaway venv or add to Mood2Music requirements as a dev-only extra.
2. Extract 16 kHz mono waveforms from the `audio` column, write to
   `/tmp/csemotions/` as wav, keep a manifest CSV with `emotion` and `speaker`.
3. Write `experiments/phase1_chinese_probe.py` modeled on
   `phase1_valence_probe.py`: load the frozen probe with `score_valence`,
   compute the five metrics above, print per-emotion means and grouped-by-
   speaker scores, save a JSON result file.
4. Repeat on a CASIA subset as an independent replication.
5. Record results in `experiments/README.md` and update the caveat in
   `m2m/valence.py` and `README.md` with the measured transfer AUC.
6. Decide the mapping policy from the interpretation bands above; if the
   probe partially transfers, add a `confidence`-style flag to `/api/analyze`
   (roadmap 1.3) rather than silently trusting valence.

## Cost / time

- Download: 1–2 shards ≈ 400–800 MB (hf-mirror was reachable at ~fast speed
  earlier in this project for other models).
- Feature extraction: the audeering model runs on CPU; RAVDESS 1440 clips took
  a few minutes. 500–1000 Chinese clips is comparable.
- No GPU / no ACE-Step needed. Fully offline after download.

## What this does NOT solve

- Acted Mandarin is not spontaneous Mandarin. A good number here means
  "transfers to studio-style Mandarin", not "works on any user".
- The sarcasm / tone–text conflict case still needs real human irony speech;
  neither CSEMOTIONS nor CASIA contains it. CHEAVD 2.0 has "sarcastic" and
  "fake/suppressed" labels and would be the dataset for that follow-up if
  access/licence can be resolved.
- Arousal and dominance come from the audeering head, which was trained on
  MSP-Podcast (English). This plan only validates valence; A/D transfer is a
  separate, simpler follow-up using the same clips.
