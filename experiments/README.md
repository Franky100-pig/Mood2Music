# Phase 1.1 — SER model bake-off

Goal: find a speech-emotion signal that actually works on labelled audio,
before touching the mapping. Baseline (Phase 0):

| Model | Data | Result |
|---|---|---|
| SenseVoiceSmall int8 2024-07-17 | RAVDESS speech, 1440 clips | 20.3% mapped-label acc, 1337/1440 `EMO_UNKNOWN` |

## Candidate A — audeering dimensional wav2vec2 (done 2026-12-18)

Model: `audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim`
(wav2vec2-large, 12 layers, fine-tuned on MSP-Podcast; outputs
`[arousal, dominance, valence]` in ~0–1; weights CC BY-NC-SA 4.0 —
research/personal only).

Script: `experiments/phase1_ser_audeering.py` (needs torch+transformers; ran
with the ACE-Step 1.5 venv). Data: full RAVDESS speech subset, 1440 clips,
24 actors. Per-clip predictions: `experiments/audeering_ravdess_results.json`.

### Per-emotion means (A / D / V), mean ± sd

| emotion | n | arousal | dominance | valence |
|---|---:|---|---|---|
| NEUTRAL | 96 | 0.437 ± 0.080 | 0.530 ± 0.064 | 0.356 ± 0.035 |
| CALM | 192 | **0.348** ± 0.087 | 0.454 ± 0.071 | 0.336 ± 0.040 |
| HAPPY | 192 | 0.643 ± 0.126 | 0.667 ± 0.088 | 0.349 ± 0.095 |
| SAD | 192 | 0.468 ± 0.144 | 0.530 ± 0.098 | 0.335 ± 0.089 |
| ANGRY | 192 | **0.758** ± 0.154 | 0.772 ± 0.112 | **0.227** ± 0.081 |
| FEARFUL | 192 | 0.676 ± 0.162 | 0.676 ± 0.112 | 0.308 ± 0.109 |
| DISGUSTED | 192 | 0.578 ± 0.117 | 0.625 ± 0.087 | 0.273 ± 0.061 |
| SURPRISED | 192 | 0.679 ± 0.108 | 0.698 ± 0.082 | 0.329 ± 0.070 |

### Speaker-independent classification (leave-one-actor-out nearest centroid on [A,D,V])

| protocol | accuracy | UAR |
|---|---:|---:|
| 8-class (RAVDESS native) | 35.7% | 36.3% |
| 7-class (calm→NEUTRAL, matches baseline) | 38.2% | 36.4% |

### Read

- **Arousal works**: clean ordering from calm (0.35) → neutral/sad (0.44–0.47)
  → disgust/happy/fearful/surprised (0.58–0.68) → angry (0.76).
- **Valence is weak**: all means sit in 0.23–0.36, spreads mostly overlap (this
  matches the known "valence gap" of dimensional SER). Angry is the only
  class clearly separated (0.23).
- Classification is ~2× the SenseVoice baseline (38.2% vs 20.3%) and has no
  `EMO_UNKNOWN` failure mode — but it is still far from a good 8-way
  classifier. Using it as a *continuous* signal (not 8-way) is the point.
- Next candidates: emotion2vec frozen features (ACL 2024) + linear probe;
  lexical cue from ASR text for valence; or drive music mainly by arousal and
  keep valence as a weak hint until a better signal exists.

### Caveats

- Weights are CC BY-NC-SA 4.0: fine for this project's research/demo use, not
  for commercial shipping without a license.
- Nearest centroid is a deliberately simple classifier; a logistic probe would
  do somewhat better but adds sklearn.
- RAVDESS is acted English speech; results may not transfer to real Mandarin.

### Reproduce

```bash
# RAVDESS full set (225 MB) — see scripts/fetch_samples.sh for the source
# then:
../ACE-Step-1.5/.venv/bin/python experiments/phase1_ser_audeering.py
```
