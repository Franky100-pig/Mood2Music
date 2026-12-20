# Phase 1.1 — SER model bake-off

**Next step:** `phase1_chinese_validation_plan.md` — validate the shipped
valence probe on Mandarin audio before trusting it in the app or portfolio.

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

## Valence probe — closing the valence gap (2026-12-20)

The audeering **head**'s valence is the weak axis (RAVDESS per-class means
0.23–0.36). Two candidates were tested on the same RAVDESS speaker-independent
protocol (pos = happy/calm/surprised vs neg = angry/sad/fearful/disgusted):

| signal | AUC (pos vs neg) | sign acc |
|---|---:|---:|
| audeering head valence (raw V) | 0.698 | — (all values < 0.5) |
| `superb/wav2vec2-base-superb-er` zero-shot (IEMOCAP 4-class → P(hap)−P(ang)−P(sad)) | 0.600 | 56.1% |
| **audeering hidden-state ridge probe** (1024-d mean-pool, λ=100, trained +1/0/−1 on RAVDESS, leave-one-actor-out) | **0.951** | **87.5%** |

`superb-er` was rejected (worse than the head; HAPPY mean −0.39 < SAD +0.01).
The hidden-state probe works: RAVDESS LOSO per-emotion mean probe score:
HAPPY +0.64 · CALM +0.69 · SURPRISED +0.77 · NEUTRAL +0.26 · SAD −0.43 ·
FEARFUL −0.57 · ANGRY −0.65 · DISGUSTED −0.68.

Shipped: `m2m/valence.py` + `m2m/valence_probe.npz` (13 KB) — `predict_dimensions`
now returns `valence_probe = tanh(score)` and `Dimensions.signed()` uses it for
valence (arousal / dominance still from the head). `VALENCE_MAJOR_MIN = 0.0`
(probe sign), display centroids re-estimated; `nearest_label` distance scaled
by (0.5, 0.3, 0.3) so the saturating valence does not dominate the display label.

Smoke after switching (`samples/`): `04_sad.wav` → SAD · 80 BPM · **A Minor**
· "slow calm somber ambient…" (was NEUTRAL · C Major · bright);
`05_angry.wav` → ANGRY · 141 BPM · A Minor;
`00_tts_happy.wav` → HAPPY · 112 BPM · C Major; `03_happy.wav` → HAPPY · 98 BPM · C Major.

Caveat: the probe is **in-domain** (trained on RAVDESS labels, validated on
unseen speakers only). It has not been validated on Chinese spontaneous speech;
a Chinese eval set is the next check. 16 unit tests pass.

## Continuity wording in captions (2026-12-20)

"system prompt" in this project = the ACE-Step **caption** (no LLM system prompt).
To make a track flow more continuously, the section-by-section wording
("intro, verse, chorus, breakdown, outro") in the three arousal buckets was
replaced with continuity language ("seamless flow, smooth gradual transitions
between sections, continuous evolving texture, no abrupt breaks, steady
atmosphere throughout, long gentle fade out" — calm; "continuous flowing
arrangement, gradual build with evolving layers, cohesive groove throughout,
smooth outro fade" — mid; "continuous driving arrangement, no abrupt cuts,
cohesive energy throughout, smooth ending" — high).

Same input / same seed → new 60 s render, measured with 1 s windows:

| track (60 s) | 1s-RMS mean step | max step | jumps >2 dB | centroid mean | centroid step |
|---|---:|---:|---:|---:|---:|
| sad, old structured | 3.61 dB | 30.0 | 40 | 861 Hz | 243 Hz |
| **sad, continuity** | **2.82 dB** | 24.7 | **28** | 562 Hz | **94 Hz** |
| happy, old structured | 2.27 dB | 23.6 | 22 | 2361 Hz | 1340 Hz |
| **happy, continuity** | **1.85 dB** | 21.7 | **16** | 2121 Hz | **799 Hz** |

Both buckets: fewer loudness/spectral jumps, smoother centroid motion. Caveat:
one seed per condition, two tracks — a proxy metric (loudness/spectral
smoothness), not a listening test; continuity wording also biases darker/warmer
(centroid down 15–35%). Old happy seed 21.7 vs 23.6 max etc. Saved as
`780bc3a1…flac` (sad) and `b0ac0bd1…flac` (happy) in `out/ace/`.
