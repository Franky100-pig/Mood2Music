# Static showcase site

A zero-backend, privacy-first version of the Mood2Music story, meant for
sharing: open `index.html` directly or host the folder on any static host
(GitHub Pages, Netlify, etc.). No build step.

**What it does:** explains the voice-emotion → music pipeline and plays four
20-second excerpts of real generated tracks. Bilingual EN / 中文 toggle.

**What it does NOT do:** no recording, no upload, no `/api` calls, no analytics,
no cookies, no localStorage. There is no server component at all — the audio
files are served as plain static assets. It cannot collect user data even if
it wanted to.

The interactive app (record → analyze → generate) is the local FastAPI app in
`m2m/web.py`; this page is the shareable, no-privacy-risk front door.

To regenerate the excerpts (needs `soundfile`, e.g. ACE-Step's venv):

```bash
../ACE-Step-1.5/.venv/bin/python - <<'PY'
import soundfile as sf
from pathlib import Path
src, dst = Path('out/ace'), Path('site/audio')
picks = [('b0ac0bd1','happy',0),('780bc3a1','sad',5),('017b669e','calm',0),('46bc04b0','bright',0)]
for pre, label, start in picks:
    f = next(src.glob(pre+'*.flac')); sr = sf.info(str(f)).samplerate
    x, _ = sf.read(str(f), start=int(start*sr), frames=int(20*sr), dtype='float32')
    sf.write(str(dst/f'{label}.flac'), x, sr, subtype='PCM_16')
PY
```
