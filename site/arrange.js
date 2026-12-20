// Browser-side emotion-driven arrangement.
// Takes 6-class emotion probabilities + a small audio library, produces one
// playable/downloadable WAV. No synthesis from scratch: it re-uses real
// ACE-Step-generated recordings and adapts them to the detected emotion.
// Everything runs in memory; nothing is uploaded or persisted.

// Model emits 6 discrete classes. Map each to a VAD anchor (signed -1..1),
// consistent with Mood2Music's continuous mapping (m2m/mapping.py).
const EMOTION_VAD = {
  HAPPY:   { v: 0.80, a: 0.70, d: 0.50 },
  SAD:     { v: -0.70, a: -0.40, d: -0.30 },
  ANGRY:   { v: -0.60, a: 0.90, d: 0.60 },
  FEAR:    { v: -0.60, a: 0.50, d: -0.40 },
  DISGUST: { v: -0.50, a: 0.30, d: -0.20 },
  NEUTRAL: { v: 0.00, a: 0.00, d: 0.00 },
};

const clamp = (x, lo, hi) => Math.max(lo, Math.min(hi, x));

// Emotion probabilities -> continuous VAD.
// A plain weighted average dilutes the leading emotion when scores are spread
// (e.g. Happy 0.43 + Fear 0.22 + Angry 0.16 drags VAD toward neutral). We keep
// the dominant emotion as the primary signal and only blend a little of the
// runner-ups, so "happy voice" reliably lands in the happy region of the room.
export function labelsToVAD(labels) {
  const sorted = [...labels]
    .map((x) => ({ label: x.label, score: Math.max(0, Number(x.score) || 0) }))
    .sort((a, b) => b.score - a.score);
  if (!sorted.length) return { v: 0, a: 0, d: 0, dominant: 'NEUTRAL' };
  const leading = sorted[0];
  const lead = EMOTION_VAD[leading.label] || EMOTION_VAD.NEUTRAL;

  // Blend weight for the rest: small when the lead is clear, larger when ambiguous.
  const gap = leading.score - (sorted[1]?.score || 0);
  const otherWeight = clamp(0.35 - gap * 0.6, 0.05, 0.30);

  let ov = 0, oa = 0, od = 0, restSum = 0;
  for (const x of sorted.slice(1)) {
    const anchor = EMOTION_VAD[x.label] || EMOTION_VAD.NEUTRAL;
    ov += anchor.v * x.score; oa += anchor.a * x.score; od += anchor.d * x.score;
    restSum += x.score;
  }
  let v, a, d;
  if (restSum > 0) {
    v = lead.v * (1 - otherWeight) + (ov / restSum) * otherWeight;
    a = lead.a * (1 - otherWeight) + (oa / restSum) * otherWeight;
    d = lead.d * (1 - otherWeight) + (od / restSum) * otherWeight;
  } else {
    v = lead.v; a = lead.a; d = lead.d;
  }
  return { v, a, d, dominant: leading.label };
}

// Same constants as m2m/mapping.py: bpm = clamp(95 + 84*arousal, 60, 160)
export function vadToParams(vad) {
  const bpm = clamp(Math.round(95 + 84 * vad.a), 60, 160);
  const major = vad.v >= 0;
  return {
    bpm,
    keyscale: major ? 'C Major' : 'A Minor',
    major,
  };
}

// Pick a library track. Prefer the dominant emotion's own recording so a
// happy voice maps to a happy track; fall back to nearest-VAD if that class
// has no entry. This keeps the audible mood consistent with the detected one.
const CLASS_TO_KEY = {
  HAPPY: 'happy', SAD: 'sad', ANGRY: 'angry', FEAR: 'fear', DISGUST: 'disgust', NEUTRAL: 'neutral',
};
export function pickTrack(vad, library) {
  if (vad.dominant) {
    const key = CLASS_TO_KEY[vad.dominant];
    const exact = library.find((t) => t.key === key);
    if (exact) return exact;
  }
  let best = null, bestD = Infinity;
  for (const track of library) {
    const dv = vad.v - track.v;
    const da = vad.a - track.a;
    const dd = vad.d - track.d;
    const dist = dv * dv + da * da + dd * dd * 0.35;
    if (dist < bestD) { bestD = dist; best = track; }
  }
  return best;
}

// Render an arrangement with the Web Audio API into an AudioBuffer.
// - playbackRate shifts tempo AND pitch together toward the target BPM
//   (like a tape speed change): faster = higher/brighter, slower = lower/darker.
//   This is a real acoustic effect, not a cosmetic label.
// - two excerpts crossfade so the result is not a verbatim copy
export async function renderArrangement(ctx, buffer, vad, params, seconds = 30) {
  const rate = clamp(params.bpm / (buffer.bpm || 96), 0.80, 1.25);
  const cross = 3.0;
  const total = Math.max(8, Math.min(seconds, Math.floor(buffer.duration / rate)));
  const frames = Math.floor(total * ctx.sampleRate);
  const out = ctx.createBuffer(2, frames, ctx.sampleRate);

  const sr = buffer.sampleRate;
  const need = Math.floor((total + cross) * rate * sr);
  const avail = buffer.length;
  const startA = Math.floor(Math.max(0, Math.min(avail - need, avail * 0.04)));
  // second excerpt starts later, so the two halves are different material
  const startB = Math.floor(Math.max(0, Math.min(avail - need, avail * 0.42)));

  const read = (ch, startFrame, n) => {
    const data = out.getChannelData(ch);
    const src = buffer.getChannelData(Math.min(ch, buffer.numberOfChannels - 1));
    for (let i = 0; i < n; i++) {
      const idx = startFrame + Math.floor(i * rate);
      data[i] = idx < src.length ? src[idx] : 0;
    }
    return data;
  };

  for (let ch = 0; ch < 2; ch++) {
    const data = read(ch, startA, frames);
    const alt = read(ch, startB, frames);
    const fadeStart = Math.max(0, frames - Math.floor(cross * ctx.sampleRate));
    for (let i = fadeStart; i < frames; i++) {
      const w = (i - fadeStart) / (frames - fadeStart);
      data[i] = data[i] * (1 - w) + alt[i] * w;
    }
    // gentle edges to avoid clicks
    const edge = Math.floor(0.4 * ctx.sampleRate);
    for (let i = 0; i < edge; i++) {
      data[i] *= i / edge;
      data[frames - 1 - i] *= i / edge;
    }
  }
  // Pitch and tempo both move with `rate`, kept in a musical 0.80–1.25 range.
  const semitones = Math.round(12 * Math.log2(rate));
  const actualBpm = Math.round((buffer.bpm || 96) * rate);
  return { buffer: out, meta: { rate, semitones, actualBpm, startA, startB, total } };
}

// Encode an AudioBuffer to 16-bit PCM WAV (Blob), no external libs.
export function encodeWAV(audioBuffer) {
  const ch = audioBuffer.numberOfChannels;
  const frames = audioBuffer.length;
  const sr = audioBuffer.sampleRate;
  const bytes = 44 + frames * ch * 2;
  const ab = new ArrayBuffer(bytes);
  const view = new DataView(ab);
  const str = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); view.setUint32(4, bytes - 8, true); str(8, 'WAVE');
  str(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
  view.setUint16(22, ch, true); view.setUint32(24, sr, true);
  view.setUint32(28, sr * ch * 2, true); view.setUint16(32, ch * 2, true);
  view.setUint16(34, 16, true); str(36, 'data'); view.setUint32(40, frames * ch * 2, true);
  const channels = [];
  for (let c = 0; c < ch; c++) channels.push(audioBuffer.getChannelData(c));
  let off = 44;
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < ch; c++) {
      const s = clamp(channels[c][i], -1, 1);
      view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
      off += 2;
    }
  }
  return new Blob([ab], { type: 'audio/wav' });
}
