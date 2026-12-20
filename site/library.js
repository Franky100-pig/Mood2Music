// The arrangement library: short excerpts of real ACE-Step-generated tracks.
// Each entry carries the VAD anchor and source BPM used for nearest-neighbour
// selection and tempo adaptation. fear/disgust are added once generated.
export const LIBRARY = [
  {
    key: 'happy',
    file: 'audio/library/happy.flac',
    v: 0.80, a: 0.70, d: 0.50,
    bpm: 112,
    label: { en: 'Bright', zh: '明亮' },
  },
  {
    key: 'sad',
    file: 'audio/library/sad.flac',
    v: -0.70, a: -0.40, d: -0.30,
    bpm: 80,
    label: { en: 'Somber', zh: '低沉' },
  },
  {
    key: 'neutral',
    file: 'audio/library/neutral.flac',
    v: 0.00, a: 0.00, d: 0.00,
    bpm: 67,
    label: { en: 'Calm', zh: '平静' },
  },
  {
    key: 'angry',
    file: 'audio/library/angry.flac',
    v: -0.60, a: 0.90, d: 0.60,
    bpm: 132,
    label: { en: 'Intense', zh: '激烈' },
  },
  {
    key: 'fear',
    file: 'audio/library/fear.flac',
    v: -0.60, a: 0.50, d: -0.40,
    bpm: 100,
    label: { en: 'Tense', zh: '紧张' },
  },
  {
    key: 'disgust',
    file: 'audio/library/disgust.flac',
    v: -0.50, a: 0.30, d: -0.20,
    bpm: 88,
    label: { en: 'Uneasy', zh: '不安' },
  },
];
