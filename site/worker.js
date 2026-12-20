// Speech-emotion recognition, fully in the browser.
// Model weights are fetched from a mirror (configurable) and cached by the browser.
// The uploaded audio never leaves this device and is never stored by this page.

const MODEL = 'onnx-community/wav2vec2-base-Speech_Emotion_Recognition-ONNX';

let classifier = null;
let loadPromise = null;

self.onmessage = async (e) => {
  const msg = e.data || {};
  const { type, id } = msg;

  if (type === 'init') {
    if (!loadPromise) {
      loadPromise = (async () => {
        const tf = await import('https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.6');
        tf.env.allowLocalModels = false;
        tf.env.remoteHost = msg.remoteHost || 'https://hf-mirror.com';
        const pipe = await tf.pipeline('audio-classification', MODEL, {
          dtype: 'q8',
          // q8 resolves to onnx/model_quantized.onnx (~95MB, mirrored)
          progress_callback: (p) => {
            if (p && (p.status === 'progress' || p.status === 'done')) {
              self.postMessage({ type: 'progress', id, file: p.file, progress: p.progress, status: p.status });
            }
          },
        });
        return pipe;
      })();
    }
    try {
      classifier = await loadPromise;
      self.postMessage({ type: 'ready', id });
    } catch (err) {
      self.postMessage({ type: 'error', id, error: String(err && err.message || err) });
    }
    return;
  }

  if (type === 'classify') {
    try {
      if (!classifier) throw new Error('Model not loaded yet');
      // Pass a bare Float32Array (already resampled to 16 kHz by the main
      // thread). transformers.js audio-classification expects raw samples.
      const samples = new Float32Array(msg.audio);
      const out = await classifier(samples, { top_k: 6 });
      // out: [{ label, score }, ...]
      const labels = (out || []).map((o) => ({ label: String(o.label).toUpperCase(), score: Number(o.score) }));
      self.postMessage({ type: 'result', id, labels });
    } catch (err) {
      self.postMessage({ type: 'error', id, error: String(err && err.message || err) });
    }
    return;
  }
};
