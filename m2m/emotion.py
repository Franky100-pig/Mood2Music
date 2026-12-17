"""Speech emotion recognition via SenseVoiceSmall (ONNX, CPU, local).

Uses sherpa-onnx so no PyTorch is required. The model returns an emotion tag
such as `<|HAPPY|>` for each utterance, alongside ASR text and language ID.
"""

from __future__ import annotations

import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx

MODEL_DIR_NAME = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"

EMOTIONS = (
    "HAPPY",
    "SAD",
    "ANGRY",
    "NEUTRAL",
    "FEARFUL",
    "DISGUSTED",
    "SURPRISED",
)


def _strip_tag(value: str | None) -> str:
    """Turn `<|HAPPY|>` into `HAPPY`; return empty string for missing tags."""
    if not value:
        return ""
    return value.replace("<|", "").replace("|>", "").strip().upper()


def normalize_emotion(raw: str) -> str:
    label = _strip_tag(raw)
    return label if label in EMOTIONS else "NEUTRAL"


@dataclass
class EmotionResult:
    label: str
    raw_label: str
    text: str
    lang: str
    event: str
    audio_seconds: float
    latency_ms: float


def _read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr = w.getframerate()
        channels = w.getnchannels()
        width = w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"expected 16-bit PCM wav, got {width * 8}-bit")
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sr


class SenseVoiceRecognizer:
    """Thin wrapper around sherpa-onnx SenseVoice (int8, CPU)."""

    def __init__(
        self,
        model_dir: str | Path | None = None,
        num_threads: int = 2,
        language: str = "auto",
    ) -> None:
        self.model_dir = Path(model_dir) if model_dir else (
            Path(__file__).resolve().parent.parent / "models" / MODEL_DIR_NAME
        )
        model = self.model_dir / "model.int8.onnx"
        tokens = self.model_dir / "tokens.txt"
        if not model.exists() or not tokens.exists():
            raise FileNotFoundError(
                f"SenseVoice model not found in {self.model_dir}. "
                "Run scripts/download_model.sh first."
            )
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model),
            tokens=str(tokens),
            num_threads=num_threads,
            language="" if language == "auto" else language,
            use_itn=True,
        )

    def recognize(self, wav_path: str | Path) -> EmotionResult:
        audio, sr = _read_wav(wav_path)
        duration = len(audio) / sr if sr else 0.0
        stream = self._recognizer.create_stream()
        stream.accept_waveform(sr, audio)
        started = time.perf_counter()
        self._recognizer.decode_stream(stream)
        latency_ms = (time.perf_counter() - started) * 1000.0
        r = stream.result
        raw_label = getattr(r, "emotion", "") or ""
        return EmotionResult(
            label=normalize_emotion(raw_label),
            raw_label=raw_label,
            text=(r.text or "").strip(),
            lang=_strip_tag(getattr(r, "lang", "")),
            event=_strip_tag(getattr(r, "event", "")),
            audio_seconds=duration,
            latency_ms=latency_ms,
        )
