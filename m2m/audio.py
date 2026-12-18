"""Shared WAV reading and resampling helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM wav into (float32 mono [-1, 1], sample_rate)."""
    import wave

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


def to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample to 16 kHz (scipy polyphase if available, else linear interp)."""
    if sr == 16000:
        return audio.astype(np.float32)
    try:
        import math

        from scipy.signal import resample_poly

        g = math.gcd(sr, 16000)
        return resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
    except Exception:
        n = max(1, int(round(len(audio) * 16000 / sr)))
        return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)


def load_wav16k(path: str | Path) -> np.ndarray:
    audio, sr = read_wav(path)
    return to_16k(audio, sr)
