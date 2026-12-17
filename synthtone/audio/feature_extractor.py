from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np

SAMPLE_RATE = 22050
HOP_LENGTH = 512
N_FFT = 2048


@dataclass
class AudioFeatures:
    path: str
    sample_rate: int
    duration_seconds: float
    mono: np.ndarray
    stereo: np.ndarray  # shape: (channels, samples); original channel information retained
    summary: dict[str, float]
    series: dict[str, np.ndarray]
    mfcc_13: np.ndarray
    mfcc_20: np.ndarray

    def classifier_vector(self, n_mfcc: int = 13) -> np.ndarray:
        """Exact ordering used by legacy train.py / train_waveform.py."""
        if n_mfcc not in (13, 20):
            raise ValueError('n_mfcc must be 13 or 20 for legacy models')
        mfcc = self.mfcc_13 if n_mfcc == 13 else self.mfcc_20
        v = [*np.mean(mfcc, axis=1), *np.std(mfcc, axis=1)]
        for name in ('centroid', 'rolloff', 'bandwidth', 'zcr', 'rms'):
            arr = self.series[name]
            v.extend((float(np.mean(arr)), float(np.std(arr))))
        return np.asarray(v, dtype=np.float64)

    def metadata(self) -> dict[str, Any]:
        return {'file': self.path, 'sample_rate': self.sample_rate,
                'duration_seconds': self.duration_seconds,
                'channels': int(self.stereo.shape[0]), 'summary': self.summary}


def _measure(y: np.ndarray, sr: int) -> tuple[dict[str, float], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    # Match legacy librosa defaults for the two pre-trained model vectors.
    mfcc13 = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    mfcc20 = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    rms = librosa.feature.rms(y=y)[0]
    # New analyses, not fed into the legacy classifiers.
    flatness = librosa.feature.spectral_flatness(y=y)[0]
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=HOP_LENGTH)
    series = {'centroid': centroid, 'rolloff': rolloff, 'bandwidth': bandwidth,
              'zcr': zcr, 'rms': rms, 'flatness': flatness, 'mel_spectrogram': mel,
              'times_seconds': times}
    summary = {name: float(np.mean(series[name])) for name in
               ('centroid', 'rolloff', 'bandwidth', 'zcr', 'rms', 'flatness')}
    return summary, series, mfcc13, mfcc20


def extract_features(file_path: str | Path, sr: int = SAMPLE_RATE) -> AudioFeatures:
    """Read WAV and compute features; trim based on legacy mono signal.

    Stereo is retained for future spatial analysis, with exactly the same trim
    interval as the mono classifier signal. Unsupported/empty/silent files fail
    explicitly rather than returning NaN features.
    """
    path = Path(file_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f'Audio file not found: {path}')
    if path.suffix.lower() != '.wav':
        raise ValueError('Only .wav files are supported in this version')
    if sr != SAMPLE_RATE:
        raise ValueError('Existing models require sample rate 22050 Hz')
    channels, actual_sr = librosa.load(str(path), sr=sr, mono=False)
    channels = np.asarray(channels, dtype=np.float64)
    if channels.ndim == 1:
        channels = channels[np.newaxis, :]
    if channels.shape[1] == 0 or not np.all(np.isfinite(channels)):
        raise ValueError('Audio is empty or contains invalid samples')
    mono = librosa.to_mono(channels)
    # librosa trim retains a small amount of low-energy samples as legacy did.
    trimmed, (start, end) = librosa.effects.trim(mono, top_db=30)
    if trimmed.size == 0 or np.max(np.abs(trimmed)) < 1e-8:
        raise ValueError('Audio contains no analyzable sound')
    stereo_trimmed = channels[:, start:end]
    summary, series, mfcc13, mfcc20 = _measure(trimmed, actual_sr)
    return AudioFeatures(str(path), actual_sr, len(trimmed) / actual_sr,
                         trimmed, stereo_trimmed, summary, series, mfcc13, mfcc20)
