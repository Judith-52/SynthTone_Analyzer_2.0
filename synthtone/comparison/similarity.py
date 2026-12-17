from __future__ import annotations

from typing import Any

import librosa
import numpy as np

from synthtone.audio.feature_extractor import AudioFeatures, HOP_LENGTH, N_FFT

EPS = 1e-10
# Relative diagnostic weights; recalibration would need listening-study labels.
WEIGHTS = {'spectral_shape': 0.35, 'envelope': 0.30, 'brightness': 0.20,
           'texture': 0.10, 'level': 0.05}


def _scaled_rms(y: np.ndarray) -> np.ndarray:
    return librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP_LENGTH)[0]


def _onset_index(rms: np.ndarray) -> int:
    """First frame reaching 8% of maximum energy (approximate acoustic onset)."""
    return int(np.flatnonzero(rms >= 0.08 * max(float(np.max(rms)), EPS))[0])


def _align_audio(a: np.ndarray, b: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Align energy envelopes with bounded time shift; never stretch pitch/time.

    librosa trim already removes most leading silence; onset-based alignment
    avoids whole-signal correlation locking on repeated harmonics. This is a
    coarse threshold method, not a precise transient or MIDI onset detector.
    """
    env_a, env_b = _scaled_rms(a), _scaled_rms(b)
    onset_a, onset_b = _onset_index(env_a), _onset_index(env_b)
    # Locate common acoustic onset, preserving tails for duration diagnostics.
    ia, ib = onset_a * HOP_LENGTH, onset_b * HOP_LENGTH
    aa, bb = a[ia:], b[ib:]
    common = min(len(aa), len(bb))
    if common < sr // 10:
        raise ValueError('Insufficient overlapping audio after onset alignment (need at least 0.1 s).')
    lag_seconds = (ib - ia) / sr
    return aa[:common], bb[:common], {
        'method': 'energy-onset threshold (8% peak)',
        'reference_onset_seconds': round(ia / sr, 5),
        'candidate_onset_seconds': round(ib / sr, 5),
        'candidate_minus_reference_onset_seconds': round(lag_seconds, 5),
        'overlap_seconds': round(common / sr, 5),
        'note': 'No pitch correction or time stretching. Best for same note/pattern.',
    }


def _logmel_shape(y: np.ndarray, sr: int) -> np.ndarray:
    power = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT,
                                            hop_length=HOP_LENGTH, n_mels=64)
    # Averaging in power domain and normalizing makes timbre insensitive to gain.
    spectrum = np.mean(power, axis=1)
    spectrum = spectrum / max(float(np.sum(spectrum)), EPS)
    return np.log(spectrum + 1e-6)


def _centroid_and_high_ratio(y: np.ndarray, sr: int) -> tuple[float, float, float]:
    mag = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP_LENGTH))
    freq = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    avg = np.mean(mag, axis=1)
    total = max(float(np.sum(avg)), EPS)
    centroid = float(np.sum(freq * avg) / total)
    high = float(np.sum(avg[freq >= 3000]) / total)
    # spectral flatness avoids conflating magnitude with peakiness
    flatness = float(np.mean(librosa.feature.spectral_flatness(S=mag)))
    return centroid, high, flatness


def _resample_profile(x: np.ndarray, steps: int = 128) -> np.ndarray:
    if len(x) == 1:
        return np.full(steps, float(x[0]))
    return np.interp(np.linspace(0, 1, steps), np.linspace(0, 1, len(x)), x)


def _rms_envelope(y: np.ndarray) -> np.ndarray:
    e = _scaled_rms(y)
    return e / max(float(np.max(e)), EPS)


def _score(distance: float, scale: float) -> float:
    # Diagnostic heuristic only, not listener-calibrated / psychoacoustic score.
    return round(float(100 * np.exp(-distance / scale)), 2)


def compare_audio(reference: AudioFeatures, candidate: AudioFeatures) -> dict[str, Any]:
    """Compare two WAVs, return JSON-serializable metrics and heuristic scores.

    Frequency/level comparisons use aligned overlap. Envelope comparisons use
    each complete trimmed note to preserve differing release and duration.
    """
    if reference.sample_rate != candidate.sample_rate:
        raise ValueError('Different sample rates; extract both with the same settings')
    sr = reference.sample_rate
    ref, att, alignment = _align_audio(reference.mono, candidate.mono, sr)
    er = _rms_envelope(reference.mono)
    ea = _rms_envelope(candidate.mono)
    # Match normalized time; do not erase duration mismatch: report independently.
    env_distance = float(np.mean(np.abs(_resample_profile(er) - _resample_profile(ea))))
    duration_ref = reference.duration_seconds
    duration_att = candidate.duration_seconds
    duration_relative_difference = float((duration_att - duration_ref) / max(duration_ref, EPS))
    envelope_distance = env_distance + 0.15 * min(abs(duration_relative_difference), 2)

    spectrum_a = _logmel_shape(ref, sr)
    spectrum_b = _logmel_shape(att, sr)
    spectral_distance = float(np.sqrt(np.mean((spectrum_a - spectrum_b)**2)))

    centroid_a, high_a, flat_a = _centroid_and_high_ratio(ref, sr)
    centroid_b, high_b, flat_b = _centroid_and_high_ratio(att, sr)
    centroid_log_ratio = float(abs(np.log((centroid_b + 1)/(centroid_a + 1))))
    high_diff = float(abs(high_b - high_a))
    brightness_distance = centroid_log_ratio * 0.6 + high_diff * 1.5
    texture_distance = float(abs(np.log((flat_b+1e-6)/(flat_a+1e-6))))

    rms_a = float(np.sqrt(np.mean(ref**2)))
    rms_b = float(np.sqrt(np.mean(att**2)))
    level_delta_db = float(20 * np.log10((rms_b + EPS)/(rms_a + EPS)))
    level_distance = abs(level_delta_db)

    raw = {'spectral_shape': spectral_distance, 'envelope': envelope_distance,
           'brightness': brightness_distance, 'texture': texture_distance,
           'level': level_distance}
    scales = {'spectral_shape': 1.2, 'envelope': 0.25, 'brightness': 0.4,
              'texture': 1.2, 'level': 12}
    scores = {key: _score(val, scales[key]) for key, val in raw.items()}
    total = round(sum(WEIGHTS[key] * scores[key] for key in WEIGHTS), 2)

    warnings = []
    if abs(duration_relative_difference) > 0.20:
        warnings.append('Audio durations differ by over 20%; envelope comparison may reflect performance length.')
    if abs(level_delta_db) > 8:
        warnings.append('Levels differ by over 8 dB; check export gain before comparing.')
    if min(duration_ref, duration_att) < 0.4:
        warnings.append('Very short audio; temporal envelope and spectral estimates may be unstable.')
    warnings.append('Pitch / MIDI note identity is not verified; use the same pitch and playing pattern.')
    warnings.append('Heuristic scores are not perceptually calibrated and cannot identify exact synth knob values.')

    return {
        'reference_file': reference.path,
        'candidate_file': candidate.path,
        'analysis_version': 'stage2-v1',
        'alignment': alignment,
        'input': {'reference_duration_seconds': round(duration_ref, 4),
                  'candidate_duration_seconds': round(duration_att, 4),
                  'duration_change_percent': round(100 * duration_relative_difference, 2)},
        'measurements': {
            'reference_spectral_centroid_hz': round(centroid_a, 2),
            'candidate_spectral_centroid_hz': round(centroid_b, 2),
            'reference_high_frequency_energy_ratio': round(high_a, 5),
            'candidate_high_frequency_energy_ratio': round(high_b, 5),
            'reference_spectral_flatness': round(flat_a, 6),
            'candidate_spectral_flatness': round(flat_b, 6),
            'candidate_minus_reference_level_db': round(level_delta_db, 2),
            'normalized_envelope_mae': round(env_distance, 5),
            'log_mel_shape_rmse': round(spectral_distance, 5),
        },
        'diagnostic_scores': {'overall': total, 'domains': scores,
                              'weights': WEIGHTS,
                              'interpretation': 'Exploratory acoustic closeness (0-100), not subjective similarity'},
        'warnings': warnings,
    }
