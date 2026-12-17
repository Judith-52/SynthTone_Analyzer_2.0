from __future__ import annotations

from typing import Any
import numpy as np
import librosa

from synthtone.audio.feature_extractor import AudioFeatures, N_FFT, HOP_LENGTH

EPS = 1e-10


def _round(x: float | None, n: int = 4):
    return None if x is None or not np.isfinite(x) else round(float(x), n)


def _active_window(y: np.ndarray, sr: int, seconds: float = 1.0) -> np.ndarray:
    # Long enough to resolve low harmonics, but avoid release-dominated tail.
    size = max(1, min(len(y), int(sr * seconds)))
    if len(y) <= size:
        return y
    # Start near strongest sustained energy; not a perfect MIDI sustain detector.
    env = librosa.feature.rms(y=y, frame_length=2048, hop_length=512, center=True)[0]
    window_frames = max(1, int(size / 512))
    if len(env) <= window_frames:
        start = 0
    else:
        smooth = np.convolve(env**2, np.ones(window_frames), 'valid')
        start = int(np.argmax(smooth)) * 512
    return y[min(start, len(y) - size):min(start, len(y) - size) + size]


def harmonic_profile(features: AudioFeatures, f0_override: float | None = None, harmonics: int = 8) -> dict[str, Any]:
    sr = features.sample_rate
    y = _active_window(features.mono, sr)
    if len(y) < 4096 or np.sqrt(np.mean(y*y)) < 1e-7:
        return {'available': False, 'reason': 'Insufficient stable audio for harmonic analysis'}
    if f0_override is not None:
        f0 = float(f0_override)
        source = 'user-supplied'
    else:
        # Autocorrelation-based YIN: preliminary f0 hypothesis, not guaranteed.
        try:
            candidates = librosa.yin(y, sr=sr, fmin=65, fmax=min(1300, sr/4), frame_length=2048, hop_length=512)
            f0 = float(np.median(candidates[np.isfinite(candidates)]))
        except (ValueError, FloatingPointError):
            return {'available': False, 'reason': 'Fundamental estimation failed'}
        source = 'yin-estimated'
    if not (0 < f0 < sr / 2):
        return {'available': False, 'reason': 'Fundamental frequency is outside the supported range'}
    # Restrict to harmonics below Nyquist. Max FFT for better bin resolution.
    n_fft = 8192
    magnitude = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=512))
    avg_power = np.mean(magnitude**2, axis=1)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    band_half_width = max(10.0, f0 * 0.035, sr/n_fft * 2)
    energies = []
    for k in range(1, harmonics + 1):
        center = k * f0
        if center >= sr / 2 - band_half_width:
            energies.append(None)
            continue
        mask = np.abs(freqs - center) <= band_half_width
        energies.append(float(np.sum(avg_power[mask])))
    valid = [v for v in energies if v is not None]
    total = sum(valid)
    if total < EPS:
        return {'available': False, 'reason': 'Harmonic peaks were not detectable'}
    ratios = [_round(e / total, 5) if e is not None else None for e in energies]
    return {'available': True, 'f0_hz': _round(f0, 2), 'f0_source': source,
            'harmonic_energy_ratios': ratios,
            'odd_harmonic_ratio': _round(sum(v for i, v in enumerate(energies) if i % 2 == 0 and v is not None) / total, 4),
            'even_harmonic_ratio': _round(sum(v for i, v in enumerate(energies) if i % 2 == 1 and v is not None) / total, 4),
            'note': 'Ratios of energy near estimated harmonics 1-8, not oscillator waveform probabilities.',
            'pitch_estimate_caution': bool(source == 'yin-estimated' and np.argmax([v if v is not None else -1 for v in energies]) >= 4)}


def envelope_profile(features: AudioFeatures, note_off_seconds: float | None = None) -> dict[str, Any]:
    y = features.mono
    sr = features.sample_rate
    # Center=False preserves onset timing; smoothed using ~20 ms RMS windows.
    hop = 128
    frame = 512
    if len(y) < frame:
        return {'available': False, 'reason': 'Audio too short'}
    env = librosa.feature.rms(y=y, frame_length=frame, hop_length=hop, center=False)[0]
    times = (np.arange(len(env)) * hop + frame/2) / sr
    env = np.maximum(env, EPS)
    peak = float(np.max(env))
    norm = env / peak
    # Attack rising 10% -> 90% of the early/local peak; acoustic shape proxy only.
    early = times <= min(1.5, float(times[-1]))
    early_env = norm[early]
    early_times = times[early]
    local_peak_idx = int(np.argmax(early_env))
    local_peak = float(early_env[local_peak_idx])
    rising = early_env[:local_peak_idx + 1]
    idx10 = np.flatnonzero(rising >= 0.1 * local_peak)
    idx90 = np.flatnonzero(rising >= 0.9 * local_peak)
    attack = (float(early_times[idx90[0]] - early_times[idx10[0]]) if len(idx10) and len(idx90) else None)
    # Late vs mid energy: a relative descriptor, not MIDI sustain level.
    begin = float(times[0]); end = float(times[-1]); duration = max(end-begin, EPS)
    mid = norm[(times >= begin+0.35*duration) & (times < begin+0.65*duration)]
    sustain_proxy = float(np.median(mid)) if len(mid) else None
    result = {'available': True, 'attack_rise_10_90_seconds': _round(attack, 4),
              'middle_energy_to_peak_ratio': _round(sustain_proxy, 4),
              'tail_decay_seconds': None, 'tail_decay_source': 'unavailable',
              'note': 'Acoustic time-envelope estimates; not synthesizer ADSR parameters.'}
    if note_off_seconds is not None:
        if not (0 <= note_off_seconds < features.duration_seconds):
            raise ValueError('note_off_seconds must be within the trimmed WAV duration')
        start_idx = int(np.searchsorted(times, note_off_seconds))
        if start_idx < len(norm) - 2:
            baseline = max(float(norm[start_idx]), EPS)
            after = np.flatnonzero(norm[start_idx:] <= baseline * 0.1)
            if len(after):
                result['tail_decay_seconds'] = _round(times[start_idx + after[0]] - times[start_idx], 4)
                result['tail_decay_source'] = 'given-note-off-to-10%-energy'
            else:
                result['tail_decay_source'] = 'not-reached-within-recording'
    else:
        result['note_off_warning'] = 'Note Off not provided: release length cannot be isolated from WAV.'
    return result


def stereo_profile(features: AudioFeatures) -> dict[str, Any]:
    x = features.stereo
    if x.shape[0] < 2:
        return {'available': False, 'reason': 'Mono input has no stereo width'}
    l, r = x[0], x[1]
    if np.sqrt(np.mean(l*l)) < 1e-8 or np.sqrt(np.mean(r*r)) < 1e-8:
        return {'available': False, 'reason': 'One channel is effectively silent'}
    mid = (l+r)/2
    side = (l-r)/2
    mid_rms = float(np.sqrt(np.mean(mid**2)))
    side_rms = float(np.sqrt(np.mean(side**2)))
    width = side_rms / max(mid_rms, EPS)
    corr = float(np.corrcoef(l, r)[0, 1]) if np.std(l)>EPS and np.std(r)>EPS else None
    return {'available': True, 'side_to_mid_rms_ratio': _round(width, 5),
            'lr_correlation': _round(corr, 5),
            'note': 'Width is side/mid RMS ratio; it is not a direct reverb or chorus amount.'}


def _vector_distance(a: list, b: list) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    if not pairs:
        return None
    return float(np.mean([abs(x-y) for x, y in pairs]))


def compare_advanced(reference: AudioFeatures, candidate: AudioFeatures,
                     note_off_reference: float | None = None,
                     note_off_candidate: float | None = None,
                     fundamental_hz: float | None = None) -> dict[str, Any]:
    a_h = harmonic_profile(reference, fundamental_hz)
    b_h = harmonic_profile(candidate, fundamental_hz)
    a_e = envelope_profile(reference, note_off_reference)
    b_e = envelope_profile(candidate, note_off_candidate)
    a_s = stereo_profile(reference)
    b_s = stereo_profile(candidate)
    warnings = ['Harmonic analysis requires isolated notes and matching pitch; estimated f0 can be an octave off.',
                'Time-domain measures are proxies, not direct synth ADSR values.']
    measurements: dict[str, Any] = {}
    if a_h['available'] and b_h['available']:
        if a_h.get('pitch_estimate_caution') or b_h.get('pitch_estimate_caution'):
            warnings.append('A high-order harmonic dominates: estimated f0 may be unreliable; use --fundamental-hz for a known MIDI note.')
        delta_cents = 1200 * np.log2(b_h['f0_hz'] / a_h['f0_hz'])
        measurements['candidate_minus_reference_pitch_cents'] = _round(delta_cents, 1)
        if abs(delta_cents) > 50:
            warnings.append('Pitch differs by more than 50 cents: do not interpret harmonic ratios as like-for-like timbre differences.')
        else:
            measurements['harmonic_ratio_mae'] = _round(_vector_distance(a_h['harmonic_energy_ratios'], b_h['harmonic_energy_ratios']), 5)
    if a_e['available'] and b_e['available']:
        for field in ('attack_rise_10_90_seconds', 'middle_energy_to_peak_ratio', 'tail_decay_seconds'):
            u, v = a_e.get(field), b_e.get(field)
            measurements['candidate_minus_reference_' + field] = _round(v-u, 4) if u is not None and v is not None else None
    if a_s['available'] and b_s['available']:
        measurements['candidate_minus_reference_side_to_mid_rms_ratio'] = _round(b_s['side_to_mid_rms_ratio']-a_s['side_to_mid_rms_ratio'], 5)
        measurements['candidate_minus_reference_lr_correlation'] = _round(b_s['lr_correlation']-a_s['lr_correlation'], 5) if a_s['lr_correlation'] is not None and b_s['lr_correlation'] is not None else None
    if note_off_reference is None or note_off_candidate is None:
        warnings.append('For release comparison, provide both MIDI Note Off times relative to trimmed audio.')
    if not a_s['available'] or not b_s['available']:
        warnings.append('Stereo comparison unavailable because at least one input is mono or has a silent channel.')
    return {'analysis_version': 'stage3-v1', 'reference_file': reference.path,
            'candidate_file': candidate.path,
            'harmonics': {'reference': a_h, 'candidate': b_h},
            'envelope': {'reference': a_e, 'candidate': b_e},
            'stereo': {'reference': a_s, 'candidate': b_s},
            'differences': measurements, 'warnings': warnings}
