from __future__ import annotations

from typing import Any
import numpy as np

from synthtone.audio.feature_extractor import AudioFeatures
from synthtone.comparison.advanced import compare_advanced
from synthtone.comparison.similarity import compare_audio


def _item(domain: str, severity: float, observation: str, action: str,
          evidence: dict, caution: str, *, confidence: str = 'medium',
          precondition: str = 'Match MIDI pitch, note duration and export settings.') -> dict[str, Any]:
    return {'domain': domain, 'priority_score': round(float(min(100, max(0, severity))), 1),
            'confidence': confidence, 'observation': observation, 'action': action,
            'measurements': evidence, 'precondition': precondition, 'caution': caution,
            'verification': '하나의 설정만 변경하여 새 WAV로 렌더링한 다음 동일한 원본과 다시 비교하세요.'}


def _reasoned_actions(deep: dict, adv: dict, *, note_off_supplied: bool,
                      trusted_pitch: bool) -> tuple[list[dict], list[str]]:
    metrics = deep['measurements']
    domains = deep['diagnostic_scores']['domains']
    diffs = adv['differences']
    warns: list[str] = []
    items: list[dict] = []
    durations = deep['input']
    length_mismatch = abs(durations['duration_change_percent']) > 20
    pitch_cents = diffs.get('candidate_minus_reference_pitch_cents')
    ref_h, cand_h = adv['harmonics']['reference'], adv['harmonics']['candidate']
    harmonics_ok = (ref_h['available'] and cand_h['available'] and
                    (trusted_pitch or (pitch_cents is not None and abs(pitch_cents) <= 50 and
                     not ref_h.get('pitch_estimate_caution') and not cand_h.get('pitch_estimate_caution'))))
    envelope_ok = not length_mismatch
    if length_mismatch:
        warns.append('연주 길이 차이가 20% 초과: Attack/Sustain 비교는 참고용으로만 사용합니다.')
        items.append(_item('recording_setup', 96,
            f"재생 길이가 {durations['duration_change_percent']:+.1f}% 다릅니다.",
            '두 음원을 같은 MIDI 노트, 노트 길이 및 렌더링 길이로 다시 출력하세요.',
            {'duration_change_percent': durations['duration_change_percent']},
            '길이가 크게 다르면 엔벨로프 및 종합 점수 비교가 왜곡될 수 있습니다.', confidence='high'))
    if not harmonics_ok:
        warns.append('배음 근거가 불확실하므로 특정 배음의 증가/감소를 단정하거나 파형 변경을 우선 권장하지 않습니다.')
    if abs(metrics['candidate_minus_reference_level_db']) > 3:
        level = metrics['candidate_minus_reference_level_db']
        items.append(_item('level', min(92, 45 + abs(level)*5),
            f'제작 음원의 RMS 레벨이 원본보다 {level:+.2f} dB 다릅니다.',
            ('출력 Gain을 낮춰' if level > 0 else '출력 Gain을 높여') +
            ' 비슷한 레벨로 렌더링한 뒤 음색 차이를 다시 점검하세요.',
            {'candidate_minus_reference_level_db': level},
            '컴프레션·다이내믹 차이까지 Gain만으로 보정할 수는 없습니다.', confidence='high'))
    brightness_ratio = ((metrics['candidate_spectral_centroid_hz'] + 1) /
                        (metrics['reference_spectral_centroid_hz'] + 1))
    high_ratio_diff = metrics['candidate_high_frequency_energy_ratio'] - metrics['reference_high_frequency_energy_ratio']
    if domains['brightness'] < 85 and (brightness_ratio < 0.85 or brightness_ratio > 1.18 or abs(high_ratio_diff) > 0.07):
        darker = high_ratio_diff < -0.04 and brightness_ratio < 1
        brighter = high_ratio_diff > 0.04 and brightness_ratio > 1
        if darker or brighter:
            direction = '높여' if darker else '낮춰'
            items.append(_item('brightness', min(90, 40 + (100-domains['brightness'])*0.6),
                f"제작 음원 고역 비율 차이 {high_ratio_diff:+.3f}, 중심주파수 비율 {brightness_ratio:.2f}입니다.",
                f'Filter Cutoff를 조금씩 {direction}보고, 필요하면 고역 EQ를 소폭 조정하세요.',
                {'high_frequency_ratio_delta': round(high_ratio_diff, 5),
                 'centroid_ratio': round(brightness_ratio, 3)},
                '같은 음높이·파형·이펙트를 사용했는지 확인하세요. Cutoff의 정확한 설정값을 역산하지 않습니다.'))
        else:
            warns.append('밝기 지표가 서로 다른 방향을 가리켜 Cutoff 수정 방향을 단정하지 않습니다.')
    if harmonics_ok:
        a = ref_h['harmonic_energy_ratios']; b = cand_h['harmonic_energy_ratios']
        deltas = [(i+1, float(y-x)) for i,(x,y) in enumerate(zip(a,b)) if x is not None and y is not None]
        if deltas:
            k, delta = max(deltas, key=lambda t: abs(t[1]))
            if abs(delta) >= 0.08:
                items.append(_item('harmonics', min(85, 35+abs(delta)*130),
                    f'{k}차 배음의 상대 에너지 비율이 원본보다 {delta:+.3f} 다릅니다.',
                    '오실레이터 Waveform/Wavetable 및 필터 설정을 하나씩 변경하며 배음 분포를 확인하세요.',
                    {'harmonic_number': k, 'ratio_delta': round(delta, 4),
                     'harmonic_ratio_mae': diffs.get('harmonic_ratio_mae')},
                    '복합 파형·이펙트·f0 추정 오차가 배음 비율에 영향을 줍니다. 특정 파형을 확정하지 않습니다.',
                    confidence='medium' if trusted_pitch else 'low'))
    er, ec = adv['envelope']['reference'], adv['envelope']['candidate']
    attack_diff = diffs.get('candidate_minus_reference_attack_rise_10_90_seconds')
    if envelope_ok and attack_diff is not None and abs(attack_diff) >= 0.06:
        items.append(_item('attack', min(92, 48 + abs(attack_diff)*25),
            f'음향적 10~90% 에너지 상승시간 차이가 {attack_diff:+.3f}초입니다.',
            ('Amp Envelope Attack을 늘려' if attack_diff < 0 else 'Amp Envelope Attack을 줄여')+
            ' 다시 녹음해 보세요.',
            {'candidate_minus_reference_attack_rise_10_90_seconds': attack_diff},
            '이 값은 실제 ADSR Attack 노브값이 아니며, 필터 엔벨로프·연주 방식의 영향도 받습니다.'))
    sustain_diff = diffs.get('candidate_minus_reference_middle_energy_to_peak_ratio')
    if envelope_ok and sustain_diff is not None and abs(sustain_diff) >= 0.15:
        items.append(_item('sustain', min(75, 32 + abs(sustain_diff)*90),
            f'중간 구간의 상대 에너지 비율 차이가 {sustain_diff:+.3f}입니다.',
            ('Sustain을 높이거나 Decay를 줄여' if sustain_diff < 0 else
             'Sustain을 낮추거나 Decay를 늘려')+' 변화 방향을 확인해 보세요.',
            {'candidate_minus_reference_middle_energy_to_peak_ratio': sustain_diff},
            '중간 구간 비율은 MIDI Sustain Level의 직접 추정값이 아닙니다.', confidence='low'))
    decay_diff = diffs.get('candidate_minus_reference_tail_decay_seconds')
    if note_off_supplied and decay_diff is not None and abs(decay_diff) >= 0.08:
        items.append(_item('release', min(90, 48+abs(decay_diff)*30),
            f'Note Off 이후 10% 수준까지 감쇠 시간 차이가 {decay_diff:+.3f}초입니다.',
            ('Release 또는 Reverb Tail을 늘려' if decay_diff < 0 else
             'Release 또는 Reverb Tail을 줄여')+' 원본과 다시 비교하세요.',
            {'candidate_minus_reference_tail_decay_seconds': decay_diff},
            '음향 감쇠에는 리버브와 이펙트가 포함되므로 신디 릴리즈 설정값으로 직접 환산할 수 없습니다.'))
    if not (adv['stereo']['reference']['available'] and adv['stereo']['candidate']['available']):
        warns.append('모노 또는 비활성 채널 입력: 스테레오 수정 가이드를 생성하지 않습니다.')
    else:
        wdiff = diffs.get('candidate_minus_reference_side_to_mid_rms_ratio')
        if wdiff is not None and abs(wdiff) >= 0.12:
            ref_w = adv['stereo']['reference']['side_to_mid_rms_ratio']
            cand_w = adv['stereo']['candidate']['side_to_mid_rms_ratio']
            items.append(_item('stereo', min(85, 40+abs(wdiff)*50),
                f'Side/Mid RMS 비율이 원본 {ref_w:.3f}, 제작 {cand_w:.3f}입니다.',
                ('Stereo Width·Chorus·Unison Spread를 조금씩 늘려' if wdiff < 0 else
                 'Stereo Width·Chorus·Unison Spread를 조금씩 줄여')+' 확인하세요.',
                {'candidate_minus_reference_side_to_mid_rms_ratio': wdiff},
                '위상 반전이나 좌우 채널 지연도 폭 수치에 영향을 줍니다. 모노 호환성을 확인하세요.'))
    if domains['spectral_shape'] < 60 and not harmonics_ok:
        items.append(_item('spectrum_check', min(66, 30 + (60-domains['spectral_shape'])*0.55),
            '전체 스펙트럼 모양이 원본과 다릅니다.',
            '오실레이터 파형, 필터 및 이펙트 설정을 한 가지씩 바꾸어 비교하세요.',
            {'spectral_shape_score': domains['spectral_shape']},
            '기본주파수·배음 추정 불확실성 때문에 특정 원인을 단정하지 않습니다.', confidence='low'))
    items.sort(key=lambda item: (-item['priority_score'], item['domain']))
    if not items:
        items = [_item('review', 0, '설정된 기준을 넘는 차이를 발견하지 못했습니다.',
            'AB 청취 후 개선이 필요한 구간이 있으면 한 가지씩 조정하세요.',
            {'overall_heuristic_score': deep['diagnostic_scores']['overall']},
            '특징 점수가 높더라도 청감상의 일치를 보장하지는 않습니다.', confidence='low')]
    return items, warns


def compare_guided(reference: AudioFeatures, candidate: AudioFeatures,
                   note_off_reference: float | None = None,
                   note_off_candidate: float | None = None,
                   fundamental_hz: float | None = None) -> dict[str, Any]:
    """Combine Stage 2+3 evidence and return prioritized, conditional edits."""
    deep = compare_audio(reference, candidate)
    advanced = compare_advanced(reference, candidate, note_off_reference,
                                note_off_candidate, fundamental_hz)
    trusted_pitch = fundamental_hz is not None
    items, warnings = _reasoned_actions(deep, advanced,
                note_off_supplied=note_off_reference is not None and note_off_candidate is not None,
                trusted_pitch=trusted_pitch)
    return {'analysis_version': 'stage4-v1', 'reference_file': reference.path,
            'candidate_file': candidate.path,
            'diagnostic_scores': deep['diagnostic_scores'],
            'prioritized_recommendations': items,
            'next_action': items[0]['action'],
            'measurements': {'stage2': deep['measurements'], 'stage3': advanced['differences']},
            'warnings': deep['warnings'] + advanced['warnings'] + warnings,
            'guidance': '진단 및 실험 가이드입니다. 실제 신디사이저 파라미터 추정이나 청감 유사도 보장은 아닙니다.'}
