from pathlib import Path
from synthtone.audio.feature_extractor import extract_features
from synthtone.models.classifier import classify
from synthtone.comparison.guided_feedback import compare_guided

TYPE_GUIDES = {
    'pad': 'Pad 성향: 느린 Attack, 긴 Release, Chorus/Reverb 등으로 공간감부터 확인해 보세요.',
    'lead': 'Lead 성향: 빠른 Attack, 선명한 중고역과 Delay/Saturation을 살펴보세요.',
    'bass': 'Bass 성향: 낮은 옥타브, 짧은 Attack, 저역 및 레벨 균형을 확인해 보세요.',
    'fx': 'FX 성향: 필터 자동화, 시간에 따른 변화, 잔향을 단계별로 확인해 보세요.',
}


def analyze_reference(path: str) -> dict:
    features = extract_features(path)
    classification = classify(features)
    return {'audio': features.metadata(), 'classification': classification,
            'initial_guide': TYPE_GUIDES.get(classification['synth_type'], '톤 특성을 확인하고 시작하세요.'),
            'interpretation': '타입과 파형은 참고용 추정이며 실제 오실레이터 설정값을 증명하지 않습니다.'}


def compare_attempt(reference: str, candidate: str, *,
                    reference_note_off: float | None = None,
                    candidate_note_off: float | None = None,
                    fundamental_hz: float | None = None) -> dict:
    if Path(reference).resolve() == Path(candidate).resolve():
        raise ValueError('원본 파일과 제작 파일은 서로 다른 경로를 선택해 주세요.')
    a = extract_features(reference)
    b = extract_features(candidate)
    return compare_guided(a, b, reference_note_off, candidate_note_off, fundamental_hz)
