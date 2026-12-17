from pathlib import Path
import joblib
import numpy as np
from synthtone.audio.feature_extractor import AudioFeatures

ROOT = Path(__file__).resolve().parents[2]


def classify(features: AudioFeatures, model_dir: str | Path = ROOT / 'models') -> dict:
    model_dir = Path(model_dir)
    # Only load local, trusted .pkl files. joblib loading executes pickle content.
    type_model = joblib.load(model_dir / 'synth_type_model.pkl')
    wave_model = joblib.load(model_dir / 'waveform_model.pkl')
    type_vector = features.classifier_vector(13).reshape(1, -1)
    wave_vector = features.classifier_vector(20).reshape(1, -1)
    type_prob = type_model.predict_proba(type_vector)[0]
    waveform_prob = wave_model.predict_proba(wave_vector)[0]
    labels = list(type_model.classes_)
    idx = int(np.argmax(type_prob))
    type_name = str(labels[idx])
    # Preserve the original GUI's FX fallback rule.
    if type_name == 'fx' and type_prob[idx] < 0.70:
        idx = int(np.argmax([p if label != 'fx' else -1 for label,p in zip(labels,type_prob)]))
        type_name = str(labels[idx])
    widx = int(np.argmax(waveform_prob))
    return {'synth_type': type_name, 'synth_type_confidence': float(type_prob[idx]),
            'synth_type_probabilities': dict(zip(map(str, labels), map(float, type_prob))),
            'waveform': str(wave_model.classes_[widx]),
            'waveform_confidence': float(waveform_prob[widx])}
