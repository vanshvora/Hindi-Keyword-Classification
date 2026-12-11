"""Inference for baseline and exported FP32/INT8 CNNs."""

import joblib
import numpy as np
import torch

from .audio import RATE, decode_audio, features, inference_audio, mono_resample, pooled
from .config import read_json
from .features import normalize
from .model import load_torchscript
from .scoring import classify

MODELS = ('baseline', 'cnn', 'cnn_aug', 'int8')


def model_path(out, name):
    suffix = 'joblib' if name == 'baseline' else 'pt'
    return out / 'models' / f'{name}.{suffix}'


class Predictor:
    def __init__(self, path, fixture=False):
        self.path = path
        if path.suffix == '.joblib':
            self.metadata = read_json(path.with_suffix('.json'))
        else:
            self.model, self.metadata = load_torchscript(path)
        if (self.metadata['data_kind'] == 'synthetic_fixture') != fixture:
            raise ValueError('Fixture model use requires explicit --fixture and fixture provenance')
        if path.suffix == '.joblib':
            self.model = joblib.load(path)
        self.classes = self.metadata['classes']
        self.threshold = self.metadata['threshold_selection']['threshold']

    def probabilities(self, mels):
        if self.metadata['format'] == 'joblib':
            return self.model.predict_proba(pooled(mels))
        x = torch.from_numpy(normalize(mels, self.metadata['normalization'])[:, None])
        with torch.inference_mode():
            return self.model(x).softmax(dim=1).numpy()

    def from_waveform(self, audio):
        mel = features(inference_audio(audio, self.metadata['audio']))
        return self.probabilities(mel[None])[0]

    def from_file(self, path, already_processed=False):
        raw, rate, canonical = decode_audio(path, self.metadata['audio']['clipping_fraction'])
        if already_processed:
            if not canonical or len(raw) != RATE:
                raise ValueError('Processed inference expects one second of 16 kHz mono PCM16 WAV')
            return self.probabilities(features(raw)[None])[0]
        return self.from_waveform(mono_resample(raw, rate))

    def predict(self, path, threshold=None, already_processed=False):
        if self.threshold is None and threshold is not None:
            raise ValueError('Confidence rejection requires an open-set model with unknown and silence classes')
        threshold = self.threshold if threshold is None else threshold
        if threshold is not None and not 0 <= threshold <= 1:
            raise ValueError('Confidence threshold must be between 0 and 1')
        probabilities = self.from_file(path, already_processed)
        predicted, rejected = classify(probabilities[None], self.classes, threshold)
        winner = int(np.argmax(probabilities))
        label = self.classes[predicted[0]]
        return {'label': label, 'confidence': float(probabilities[winner]), 'raw_label': self.classes[winner],
                'threshold': threshold, 'rejected': bool(rejected[0]), 'data_kind': self.metadata['data_kind'],
                'task': 'closed_set' if self.threshold is None else 'keyword_spotting'}
