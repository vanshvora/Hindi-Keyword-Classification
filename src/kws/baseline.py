"""Multinomial logistic regression on pooled log-mel features."""

from inspect import signature as estimator_signature
from time import perf_counter

import joblib
import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .audio import pooled
from .config import atomic_path, fingerprint, read_json, write_json
from .features import FEATURE_VERSION, split_features
from .scoring import select_threshold


def train_baseline(data, out, config):
    options = config['baseline']
    signature = fingerprint(['baseline-v1', FEATURE_VERSION, data['signature'], options, config['thresholds'],
                             sklearn.__version__])
    model_path = out / 'models' / 'baseline.joblib'
    meta_path = model_path.with_suffix('.json')
    if model_path.is_file() and meta_path.is_file():
        saved = read_json(meta_path)
        if saved['signature'] == signature:
            return saved
    train_x, train_y = split_features(data, out, 'train')
    val_x, val_y = split_features(data, out, 'validation')
    train_x, val_x = pooled(train_x), pooled(val_x)
    start = perf_counter()
    trials, models = [], []
    uses_alpha = 'alpha' in estimator_signature(LogisticRegression).parameters
    with threadpool_limits(limits=1):
        for c in options['c_values']:
            regularization = {'alpha': 1 / c} if uses_alpha else {'C': c}
            pipeline = make_pipeline(StandardScaler(), LogisticRegression(
                solver='lbfgs', max_iter=options['max_iter'], random_state=config['seed'],
                class_weight='balanced' if options['weighted'] else None, **regularization))
            pipeline.fit(train_x, train_y)
            val = pipeline.predict_proba(val_x)
            score = f1_score(val_y, val.argmax(axis=1), labels=range(len(data['classes'])),
                             average='macro', zero_division=0)
            trials.append({'C': c, 'validation_macro_f1': float(score)})
            models.append((pipeline, val))
    best = int(np.argmax([trial['validation_macro_f1'] for trial in trials]))
    model, probabilities = models[best]
    metadata = {
        'model': 'baseline', 'format': 'joblib', 'signature': signature,
        'split_signature': data['signature'], 'classes': data['classes'], 'audio': data['audio'],
        'data_kind': data['data_kind'], 'training_seconds': perf_counter() - start,
        'training_options': options, 'seed': config['seed'], 'scikit_learn': sklearn.__version__,
        'parameters': None, 'selected': trials[best], 'trials': trials,
        'threshold_selection': select_threshold(probabilities, val_y, data['classes'], config['thresholds']),
    }
    with atomic_path(model_path) as temporary:
        joblib.dump(model, temporary)
    write_json(meta_path, metadata)
    return metadata
