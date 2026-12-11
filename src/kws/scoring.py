"""Classification metrics and validation-only rejection calibration."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def classify(probabilities, classes, threshold):
    indices = probabilities.argmax(axis=-1)
    if threshold is None:
        return indices, np.zeros(indices.shape, dtype=bool)
    confidence = probabilities.max(axis=-1)
    non_commands = [classes.index('unknown'), classes.index('silence')]
    rejected = ~np.isin(indices, non_commands) & (confidence < threshold)
    return np.where(rejected, classes.index('unknown'), indices), rejected


def select_threshold(probabilities, targets, classes, thresholds):
    if 'unknown' not in classes:
        return {'threshold': None, 'status': 'closed_set', 'grid': []}
    scores = []
    for threshold in sorted(set(thresholds)):
        predictions, _ = classify(probabilities, classes, threshold)
        macro = f1_score(targets, predictions, labels=range(len(classes)), average='macro', zero_division=0)
        scores.append({'threshold': threshold, 'validation_macro_f1': float(macro)})
    winner = max(scores, key=lambda row: (row['validation_macro_f1'], row['threshold']))
    return {**winner, 'grid': scores}


def classification_metrics(targets, predictions, classes):
    indices = range(len(classes))
    prec, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=indices, average=None, zero_division=0)
    return {
        'accuracy': float(accuracy_score(targets, predictions)),
        'macro_f1': float(f1.mean()),
        'weighted_f1': float(np.average(f1, weights=support)),
        'per_class': {label: {'precision': float(p), 'recall': float(r), 'f1': float(f), 'support': int(n)}
                      for label, p, r, f, n in zip(classes, prec, recall, f1, support)},
        'confusion_matrix': confusion_matrix(targets, predictions, labels=indices).tolist(),
    }
