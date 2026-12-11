"""Feature caching and training-only normalization."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .audio import MELS, RATE, digest, features, read_audio
from .config import atomic_path

FEATURE_VERSION = 1


def clip_path(out, row, audio_root):
    directory = Path(audio_root) if row.get('storage') == 'original' else out
    return directory / row['path']


def load_clip(out, row, audio_root):
    audio = read_audio(clip_path(out, row, audio_root))
    if audio.shape != (RATE,) or digest(audio) != row['audio_hash']:
        raise ValueError(f"Prepared clip changed or has the wrong duration: {row['path']}")
    return audio


def split_features(split_data, out, name):
    path = out / 'features' / f"{split_data['signature']}-{FEATURE_VERSION}-{name}.npz"
    rows = split_data['splits'][name]
    if path.is_file():
        with np.load(path, allow_pickle=False) as cache:
            return cache['x'], cache['y']
    class_indices = {label: index for index, label in enumerate(split_data['classes'])}
    with threadpool_limits(limits=1, user_api='blas'):
        inputs = np.stack([features(load_clip(out, row, split_data['audio_root'])) for row in rows])
    labels = np.array([class_indices[row['label']] for row in rows], dtype=np.int64)
    with atomic_path(path) as temporary:
        np.savez(temporary, x=inputs, y=labels)
    return inputs, labels


def normalization(training):
    mean = training.mean(axis=(0, 2), dtype=np.float64).astype(np.float32)
    std = training.std(axis=(0, 2), dtype=np.float64).astype(np.float32)
    return {'mean': mean.tolist(), 'std': np.maximum(std, 1e-5).tolist()}


def normalize(mels, stats):
    mean = np.asarray(stats['mean'], dtype=np.float32).reshape(MELS, 1)
    std = np.asarray(stats['std'], dtype=np.float32).reshape(MELS, 1)
    return (mels - mean) / std
