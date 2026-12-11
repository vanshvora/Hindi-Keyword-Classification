"""Configuration loading and run fingerprints."""

import hashlib
import json
import os
import tempfile
import unicodedata
from contextlib import contextmanager
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[2] / 'configs' / 'default.json'


def load_config(path=None):
    config = read_json(DEFAULT)
    if path:
        overrides = read_json(path)
        if 'labels' in overrides:
            config['labels'] = overrides.pop('labels')
        for key, value in overrides.items():
            if isinstance(value, dict) and isinstance(config.get(key), dict):
                config[key].update(value)
            else:
                config[key] = value
    non_commands = set(config['non_commands'])
    if non_commands not in (set(), {'unknown', 'silence'}):
        raise ValueError('Use no non-command labels for closed-set mode, or configure unknown and silence')
    if not non_commands < set(config['labels']) or set(config['labels']) & {'unknown', 'silence'} != non_commands:
        raise ValueError('Configure at least one command and match the optional unknown and silence labels to non_commands')
    label_aliases(config)
    ratios = config['splits']
    if len(ratios) != 3 or min(ratios) <= 0 or abs(sum(ratios) - 1) > 1e-8:
        raise ValueError('splits must contain three positive fractions summing to one')
    if not config['thresholds'] or not all(0 <= value <= 1 for value in config['thresholds']):
        raise ValueError('thresholds must contain confidence thresholds between 0 and 1')
    coverage = config['coverage']
    if min(coverage.values()) < 1 or not coverage['min_clips'] <= coverage['target_clips']:
        raise ValueError('Coverage limits must be positive and target_clips must meet min_clips')
    stream = config['stream']
    if not 1 <= stream['stride_ms'] <= 1000 or stream['min_windows'] < 1 or stream['cooldown_ms'] < 0:
        raise ValueError('Invalid sliding-window stride, minimum windows, or cooldown')
    return config


def clean_label(label):
    return unicodedata.normalize('NFC', str(label)).strip().casefold().replace('\u200c', '').replace('\u200d', '')


def label_aliases(config):
    result = {}
    for label, aliases in config['labels'].items():
        for value in [label, *aliases]:
            key = clean_label(value)
            if key in result and result[key] != label:
                raise ValueError(f'Ambiguous label alias {value!r}')
            result[key] = label
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_path(path) as temporary:
        temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                             encoding='utf-8')
