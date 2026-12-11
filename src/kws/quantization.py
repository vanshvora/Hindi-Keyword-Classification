"""Static CPU INT8 quantization and optional FP32 ONNX export."""

import numpy as np
import torch
from torch.ao.quantization import convert, fuse_modules, get_default_qconfig, prepare

from .config import atomic_path, fingerprint, read_json, write_json
from .features import normalize, split_features
from .model import KeywordCNN, export_torchscript, load_torchscript, select_backend
from .scoring import select_threshold
from .training import cnn_probabilities


def calibration_indices(labels, limit, seed):
    order = np.random.default_rng(seed).permutation(len(labels))
    representatives = [order[np.flatnonzero(labels[order] == label)[0]] for label in np.unique(labels)]
    if limit < len(representatives):
        raise ValueError('quantization.calibration_clips must allow at least one example per class')
    remaining = order[~np.isin(order, representatives)]
    return np.r_[representatives, remaining][:limit]


def export_onnx(model, example, target):
    try:
        import onnx
    except ImportError as error:
        raise ValueError('Install the optional onnx dependency to use --onnx') from error
    with atomic_path(target) as temporary:
        torch.onnx.export(model, (example,), str(temporary), input_names=['logmel'], output_names=['logits'],
                          dynamic_axes={'logmel': {0: 'batch'}, 'logits': {0: 'batch'}},
                          opset_version=17, dynamo=False)
        onnx.checker.check_model(str(temporary))


def quantize_model(data, out, config, onnx=False):
    models = out / 'models'
    candidates = [read_json(models / f'{name}.json') for name in ('cnn', 'cnn_aug')
                  if (models / f'{name}.json').is_file()]
    candidates = [row for row in candidates if row['split_signature'] == data['signature']]
    if not candidates:
        raise ValueError('Train a CNN for these splits before quantization')
    winner = max(candidates, key=lambda item: item['validation_macro_f1'])
    selected = winner['model']
    winner_path = out / 'checkpoints' / selected / 'best.pt'
    options = config['quantization']
    backend = select_backend(options['backend'])
    signature = fingerprint(['int8-v1', winner['signature'], options, backend, torch.__version__, config['thresholds']])
    model_path = models / 'int8.pt'
    meta_path = models / 'int8_export.json'
    onnx_path = models / f'{selected}.onnx'
    if model_path.is_file() and meta_path.is_file():
        existing = read_json(meta_path)
        if existing['signature'] == signature and (not onnx or onnx_path.is_file()):
            return existing
    torch.set_num_threads(1)
    checkpoint = torch.load(winner_path, map_location='cpu', weights_only=True)
    if checkpoint['metadata']['signature'] != winner['signature']:
        raise ValueError('CNN checkpoint and export are out of sync. Resume training to regenerate the export.')
    model = KeywordCNN(len(data['classes'])).eval()
    model.load_state_dict(checkpoint['weights'])
    train_x, train_y = split_features(data, out, 'train')
    val_x, val_y = split_features(data, out, 'validation')
    stats = winner['normalization']
    selected_indices = calibration_indices(train_y, options['calibration_clips'], config['seed'])
    calibration = torch.from_numpy(normalize(train_x[selected_indices], stats)[:, None])
    example = calibration[:1]
    if onnx:
        export_onnx(model, example, onnx_path)
    for block in model.blocks:
        fuse_modules(block, ['0', '1', '2'], inplace=True)
    model.qconfig = get_default_qconfig(backend)
    prepare(model, inplace=True)
    with torch.inference_mode():
        for batch in calibration.split(32):
            model(batch)
    convert(model, inplace=True)
    probabilities = cnn_probabilities(model, val_x, stats)
    metadata = {
        **winner, 'model': 'int8', 'format': 'torchscript-int8', 'signature': signature,
        'source_model': selected, 'source_model_signature': winner['signature'], 'backend': backend,
        'model_selection_trials': {row['model']: row['validation_macro_f1'] for row in candidates},
        'calibration_split': 'train', 'calibration_clips': len(calibration),
        'threshold_selection': select_threshold(probabilities, val_y, data['classes'], config['thresholds']),
    }
    with atomic_path(model_path) as staged:
        export_torchscript(model, example, staged, metadata)
        artifact, _ = load_torchscript(staged)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            with torch.inference_mode():
                artifact(example)
        operations = {event.key: event.count for event in profile.key_averages() if event.key.startswith('quantized::')}
        if sum(count for op, count in operations.items() if op.startswith('quantized::conv2d')) != 3:
            raise ValueError(f'Expected three executed INT8 convolutions and found {operations}')
        metadata.update(executed_quantized_ops=operations, graph=str(artifact.inlined_graph))
    write_json(meta_path, metadata)
    return metadata
