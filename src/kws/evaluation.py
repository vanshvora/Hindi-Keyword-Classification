"""Final test metrics, deployment benchmarks, and continuous-speech false accepts."""

import os
import platform
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from threadpoolctl import threadpool_info, threadpool_limits

from .audio import RATE, digest, features, inference_audio, read_audio
from .config import atomic_path, read_json, write_json
from .data import field, file_digest, inside, manifest_rows, write_csv
from .features import clip_path, split_features
from .inference import MODELS, Predictor, model_path
from .scoring import classification_metrics, classify
from .splitting import connected_groups

def predictors(data, out):
    available = []
    for name in MODELS:
        path = model_path(out, name)
        if not path.is_file():
            continue
        predictor = Predictor(path, data['data_kind'] == 'synthetic_fixture')
        if predictor.metadata['split_signature'] != data['signature']:
            continue
        available.append((name, predictor))
    models = dict(available)
    if 'int8' in models:
        meta = models['int8'].metadata
        source = models.get(meta['source_model'])
        if source is None or meta['source_model_signature'] != source.metadata['signature']:
            raise ValueError('INT8 export is stale. Run quantize before final evaluation.')
    if not available:
        raise ValueError('Train at least one model for these splits first')
    return available


@contextmanager
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1):
            yield
    finally:
        torch.set_num_threads(previous)


def hardware():
    processor = platform.processor() or os.environ.get('PROCESSOR_IDENTIFIER', '')
    if sys.platform == 'win32':
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                processor = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
    elif sys.platform.startswith('linux'):
        cpuinfo = Path('/proc/cpuinfo')
        if cpuinfo.is_file():
            processor = next((line.partition(':')[2].strip() for line in cpuinfo.read_text().splitlines()
                              if line.startswith('model name')), processor)
    return {'platform': platform.platform(), 'machine': platform.machine(), 'processor': processor or platform.machine(),
            'logical_cpus': os.cpu_count(), 'python': platform.python_version(), 'torch': str(torch.__version__),
            'numpy': np.__version__, 'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__,
            'torch_threads': torch.get_num_threads(), 'native_threadpools': threadpool_info()}


def time_calls(function, count, options):
    if options['runs'] < 1 or options['warmup'] < 0:
        raise ValueError('benchmark requires positive runs and a nonnegative warmup')
    for index in range(options['warmup']):
        function(index % count)
    durations = []
    for index in range(options['runs']):
        start = perf_counter_ns()
        function(index % count)
        durations.append((perf_counter_ns() - start) / 1e6)
    return {'median_ms': float(np.median(durations)), 'p95_ms': float(np.percentile(durations, 95))}


def benchmark(predictor, clip_paths, mels, options):
    with single_thread():
        return {
            'thread_limit': 1, 'batch_size': 1, 'samples': len(clip_paths), 'input_split': 'validation', **options,
            'hardware_and_software': hardware(),
            'model_only': time_calls(lambda i: predictor.probabilities(mels[i:i + 1]), len(mels), options),
            'end_to_end': time_calls(lambda i: predictor.predict(clip_paths[i], already_processed=True),
                                     len(clip_paths), options),
        }


def benchmark_models(data, out, config, available=None):
    if available is None:
        available = predictors(data, out)
    mels, _ = split_features(data, out, 'validation')
    clips = [clip_path(out, row, data['audio_root']) for row in data['splits']['validation']]
    results = {}
    for name, predictor in available:
        results[name] = benchmark(predictor, clips, mels, config['benchmark'])
        write_json(out / 'evaluation' / f'{name}_benchmark.json', {
            'data_kind': data['data_kind'], 'model_signature': predictor.metadata['signature'], **results[name],
        })
    return results


def continuous_audio(manifest, data):
    manifest = manifest.resolve()
    expected = ['path', 'speaker_id', 'source_id']
    clips = [row for rows in data['splits'].values() for row in rows]
    streams = []
    for index, row in enumerate(manifest_rows(manifest), 1):
        if any(not field(row, key) for key in expected):
            raise ValueError(f'Continuous-speech row {index} requires path, speaker_id, and source_id')
        path = inside(manifest.parent, field(row, 'path'))
        audio = read_audio(path)
        if len(audio) < RATE:
            raise ValueError(f'Continuous-speech row {index} must be at least one second')
        streams.append({'path': path, 'speaker_id': field(row, 'speaker_id'), 'source_id': field(row, 'source_id'),
                        'source_group': field(row, 'source_group'), 'file_hash': file_digest(path),
                        'original_audio_hash': digest(audio), 'samples': len(audio)})
    # Audit overlaps with clip splits while allowing several recordings per stream speaker.
    provenance = clips + streams
    for group in connected_groups(provenance):
        if any(index < len(clips) for index in group) and any(index >= len(clips) for index in group):
            raise ValueError('Continuous-speech speaker, audio, or source overlaps the clip dataset')
    for field_name in ('source_id', 'original_audio_hash', 'file_hash'):
        if len({row[field_name] for row in streams}) != len(streams):
            raise ValueError(f'Duplicate continuous-speech input by {field_name}')
    seen_sources = set()
    for row in streams:
        sources = {row['source_id'], row['source_group']} - {''}
        if seen_sources & sources:
            raise ValueError('Continuous-speech recordings share a source or parent recording')
        seen_sources.update(sources)
    return streams


def starts_and_decisions(predictor, audio, stride):
    starts = range(0, len(audio) - RATE + 1, stride)
    for index in range(0, len(starts), 64):
        portion = starts[index:index + 64]
        inputs = np.stack([features(inference_audio(audio[start:start + RATE], predictor.metadata['audio']))
                           for start in portion])
        predictions, _ = classify(predictor.probabilities(inputs), predictor.classes, predictor.threshold)
        yield from zip(portion, (predictor.classes[index] not in ('unknown', 'silence') for index in predictions))


def count_events(windows, min_windows, cooldown):
    count, consecutive, next_allowed = 0, 0, 0
    for start, accepted in windows:
        consecutive = consecutive + 1 if accepted else 0
        if consecutive == min_windows and start >= next_allowed:
            count += 1
            next_allowed = start + cooldown
    return count


def false_accept_rate(predictor, streams, options):
    if not streams:
        return {'status': 'not_measured', 'reason': 'No independent continuous non-command speech supplied'}
    stride = round(options['stride_ms'] * RATE / 1000)
    cooldown = round(options['cooldown_ms'] * RATE / 1000)
    events, total_samples = 0, 0
    with single_thread():
        for row in streams:
            audio = read_audio(row['path'])
            if len(audio) != row['samples'] or digest(audio) != row['original_audio_hash']:
                raise ValueError('Continuous audio changed after its provenance audit')
            events += count_events(starts_and_decisions(predictor, audio, stride), options['min_windows'], cooldown)
            total_samples += len(audio)
    hours = total_samples / RATE / 3600
    return {'status': 'measured', 'value': events / hours, 'events': events, 'hours': hours, 'recordings': len(streams),
            'window_ms': 1000, 'threshold': predictor.threshold, **options}


def confusion_plot(matrix, classes, path):
    fig, axis = plt.subplots(figsize=(9, 8), layout='constrained')
    ConfusionMatrixDisplay(np.asarray(matrix), display_labels=classes).plot(
        ax=axis, xticks_rotation=55, colorbar=False, cmap='Blues')
    with atomic_path(path) as temporary:
        fig.savefig(temporary, dpi=150)
    plt.close(fig)


def training_plots(out, names):
    for name in ('cnn', 'cnn_aug'):
        if name not in names:
            continue
        history = read_json(out / 'checkpoints' / name / 'history.json')
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout='constrained')
        for axis, metric in zip(axes, ('loss', 'accuracy')):
            for split, label in (('train', 'Train'), ('val', 'Validation')):
                axis.plot([row['epoch'] for row in history], [row[f'{split}_{metric}'] for row in history],
                          label=label, marker='o', markersize=2)
            axis.set(xlabel='Epoch', ylabel=metric.capitalize())
            axis.legend()
        path = 'training_curves.png' if name == 'cnn' else 'training_curves_aug.png'
        with atomic_path(out / 'evaluation' / path) as temporary:
            fig.savefig(temporary, dpi=150)
        plt.close(fig)


def evaluate(data, out, config, non_command_manifest=None):
    available = predictors(data, out)
    closed_set_task = 'unknown' not in data['classes']
    if closed_set_task and non_command_manifest:
        raise ValueError('Continuous false-accept evaluation requires a model with unknown and silence classes')
    if non_command_manifest and data['data_kind'] == 'synthetic_fixture':
        raise ValueError('Continuous-speech evaluation requires real-data provenance')
    streams = continuous_audio(non_command_manifest, data) if non_command_manifest else []
    validation_benchmarks = benchmark_models(data, out, config, available)
    test_x, test_y = split_features(data, out, 'test')
    results, comparison, prediction_rows = {}, [], []
    directory = out / 'evaluation'
    for name, predictor in available:
        with single_thread():
            probabilities = np.concatenate([predictor.probabilities(test_x[start:start + 64])
                                            for start in range(0, len(test_x), 64)])
        predicted = probabilities.argmax(axis=1)
        closed_set = classification_metrics(test_y, predicted, data['classes'])
        thresholded = None
        if not closed_set_task:
            operating_predictions, _ = classify(probabilities, data['classes'], predictor.threshold)
            thresholded = classification_metrics(test_y, operating_predictions, data['classes'])
        far = ({'status': 'not_measured', 'reason': 'Closed-set experiment with no open-set rejection evaluation'}
               if closed_set_task else false_accept_rate(predictor, streams, config['stream']))
        for entry, index, confidence in zip(data['splits']['test'], predicted, probabilities.max(axis=1)):
            prediction_rows.append({
                'model': name, 'manifest_row': entry['manifest_row'], 'source_path': entry['source_path'],
                'actual': entry['label'], 'prediction': data['classes'][index], 'confidence': float(confidence),
                'upstream_audio_flag': entry['manifest_metadata'].get('audio_flag'),
                'upstream_trimmed_seconds': entry['manifest_metadata'].get('duration_trimmed_s'),
            })
        meta = predictor.metadata
        latency = validation_benchmarks[name]
        result = {**closed_set, 'thresholded': thresholded, 'task': 'closed_set' if closed_set_task else 'keyword_spotting',
                  'classes': data['classes'], 'data_kind': data['data_kind'], 'model': name,
                  'model_signature': meta['signature'], 'split_signature': data['signature'],
                  'training_seconds': meta['training_seconds'], 'parameters': meta['parameters'],
                  'file_size_bytes': predictor.path.stat().st_size, 'latency': latency,
                  'threshold': predictor.threshold, 'false_accepts_per_hour': far}
        write_json(directory / f'{name}.json', result)
        confusion_plot(result['confusion_matrix'], data['classes'], directory / f'{name}_confusion.png')
        if thresholded:
            confusion_plot(thresholded['confusion_matrix'], data['classes'],
                           directory / f'{name}_thresholded_confusion.png')
        results[name] = result
        comparison.append({
            'model': name, 'source_model': meta.get('source_model'), 'data_kind': data['data_kind'],
            'accuracy': result['accuracy'], 'macro_f1': result['macro_f1'], 'weighted_f1': result['weighted_f1'],
            'thresholded_macro_f1': thresholded['macro_f1'] if thresholded else None, 'model_bytes': result['file_size_bytes'],
            'parameters': result['parameters'], 'training_s': result['training_seconds'],
            'cpu_median_ms': latency['model_only']['median_ms'], 'cpu_p95_ms': latency['model_only']['p95_ms'],
            'end_to_end_median_ms': latency['end_to_end']['median_ms'], 'end_to_end_p95_ms': latency['end_to_end']['p95_ms'],
            'false_accepts_per_hour': far.get('value'), 'false_accepts_status': far['status'],
        })
    write_csv(directory / 'comparison.csv', comparison, list(comparison[0]))
    write_json(directory / 'comparison.json', comparison)
    write_csv(directory / 'test_predictions.csv', prediction_rows, list(prediction_rows[0]))
    write_json(directory / 'error_analysis.json', error_analysis(results, prediction_rows, data['report']))
    training_plots(out, results)
    return results


def error_analysis(results, predictions, split_report):
    summaries = {}
    for name, metrics in results.items():
        labels = metrics['classes']
        confusions = [{'actual': actual, 'prediction': predicted, 'count': count}
                      for i, actual in enumerate(labels) for j, predicted in enumerate(labels)
                      if i != j and (count := metrics['confusion_matrix'][i][j])]
        by_audio_flag = {}
        correct_by_row = {}
        for row in predictions:
            if row['model'] != name:
                continue
            correct = row['actual'] == row['prediction']
            correct_by_row[row['manifest_row']] = correct
            flag = row['upstream_audio_flag'] or 'unavailable'
            group = by_audio_flag.setdefault(flag, {'clips': 0, 'errors': 0})
            group['clips'] += 1
            group['errors'] += int(not correct)
        summaries[name] = {
            'largest_confusions': sorted(confusions, key=lambda row: (-row['count'], row['actual'], row['prediction']))[:10],
            'lowest_recall': sorted(({'label': label, 'recall': row['recall'], 'support': row['support']}
                                     for label, row in metrics['per_class'].items()), key=lambda row: row['recall'])[:3],
            'by_upstream_audio_flag': by_audio_flag,
        }
        if name == 'cnn':
            unaugmented = correct_by_row
        if name == 'cnn_aug' and 'cnn' in results:
            summaries[name]['paired_vs_unaugmented'] = {
                'corrected': sum(correct and not unaugmented[index] for index, correct in correct_by_row.items()),
                'new_errors': sum(not correct and unaugmented[index] for index, correct in correct_by_row.items()),
            }
    return {'models': summaries, 'split_class_counts': {k: v['by_class'] for k, v in split_report['distribution'].items()}}
