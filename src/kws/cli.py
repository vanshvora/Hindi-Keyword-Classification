"""One CLI for staged workflows and full project runs."""

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

from .config import load_config, read_json, write_json
from .data import prepare_dataset
from .splitting import make_splits, verify_leakage

PROJECT = Path(__file__).resolve().parents[2]


@contextmanager
def run_lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.run.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt

            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError(f'Another pipeline process is using {out}') from error
        else:
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise ValueError(f'Another pipeline process is using {out}') from error
        yield


def parse(argv):
    parser = argparse.ArgumentParser(description='Hindi keyword spotting')
    stages = parser.add_subparsers(dest='stage', required=True)
    descriptions = {
        'pipeline': 'Run intake, splits, all experiments, quantization, and final evaluation',
        'validate': 'Validate local inputs and write coverage and rejection reports',
        'prepare': 'Validate and cache prepared clips',
        'split': 'Create and check speaker-independent split manifests',
        'train-baseline': 'Fit and select logistic regression using validation data',
        'train-cnn': 'Train the CNN or the augmented CNN',
        'quantize': 'Calibrate and export the validation-selected CNN in INT8',
        'benchmark': 'Measure CPU latency on validation clips',
        'evaluate': 'Run final held-out test evaluation and write plots and comparisons',
        'infer': 'Predict one WAV file',
    }
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument('--config', type=Path, help='Overrides for configs/default.json')
    base.add_argument('--out', type=Path, default=PROJECT / 'outputs' / 'run')
    base.add_argument('--data-root', type=Path, help='Delivered ZIP or directory')
    base.add_argument('--manifest', help='Manifest path relative to dataset root, or an absolute local path')
    base.add_argument('--extract-dir', type=Path, help='ZIP extraction cache directory')
    base.add_argument('--fixture', action='store_true', help=argparse.SUPPRESS)
    base.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    for stage, description in descriptions.items():
        aliases = ['predict'] if stage == 'infer' else []
        command = stages.add_parser(stage, aliases=aliases, parents=[base], help=description, description=description)
        if stage in ('pipeline', 'train-cnn'):
            command.add_argument('--resume', action='store_true', help='Resume from the last completed checkpoint epoch')
        if stage == 'train-cnn':
            command.add_argument('--augmented', action='store_true', help='Use training-only waveform and SpecAugment')
        if stage in ('pipeline', 'quantize'):
            command.add_argument('--onnx', action='store_true', help='Also export the selected FP32 CNN as ONNX')
        if stage in ('pipeline', 'evaluate'):
            command.add_argument('--non-command-manifest', type=Path, help='Independent continuous non-command speech')
        if stage == 'infer':
            command.add_argument('--wav', type=Path, required=True)
            command.add_argument('--model', choices=('baseline', 'cnn', 'cnn_aug', 'int8'), default='int8')
            command.add_argument('--model-path', type=Path, help='Use an arbitrary trusted exported model path')
            command.add_argument('--threshold', type=float, help='Override the validation-selected threshold')
            command.add_argument('--already-processed', action='store_true', help='Input is an exact canonical PCM16 clip')
    return parser.parse_args(argv)


def check_kind(data, fixture):
    if (data['data_kind'] == 'synthetic_fixture') != fixture:
        raise ValueError('Fixture artifact requires explicit --fixture and fixture provenance')


def run(args, config):
    stage, out = args.stage, args.out.resolve()
    if stage in ('infer', 'predict'):
        from threadpoolctl import threadpool_limits
        import torch

        from .inference import Predictor, model_path

        torch.set_num_threads(1)
        with threadpool_limits(limits=1):
            predictor = Predictor(args.model_path or model_path(out, args.model), args.fixture)
            result = predictor.predict(args.wav, args.threshold, args.already_processed)
        print(json.dumps(result, ensure_ascii=False))
        return result

    with run_lock(out):
        if stage in ('validate', 'prepare') or args.data_root or args.manifest:
            if not args.data_root:
                raise ValueError(f'{stage} requires --data-root and --manifest')
            prepared = prepare_dataset(args.data_root, args.manifest, out, config, args.fixture, args.extract_dir)
        else:
            if stage == 'pipeline' and not (out / 'prepared.json').is_file():
                raise ValueError('Supply --data-root and --manifest, or prepare this run directory first')
            prepared = read_json(out / 'prepared.json')
        check_kind(prepared, args.fixture)
        if stage in ('validate', 'prepare'):
            print(f"Prepared {prepared['report']['accepted_records']} clips. Report: {out / 'coverage.json'}")
            for blocker in prepared['report']['blockers']:
                print(f'Coverage blocker: {blocker}')
            return prepared['report']
        if list(config['labels']) != prepared['classes'] or config['audio'] != prepared['audio']:
            raise ValueError('Pass the same data configuration used for preparation or rerun prepare with the new settings')
        data = make_splits(prepared, out, config)
        verify_leakage([row for rows in data['splits'].values() for row in rows])
        if stage == 'split':
            print(f"Split report: {out / 'split_report.json'}")
            return data['report']
        write_json(out / 'run_config.json', config)

        if stage in ('pipeline', 'train-baseline'):
            from .baseline import train_baseline

            print('Training or loading the logistic regression baseline', flush=True)
            result = train_baseline(data, out, config)
        if stage in ('pipeline', 'train-cnn'):
            from .training import train_cnn

            if stage == 'pipeline':
                for augmented in (False, True):
                    print(f'Training or loading CNN, augmentation={augmented}', flush=True)
                    result = train_cnn(data, out, config, args.device, augmented, args.resume)
            else:
                result = train_cnn(data, out, config, args.device, args.augmented, args.resume)
        if stage in ('pipeline', 'quantize'):
            from .quantization import quantize_model

            print('Exporting or loading the validation-selected INT8 CNN', flush=True)
            result = quantize_model(data, out, config, args.onnx)
        if stage in ('pipeline', 'evaluate'):
            from .evaluation import evaluate

            print('Evaluating on the held-out test split', flush=True)
            result = evaluate(data, out, config, args.non_command_manifest)
            print(f"Comparison: {out / 'evaluation' / 'comparison.csv'}")
        if stage == 'benchmark':
            from .evaluation import benchmark_models

            result = benchmark_models(data, out, config)
        return result


def main(argv=None):
    args = parse(argv)
    return run(args, load_config(args.config))


def entrypoint():
    import sys

    try:
        main()
    except (ValueError, OSError) as error:
        print(f'Error: {error}', file=sys.stderr)
        raise SystemExit(2) from error
