import csv
import importlib.util
import json
import wave
import zipfile
from pathlib import Path

import numpy as np
import pytest


def fixture(root: Path):
    rng = np.random.default_rng(1234)
    root.mkdir()
    (root / '.kws-test-fixture').touch()
    columns = ['file', 'who', 'label', 'ref']
    with (root / 'input.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for speaker in range(8):
            for label, tone in [('haan', 250), ('nahin', 430), ('unknown', 670), ('silence', 0)]:
                filename = f'{speaker}_{label}.wav'
                audio = rng.normal(0, .0005, 16000)
                if tone:
                    audio[3000:13000] += .15 * np.sin(np.arange(10000) * 2 * np.pi * tone / 16000)
                with wave.open(str(root / filename), 'wb') as clip:
                    clip.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                    clip.writeframes((audio * 32767).astype('<i2').tobytes())
                writer.writerow(dict(zip(columns, [filename, f's{speaker}', label, filename])))
    return root / 'input.csv'


def test_logmel_dimensions_and_audio_rejection():
    from kws.audio import AudioRejected, features, prepare

    assert features(np.zeros(16000, dtype=np.float32)).shape == (40, 98)
    with pytest.raises(AudioRejected, match='speech_exceeds_window'):
        prepare(np.full(24000, .2), False, {})
    with pytest.raises(AudioRejected, match='excessive_silence'):
        prepare(np.zeros(16000), False, {})
    padded_speech = np.zeros(160000)
    padded_speech[75000:85000] = .2
    with pytest.raises(AudioRejected, match='silence_label_has_excess_energy'):
        prepare(padded_speech, silence=True)


def test_stereo_resampling_and_clipping(tmp_path):
    from scipy.io.wavfile import write
    from kws.audio import AudioRejected, features, prepare, read_audio

    path = tmp_path / 'stereo.wav'
    tone = .2 * np.sin(np.arange(12000) * 2 * np.pi * 400 / 24000)
    channels = (np.stack((tone, tone / 2), axis=1) * 32767).astype(np.int16)
    write(path, 24000, channels)
    mono = read_audio(path)
    assert mono.shape == (8000,)
    assert features(prepare(mono)).shape == (40, 98)
    channels[:, 0] = -32768
    write(path, 24000, channels)
    with pytest.raises(AudioRejected, match='clipping'):
        read_audio(path, clipping_fraction=.001)


def test_connected_groups_prevent_source_and_speaker_leakage():
    from kws.data import split_rows
    from kws.splitting import verify_leakage

    rows = [{'speaker_id': f's{i}', 'source_id': f'u{i}', 'audio_hash': f'h{i}', 'label': 'haan'}
            for i in range(12)]
    rows[1]['source_id'] = 'u0'
    rows[2]['speaker_id'] = 's1'
    splits, report = split_rows(rows, ['haan'], 12)
    assert len(splits) == 3
    assert len({row['split'] for row in rows[:3]}) == 1
    assert report['leakage_free']
    rows[2]['split'] = 'test' if rows[0]['split'] != 'test' else 'train'
    with pytest.raises(ValueError, match='leakage'):
        verify_leakage(rows)


def test_full_pipeline_and_resume(tmp_path):
    from kws.cli import main

    root = tmp_path / 'fixture'
    manifest = fixture(root)
    config = tmp_path / 'config.json'
    config.write_text(json.dumps({'labels': {'haan': [], 'nahin': [], 'unknown': [], 'silence': []},
                                 'columns': {'path': 'file', 'speaker': 'who', 'label': 'label', 'source': 'ref'},
                                 'coverage': {'min_clips': 3, 'min_speakers': 3},
                                 'training': {'epochs': 1, 'batch_size': 8},
                                 'benchmark': {'warmup': 1, 'runs': 2}}), encoding='utf-8')
    out = tmp_path / 'fixture_run'
    args = ['--config', str(config), '--out', str(out), '--data-root', str(root),
            '--manifest', str(manifest), '--device', 'cpu']
    with pytest.raises(ValueError, match='fixture'):
        main(['pipeline', *args])
    optional = ['--onnx'] if importlib.util.find_spec('onnx') else []
    main(['validate', *args, '--fixture'])
    cached = ['--config', str(config), '--out', str(out), '--device', 'cpu', '--fixture']
    main(['pipeline', *cached, *optional])
    for name in ('baseline', 'cnn', 'cnn_aug', 'int8'):
        metrics = json.loads((out / 'evaluation' / f'{name}.json').read_text())
        assert metrics['data_kind'] == 'synthetic_fixture'
        assert metrics['false_accepts_per_hour']['status'] == 'not_measured'
        assert 'macro_f1' in metrics
    assert 'quantized::conv2d' in json.loads((out / 'models' / 'int8_export.json').read_text())['graph']
    assert (out / 'evaluation' / 'training_curves.png').is_file()
    assert (out / 'evaluation' / 'training_curves_aug.png').is_file()
    if optional:
        import onnx
        from onnx.reference import ReferenceEvaluator

        import torch
        from kws.model import load_torchscript

        artifact = next((out / 'models').glob('*.onnx'))
        experiment, _ = load_torchscript(artifact.with_suffix('.pt'))
        sample = np.zeros((2, 1, 40, 98), dtype=np.float32)
        logits = ReferenceEvaluator(onnx.load(artifact)).run(None, {'logmel': sample})[0]
        with torch.inference_mode():
            np.testing.assert_allclose(logits, experiment(torch.from_numpy(sample)).numpy(), atol=1e-5)
    config_data = json.loads(config.read_text())
    config_data['training']['epochs'] = 2
    config.write_text(json.dumps(config_data), encoding='utf-8')
    main(['train-cnn', *args, '--fixture', '--resume'])
    assert len(json.loads((out / 'checkpoints' / 'history.json').read_text())) == 2
    result = main(['infer', *args, '--fixture', '--wav', str(root / '0_haan.wav'), '--model', 'cnn'])
    assert result['label'] in {'haan', 'nahin', 'unknown', 'silence'}


def test_zip_json_unicode_and_preprocessed_pcm(tmp_path):
    from kws.config import load_config
    from kws.data import prepare_dataset

    root = tmp_path / 'samples'
    fixture(root)
    archive = tmp_path / 'delivery.zip'
    wav = root / '0_haan.wav'
    row = {'clip': 'clips/sample.wav', 'voice': 'speaker-0', 'word': 'हां', 'record': 'utt0',
           'parent': 'recording-1', 'status': 'accepted'}
    with zipfile.ZipFile(archive, 'w') as package:
        package.writestr('delivery/.kws-test-fixture', '')
        package.write(wav, 'delivery/clips/sample.wav')
        package.writestr('delivery/records.json', json.dumps({'samples': [row, row, {**row, 'status': 'skip'}]}))
    config_path = tmp_path / 'adapter.json'
    config_path.write_text(json.dumps({
        'audio_root': 'delivery', 'manifest_key': 'samples', 'already_processed': True,
        'accepted_statuses': ['accepted'],
        'columns': {'path': 'clip', 'speaker': 'voice', 'label': 'word',
                    'source': 'record', 'group': 'parent', 'status': 'status'},
    }))
    out = tmp_path / 'outputs'
    result = prepare_dataset(archive, 'delivery/records.json', out, load_config(config_path), fixture=True)
    accepted, = result['rows']
    assert accepted['label'] == 'haan'
    assert accepted['source_group'] == 'recording-1'
    extracted = Path(result['audio_root']) / accepted['path']
    assert accepted['storage'] == 'original'
    assert wav.read_bytes() == extracted.read_bytes()
    assert result['report']['rejections_by_reason'] == {'duplicate_source_for_label': 1, 'upstream_status_excluded': 1}
    assert not result['report']['by_class']['silence']['meets_minimum']


def test_multipart_closed_set_preserves_splits_and_original_wavs(tmp_path):
    import io

    from kws.cli import main
    from kws.delivery import PARTS
    from kws.scoring import classify, select_threshold
    from kws.splitting import supplied_splits

    root = tmp_path / 'clips_fixture'
    fixture(root)
    archive = tmp_path / 'delivery.zip'
    records = [{'clip_file': f'clips/spk{i}/clip.wav', 'speaker_id': f's{i}', 'word_key': 'haan',
                'class': 'command', 'needs_alignment': 'yes' if i == 3 else 'no',
                'tier': 'embedded' if i == 3 else 'standalone', 'split': split,
                'shard': 'train.parquet', 'row_group': '1', 'row_index': str(i), 'audio_flag': 'ok'}
               for i, split in enumerate(('train', 'val', 'test', 'train'))]

    def csv_bytes(rows):
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(rows)
        return stream.getvalue().encode()

    with zipfile.ZipFile(archive, 'w') as outer:
        outer.writestr('delivery/metadata.csv', csv_bytes(records))
        for i, (part, record) in enumerate(zip(PARTS, records)):
            binary = io.BytesIO()
            with zipfile.ZipFile(binary, 'w') as inner:
                inner.write(root / f'{i}_haan.wav', record['clip_file'])
                inner.writestr(f'metadata_part{i+1}of4.csv', csv_bytes([record]))
                if i == 0:
                    inner.writestr('.kws-test-fixture', '')
            outer.writestr(f'delivery/{part}', binary.getvalue())
    config = tmp_path / 'delivery.json'
    production = Path(__file__).resolve().parents[1] / 'configs' / 'indicvoices_closed_set.json'
    settings = json.loads(production.read_text(encoding='utf-8'))
    settings.update(labels={'haan': ['हाँ']}, coverage={'min_clips': 3, 'min_speakers': 3})
    config.write_text(json.dumps(settings), encoding='utf-8')
    out = tmp_path / 'run'
    common = ['--out', str(out), '--config', str(config), '--fixture']
    report = main(['validate', '--data-root', str(archive), *common])
    assert report['accepted_records'] == 3
    assert report['rejections_by_reason'] == {'needs_alignment': 1}
    split_report = main(['split', *common])
    assert split_report['method'] == 'supplied'
    assert split_report['assignments_changed'] == 0
    assert all(data['clips'] == 1 for data in split_report['distribution'].values())
    payload = json.loads((out / 'prepared.json').read_text(encoding='utf-8'))
    assert payload['rows'][0]['source_id'].startswith('["train.parquet","1",')
    assert all(row['storage'] == 'original' for row in payload['rows'])
    assert json.loads((out / 'delivery_audit.json').read_text())['part_manifests_match_shared_metadata']
    assert (out / 'alignment_pending.csv').is_file()
    rows = payload['rows']
    rows[1]['speaker_id'] = rows[0]['speaker_id']
    with pytest.raises(ValueError, match='leakage'):
        supplied_splits(rows, ['haan'])
    probabilities = np.array([[.45, .55]])
    decisions, rejected = classify(probabilities, ['haan', 'nahin'], None)
    assert decisions.tolist() == [1] and not rejected.any()
    assert select_threshold(probabilities, [1], ['haan', 'nahin'], [.9])['threshold'] is None


def test_continuous_event_count_and_provenance(tmp_path):
    from kws.evaluation import continuous_audio, count_events, false_accept_rate

    assert count_events(enumerate([False, True, True, True, False, True, True, False, True, True]), 2, 5) == 2
    root = tmp_path / 'samples'
    fixture(root)
    from scipy.io.wavfile import read, write

    _, waveform = read(root / '0_haan.wav')
    write(root / 'long.wav', 16000, np.tile(waveform, 3))
    manifest = root / 'streams.csv'
    manifest.write_text('path,speaker_id,source_id\nlong.wav,shared,recording\n', encoding='utf-8')
    data = {'splits': {'train': [{'speaker_id': 'shared', 'source_id': 'elsewhere'}]}}
    with pytest.raises(ValueError, match='overlaps'):
        continuous_audio(manifest, data)
    manifest.write_text('path,speaker_id,source_id\nlong.wav,independent,recording\n', encoding='utf-8')
    streams = continuous_audio(manifest, data)
    assert streams[0]['samples'] == 48000

    class AlwaysAccept:
        metadata = {'audio': {}}
        classes = ['haan', 'unknown', 'silence']
        threshold = .5

        @staticmethod
        def probabilities(mels):
            return np.tile([.8, .1, .1], (len(mels), 1))

    result = false_accept_rate(AlwaysAccept(), streams, {'stride_ms': 100, 'min_windows': 2, 'cooldown_ms': 500})
    assert result['events'] == 1
    assert result['hours'] == 3 / 3600
