"""Local manifest intake, clip preparation, and coverage reports."""

import csv
import hashlib
import json
import shutil
import stat
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from scipy.io import wavfile

from .audio import RATE, AudioRejected, decode_audio, digest, mono_resample, pcm, prepare
from .config import atomic_path, clean_label, fingerprint, label_aliases, read_json, write_json

PREPARATION_VERSION = 5
FIXTURE_MARKER = '.kws-test-fixture'
IDENTITY_FIELDS = ('speaker_id', 'source_id', 'source_group', 'audio_hash', 'original_audio_hash', 'file_hash')


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def inside(root, value):
    path = Path(str(value).replace('\\', '/'))
    if path.is_absolute() or path.drive or '..' in path.parts:
        raise ValueError('Path must be relative to the configured root and cannot contain ..')
    candidate = (root / path).resolve()
    if not candidate.is_relative_to(root.resolve()):
        raise ValueError('Path resolves outside the configured root')
    return candidate


def open_dataset(source, extract_dir):
    source = Path(source).resolve()
    if source.is_dir():
        return source
    if source.suffix.lower() != '.zip' or not source.is_file():
        raise ValueError(f'Expected a dataset directory or ZIP file: {source}')
    extract_dir.mkdir(parents=True, exist_ok=True)
    target = extract_dir / file_digest(source)
    if (target / '.extraction-complete').is_file():
        return target
    with tempfile.TemporaryDirectory(dir=extract_dir) as temp:
        staging = Path(temp) / 'dataset'
        staging.mkdir()
        with zipfile.ZipFile(source) as archive:
            seen = set()
            for entry in archive.infolist():
                name = entry.filename.replace('\\', '/')
                parts = PurePosixPath(name).parts
                if (not parts or name.startswith('/') or
                        any(part == '..' or ':' in part or part.endswith((' ', '.')) for part in parts)
                        or stat.S_ISLNK(entry.external_attr >> 16)):
                    raise ValueError(f'Unsafe ZIP member: {entry.filename}')
                path = inside(staging, name)
                identity = str(path.relative_to(staging)).casefold()
                if identity in seen or path == staging / '.extraction-complete':
                    raise ValueError(f'Duplicate or reserved ZIP member: {entry.filename}')
                seen.add(identity)
                if entry.is_dir():
                    path.mkdir(parents=True, exist_ok=True)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(entry) as original, path.open('xb') as destination:
                        shutil.copyfileobj(original, destination)
        (staging / '.extraction-complete').touch()
        try:
            staging.rename(target)
        except OSError:
            if not (target / '.extraction-complete').is_file():
                raise
    return target


def manifest_rows(path, key=None):
    path = Path(path)
    if path.suffix.lower() == '.csv':
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
                raise ValueError('CSV must contain unique column headers')
            rows = list(reader)
        if any(None in row for row in rows):
            raise ValueError('CSV row contains more fields than its header')
        return rows
    if path.suffix.lower() == '.json':
        rows = read_json(path)
        if key:
            if not isinstance(rows, dict) or key not in rows:
                raise ValueError(f'JSON manifest has no {key!r} array')
            rows = rows[key]
        if isinstance(rows, list) and all(isinstance(row, dict) for row in rows):
            return rows
    raise ValueError('Manifest must be a CSV or a JSON array of records (optionally under manifest_key)')


def field(row, column):
    value = row.get(column)
    if value is None:
        return ''
    if isinstance(value, (list, dict, bool)):
        raise ValueError(f'Manifest field {column!r} must be text or numeric')
    return str(value).strip()


def resolve_manifest(root, manifest):
    if not manifest:
        raise ValueError('Supply --manifest with a CSV or JSON path')
    manifest = Path(manifest)
    if manifest.is_absolute() or manifest.is_file():
        return manifest.resolve()
    return inside(root, manifest)


def guard_fixture(root, manifest, fixture):
    markers = (root / FIXTURE_MARKER).is_file() or any(root.rglob(FIXTURE_MARKER))
    markers |= any((parent / FIXTURE_MARKER).is_file() for parent in (*root.parents, *manifest.parents))
    if markers != fixture:
        raise ValueError('Synthetic fixture data requires a fixture marker and explicit --fixture')


def inventory(raw_rows, columns, audio_root):
    hashes = {}
    for row in raw_rows:
        try:
            path = inside(audio_root, field(row, columns['path']))
            if path.is_file() and path not in hashes:
                hashes[path] = file_digest(path)
        except (ValueError, OSError):
            continue
    return hashes


def adapt(row, index, config, aliases):
    columns = config['columns']
    result = {key: field(row, columns.get(key)) for key in
              ('path', 'speaker', 'label', 'source', 'group', 'start', 'end', 'status', 'processed', 'split', 'class')}
    if columns.get('source_parts'):
        parts = [field(row, name) for name in columns['source_parts']]
        result['source'] = json.dumps(parts, ensure_ascii=False, separators=(',', ':')) if all(parts) else ''
    for key in ('path', 'speaker', 'label', 'source'):
        if not result[key]:
            raise AudioRejected(f'missing_{key}')
    if config.get('accepted_statuses') is not None and result['status'] not in config['accepted_statuses']:
        reason = config.get('status_rejection_reasons', {}).get(result['status'], 'upstream_status_excluded')
        raise AudioRejected(reason)
    if clean_label(result['label']) in config.get('excluded_labels', []):
        raise AudioRejected('excluded_command_scope')
    if result['class'] in config.get('excluded_manifest_classes', []):
        raise AudioRejected('excluded_manifest_class')
    if config.get('preserve_splits') and result['split'] not in ('train', 'val', 'validation', 'test'):
        raise AudioRejected('invalid_or_missing_split')
    label = aliases.get(clean_label(result['label']))
    if label is None:
        raise AudioRejected('unmapped_label')
    processed = config['already_processed']
    if result['processed']:
        if result['processed'].lower() not in {'true', 'false', '1', '0', 'yes', 'no'}:
            raise AudioRejected('invalid_processed_flag')
        processed = result['processed'].lower() in {'true', '1', 'yes'}
    return {
        'manifest_row': index, 'source_path': result['path'], 'speaker_id': result['speaker'],
        'label': label, 'source_id': result['source'], 'source_group': result['group'],
        'start_s': result['start'], 'end_s': result['end'], 'already_processed': processed,
        'original_split': result['split'], 'manifest_metadata': row,
    }


def process(row, source, clip_dir, options):
    original, rate, canonical = decode_audio(source)
    full_audio = mono_resample(original, rate)
    row['original_audio_hash'] = digest(full_audio)
    start, end = row['start_s'], row['end_s']
    processed = row['already_processed']
    if start or end:
        if processed:
            raise AudioRejected('processed_clip_cannot_have_crop_offsets')
        try:
            first, last = round(float(start) * rate), round(float(end) * rate)
        except (ValueError, OverflowError) as error:
            raise AudioRejected('invalid_crop_offsets') from error
        if not 0 <= first < last <= len(original):
            raise AudioRejected('crop_outside_recording')
        original = original[first:last]
        row['start_s'], row['end_s'] = float(start), float(end)
        audio = mono_resample(original, rate)
    else:
        audio = full_audio
    if (abs(original) >= .999).mean() > options['clipping_fraction']:
        raise AudioRejected('clipping')
    if processed and not canonical:
        raise AudioRejected('expected_16khz_mono_pcm16_wav')
    clip = prepare(audio, row['label'] == 'silence', options, preserve=processed)
    if (abs(clip) >= .999).mean() > options['clipping_fraction']:
        raise AudioRejected('clipping_after_resample')
    clip_hash = digest(clip)
    if processed:
        row.update(audio_hash=clip_hash, path=row['source_path'], storage='original')
        return
    destination = clip_dir / f'{clip_hash}.wav'
    try:
        samples, verified_rate, verified_format = decode_audio(destination) if destination.is_file() else (None, 0, False)
        matches = verified_format and verified_rate == RATE and len(samples) == RATE and digest(samples) == clip_hash
    except AudioRejected:
        matches = False
    if not matches:
        with atomic_path(destination) as temporary:
            wavfile.write(temporary, RATE, pcm(clip))
    row.update(audio_hash=clip_hash, path=f'clips/{destination.name}', storage='prepared')


def diversify(rows, config, rejections):
    limits = config['coverage']
    by_label = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_label[row['label']][row['speaker_id']].append(row)
    selected = []
    for label in config['labels']:
        speakers = by_label[label]
        seed = config['seed']
        ordered = sorted(speakers, key=lambda speaker: fingerprint([seed, label, speaker]))
        for speaker in ordered:
            speakers[speaker].sort(key=lambda row: (not row['already_processed'],
                                                     fingerprint([seed, row['source_id'], row['audio_hash']])))
        cap = limits['cap'] if label not in config['non_commands'] else max(map(len, speakers.values()), default=0)
        target = limits['target_clips'] if label not in config['non_commands'] else float('inf')
        count = 0
        for position in range(max(map(len, speakers.values()), default=0)):
            for speaker in ordered:
                if position >= len(speakers[speaker]):
                    continue
                row = speakers[speaker][position]
                if position >= cap or count >= target:
                    rejections.append(rejection(row, 'speaker_cap' if position >= cap else 'class_target_cap'))
                else:
                    selected.append(row)
                    count += 1
    return selected


def rejection(row, reason):
    keys = ('manifest_row', 'source_path', 'source_id', 'speaker_id', 'label', 'original_split')
    return {**{key: row.get(key) for key in keys}, 'reason': reason}


def deduplicate(rows, rejections):
    labels_by_hash = defaultdict(set)
    priority = {'test': 0, 'validation': 1, 'val': 1, 'train': 2}
    for row in sorted(rows, key=lambda item: (priority.get(item['original_split'], 3),
                                               item['source_path'], item['manifest_row'])):
        labels_by_hash[row['audio_hash']].add(row['label'])
    source_labels, clips = set(), set()
    valid = []
    for row in rows:
        source_label = (row['source_id'], row['label'])
        clip_hash = row['audio_hash']
        if len(labels_by_hash[clip_hash]) > 1:
            reason = 'conflicting_labels_for_identical_audio'
        elif source_label in source_labels:
            reason = 'duplicate_source_for_label'
        elif clip_hash in clips:
            reason = 'duplicate_audio'
        else:
            source_labels.add(source_label)
            clips.add(clip_hash)
            valid.append(row)
            continue
        rejections.append(rejection(row, reason))
    return valid


def coverage_report(rows, config):
    counts = defaultdict(Counter)
    by_speaker = defaultdict(Counter)
    for row in rows:
        counts[row['label']][row['speaker_id']] += 1
        by_speaker[row['speaker_id']][row['label']] += 1
    limits = config['coverage']
    classes, blockers = {}, []
    for label in config['labels']:
        speakers = counts[label]
        total = sum(speakers.values())
        command = label not in config['non_commands']
        clip_min = limits['min_clips' if command else 'min_non_command_clips']
        speaker_min = limits['min_speakers' if command else 'min_non_command_speakers']
        passes = total >= clip_min and len(speakers) >= speaker_min
        classes[label] = {'clips': total, 'speakers': len(speakers), 'meets_minimum': passes,
                          'reaches_target_range': total >= limits['target_min_clips'] if command else None}
        if not passes:
            action = 'supply eligible clips or explicitly remove this command from labels' if command else 'supply independently sourced clips'
            blockers.append(f'{label}: {total}/{clip_min} clips and {len(speakers)}/{speaker_min} speakers. {action}')
    return {'by_class': classes, 'by_speaker': by_speaker, 'blockers': blockers}


def prepare_dataset(source, manifest, out, config, fixture=False, extract_dir=None):
    extract_dir = Path(extract_dir).resolve() if extract_dir else out / 'extracted'
    if config.get('delivery') == 'indicvoices_parts':
        from .delivery import audit_delivery, extract_delivery

        root = extract_delivery(source, extract_dir)
        audit_delivery(root, out)
        manifest = manifest or 'metadata.csv'
    else:
        root = open_dataset(source, extract_dir)
    manifest = resolve_manifest(root, manifest)
    guard_fixture(root, manifest, fixture)
    data_kind = 'synthetic_fixture' if fixture else 'real_data'
    columns = config['columns']
    raw_rows = manifest_rows(manifest, config['manifest_key'])
    required = {columns[key] for key in ('path', 'speaker', 'label')}
    required.update(columns.get('source_parts') or [columns['source']])
    if config.get('preserve_splits'):
        required.add(columns['split'])
    if config.get('accepted_statuses') is not None:
        required.add(columns['status'])
    if config.get('excluded_manifest_classes'):
        required.add(columns['class'])
    if raw_rows and (missing := required.difference(set().union(*(row.keys() for row in raw_rows)))):
        raise ValueError(f'Manifest is missing mapped fields: {", ".join(sorted(missing))}')
    audio_root = inside(root, config['audio_root'])
    hashes = inventory(raw_rows, columns, audio_root)
    settings = {key: config.get(key) for key in ('columns', 'manifest_key', 'audio_root',
                'already_processed', 'audio', 'coverage', 'non_commands', 'seed', 'accepted_statuses',
                'status_rejection_reasons', 'excluded_labels', 'excluded_manifest_classes', 'preserve_splits')}
    signature = fingerprint([PREPARATION_VERSION, data_kind, list(config['labels'].items()), settings,
                             file_digest(manifest), sorted((p.relative_to(root).as_posix(), h) for p, h in hashes.items())])
    artifact = out / 'prepared.json'
    if artifact.is_file():
        saved = read_json(artifact)
        if saved['data_kind'] != data_kind:
            raise ValueError('This output directory belongs to a different data kind')
        if (saved['signature'] == signature and (out / 'accepted_manifest.csv').is_file()
                and (out / 'rejections.csv').is_file() and (out / 'coverage.json').is_file()
                and all(((audio_root if row['storage'] == 'original' else out) / row['path']).is_file()
                        for row in saved['rows'])):
            if saved['audio_root'] != str(audio_root):
                saved['audio_root'] = str(audio_root)
                write_json(artifact, saved)
            return saved
    aliases = label_aliases(config)
    candidates, rejections = [], []
    for index, raw in enumerate(raw_rows, 1):
        row = {'manifest_row': index}
        try:
            row = adapt(raw, index, config, aliases)
            source_path = inside(audio_root, row['source_path'])
            if source_path not in hashes:
                raise AudioRejected('missing_or_unreadable_file')
            row['file_hash'] = hashes[source_path]
            process(row, source_path, out / 'clips', config['audio'])
            candidates.append(row)
        except (ValueError, OSError) as error:
            if 'source_path' not in row:
                source_id = raw.get(columns['source'])
                if columns.get('source_parts'):
                    parts = [raw.get(name) for name in columns['source_parts']]
                    source_id = json.dumps(parts, ensure_ascii=False, separators=(',', ':')) if all(parts) else None
                row.update(source_path=raw.get(columns['path']), speaker_id=raw.get(columns['speaker']),
                           label=raw.get(columns['label']), source_id=source_id,
                           original_split=raw.get(columns.get('split')))
            rejections.append(rejection(row, str(error)))
    rows = diversify(deduplicate(candidates, rejections), config, rejections)
    report = coverage_report(rows, config)
    report.update(manifest_records=len(raw_rows), accepted_records=len(rows), rejected_records=len(rejections),
                  accepted_speakers=len({row['speaker_id'] for row in rows}), data_kind=data_kind,
                  rejections_by_reason=Counter(row['reason'] for row in rejections))
    payload = {'signature': signature, 'data_kind': data_kind, 'classes': list(config['labels']),
               'audio': config['audio'], 'audio_root': str(audio_root), 'rows': rows, 'report': report}
    write_csv(out / 'accepted_manifest.csv', rows, MANIFEST_COLUMNS)
    write_csv(out / 'rejections.csv', rejections, ['manifest_row', 'source_path', 'source_id',
                                                  'speaker_id', 'label', 'original_split', 'reason'])
    write_json(out / 'coverage.json', report)
    write_json(artifact, payload)
    return payload


MANIFEST_COLUMNS = ['manifest_row', 'path', 'storage', 'label', 'speaker_id', 'source_id', 'source_group',
                    'source_path', 'start_s', 'end_s', 'audio_hash', 'original_audio_hash', 'file_hash',
                    'original_split', 'split']


def write_csv(path, rows, columns):
    with atomic_path(path) as temporary, temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


# Existing callers import split_rows from this module.
def split_rows(rows, classes, seed):
    from .splitting import split_rows as assign

    return assign(rows, classes, seed)
