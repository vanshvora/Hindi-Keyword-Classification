"""Integration and audit for the four-part IndicVoices delivery."""

import hashlib
import shutil
import tempfile
import wave
from collections import Counter, defaultdict
from pathlib import Path

from .config import write_json
from .data import file_digest, inside, manifest_rows, open_dataset, write_csv

PARTS = tuple(f'hindi_kws_dataset_part{number}of4.zip' for number in range(1, 5))
SOURCE_COLUMNS = ('shard', 'row_group', 'row_index')


def extract_delivery(source, extract_dir):
    """Merge WAV paths and retain the four sets of accompanying documents."""
    outer = open_dataset(source, extract_dir)
    part_sets = sorted(outer.rglob(PARTS[0]))
    if not part_sets and (outer / 'metadata.csv').is_file() and (outer / 'clips').is_dir():
        return outer
    if len(part_sets) != 1:
        raise ValueError('Expected exactly one four-part IndicVoices delivery in the archive')
    delivery = part_sets[0].parent
    parts = [delivery / name for name in PARTS]
    if not all(part.is_file() for part in parts) or not (delivery / 'metadata.csv').is_file():
        raise ValueError('Delivery must contain all four audio ZIPs and the shared metadata.csv')
    archive_key = outer.name if Path(source).is_file() else hashlib.sha256(
        ''.join(file_digest(path) for path in [*parts, delivery / 'metadata.csv']).encode()).hexdigest()
    merged = extract_dir / f'indicvoices-{archive_key}'
    if (merged / '.extraction-complete').is_file():
        return merged.resolve()
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=extract_dir) as work:
        workspace = Path(work)
        staged = workspace / 'dataset'
        staged.mkdir()
        for name in ('metadata.csv', 'README.md'):
            path = delivery / name
            if path.is_file():
                shutil.copy2(path, staged / name)
        for index, part in enumerate(parts, 1):
            unpacked = open_dataset(part, workspace / 'parts')
            for path in sorted(unpacked.rglob('*')):
                if not path.is_file() or path.name == '.extraction-complete':
                    continue
                relative = path.relative_to(unpacked)
                if path.suffix.lower() == '.wav':
                    if relative.parts[0] != 'clips':
                        raise ValueError(f'WAV path outside clips/: {relative}')
                    target = staged / relative
                else:
                    target = staged / 'provenance' / f'part{index}' / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError(f'Duplicate WAV path across delivery parts: {relative}')
                path.rename(target)
        (staged / '.extraction-complete').touch()
        try:
            staged.rename(merged)
        except OSError:
            if not (merged / '.extraction-complete').is_file():
                raise
    return merged.resolve()


def split_overlaps(rows, identify):
    splits = defaultdict(set)
    for row in rows:
        value = identify(row)
        if value:
            splits[value].add(row['split'])
    return sum(len(group) > 1 for group in splits.values())


def audit_delivery(root, out):
    rows = manifest_rows(root / 'metadata.csv')
    formats, malformed, by_digest = Counter(), [], defaultdict(list)
    waves = sorted((root / 'clips').rglob('*.wav'))
    digests = {}
    for path in waves:
        name = path.relative_to(root).as_posix()
        try:
            with wave.open(str(path), 'rb') as clip:
                fmt = (clip.getframerate(), clip.getnchannels(), clip.getsampwidth(),
                       clip.getnframes(), clip.getcomptype())
                audio = clip.readframes(clip.getnframes())
                if not audio or len(audio) != fmt[1] * fmt[2] * fmt[3]:
                    raise ValueError('empty or incomplete PCM frame data')
        except (OSError, ValueError, EOFError, wave.Error) as error:
            malformed.append({'path': name, 'reason': str(error)})
            continue
        formats[fmt] += 1
        digests[name] = fmt, hashlib.sha256(audio).hexdigest()
        by_digest[digests[name]].append(name)

    paths = [row['clip_file'] for row in rows]
    metadata = {row['clip_file']: row for row in rows}
    wav_paths = {path.relative_to(root).as_posix() for path in waves}
    duplicates = []
    for identical in by_digest.values():
        if len(identical) < 2:
            continue
        duplicates.append([{'path': path, **{key: metadata.get(path, {}).get(key) for key in
                           ('word_key', 'split', 'needs_alignment', *SOURCE_COLUMNS)}} for path in identical])
    by_split = defaultdict(list)
    for row in rows:
        by_split[row['split']].append(row)
    standalone = [row for row in rows if row['needs_alignment'] == 'no']
    pending = [row for row in rows if row['needs_alignment'] == 'yes']
    part_manifests = sorted((root / 'provenance').glob('*/metadata_part*.csv'))
    part_rows = [row for path in part_manifests for row in manifest_rows(path)]
    part_matches = bool(part_manifests) and len(part_rows) == len(rows) and all(
        metadata.get(row['clip_file']) == row for row in part_rows) and len({row['clip_file'] for row in part_rows}) == len(rows)
    logged_manifest = root / 'provenance' / 'part1' / 'manifest.csv'
    candidate_audit = None
    if logged_manifest.is_file():
        candidates = manifest_rows(logged_manifest)
        identity_columns = ('word_key', *SOURCE_COLUMNS)
        delivered = {tuple(row[key] for key in identity_columns) for row in rows}
        missing_extracted = [{key: row[key] for key in identity_columns} for row in candidates
                             if row['status'] == 'extracted' and tuple(row[key] for key in identity_columns) not in delivered]
        candidate_audit = {'rows': len(candidates), 'statuses': Counter(row['status'] for row in candidates),
                           'marked_extracted_without_delivered_clip': missing_extracted}
    report = {
        'manifest_rows': len(rows), 'audio_files': len(waves), 'audio_bytes': sum(path.stat().st_size for path in waves),
        'unique_speakers': len({row['speaker_id'] for row in rows if row['speaker_id']}),
        'input_tier_counts': Counter(row['tier'] for row in rows),
        'alignment_counts': Counter(row['needs_alignment'] for row in rows),
        'audio_flag_counts': Counter(row['audio_flag'] for row in rows),
        'standalone_by_word_key': Counter(row['word_key'] for row in standalone),
        'standalone_unknown': sum(row['class'] == 'unknown' for row in standalone),
        'standalone_silence': sum(row['class'] == 'silence' for row in standalone),
        'splits': {name: {'clips': len(members), 'speakers': len({row['speaker_id'] for row in members})}
                   for name, members in by_split.items()},
        'formats': [{'rate_hz': rate, 'channels': channels, 'bytes_per_sample': width, 'frames': frames,
                     'duration_seconds': frames / rate, 'compression': codec, 'clips': count}
                    for (rate, channels, width, frames, codec), count in sorted(formats.items())],
        'unreadable_wavs': malformed, 'missing_wavs': sorted(set(paths) - wav_paths),
        'unlisted_wavs': sorted(wav_paths - set(paths)), 'duplicate_paths_in_metadata': len(paths) - len(set(paths)),
        'speaker_overlap_groups': split_overlaps(rows, lambda row: row['speaker_id']),
        'source_overlap_groups': split_overlaps(rows, lambda row: tuple(row[key] for key in SOURCE_COLUMNS)),
        'pcm_overlap_groups': split_overlaps(rows, lambda row: digests.get(row['clip_file'])),
        'duplicate_pcm_groups': duplicates, 'part_manifest_rows': len(part_rows),
        'part_manifests_match_shared_metadata': part_matches, 'candidate_manifest': candidate_audit,
    }
    write_json(out / 'delivery_audit.json', report)
    if pending:
        write_csv(out / 'alignment_pending.csv', pending, list(rows[0]))
    if report['duplicate_paths_in_metadata']:
        raise ValueError('Shared metadata assigns several rows to the same WAV path. See delivery_audit.json')
    return report
