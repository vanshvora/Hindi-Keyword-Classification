"""Leakage-aware splits over connected components of provenance identities."""

from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from .config import fingerprint, read_json, write_json
from .data import IDENTITY_FIELDS, MANIFEST_COLUMNS, write_csv

NAMES = ('train', 'validation', 'test')
SPLIT_VERSION = 4


def connected_groups(rows):
    parents = list(range(len(rows)))

    def root(index):
        while index != parents[index]:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    seen = {}
    for index, row in enumerate(rows):
        for field in IDENTITY_FIELDS:
            if value := row.get(field):
                # A parent recording ID may also appear as an utterance ID.
                if field in ('source_id', 'source_group'):
                    namespace = 'source'
                elif field in ('audio_hash', 'original_audio_hash'):
                    namespace = 'audio'
                else:
                    namespace = field
                key = (namespace, value)
                parents[root(index)] = root(seen.setdefault(key, index))
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[root(index)].append(index)
    return list(groups.values())


def verify_leakage(rows):
    for group in connected_groups(rows):
        names = {rows[index]['split'] for index in group}
        if len(names) != 1:
            raise ValueError(f'Speaker, duplicate audio or source leakage across {sorted(names)}')


def coverage_repair(matrix, assignment):
    """Find full coverage where feasible when the greedy search leaves a gap."""
    groups, labels = matrix.shape
    constraints = lil_matrix((groups + 3 * labels + 3, groups * 3))
    lower = np.ones(groups + 3 * labels + 3)
    upper = np.r_[np.ones(groups), np.full(3 * labels + 3, np.inf)]
    for group in range(groups):
        constraints[group, group * 3:group * 3 + 3] = 1
    for split in range(3):
        constraints[groups + 3 * labels + split, split::3] = 1
    for label in range(labels):
        available = np.flatnonzero(matrix[:, label])
        for split in range(3):
            row = groups + label * 3 + split
            if len(available) >= 3 or split == 0:
                constraints[row, available * 3 + split] = 1
            else:
                lower[row] = 0
    cost = np.ones((groups, 3))
    cost[np.arange(groups), assignment] = 0
    solved = milp(cost.ravel(), integrality=np.ones(groups * 3), bounds=Bounds(0, 1),
                  constraints=LinearConstraint(constraints.tocsr(), lower, upper),
                  options={'time_limit': 15})
    if solved.x is not None:
        return solved.x.reshape(groups, 3).argmax(axis=1), 'full_coverage_assignment_found'
    return assignment, 'full_coverage_infeasible' if solved.status == 2 else 'coverage_search_limit'


def split_rows(rows, classes, seed, ratios=(.70, .15, .15)):
    groups = connected_groups(rows)
    if len(groups) < 3:
        raise ValueError('At least three independent speaker/source groups are needed')
    counts = np.array([[sum(rows[i]['label'] == label for i in group) for label in classes] for group in groups])
    speakers = np.array([len({rows[i]['speaker_id'] for i in group}) for group in groups])
    availability = (counts > 0).sum(axis=0)
    matrix = np.column_stack((counts, speakers, counts.sum(axis=1)))
    targets = np.asarray(ratios)[:, None] * matrix.sum(axis=0)
    weights = np.r_[np.full(len(classes), 1 / len(classes)), 1.0, .35]
    scale = weights / np.maximum(targets, 1)
    rarity = (counts > 0) @ (1 / np.maximum(availability, 1))
    rng = np.random.default_rng(seed)
    best_score = float('inf')
    best = None

    for _ in range(12):
        ordering = np.argsort(-rarity * rng.uniform(.75, 1.25, len(groups)), kind='stable')
        totals = np.zeros_like(targets)
        assignment = np.empty(len(groups), dtype=int)
        for group in ordering:
            row = matrix[group]
            balance = ((2 * (totals - targets) + row) * row * scale).sum(axis=1)
            new_coverage = (totals[:, :len(classes)] == 0) & (counts[group] > 0)
            coverage_bonus = new_coverage @ (100 / np.maximum(availability, 1))
            coverage_bonus[0] += 10 * np.count_nonzero(new_coverage[0])
            split = np.argmin(balance - coverage_bonus)
            totals[split] += row
            assignment[group] = split
        missing = totals[:, :len(classes)] == 0
        score = (((totals - targets) ** 2) * scale).sum() + 1000 * missing.sum() + 10000 * missing[0].sum()
        score += 10000 * np.count_nonzero(totals[:, -2] == 0)
        if score < best_score:
            best_score, best, best_missing = score, assignment, missing

    repair = 'not_needed'
    if best_missing[0].any() or best_missing[:, availability >= 3].any():
        best, repair = coverage_repair(counts, best)

    splits = {name: [] for name in NAMES}
    for group, split in zip(groups, best):
        name = NAMES[split]
        for index in group:
            rows[index]['split'] = name
            splits[name].append(rows[index])
    return splits, describe_splits(splits, classes, ratios, repair)


def supplied_splits(rows, classes):
    splits = {name: [] for name in NAMES}
    for row in rows:
        original = row.get('original_split')
        name = 'validation' if original == 'val' else original
        if name not in splits:
            raise ValueError(f'Unexpected original split: {original!r}')
        splits[name].append({**row, 'split': name})
    return splits, describe_splits(splits, classes, None, 'not_needed', 'supplied')


def describe_splits(splits, classes, ratios, repair, method='generated'):
    rows = [row for members in splits.values() for row in members]
    verify_leakage(rows)
    groups = connected_groups(rows)
    labels_in_group = [{rows[index]['label'] for index in group} for group in groups]
    distribution, missing_by_split = {}, {}
    for name, members in splits.items():
        by_class = Counter(row['label'] for row in members)
        distribution[name] = {
            'clips': len(members), 'speakers': len({row['speaker_id'] for row in members}),
            'by_class': {label: by_class[label] for label in classes},
        }
        missing_by_split[name] = [label for label in classes if not by_class[label]]
    return {
        'method': method, 'leakage_free': True, 'connected_groups': len(groups),
        'target_fractions': dict(zip(NAMES, ratios)) if ratios else None,
        'assignments_changed': sum(row.get('original_split', row['split']) not in
                                   (row['split'], 'val' if row['split'] == 'validation' else row['split'])
                                   for row in rows if row.get('original_split')),
        'distribution': distribution, 'missing_classes': missing_by_split, 'coverage_repair': repair,
        'groups_per_class': {label: sum(label in labels for labels in labels_in_group) for label in classes},
    }


def make_splits(prepared, out, config):
    if prepared['report']['blockers']:
        raise ValueError('Training coverage gate failed. See coverage.json. ' + ' | '.join(prepared['report']['blockers']))
    preserve = config.get('preserve_splits', False)
    signature = fingerprint([SPLIT_VERSION, prepared['signature'], config['seed'], config['splits'], preserve])
    artifact = out / 'splits.json'
    if artifact.is_file():
        cached = read_json(artifact)
        if cached['signature'] == signature and (out / 'split_report.json').is_file() and all(
                (out / 'splits' / f'{name}.csv').is_file() for name in NAMES):
            if cached['audio_root'] != prepared['audio_root']:
                cached['audio_root'] = prepared['audio_root']
                write_json(artifact, cached)
            return cached
    if preserve:
        splits, report = supplied_splits(prepared['rows'], prepared['classes'])
    else:
        splits, report = split_rows(prepared['rows'], prepared['classes'], config['seed'], config['splits'])
    report['data_kind'] = prepared['data_kind']
    write_json(out / 'split_report.json', report)
    for name, rows in splits.items():
        write_csv(out / 'splits' / f'{name}.csv', rows, MANIFEST_COLUMNS)
    if preserve and any(report['missing_classes'].values()):
        raise ValueError('The supplied splits lack full command coverage after filtering. See split_report.json')
    if any(not rows for rows in splits.values()) or report['missing_classes']['train']:
        raise ValueError('Could not build three nonempty splits with full training coverage. See split_report.json')
    payload = {'signature': signature, 'prepared_signature': prepared['signature'], 'classes': prepared['classes'],
               'data_kind': prepared['data_kind'], 'audio': prepared['audio'], 'audio_root': prepared['audio_root'],
               'splits': splits, 'report': report}
    write_json(artifact, payload)
    return payload
