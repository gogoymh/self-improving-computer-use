"""Read-only verification of the pre-inference lock and sealed prediction files."""
import hashlib
import json
import re
from pathlib import Path

from bbox_paired import compare


ARMS = ('selected_detector', 'tile', 'initial', 'tuned', 'screen')
ROOT = Path(__file__).resolve().parents[1] / 'reports' / 'wcd90'


def checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f'digest mismatch for {path}')
    return data


def indexed(data):
    rows = {}
    for line in data.splitlines():
        row = json.loads(line)
        key = row['id']
        if key in rows or not re.fullmatch(r'[0-9a-f]{20,64}', key):
            raise ValueError('duplicate or invalid anonymous ID')
        rows[key] = row
    if not rows:
        raise ValueError('empty rows file')
    return rows


def blind_input(row):
    if set(row) != {'id', 'instruction', 'png_sha256'}:
        raise ValueError('unexpected inference input fields')
    if not isinstance(row['instruction'], str) or not row['instruction'].strip():
        raise ValueError('missing instruction')
    if not re.fullmatch(r'[0-9a-f]{64}', row['png_sha256']):
        raise ValueError('invalid PNG digest')


def read_closed(root):
    lock = json.loads((root / 'test-lock.json').read_bytes())
    sealed = json.loads((root / 'prediction-hashes.json').read_bytes())
    inputs = indexed(checked_bytes(root / 'inputs.jsonl', lock['inputs_sha256']))
    for row in inputs.values():
        blind_input(row)
    if set(sealed) != set(ARMS):
        raise ValueError('missing or extra prediction arm')
    predictions = {}
    for arm in ARMS:
        records = indexed(checked_bytes(root / f'{arm}.jsonl', sealed[arm]))
        if records.keys() != inputs.keys():
            raise ValueError(f'{arm} coverage differs from frozen input')
        predictions[arm] = records
    return lock, inputs, predictions


def paired_endpoint(root):
    lock, inputs, predictions = read_closed(root)
    truth = indexed(checked_bytes(root / 'truth.jsonl', lock['truth_sha256']))
    if truth.keys() != inputs.keys():
        raise ValueError('truth differs from frozen input IDs')
    groups = {key: row['cluster'] for key, row in truth.items()}
    hits = {}
    for arm, records in predictions.items():
        hits[arm] = {}
        for key, row in records.items():
            point = row['click_px']
            x1, y1, x2, y2 = truth[key]['bbox_px']
            hits[arm][key] = bool(row['candidates'] and not row['error'] and point is not None
                                  and x1 <= point[0] <= x2 and y1 <= point[1] <= y2)
    if type(lock['powered']) is not bool:
        raise ValueError('invalid power determination')
    return compare(groups, hits['selected_detector'], hits['tile'], lock['powered'])
