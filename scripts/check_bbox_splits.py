"""Reject any cross-split edge, including indirect leakage through a third screen."""
import json
import math
import re
from collections import defaultdict

from bbox_frozen import checked_bytes


def audit(rows):
    exact = {}
    bands = defaultdict(list)
    counts = defaultdict(int)
    for row in rows:
        split = row['split']
        if split not in ('history', 'train', 'dev', 'test'):
            raise ValueError('unknown split')
        counts[split] += 1
        for field in ('id', 'source_sha256', 'rgb_sha256', 'site', 'template'):
            value = row[field]
            if field in ('site', 'template') and not value:
                continue
            if not value or ('sha256' in field and not re.fullmatch(r'[a-f0-9]{64}', value)):
                raise ValueError('invalid identity')
            key = (field, value)
            prior = exact.setdefault(key, set())
            if field in ('id', 'rgb_sha256', 'source_sha256') and split in prior and split != 'history':
                raise ValueError('duplicate screen')
            if prior - {split} and ({split} | prior) & {'dev', 'test'}:
                raise ValueError(f'cross-split {field}')
            prior.add(split)
        aspect = row['aspect']
        if not math.isfinite(aspect) or aspect <= 0 or not re.fullmatch(r'[a-f0-9]{16}', row['dhash']):
            raise ValueError('invalid perceptual identity')
        bits = int(row['dhash'], 16)
        # Seven disjoint bands: at most six flipped bits leave at least one intact.
        keys = [(i, (bits >> (9 * i)) & (1023 if i == 6 else 511)) for i in range(7)]
        for key in keys:
            for other, ratio, old_split in bands[key]:
                if old_split == split or {split, old_split} == {'train', 'history'}:
                    continue
                if 0.9 <= aspect / ratio <= 1 / 0.9 and bin(bits ^ other).count('1') <= 6:
                    raise ValueError('cross-split perceptual duplicate')
        for key in keys:
            bands[key].append((bits, aspect, split))
    return dict(counts)


def verify_data(report):
    lock = json.loads((report / 'data-lock.json').read_bytes())
    rows = []
    for split in ('history', 'train', 'dev', 'test'):
        data = checked_bytes(report / f'{split}-identities.jsonl', lock['identity_sha256'][split])
        for line in data.splitlines():
            row = json.loads(line)
            if row['split'] != split:
                raise ValueError('identity in wrong file')
            rows.append(row)
    counts = audit(rows)
    if counts != lock['counts'] or counts.get('train') != 10000 or counts.get('dev') != 300:
        raise ValueError('incomplete frozen split')
    if counts.get('test', 0) != lock['power']['frozen_screens'] or not counts.get('history'):
        raise ValueError('incomplete history or power lock')
    return counts
