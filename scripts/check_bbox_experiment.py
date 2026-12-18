"""Offline checks for the WCD-90 experiment."""
import argparse
import gzip
import json

from bbox_frozen import ROOT, blind_input, checked_bytes, indexed, paired_endpoint, read_closed
from bbox_paired import compare, recommend
from check_wcd87 import ROOT as HISTORICAL, measurements, rows, validate_plan


def historical_baseline():
    validate_plan()
    truth = rows(HISTORICAL / 'test.jsonl')
    predictions = json.loads(gzip.decompress((HISTORICAL / 'predictions.json.gz').read_bytes()))
    ids = [item['id'] for item in truth]
    if len(ids) != 96 or len(set(ids)) != 96:
        raise ValueError('expected 96 distinct historical screens')
    metrics = {}
    for arm in ('initial', 'tuned', 'tile'):
        records = predictions[arm]
        if [record['id'] for record in records] != ids:
            raise ValueError(f'{arm} predictions differ from frozen screen order')
        metrics[arm] = [measurements(t, p) for t, p in zip(truth, records)]
    shared = [i for i in range(len(ids))
              if metrics['initial'][i]['available'] and metrics['tuned'][i]['available']]
    result = {
        'hits': [sum(row['hit'] for row in metrics[arm]) for arm in ('initial', 'tuned', 'tile')],
        'available': [sum(row['available'] for row in metrics[arm]) for arm in ('initial', 'tuned')],
        'shared': len(shared),
        'shared_hits': [sum(metrics[arm][i]['hit'] for i in shared) for arm in ('initial', 'tuned')],
    }
    if result != {'hits': [33, 28, 48], 'available': [56, 56], 'shared': 48, 'shared_hits': [29, 24]}:
        raise ValueError(f'historical baseline mismatch: {result}')
    print(json.dumps(result))


def negative_tests():
    for delta, lower, powered, expected in [
        (5, 0.01, True, True), (4, 0.01, True, False),
        (5, 0, True, False), (5, -0.01, True, False), (5, 0.01, False, False),
    ]:
        if recommend(delta, 100, lower, powered) != expected:
            raise ValueError('adoption threshold mismatch')
    groups = {'a': 'one', 'b': 'two', 'c': 'two'}
    a = {'a': True, 'b': False, 'c': False}
    b = {'a': False, 'b': True, 'c': True}
    result = compare(groups, a, b, True)
    if result['difference'] != -1 / 3 or result['ci95'] != [-1, 1] or result['recommend']:
        raise ValueError('unequal cluster size changed the item-weighted endpoint')
    try:
        compare(groups, a, {'a': False}, True)
    except ValueError:
        pass
    else:
        raise ValueError('missing prediction was accepted')
    invalid = [
        (indexed, (b'{"id":"00000000000000000000"}\n' * 2,)),
        (blind_input, (dict(id='0' * 20, png_sha256='a' * 64, instruction='Click', bbox=[0, 1, 2, 3]),)),
        (checked_bytes, (ROOT / 'plan.json', '0' * 64)),
    ]
    for check, args in invalid:
        try:
            check(*args)
        except ValueError:
            continue
        raise ValueError(f'{check.__name__} accepted invalid evidence')
    print('Paired endpoint, duplicate ID, leaked input and digest checks passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['baseline', 'negative-tests', 'blind', 'results'])
    args = parser.parse_args()
    if args.command == 'baseline':
        historical_baseline()
    elif args.command == 'negative-tests':
        negative_tests()
    elif args.command == 'blind':
        read_closed(ROOT)
    else:
        actual = paired_endpoint(ROOT)
        if actual != json.loads((ROOT / 'primary-result.json').read_bytes()):
            raise ValueError('reported primary comparison differs from sealed predictions')
        print(json.dumps(actual))
