"""Primary endpoint for a frozen, paired screen evaluation."""

import random
from collections import Counter, defaultdict


def recommend(delta_hits, screens, lower, powered):
    return powered and 20 * delta_hits >= screens and lower > 0


def quantile(ordered, probability):
    position = probability * (len(ordered) - 1)
    left = int(position)
    return ordered[left] + (position - left) * (ordered[left + 1] - ordered[left])


def compare(groups, detector, tile, powered):
    """Mappings keyed by frozen item ID, with bools including failed rows as False."""
    if not groups or groups.keys() != detector.keys() or groups.keys() != tile.keys():
        raise ValueError("missing or extra paired outcomes")
    clusters = defaultdict(list)
    pairs = Counter()
    for item in sorted(groups):
        a, b = detector[item], tile[item]
        if type(a) is not bool or type(b) is not bool or not groups[item]:
            raise ValueError("invalid click outcome or empty cluster")
        clusters[groups[item]].append(int(a) - int(b))
        pairs[a, b] += 1
    units = [(sum(clusters[g]), len(clusters[g])) for g in sorted(clusters)]
    rng = random.Random(87)
    samples = []
    for _ in range(10000):
        drawn = rng.choices(units, k=len(units))
        samples.append(sum(d for d, n in drawn) / sum(n for d, n in drawn))
    samples.sort()
    limits = [quantile(samples, q) for q in (0.025, 0.975)]
    delta = pairs[True, False] - pairs[False, True]
    return dict(
        screens=len(groups),
        clusters=len(units),
        both_hit=pairs[True, True],
        both_miss=pairs[False, False],
        gained=pairs[True, False],
        lost=pairs[False, True],
        difference=delta / len(groups),
        ci95=limits,
        recommend=recommend(delta, len(groups), limits[0], powered),
    )
