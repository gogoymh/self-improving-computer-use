"""Estimate the design effect from paired development outcomes with unequal site sizes."""

import math
from collections import defaultdict
from statistics import NormalDist


def plan(groups, first, second, test_pool):
    if groups.keys() != first.keys() or groups.keys() != second.keys() or len(groups) < 2:
        raise ValueError("incomplete paired development set")
    sites = defaultdict(list)
    for i, g in groups.items():
        sites[g].append(int(first[i]) - int(second[i]))
    n = len(groups)
    m = len(sites)
    if m < 2 or n <= m:
        raise ValueError("cannot estimate within-site correlation")
    discordance = sum(abs(v) for rows in sites.values() for v in rows) / n
    grand = sum(sum(rows) for rows in sites.values()) / n
    between = sum(len(rows) * (sum(rows) / len(rows) - grand) ** 2 for rows in sites.values()) / (m - 1)
    within = sum(sum((v - sum(rows) / len(rows)) ** 2 for v in rows) for rows in sites.values()) / (
        n - m
    )
    effective = (n - sum(len(rows) ** 2 for rows in sites.values()) / n) / (m - 1)
    denominator = between + (effective - 1) * within
    rho = max(0.0, min(1.0, (between - within) / denominator if denominator else 0.0))
    z = NormalDist()
    iid = math.ceil((z.inv_cdf(0.975) + z.inv_cdf(0.8)) ** 2 * discordance / 0.05**2)
    counts = defaultdict(int)
    selected = 0
    for row in test_pool:
        counts[row["cluster"]] += 1
        selected += 1
        deff = 1 + rho * (sum(v * v for v in counts.values()) / selected - 1)
        if selected >= 1200 and selected >= math.ceil(iid * deff) and len(counts) > 1:
            break
    if not selected:
        raise ValueError("empty test pool")
    required = math.ceil(iid * deff)
    return dict(
        development_discordance=discordance,
        icc=rho,
        design_effect=deff,
        independent_item_target=iid,
        required_screens=required,
        required_groups=math.ceil(required / (selected / len(counts))),
        frozen_screens=selected,
        frozen_groups=len(counts),
        powered=selected >= max(1200, required) and len(counts) > 1,
    )
