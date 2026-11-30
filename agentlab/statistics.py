"""Estimates from fixed calibration samples, paired panels and independent world seeds."""
from __future__ import annotations

import math
import random
from statistics import fmean
from collections import defaultdict


def upper_binomial(k: int, n: int, alpha: float) -> float:
    """Exact one-sided upper endpoint by inversion of P_p(X <= k). Empty cell fails open."""
    if not (0 <= k <= n and 0 < alpha < 1):
        raise ValueError("invalid binomial inputs")
    if k == n:
        return 1.
    low, high = 0., 1.
    log_coeff = [math.lgamma(n+1) - math.lgamma(j+1) - math.lgamma(n-j+1)
                 for j in range(k+1)]
    for _ in range(45):
        mid = (low+high)/2
        terms = [c + j*math.log(mid) + (n-j)*math.log1p(-mid) for j,c in enumerate(log_coeff)]
        m = max(terms)
        if m + math.log(sum(math.exp(t-m) for t in terms)) > math.log(alpha):
            low = mid
        else:
            high = mid
    return high


def ranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    out = [0.] * len(order)
    i = 0
    while i < len(order):
        j = i+1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        for ix in order[i:j]:
            out[ix] = (i+j-1)/2
        i = j
    return out


def spearman(x, y):
    if len(x) != len(y) or len(x) < 2:
        return None
    a, b = ranks(x), ranks(y)
    ac = [v-fmean(a) for v in a]
    bc = [v-fmean(b) for v in b]
    denom = math.sqrt(sum(v*v for v in ac) * sum(v*v for v in bc))
    return sum(u*v for u,v in zip(ac,bc)) / denom if denom else None


def bootstrap(values, seed, draws=1000):
    """Percentile interval for a mean. Inputs are independent top-level units."""
    if not values:
        raise ValueError("empty sample")
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    samples = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(draws))
    return [samples[int(.025*draws)], samples[math.ceil(.975*draws)-1]]


def paired_panel(rows, seed):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(row["winner"] - row["incumbent"])
    effects = {f: fmean(v) for f,v in by_family.items()}
    values = list(effects.values())
    return {"paired_delta_family_macro": fmean(values), "by_family": effects,
            "family_bootstrap_95": bootstrap(values,seed), "families": len(values),
            "family_regressions": sum(v < 0 for v in values)}


def wilson(k, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = k/n
    d = 1+z*z/n
    mid = (p+z*z/(2*n))/d
    half = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
    return [0. if k == 0 else max(0.,mid-half), 1. if k == n else min(1.,mid+half)]
