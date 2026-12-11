"""CPU-only paired replay with predictable, positive wealth factors."""

import math
import numpy as np


def replay(differences, changed, lower, upper, round_index=1, method="dc-ons",
           cap=.5, null=0., *, freeze_ons_at_zero=False):
    """Each row is an independent stream in calendar order. Stop 0 means HOLD."""
    d = np.asarray(differences, dtype=float)
    e = np.asarray(changed, dtype=bool)
    if d.ndim != 2 or d.shape != e.shape or not lower < null < upper:
        raise ValueError("expected matching streams and an interior null")
    if not 0 < cap < 1 or type(round_index) is not int or round_index < 1:
        raise ValueError("invalid cap or round index")
    assert np.all(np.abs(d[~e]) <= 1e-15)
    assert np.all((lower <= d) & (d <= upper))
    if method not in {"orig", "dc-eb", "dc-ons", "all-ons"}:
        raise ValueError("unknown betting rule")
    if method == "orig":
        span = max(-lower, upper)
        lower, upper = -span, span
    alpha = .05 / (round_index * (round_index + 1))
    threshold = -math.log(alpha)
    wealth = np.zeros(d.shape[0])
    peak = wealth.copy()
    stop = np.zeros(d.shape[0], dtype=int)
    n = stop.copy()
    stake = wealth.copy()
    curvature = np.ones_like(wealth)
    variance = np.full_like(wealth, .25)
    total = np.full_like(wealth, .5)
    m = (null - lower) / (upper - lower)
    for i, value in enumerate(d.T, 1):
        active = e[:, i-1] if method.startswith("dc-") else True
        n += active
        if method in {"dc-eb", "orig"}:
            z = (value - lower) / (upper - lower)
            eta = np.minimum(np.sqrt(2 * math.log(2/alpha) /
                             (variance * np.log1p(np.maximum(n, 1)))), cap/m)
            factor_delta = eta * (z-m)
            total += np.where(active, z, 0.)
            variance += np.where(active, (z-total/(n+1))**2, 0.)
        else:
            reference = 0. if freeze_ons_at_zero else null
            u = (value-reference)/(reference-lower)
            # For inversion, freeze the predictable zero-null fractional stake
            # trajectory and cap its effective raw-unit slope at each null.
            slope = np.minimum(stake/(reference-lower), cap/(null-lower))
            factor_delta = slope * (value-null)
            grad = u/(1+stake*u)
            curvature += np.where(active, grad**2, 0.)
            update = np.clip(stake + (2/(2-math.log(3))) * grad/curvature, 0., cap)
            stake = np.where(active, update, stake)
        wealth += np.where(active, np.log1p(factor_delta), 0.)
        peak = np.maximum(peak, wealth)
        stop[(stop == 0) & (wealth > threshold)] = i
    return dict(stop=stop, log_wealth=wealth, log_peak=peak)


def lower_bound(differences, changed, lower, upper, round_index=1,
                method="dc-ons", cap=.5, *, iterations=40):
    """Invert a nested family with a common predictable stake trajectory."""
    lo = np.full(len(differences), lower, dtype=float)
    hi = np.full(len(differences), upper, dtype=float)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        rejects = np.array([
            replay([row], [mask], lower, upper, round_index, method, cap, null,
                   freeze_ons_at_zero=True)["stop"][0] > 0
            for row, mask, null in zip(differences, changed, mid, strict=True)
        ])
        lo = np.where(rejects, mid, lo)
        hi = np.where(rejects, hi, mid)
    return lo
