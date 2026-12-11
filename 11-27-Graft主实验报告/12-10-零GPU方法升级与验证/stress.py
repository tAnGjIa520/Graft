"""Monte Carlo finite-horizon checks for the sequential family and power."""
import csv
import json
from pathlib import Path

import numpy as np
from betting import replay

METHODS = (("orig", .5), ("dc-eb", .5), ("dc-ons", .5), ("dc-ons", .75), ("all-ons", .5))


def sample(rng, shape, mean, kind):
    if kind == "balanced":
        magnitude = 1.
    else:
        magnitude = rng.choice([.015, .08, .40, 1.27], size=shape, p=[.50, .29, .16, .05])
    rate = .6
    negative = np.full(shape, magnitude) if kind == "balanced" else magnitude
    # Conditional expected gain is mean/rate for every mixture component.
    p = (negative + mean/rate)/(1+negative)
    assert np.all((0 <= p) & (p <= 1))
    e = rng.random(shape) < rate
    return np.where(e, np.where(rng.random(shape) < p, 1., -negative), 0.), e


def tilted_support(values, target):
    """Reweight the finite empirical atoms to the desired population mean."""
    from scipy.optimize import brentq
    values = np.asarray(values)
    def weights(tilt):
        x = tilt*values
        w = np.exp(x-x.max())
        return w/w.sum()
    if not values.min() < target < values.max():
        raise ValueError("target lies outside empirical support")
    tilt = brentq(lambda t: weights(t) @ values-target, -1000, 1000)
    probabilities = weights(tilt)
    assert abs(probabilities @ values-target) < 1e-12
    return probabilities


def main():
    rng = np.random.default_rng(20271210)
    null = []
    for case, mean in (("balanced", 0.), ("balanced", -.001), ("skew", 0.)):
        errors = {m: np.zeros(5000, dtype=bool) for m in METHODS}
        for round_index, n in enumerate((253, 253, 254), 1):
            d, e = sample(rng, (5000, n), mean, case)
            for (method, cap), failed in errors.items():
                failed |= replay(d, e, -1.27, 1., round_index, method, cap)["stop"] > 0
        for (method, cap), failed in errors.items():
            null.append(dict(case=case, mean=mean, trials=len(failed), method=method, cap=cap,
                             errors=int(failed.sum()), fwer=float(failed.mean())))
    power = []
    n, trials = 12000, 2000
    for method, cap in METHODS:
        stops = []
        # Reset seed so all methods see identical synthetic streams.
        power_rng = np.random.default_rng(20271211)
        for _ in range(trials//200):
            d, e = sample(power_rng, (200, n), .02, "skew")
            stops.extend(replay(d, e, -1.27, 1., 3, method, cap)["stop"])
        stops = np.sort(np.where(np.asarray(stops) > 0, stops, n+1))
        for point in (254, 500, 1000, 2000, 3352, 4000, 6527, 8000, 12000):
            power.append(dict(method=method, cap=cap, horizon=point, trials=trials,
                              power=float(np.mean(stops <= point)),
                              n50=int(stops[999]) if stops[999] <= n else None,
                              n80=int(stops[1599]) if stops[1599] <= n else None))
    for name, rows in (("type-i", null), ("synthetic-power", power)):
        with Path(f"{name}.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        Path(f"{name}.json").write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
