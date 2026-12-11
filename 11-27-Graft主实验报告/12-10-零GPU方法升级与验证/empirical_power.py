"""Compare stopping rules on the same tilted S4-R3 cached task distribution."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
from betting import replay
from stress import METHODS, tilted_support


def main():
    source = json.loads(Path(sys.argv[1]).read_text())["s4r3_empirical_support"]
    trials, horizon = 2000, 12000
    result = []
    for lam, panel in source.items():
        d, changed = np.array(panel["d"]), np.array(panel["changed"])
        weights = tilted_support(d, .02)
        for method, cap in METHODS:
            rng = np.random.default_rng(20271212)
            stops = []
            for _ in range(trials//200):
                ix = rng.choice(len(d), size=(200, horizon), p=weights)
                stops.extend(replay(d[ix], changed[ix], panel["lower"], panel["upper"],
                                    3, method, cap)["stop"])
            stops = np.sort(np.where(np.asarray(stops) > 0, stops, horizon+1))
            for point in (254, 500, 1000, 2000, 3352, 4000, 6527, 8000, 12000):
                result.append(dict(lam=lam, method=method, cap=cap, horizon=point, trials=trials,
                                   n50=int(stops[999]) if stops[999] <= horizon else None,
                                   n80=int(stops[1599]) if stops[1599] <= horizon else None,
                                   power=float(np.mean(stops <= point)), empirical_gain=float(d.mean()),
                                   original_disagreement=float(changed.mean()),
                                   tilted_disagreement=float(weights @ changed)))
    with Path("empirical-power.csv").open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    Path("empirical-power.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
