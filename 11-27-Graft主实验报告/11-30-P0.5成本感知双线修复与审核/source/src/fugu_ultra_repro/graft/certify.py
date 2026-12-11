"""One locked policy on independent paired certification tasks, conditional on a swap."""
import math

import numpy as np
from scipy.stats import binomtest


def _risk(delta):
    if not 0 < delta < 1:
        raise ValueError("delta must lie in (0, 1)")
    return float(delta)


def _values(diffs):
    x = np.asarray(list(diffs), dtype=float)
    if x.ndim != 1 or not np.all(np.isfinite(x)) or np.any(np.abs(x) > 1):
        raise ValueError("expected a sequence of finite differences in [-1, 1]")
    return x


def empirical_bernstein_hoeffding(diffs, delta=.05, span=2.):
    """Historical fixed-horizon union bound. Preserve the original result schema."""
    _risk(delta)
    if not math.isfinite(span) or span <= 0:
        raise ValueError("span must be finite and positive")
    x = np.asarray(list(diffs), dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or (x.size and np.ptp(x) > span):
        raise ValueError("differences exceed the specified range")
    n = len(x)
    if n < 2:
        return dict(n_s=n, lb=None, deploy='old')
    mean, variance = float(x.mean()), float(x.var(ddof=1))
    log = math.log(4/delta)
    eb = mean - math.sqrt(2*variance*log/n) - 7*span*log/(3*(n-1))
    hoeffding = mean - span*math.sqrt(math.log(2/delta)/(2*n))
    lb = max(eb, hoeffding)
    return dict(n_s=n, mean=mean, variance=variance, empirical_bernstein=eb,
                hoeffding=hoeffding, lb=lb, deploy='graft' if lb >= 0 else 'old', span=span)


bounds = empirical_bernstein_hoeffding


def exact_mcnemar_certify(diffs, delta=.05):
    """Fixed-horizon one-sided test of P(win | discordance) <= 1/2; never peek."""
    _risk(delta)
    x = _values(diffs)
    if not np.isin(x, (-1, 0, 1)).all():
        raise ValueError("exact McNemar requires binary paired utilities")
    wins, losses = int(np.sum(x == 1)), int(np.sum(x == -1))
    discordant = wins + losses
    test = binomtest(wins, discordant, .5, alternative='greater') if discordant else None
    p = float(test.pvalue) if test else 1.
    passed = p <= delta
    return dict(n_s=len(x), stop_n=len(x), passed=passed, deploy='graft' if passed else 'old',
                wins=wins, losses=losses, p=p,
                conditional_win_lb=float(test.proportion_ci(1-delta).low) if test else None)


def round_delta(delta, t, total_rounds=None):
    """Union-bound allocation for a prespecified round index (one-based)."""
    _risk(delta)
    if type(t) is not int or t < 1:
        raise ValueError("round must be a positive integer")
    if total_rounds is None:
        return delta / (t*(t+1))
    if type(total_rounds) is not int or total_rounds < t:
        raise ValueError("round exceeds the declared horizon")
    return delta / total_rounds


class BettingLowerCS:
    """Waudby-Smith & Ramdas, Theorem 3, positive portfolio (theta=1), Eq. 26.

    X=(1+d)/2. Each stake uses only the past. For m=.5 each conditional
    factor has expectation <=1 under nonpositive conditional mean difference.
    Ville's inequality controls the first crossing at any monitored time.
    """
    def __init__(self, delta=.05, cap=.5):
        self.delta = _risk(delta)
        if not 0 < cap < 1:
            raise ValueError("cap must lie in (0, 1)")
        self.cap = cap
        self.threshold = math.log(1/delta)
        self.values, self.stakes = [], []
        self.var_sum, self.total = .25, .5
        self.log_null, self.stop_n = 0., None

    def update(self, diff):
        if not math.isfinite(diff) or not -1 <= diff <= 1:
            raise ValueError("difference outside [-1, 1]")
        x = (diff+1)/2
        t = len(self.values)+1
        stake = math.sqrt(2*math.log(2/self.delta) / (self.var_sum*math.log1p(t)))
        self.log_null += math.log1p(min(stake, 2*self.cap)*(x-.5))
        self.stakes.append(stake)
        self.values.append(x)
        self.total += x
        self.var_sum += (x-self.total/(t+1))**2
        if self.stop_n is None and self.log_null > self.threshold:
            self.stop_n = t
        return self.stop_n is not None

    def _lower(self, all_prefixes, end=None):
        if not self.values:
            return -1.
        x, stakes = np.asarray(self.values[:end]), np.asarray(self.stakes[:end])
        def rejected(m):
            bets = np.minimum(stakes, self.cap/m) if m else stakes
            log_factors = np.log1p(bets*(x-m))
            log_capital = np.min(np.cumsum(log_factors)) if all_prefixes else np.sum(log_factors)
            return log_capital > self.threshold
        if not rejected(0.):
            return -1.
        lo, hi = 0., 1.
        for _ in range(40):
            mid = (lo+hi)/2
            if rejected(mid):
                lo = mid
            else:
                hi = mid
        return 2*lo-1     # Round toward the conservative side.

    def result(self):
        return dict(n_s=len(self.values), stop_n=self.stop_n, passed=self.stop_n is not None,
                    deploy='graft' if self.stop_n is not None else 'old',
                    min_lb=self._lower(True), final_lb=self._lower(False),
                    stop_lb=self._lower(False,self.stop_n) if self.stop_n is not None else None,
                    log_capital_null=self.log_null)


def betting_sequential_certify(diffs, delta=.05, *, cap=.5, stop_early=False):
    """Use stop_early for live streams; full replay also measures final and worst-prefix bounds."""
    cs = BettingLowerCS(delta, cap)
    for diff in diffs:
        if cs.update(float(diff)) and stop_early:
            break
    return cs.result()


def choose_threshold(curve):
    """Legacy public API for precomputed curves."""
    return max(curve, key=lambda row: (row['p']*row['mean_d'], row['threshold']))['threshold']
