from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Utility:
    alpha: float = 0.
    kappa: float = 5.
    max_steps: int = 5
    ceiling: float = None

    def __post_init__(self):
        if not 0 <= self.alpha < 1 or not isfinite(self.kappa) or self.kappa <= 0 or self.max_steps < 1:
            raise ValueError("invalid cost configuration")
        if self.ceiling is not None and (not isfinite(self.ceiling) or self.ceiling <= 0):
            raise ValueError("invalid cost ceiling")

    @property
    def maximum(self):
        return self.ceiling or self.max_steps * max(1., self.kappa)

    def cost(self, route):
        return sum(self.kappa if role == 3 else 1. for role in route)

    def value(self, correct, route):
        if correct not in (0, 1):
            raise ValueError("expected binary correctness")
        return (1-self.alpha)*correct-self.alpha*min(1., self.cost(route)/self.maximum)

    def difference(self, stay, old, swap, new):
        value = self.value(swap,new)-self.value(stay,old)
        assert abs(value) <= 1.+1e-12
        return value

