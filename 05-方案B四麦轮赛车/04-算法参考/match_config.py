"""V5 advisory planning settings. Distances in mm and durations in seconds."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PlanningOptions:
    radius: float = 205.
    clearance: float = 50.
    risk_weight: float = 1.25
    adaptive: bool = True
    depth: int = 3
    width: int = 5
    branches: int = 5
    tracking: bool = True
    sipp: bool = True
    horizon: float = 1.5
    moving_pad: float = 20.

    def __post_init__(self):
        if not all(type(q) in (int,float) and isfinite(q) for q in
                   (self.radius,self.clearance,self.risk_weight,self.horizon,self.moving_pad)):
            raise ValueError('non-finite planning option')
        if (not 205 <= self.radius <= 260 or not 0 <= self.clearance <= 100
                or not 0 <= self.risk_weight <= 10 or not .5 <= self.horizon <= 3
                or not 0 <= self.moving_pad <= 150):
            raise ValueError('invalid planning envelope or horizon')
        if any(type(n) is not int or not 1 <= n <= cap for n,cap in
               ((self.depth,3),(self.width,8),(self.branches,8))):
            raise ValueError('bad beam dimensions')
        if not all(type(b) is bool for b in (self.tracking,self.sipp,self.adaptive)):
            raise ValueError('flags must be boolean')

    def stages(self):
        if not self.adaptive:
            return (248.5,)
        minimum = self.radius+34+9.5
        preferred = min(325.,max(minimum,self.radius+34+self.clearance))
        return tuple(dict.fromkeys((preferred, (preferred+minimum)/2, minimum)))


DEFAULT_OPTIONS = PlanningOptions()
