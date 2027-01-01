"""Fixed-heading translation costs for the F407 mecanum drive. Units: mm, s, rad."""
from dataclasses import dataclass
from math import cos, hypot, isfinite, pi, remainder, sin, tau

from protocol import config_values
from push_model import Slip

CRUISE_MM_S = 300.
PUSH_MM_S = 160.
TURN_RAD_S = .9
SETUP_S = 2.


@dataclass(frozen=True)
class MecanumTiming:
    """The defaults are planning assumptions, never a measured or armed vehicle."""
    wheel_mm_s: float = CRUISE_MM_S
    side_scale: float = 1.
    arm_mm: float = 185.

    def __post_init__(self):
        values = self.wheel_mm_s, self.side_scale, self.arm_mm
        if not all(type(x) in (float, int) and isfinite(x) for x in values):
            raise ValueError('invalid drive limits')
        if not (0 < self.wheel_mm_s < 1920 and .3 < self.side_scale < 2 and 30 < self.arm_mm < 300):
            raise ValueError('drive limits outside controller range')

    @classmethod
    def from_vehicle(cls, vehicle):
        """Use the same verified geometry, loaded wheel limit and ky as motion.c."""
        try:
            r, arm, ky, limit, *_ = config_values(vehicle)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'invalid measured vehicle: {exc}') from exc
        return cls(wheel_mm_s=1000*r*limit, side_scale=ky, arm_mm=1000*arm)

    def metric(self, yaw, slip=Slip()):
        """Return translation seconds for a world displacement with constant yaw."""
        if not isfinite(yaw):
            raise ValueError('invalid travel heading')
        c, s = cos(yaw), sin(yaw)
        # Avoid infinitesimal cross-axis travel at cardinal headings.
        c, s = (0. if abs(v) < 1e-15 else v for v in (c, s))
        f, l = slip.forward, slip.lateral
        ky, wheel = self.side_scale, self.wheel_mm_s

        def seconds(dx, dy):
            # Undo residual slip once. The firmware already divides lateral
            # commands by ky, so ky only belongs in the wheel-speed constraint.
            u = (c*dx + s*dy)/f
            v = (c*dy - s*dx)/l
            # max(|u-v/ky|, |u+v/ky|) = |u| + |v|/ky.
            return max(hypot(u, v)/CRUISE_MM_S, (abs(u) + abs(v)/ky)/wheel)
        return seconds

    def approaches(self, yaw, target, slip=Slip()):
        """One in-place turn, either before travel or at the staging point."""
        if yaw is not None:
            yield yaw, 'stage', self.metric(yaw, slip)
        # A half turn reverses both axes and has exactly the same travel norm.
        if yaw is None or abs(remainder(target-yaw, pi)) > 1e-12:
            yield target, 'start', self.metric(target, slip)

    def travel_seconds(self, path, yaw, slip=Slip()):
        cost = self.metric(yaw, slip)
        return sum(cost(b[0]-a[0], b[1]-a[1]) for a,b in zip(path, path[1:]))

    def turn_seconds(self, yaw, target):
        angle = pi if yaw is None else abs(remainder(target-yaw, tau))
        return angle / min(TURN_RAD_S, self.wheel_mm_s/self.arm_mm)

    def push_seconds(self, distance, slip=Slip()):
        return distance / (min(PUSH_MM_S, self.wheel_mm_s)*slip.forward)


DEFAULT_TIMING = MecanumTiming()
