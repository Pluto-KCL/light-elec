"""Deterministic, short-horizon model for the flat 180 mm push bar.

World and body distances in mm, pose yaw in radians. Body twist is in
mm/s, mm/s and mrad/s (as in the V2 wire format). This is a geometry
approximation, not a learned friction model or a safety supervisor.
"""
from dataclasses import dataclass
from math import ceil, cos, sin, hypot, dist, isfinite, remainder, tau

DT = .020
RADIUS = 33.5
CONTACT = 135 + RADIUS
LANE = 90 - RADIUS
WING = 22
HORIZON = 25
ZERO = (0, 0, 0)


def contact_margin(lateral, longitudinal):
    """Minimum bar-edge clearance and a deterministic ranking weight, not a probability."""
    edge = LANE - max(map(abs, lateral))
    skew = max(longitudinal) - min(longitudinal)
    if edge <= 0 or (len(lateral) == 2 and abs(lateral[0]-lateral[1]) < 2*RADIUS-1e-6):
        return edge, 0.
    # Soft penalty below 30 mm of reserve. A 12 mm fore/aft mismatch halves
    # the contact weight. Coefficients are priors to check with actual pushes.
    return edge, min(1., edge/30.) / (1. + skew/12.)


def body(pose, xy):
    dx, dy = xy[0]-pose[0], xy[1]-pose[1]
    c, s = cos(pose[2]), sin(pose[2])
    return dx*c+dy*s, dy*c-dx*s


@dataclass(frozen=True)
class Slip:
    """Residual travel ratios AFTER any calibration in the wheel controller."""
    forward: float = 1.
    lateral: float = 1.

    def __post_init__(self):
        if not all(.3 <= x <= 1.5 for x in (self.forward, self.lateral)):
            raise ValueError('check residual slip ratios')


def slip_delta(previous, current, slip):
    """Relative travel bias in world mm, for goal reserve checks only.

    Integrate local F407 displacement on the same coordinate epoch. Never
    feed this estimate to the wall observer or apply it to measured tracks.
    """
    a = previous[2]+remainder(current[2]-previous[2], tau)/2
    c, s = cos(a), sin(a)
    dx, dy = current[0]-previous[0], current[1]-previous[1]
    u = (dx*c+dy*s)*(slip.forward-1.)
    v = (dy*c-dx*s)*(slip.lateral-1.)
    return u*c-v*s, u*s+v*c


def _ramp(v, goal, limit):
    return v + max(-limit, min(limit, goal-v))


def advance(pose, twist, command, slip):
    # Match the per-20-ms command slew in motion.c, not the 2 ms wheel loop.
    u = _ramp(twist[0], command[0], 16)
    v = _ramp(twist[1], command[1], 16)
    w = _ramp(twist[2], command[2], 80)
    da = w*DT/1000
    a = pose[2]+da/2
    c, s = cos(a), sin(a)
    dx, dy = u*DT*slip.forward, v*DT*slip.lateral
    return ((pose[0]+dx*c-dy*s, pose[1]+dx*s+dy*c, remainder(pose[2]+da, tau)),
            (u, v, w))


def _collision(a, b, obstacles, elapsed, envelope=215):
    # Distance of the relative-motion segment to the origin. Covers both
    # static discs (zero velocity) and measured constant-velocity opponents.
    # 215 mm encloses the conservative 205 mm car and the two carried disks
    # within the straight part of the bar (169^2 + 56.5^2)^.5 + 33.5 < 215.
    for x, y, radius, vx, vy in obstacles:
        u, v = a[0]-x-vx*elapsed, a[1]-y-vy*elapsed
        dx, dy = b[0]-a[0]-vx*DT, b[1]-a[1]-vy*DT
        f = min(1., max(0., -(u*dx+v*dy)/max(1e-9, dx*dx+dy*dy)))
        if (u+f*dx)**2+(v+f*dy)**2 <= (envelope+radius)**2:
            return True
    return False


def _inside(p, envelope):
    return abs(p[0])+envelope < 1500 and abs(p[1])+envelope < 1000


def _touch(pose, pieces):
    """Frictionless unilateral contact. Reject side-wing contact or overlapping disks."""
    out = []
    edge = LANE
    c, s = cos(pose[2]), sin(pose[2])
    for xy in pieces:
        x, y = body(pose, xy)
        if x <= CONTACT+WING:
            edge = min(edge, LANE-abs(y))
            if edge <= 0 or x < CONTACT-8:
                return None
        if x < CONTACT:
            xy = xy[0]+c*(CONTACT-x), xy[1]+s*(CONTACT-x)
        if abs(xy[0])+RADIUS >= 1500 or abs(xy[1])+RADIUS >= 1000:
            return None
        out.append(xy)
    if len(out) == 2 and dist(*out) < 2*RADIUS-1e-6:
        return None
    return tuple(out), edge


def _vector(v, n):
    return len(v) == n and all(isfinite(x) for x in v)


def contact_at_report(pose, latest, pieces, dt_ms):
    """Estimate only the post-exposure motion forced by observed bar travel.

    A disk ahead stays fixed until touched. Use the measured poses at both
    ends, interpolating in <=20 ms intervals. Never change a track or its age.
    """
    if not 0 <= dt_ms <= 110 or not 1 <= len(pieces) <= 2:
        return None
    da = remainder(latest[2]-pose[2], tau)
    if (dist(pose[:2], latest[:2]) > .6*dt_ms+2 or abs(da) > .0021*dt_ms+.002
            or any(body(pose, p)[0] < CONTACT-3 for p in pieces)):
        return None
    if dt_ms == 0:
        return pieces if tuple(pose) == tuple(latest) else None
    if len(pieces) == 2 and dist(*pieces) < 2*RADIUS-1e-6:
        return None
    count = ceil(dt_ms/20)
    for i in range(1, count+1):
        f = i/count
        mid = (pose[0]+f*(latest[0]-pose[0]), pose[1]+f*(latest[1]-pose[1]), pose[2]+f*da)
        hit = _touch(mid, pieces)
        if hit is None:
            return None
        pieces = hit[0]
    return pieces


def rollout(pose, pieces, twist, command, obstacles=(), slip=Slip(), *, envelope=215.):
    """Hold one candidate command for 500 ms. None means infeasible.
    Check all 25 substeps. Return samples only at 100, 300 and 500 ms.
    Obstacles must be world (x, y, radius, vx, vy) at the initial time.
    """
    obstacles = tuple(obstacles)
    if (not _vector(pose, 3) or not _vector(twist, 3) or not _vector(command, 3)
            or not 1 <= len(pieces) <= 2 or any(not _vector(p, 2) for p in pieces)
            or any(not _vector(b, 5) or b[2] < 0 for b in obstacles)):
        raise ValueError('invalid model input')
    if not isfinite(envelope) or envelope < 215:
        raise ValueError('unsafe local envelope')
    if (not _inside(pose,envelope) or not 0 <= command[0] <= 160 or abs(command[1]) > 80
            or abs(command[2]) > 500 or hypot(*twist[:2]) > 600 or abs(twist[2]) > 2099):
        return None
    if len(pieces) == 2 and dist(*pieces) < 2*RADIUS-1e-6:
        return None
    # Do not silently correct an already impossible initial penetration.
    if any(body(pose, p)[0] < CONTACT-3 for p in pieces):
        return None
    initial = _touch(pose, pieces)
    if initial is None:
        return None
    clearance = initial[1]
    samples = []
    for i in range(HORIZON):
        old = pose
        pose, twist = advance(old, twist, command, slip)
        if not _inside(pose,envelope) or _collision(old, pose, obstacles, i*DT,envelope):
            return None
        contact = _touch(pose, pieces)
        if contact is None:
            return None
        next_pieces, margin = contact
        if obstacles and any(_collision(p, q, obstacles, i*DT, RADIUS)
                             for p, q in zip(pieces, next_pieces)):
            return None
        pieces = next_pieces
        clearance = min(clearance, margin)
        if i+1 in (5, 15, 25):
            samples.append(dict(dt_ms=(i+1)*20, pose=pose, pieces=pieces, twist=twist))
    return dict(edge_mm=clearance, samples=samples)


def centre(pieces):
    return tuple(sum(q[i] for q in pieces)/len(pieces) for i in (0, 1))


def local_step(pose, pieces, twist, goal, yaw, obstacles=(), slip=Slip(), *,
               envelope=215., residual_model=None):
    """Sampled receding-horizon advice. Re-evaluate on the next real observation.
    Never propose reverse, and never boost output using an unobserved state.
    """
    if (not _vector(goal, 2) or not isfinite(yaw) or len(pieces) not in (1, 2)
            or not _vector(twist, 3) or not _vector(pose, 3)
            or any(not _vector(p, 2) for p in pieces)):
        raise ValueError('invalid local target')
    target = centre(pieces)
    x, y = body(pose, target)
    da = remainder(yaw-pose[2], tau)
    if (not CONTACT-3 <= x <= 340 or abs(y) > 85 or abs(da) > .35
            or any(body(pose, q)[0] < CONTACT-3 for q in pieces)):
        return None
    if len(pieces) == 2 and (not 67-1e-6 <= dist(*pieces) <= 92 or
                            abs(body(pose, pieces[0])[0]-body(pose, pieces[1])[0]) > 12):
        return None
    # The robot covers at most 600 mm/s * 1.5 * 0.5 s, and the moving
    # opponents cover at most |v|*0.5. Include the initial target area too.
    obstacles = tuple(obstacles)
    if any(not _vector(b, 5) or b[2] < 0 for b in obstacles):
        raise ValueError('invalid obstacle')
    obstacles = tuple(b for b in obstacles
                      if dist(pose[:2], b[:2]) <= 450+envelope+b[2]+.5*hypot(*b[3:]))
    # No forward command when the alignment gate is closed. Include a
    # stationary alternative, so prediction cannot force movement.
    aligned = abs(y) < 10 and abs(da) < .07
    near = x <= CONTACT+10
    speeds = (0, 40, 80, 120, 160) if near else (0, 40, 80, 100)
    turn = round(min(500, max(-500, 2000*da)))
    best = None
    for vx in (speeds if aligned else (0,)):
        for w in dict.fromkeys((0, turn, round(turn/2))):
            # Pivot around the selected centre: yaw alone moves its apparent
            # lateral position by approximately -x * delta_yaw.
            lateral = round(min(80, max(-80, (2*y-x*w/1000)/slip.lateral)))
            for vy in dict.fromkeys((0, lateral, round(lateral/2))):
                cmd = (vx, vy, w)
                result = rollout(pose, pieces, twist, cmd, obstacles, slip,envelope=envelope)
                if result is None:
                    continue
                final = result['samples'][-1]
                xy = centre(final['pieces'])
                u, v = body(final['pose'], xy)
                heading = abs(remainder(yaw-final['pose'][2], tau))
                # All terms expressed as equivalent mm. Prefer staying centred,
                # matching heading and leaving reserve beside each wing.
                cost = (dist(xy, goal) + max(0., u-CONTACT) + 2*abs(v) + 450*heading
                        + 2*max(0., 12-result['edge_mm']) + .01*abs(vy) + .002*abs(w))
                if residual_model is not None:
                    # Only rank actions already accepted by the deterministic
                    # collision and contact tests. Never rewrite observed state.
                    error = residual_model.predict(pose,pieces,twist,cmd,slip)
                    if error is not None:
                        if not _vector(error,2) or hypot(*error)>40:
                            raise ValueError('unbounded residual')
                        c,s = cos(pose[2]),sin(pose[2])
                        corrected = (xy[0]+c*error[0]-s*error[1],xy[1]+s*error[0]+c*error[1])
                        extra = max(0.,dist(corrected,goal)-dist(xy,goal))
                        result.update(residual_500_body_mm=error,model_penalty_mm=extra)
                        cost += extra
                if best is None or cost < best['cost']:
                    best = dict(result, command=cmd, cost=cost,
                                phase='align' if not aligned else ('push' if near else 'approach'))
    return best
