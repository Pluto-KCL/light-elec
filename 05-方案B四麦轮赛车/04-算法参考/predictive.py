"""Frame-by-frame advisory planning. Pure Python. Does not generate motor packets."""
from math import dist, isfinite, remainder, tau

from planner import choose, in_goal
from travel_time import DEFAULT_TIMING
from push_model import Slip, ZERO, centre, contact_at_report, local_step, slip_delta

MAX_AGE_MS = 110


def _hold(reason):
    return dict(phase='hold', reason=reason, command=ZERO, suggestion=None)


def obstacles_at(row):
    """Obstacles at exposure, plus optional independent world velocities in mm/s."""
    elapsed = (row.get('now_ms', row['t_ms'])-row['t_ms'])/1000
    result = []
    for b in row.get('opponents', ()):
        if len(b) not in (3, 5) or not all(map(isfinite, b)) or b[2] < 0:
            raise ValueError('opponent must be (x,y,r) or (x,y,r,vx,vy)')
        vx, vy = b[3:] if len(b) == 5 else (0., 0.)
        result.append((b[0]+elapsed*vx, b[1]+elapsed*vy, b[2], vx, vy))
    return result


class PushPlanner:
    """One instance per round. A lock contains stable IDs and fixed goal geometry,
    never coordinates predicted in place of an observation.
    """
    def __init__(self, team, *, golden=False, pair=False, slip=Slip(), simplify=True,
                 timing=DEFAULT_TIMING):
        if team not in ('red', 'white'):
            raise ValueError('team')
        self.team, self.golden = team, golden
        self.pair, self.slip = pair and not golden, slip
        self.simplify, self.timing = simplify, timing
        self.lock = None
        self.last = self.epoch = self.last_now = None
        self.reference = None
        self.bias = (0., 0.)

    def _reset(self, reason):
        self.lock = None
        return _hold(reason)

    def decide(self, row):
        """Input is a snapshot with world tracks, calibrated exposure and latest pose.
        Every call is an observation, not a heartbeat. Unchecked scenes invalidate locks.
        """
        t = row['t_ms']
        now = row.get('now_ms', t)
        epoch = row.get('epoch', 0)
        if not isfinite(t) or t < 0 or (self.last is not None and t <= self.last):
            return self._reset('old_frame')
        discontinuity = self.last is not None and (t-self.last > MAX_AGE_MS or self.epoch != epoch)
        self.last, self.epoch = t, epoch
        if not isfinite(now) or (self.last_now is not None and now < self.last_now):
            return self._reset('clock_break')
        self.last_now = now
        if row.get('team', self.team) != self.team:
            return self._reset('team_mismatch')
        if row.get('scene_checked') is not True:
            return self._reset('unchecked')
        expires = row.get('expires_ms', t+MAX_AGE_MS)
        if (not isfinite(expires)
                or not t <= now <= min(t+MAX_AGE_MS, expires)):
            return self._reset('stale')
        if discontinuity:
            return self._reset('time_or_pose_break')
        remaining = row['remaining_s']
        if not 0 <= remaining <= (60 if self.golden else 120):
            raise ValueError('bad clock')
        seconds = remaining-1.-(now-t)/1000
        if seconds < .5:
            return self._reset('timeout')
        pose = row.get('pose_now', row['pose'])
        tracks = row['tracks']
        if (len(row['pose']) != 3 or not all(map(isfinite, row['pose']))
                or len(pose) != 3 or not all(map(isfinite, pose))
                or any(len(q['xy']) != 2 or not all(map(isfinite, q['xy'])) for q in tracks)
                or len({q['uid'] for q in tracks}) != len(tracks)):
            return self._reset('invalid_state')
        pose_ms = row.get('pose_ms', now if 'pose_now' in row else t)
        if not t <= pose_ms <= now or ('pose_now' in row and now-pose_ms > 55):
            return self._reset('pose_time')
        if any(q.get('last_seen_ms') != t and q.get('team') == self.team for q in tracks):
            return self._reset('unconfirmed_target')
        opponents = obstacles_at(row)
        if self.lock is None:
            # Expensive path planning belongs off the 20 ms heartbeat thread.
            plan = choose(self.team, pose[:2], tracks, seconds, [b[:3] for b in opponents],
                          self.golden, self.pair, pose[2], simplify=self.simplify,
                          timing=self.timing, slip=self.slip)
            if not plan:
                return _hold('no_path')
            selected = [tracks[i] for i in plan['indices']]
            ids = [q['uid'] for q in selected]
            plan['uid'] = ids
            # Hand over before approaching closer than the inflated A* radius.
            # Do not skip the waypoints of a detour, even in a short approach.
            if (dist(pose[:2], plan['stage']) > 55 or len(plan['path']) > 2
                    or abs(remainder(plan['yaw']-pose[2], tau)) > .35):
                return dict(phase='travel', reason='follow_path', command=ZERO, suggestion=plan)
            self.lock = (tuple(ids), plan['goal'], plan['yaw'])
            self.reference = row['pose']
            self.bias = (0., 0.)

        ids, goal, yaw = self.lock
        by_id = {q['uid']: q for q in tracks}
        selected = [by_id.get(uid) for uid in ids]
        if not all(q and q['team'] == self.team and q['last_seen_ms'] == t
                   and q.get('refined') is True and 0 < q['probability'] <= 1 for q in selected):
            return self._reset('unconfirmed_target')
        pieces = [q['xy'] for q in selected]
        if any(sum(dist(q['xy'], p) <= 36 for q in tracks) != 1 for p in pieces):
            return self._reset('ambiguous_target')
        # Check a second, slip-adjusted estimate before treating the observed
        # goal margin as sufficient. It cannot certify a goal on its own.
        delta = slip_delta(self.reference, row['pose'], self.slip)
        self.reference = row['pose']
        self.bias = tuple(a+b for a,b in zip(self.bias, delta))
        if dist(self.bias, (0., 0.)) > 90:
            return self._reset('relocalize')
        shifted = [(x+self.bias[0], y+self.bias[1]) for x,y in pieces]
        if all(in_goal(self.team, p, 25) for p in pieces+shifted):
            return dict(self._reset('verify_goal'), bias_mm=self.bias)
        if any(abs(p[0]) >= abs(goal[0]) and p[0]*goal[0] > 0 for p in pieces+shifted):
            return self._reset('goal_geometry')
        if dist(centre(pieces), goal)/160 > seconds:
            return self._reset('insufficient_time')
        twist = row.get('twist')
        if twist is None:
            return _hold('need_velocity')
        blocks = opponents + [(*q['xy'], 34, 0., 0.) for q in tracks if q['uid'] not in ids]
        # Only the forecast starts from extrapolated contact. Vote, lock, goal
        # checks and position corrections above require real measurements.
        preview_pieces = contact_at_report(row['pose'], pose, pieces, pose_ms-t)
        if preview_pieces is None:
            return self._reset('contact_uncertain')
        result = local_step(pose, preview_pieces, twist, goal, yaw, blocks, self.slip)
        if result is None:
            return self._reset('no_safe_rollout')
        return dict(result, reason='preview_only', bias_mm=self.bias, projection_ms=pose_ms-t,
                    suggestion=dict(uid=list(ids), goal=goal, yaw=yaw))
