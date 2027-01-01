"""RDK X5 integration. One vision producer, one serialized control consumer.

This module never opens a serial port or arms the car. The application owns the
latest-only queue, real timestamps, interlocks, collision checks and UART write.
"""
from copy import deepcopy
from dataclasses import dataclass
import math

from feedback import MAX_FRAME_MS, MAX_REPORT_MS, PositionLoop, Reports, prepare_floor
from localize import at_time, wall_observations
from planner import world
from protocol import telemetry
from replay import Tracks


@dataclass(frozen=True)
class Frame:
    exposure_ms: float
    tokens: list
    state: dict
    robots: list
    floor: object


def process_frame(pipe, image, exposure_ms, *, walls=True):
    """Vision worker. The exposure timestamp must precede processing and use host monotonic time."""
    if not math.isfinite(exposure_ms):
        raise ValueError('invalid exposure timestamp')
    tokens = pipe.infer(image)
    floor = prepare_floor(pipe, image) if walls else None
    return Frame(exposure_ms, tokens, dict(pipe.vision.status), list(pipe.vision.robots), floor)


class VehicleLink:
    """All methods on this object run on a single control thread; reset on local re-arm."""
    def __init__(self, team, wall_profile=None, *, tx_ms):
        if team not in ('red', 'white'):
            raise ValueError('set the local team')
        self.team = team
        self.loop = PositionLoop(wall_profile, tx_ms)
        self.stream = Reports()
        self.tracker = Tracks()
        self.objects = []
        self.opponents_body = []
        self.opponents_world = []
        self.status = {}

    def report(self, raw, sample_ms):
        """Handle one synchronized report and maintain the tracker in the same world frame."""
        old_epoch = self.loop.epoch
        if not self.loop.report(raw, sample_ms):
            return False
        changed = old_epoch != self.loop.epoch
        if (not self.loop.armed or self.loop.stopped or (changed and self.loop.shift is None)
                or self.loop.gate.reason == 'report_gap'):
            # Never reuse a former target ID after ambiguous motion or a clock break.
            self.tracker.items.clear()
            self.objects = []
            self.opponents_world = []
            self.opponents_body = []
            self.status = dict(scene_checked=False, correction_reason=self.loop.gate.reason)
        elif changed:
            shift = self.loop.shift
            for item in self.tracker.items:
                item['xy'] = shift.point(item['xy'])
            self.objects = [dict(obj, xy=shift.point(obj['xy'])) for obj in self.objects]
            self.opponents_world = [shift.point(p) for p in self.opponents_world]
            self.status.update(pose=self.loop.frame_pose, correction_reason=self.loop.gate.reason)
        return True

    def feed(self, data, newest_sample_ms):
        """Receive raw UART chunks. newest_sample_ms is the calibrated sample time of
        the last complete report in this chunk. Backdate preceding reports from MCU ticks.
        For independent hardware stamps use self.report(raw, sample_ms) per report.
        """
        frames = self.stream.feed(data)
        if not frames:
            return 0
        ticks = [telemetry(b)['ms'] for b in frames]
        count = 0
        for b, tick in zip(frames, ticks):
            offset = (ticks[-1]-tick) & 0xffffffff
            if offset <= 600 and self.report(b, newest_sample_ms-offset):
                count += 1
        return count

    def accept(self, frame, now_ms):
        """Accept the latest processed frame when telemetry brackets its exposure.
        If still waiting for the next pose, retain this frame only until a newer one arrives.
        """
        t = frame.exposure_ms
        if (not math.isfinite(now_ms) or not 0 <= now_ms-t <= MAX_FRAME_MS-self.loop.tx_ms
                or t <= self.loop.last_t or not self.loop.armed or self.loop.stopped):
            return False
        pose = at_time(list(self.loop.poses), t)
        if pose is None:
            return False
        obs = []
        if self.loop.profile and frame.floor is not None:
            floor, valid, lines = frame.floor
            obs = wall_observations(floor, valid, pose, self.loop.profile, lines)
        if not self.loop.observe_verified(t, obs, frame.tokens):
            return False
        self.objects = self.tracker.update(t, pose, frame.tokens)
        self.opponents_body = frame.robots
        self.opponents_world = [world(pose, (r['x_mm'], r['y_mm'])) for r in frame.robots]
        self.status = dict(frame.state, t_ms=t, pose=pose, walls=sorted({o[0] for o in obs}),
                           correction_reason=self.loop.gate.reason, scene_checked=False)
        return True

    def visual_opponent_discs(self, covering_radius_mm):
        """Return raw field-frame observations, never a clearance certificate.

        The projected box bottom is a ground reference, not a measured vehicle
        centre. Supply a calibrated radius covering the whole opponent about
        that point, including projection error. None denotes missing coverage.
        """
        if not math.isfinite(covering_radius_mm) or covering_radius_mm <= 0:
            raise ValueError('need an observed covering radius')
        if (self.status.get('opponent_supported') is not True
                or self.status.get('opponent_boxes') != len(self.opponents_world)
                or not all(all(map(math.isfinite,p)) for p in self.opponents_world)):
            return None
        return [(x,y,covering_radius_mm) for x,y in self.opponents_world]

    def planning_snapshot(self, now_ms, remaining_s, *, scene_checked=False, opponents=None):
        """Copy once per accepted frame. Compute planning and disk I/O off the control thread.

        opponents: verified world discs at exposure, (x, y, radius[, vx, vy]).
        None means unknown coverage. An empty list requires independent clearance.
        The 17 byte report carries pose only. Velocity below is estimated, not raw sensors.
        """
        loop = self.loop
        t = loop.frame_t
        if t is None or not loop.poses or not loop.armed or loop.stopped:
            return None
        stamp, latest = loop.poses[-1]
        expires = min(t + MAX_FRAME_MS-loop.tx_ms, stamp+MAX_REPORT_MS)
        if not math.isfinite(now_ms) or not 0 <= remaining_s <= 120:
            raise ValueError('snapshot clock')
        ready = (scene_checked is True and opponents is not None and stamp <= now_ms <= expires
                 and loop.pending is None and loop.basis_start is None)
        discs = list(opponents) if opponents is not None else []
        # A clipped opponent box is evidence of incomplete coverage, not free space.
        if (self.status.get('opponent_boxes', 0) > len(self.opponents_world)
                or any(not any(math.dist(p, b[:2]) <= b[2] for b in discs)
                       for p in self.opponents_world)):
            ready = False
        twist = None
        if len(loop.poses) >= 2:
            prev_stamp, prev = loop.poses[-2]
            dt = (stamp-prev_stamp)/1000
            if .005 <= dt <= .060:
                da = math.remainder(latest[2]-prev[2], 2*math.pi)
                angle = prev[2]+da/2
                c, s = math.cos(angle), math.sin(angle)
                u, v = (latest[0]-prev[0])/dt, (latest[1]-prev[1])/dt
                twist = (u*c+v*s, v*c-u*s, da*1000/dt)
        return deepcopy(dict(team=self.team, t_ms=t, now_ms=now_ms, expires_ms=expires,
                             remaining_s=remaining_s, epoch=loop.epoch, scene_checked=ready,
                             pose=loop.frame_pose, pose_now=latest, pose_ms=stamp, twist=twist,
                             tracks=self.objects, tokens=loop.tokens, opponents=discs,
                             vision=self.status, mcu_ms=loop.tick, previous_packet=loop.last,
                             previous_packet_ms=loop.last_packet))

    def _expected(self, uid):
        pose = self.loop.frame_pose
        if pose is None:
            return None
        target = next((o for o in self.objects if o['uid'] == uid and o['team'] == self.team
                       and o['last_seen_ms'] == self.loop.frame_t), None)
        if target is None:
            return None
        dx, dy = target['xy'][0]-pose[0], target['xy'][1]-pose[1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return (dx*c+dy*s, -dx*s+dy*c)

    def packet(self, now_ms, target, *, permitted=False, approach_uid=None):
        """Only the caller's safety supervisor can permit motion. No default drive.
        Pass a confirmed own-side track id in the final approach. Lost lock => zero twist.
        """
        approach = None if approach_uid is None else (self.team, self._expected(approach_uid))
        return self.loop.packet(now_ms, target, permitted=permitted, approach=approach)
