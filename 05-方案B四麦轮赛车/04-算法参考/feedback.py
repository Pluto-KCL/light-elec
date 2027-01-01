"""Timed X5 <-> F407 feedback. All methods must run serially on the control thread.

Input timestamps are calibrated host-monotonic milliseconds, not raw MCU ticks.
No motor, GPIO or serial I/O here. Send exactly the bytes returned by packet().
"""
from collections import deque
from dataclasses import dataclass
import math
from statistics import median

import cv2 as cv
import numpy as np

from localize import WALLS, at_time, residual, segments, wall_observations
from planner import align, world
from protocol import command, telemetry, POSE_GAIN

MAX_FRAME_MS = 110    # includes downlink allowance, leaves margin below the MCU's 150 ms limit
MAX_REPORT_MS = 55


class Reports:
    """Split fragmented UART chunks. Caller supplies synchronized sample times per decoded report."""
    def __init__(self):
        self.buf = bytearray()

    def feed(self, chunk):
        self.buf.extend(chunk)
        frames = []
        while True:
            pos = self.buf.find(b'\x5a\xb2')
            if pos < 0:
                self.buf[:] = self.buf[-1:] if self.buf.endswith(b'\x5a') else b''
                break
            del self.buf[:pos]
            if len(self.buf) < 17:
                break
            raw = bytes(self.buf[:17])
            try:
                telemetry(raw)
            except ValueError:
                del self.buf[0]
            else:
                del self.buf[:17]
                frames.append(raw)
        return frames


def transported(delta, old, now, axes):
    """Carry a world correction forward by rotating the travel since exposure."""
    dx, dy, da = delta
    u, v = now[0]-old[0], now[1]-old[1]
    c, s = math.cos(da), math.sin(da)
    ex = dx + (c-1)*u - s*v
    ey = dy + s*u + (c-1)*v
    # The coordinate along a single wall is unobservable.
    return (round(ex) if 0 in axes else 0, round(ey) if 1 in axes else 0, round(da*1000))


@dataclass(frozen=True)
class PoseShift:
    """A confirmed F407 world-coordinate update. The pivot is the pose just before sending.

    The firmware translates the current estimate by gain*(dx,dy) and adds gain*d_yaw.
    A historical point rotates about that estimate, not about the field origin.
    """
    pivot: tuple
    delta: tuple

    def point(self, xy):
        x, y, _ = self.pivot
        dx, dy, da = self.delta
        u, v = xy[0]-x, xy[1]-y
        angle = POSE_GAIN * da / 1000
        c, s = math.cos(angle), math.sin(angle)
        return x+POSE_GAIN*dx+c*u-s*v, y+POSE_GAIN*dy+s*u+c*v

    def pose(self, p):
        yaw = math.remainder(p[2]+POSE_GAIN*self.delta[2]/1000, 2*math.pi)
        return (*self.point(p), yaw)


class CorrectionGate:
    def __init__(self):
        self.history = deque(maxlen=3)
        self.reset('no_frame')

    def reset(self, reason):
        self.history.clear()
        self.proposal = None
        self.reason = reason

    def observe(self, t, pose, observations):
        self.proposal = None
        if not observations:
            self.reset('no_verified_wall')
            return
        # No silently discarded wall is allowed to create a fictitious second observable axis.
        if any(w not in WALLS or residual(pose, [(w, a, b)]) is None for w, a, b in observations):
            self.reset('wall_outlier')
            return
        walls = tuple(sorted({o[0] for o in observations}))
        delta = residual(pose, observations)
        if delta is None or math.hypot(*delta[:2]) > 90 or abs(delta[2]) > .10:
            self.reset('large_or_inconsistent')
            return
        if self.history:
            last, labels, prev = self.history[-1]
            if (walls != labels or not 0 < t-last <= 90 or math.dist(prev[:2], delta[:2]) > 14
                    or abs(prev[2]-delta[2]) > .020):
                self.reset('discontinuity')
        self.history.append((t, walls, delta))
        if len(self.history) < 3:
            self.reason = 'confirming'
            return
        d = tuple(median(row[2][i] for row in self.history) for i in range(3))
        if any(math.dist(row[2][:2], d[:2]) > 14 or abs(row[2][2]-d[2]) > .020 for row in self.history):
            self.reset('unstable')
            return
        if math.hypot(*d[:2]) < 2 and abs(d[2]) < .003:
            self.reset('within_tolerance')
            return
        axes = {WALLS[w][0] for w in walls}
        self.proposal = pose, d, axes
        self.reason = 'ready'

    def correction(self, current):
        if self.proposal is None:
            return None
        old, delta, axes = self.proposal
        corr = transported(delta, old, current, axes)
        if math.hypot(*corr[:2]) > 100 or abs(corr[2]) > 100:
            self.reset('transport_outlier')
            return None
        return corr


def local_approach(tokens, team, expected_body, pose_at_exposure, latest_pose, goal_yaw):
    """Refine one already confirmed target only. Return body mm/s, mm/s, mrad/s.

    A moving token is never used as absolute localization. expected_body is the predicted
    centre (mm) for the chosen track at exposure time. Lock must be supplied by the caller.
    """
    if team not in ('red', 'white') or not math.isfinite(goal_yaw):
        raise ValueError('approach needs team and desired field yaw (rad)')
    if expected_body is None:
        return (0, 0, 0)
    hits = [t for t in tokens if math.dist((t['x_mm'], t['y_mm']), expected_body) <= 36]
    if len(hits) != 1 or hits[0]['team'] != team or not hits[0].get('refined'):
        return (0, 0, 0)
    t = hits[0]
    x, y = world(pose_at_exposure, (t['x_mm'], t['y_mm']))
    u, v = x-latest_pose[0], y-latest_pose[1]
    a = latest_pose[2]
    return align(math.cos(a)*u+math.sin(a)*v, -math.sin(a)*u+math.cos(a)*v, goal_yaw-a)


def prepare_floor(pipeline, image):
    """Run remap and Hough on the vision worker, never inside the 20 ms transmit tick."""
    floor = pipeline.project.warp(image, 'points0')
    valid = pipeline.project.valid['points0'].copy()
    valid[-140:] = 0
    if pipeline.vision.raw_robots:
        mask = np.zeros(image.shape[:2], np.uint8)
        for x0, y0, x1, y1 in pipeline.vision.raw_robots:
            cv.rectangle(mask, (int(x0), int(y0)), (round(x1), round(y1)), 255, -1)
        behind = cv.remap(mask, *pipeline.project.maps['points0'], cv.INTER_NEAREST)
        valid[cv.dilate(behind, np.ones((21, 21), np.uint8)) > 0] = 0
    return floor, valid, segments(floor, valid)


def observe_floor(pipeline, image, pose, profile):
    if not profile:
        return []
    floor, valid, lines = prepare_floor(pipeline, image)
    return wall_observations(floor, valid, pose, profile, lines)


class PositionLoop:
    """One owner for sequence numbers, frame age, exposure poses and one-shot corrections.

    A mode-0 packet is a latched stop. Build a new instance after local re-arm.
    report() accepts a 17 B frame at its synchronized sample time. observe() accepts
    one completed vision frame. Call packet() at the control cadence, e.g. every 20 ms.
    """
    def __init__(self, wall_profile=None, tx_ms=5):
        if not 0 <= tx_ms <= 40:
            raise ValueError('check downlink allowance')
        self.profile, self.tx_ms = wall_profile, tx_ms
        self.poses = deque(maxlen=32)
        self.gate = CorrectionGate()
        self.tick = self.pending = self.last_packet = self.basis_start = None
        self.pending_shift = self.shift = None
        self.epoch = 0
        self.seq, self.last_t = 0, -math.inf
        self.frame_t = self.frame_pose = None
        self.armed = self.stopped = False
        self.tokens = []
        self.last = {}

    def _invalidate(self, why):
        self.frame_t = self.frame_pose = None
        self.tokens = []
        self.gate.reset(why)

    def _acknowledge(self, seq, sample_ms):
        # A later echo could mean the correction itself was lost. Do not infer its
        # effect from a newer sequence number. A clock gap also breaks continuity.
        self.epoch += 1
        self.shift = self.pending_shift if self.poses and seq == self.pending else None
        if self.shift is not None:
            # Interpolate ONLY after both endpoints have the same coordinate basis.
            self.poses = deque(((t, self.shift.pose(p)) for t, p in self.poses),
                               maxlen=self.poses.maxlen)
            if self.frame_pose is not None:
                self.frame_pose = self.shift.pose(self.frame_pose)
        else:
            self.poses.clear()
        self.pending = self.pending_shift = None
        self.basis_start = sample_ms
        self.gate.reset('acknowledged' if self.shift else 'uncertain_ack')

    def report(self, raw, sample_ms):
        r = telemetry(raw)
        if not math.isfinite(sample_ms) or abs(r['pose'][2]) > 3.142 or r['mode'] not in (0, 1, 2):
            raise ValueError('bad clock, yaw or status')
        # halt() can clear armed without advancing tick_ms. A repeated tick must
        # never conceal a stop, and a newly armed MCU may have restarted its clock.
        if self.tick is not None and r['armed'] and self.armed:
            dt = (r['ms']-self.tick) & 0xffffffff
            if not 0 < dt < 0x80000000 or sample_ms <= self.poses[-1][0]:
                return False
            if abs(sample_ms-self.poses[-1][0]-dt) > 12 or dt > 60:
                self.poses.clear()
                self._invalidate('report_gap')
        self.tick = r['ms']
        if not r['armed'] or self.armed != r['armed']:
            self.poses.clear()
            self.pending = self.pending_shift = self.basis_start = None
            self._invalidate('arm_change')
            if self.armed:
                self.stopped = True
            self.seq = r['seq']
        self.armed = r['armed']
        if self.pending is not None and ((r['seq']-self.pending) & 0xffff) < 0x8000:
            self._acknowledge(r['seq'], sample_ms)
        self.poses.append((sample_ms, r['pose']))
        return True

    def observe(self, exposure_ms, pipeline, image, tokens):
        """Pass the same frame and tokens just produced by pipeline.infer(image)."""
        pose = at_time(list(self.poses), exposure_ms)
        obs = [] if pose is None else observe_floor(pipeline, image, pose, self.profile)
        return self.observe_verified(exposure_ms, obs, tokens)

    def observe_verified(self, exposure_ms, observations, tokens=()):
        """Alternative for replay or pre-associated fixed landmarks, never arbitrary Hough lines."""
        if not math.isfinite(exposure_ms) or exposure_ms <= self.last_t:
            return False
        pre_ack = self.basis_start is not None and exposure_ms < self.basis_start
        if pre_ack and self.shift is None:
            self.gate.reset('uncertain_ack')
            return False
        pose = at_time(list(self.poses), exposure_ms)
        if not self.armed or self.stopped or pose is None:
            self._invalidate('no_exposure_pose')
            return False
        self.last_t = exposure_ms
        self.frame_t, self.frame_pose = exposure_ms, pose
        self.tokens = list(tokens)
        if pre_ack:
            # A distinct, timestamped image remains useful for tracking. Its wall
            # observations must not seed a second correction in the same epoch.
            self.gate.reset('tracking_only')
            return True
        self.basis_start = None
        if self.pending is None:
            self.gate.observe(exposure_ms, pose, observations)
        else:
            self.gate.reset('await_feedback')
        return True

    def packet(self, now_ms, target, *, permitted=False, approach=None):
        """Return one V2 packet. target=(X_mm,Y_mm,yaw_mrad) or None to latch stop.

        permitted comes from the external safety and collision supervisor on EVERY call.
        approach=(team, expected_body) selects local servo for one previously confirmed
        stationary target. Missing/ambiguous refinement commands zero twist.
        """
        if self.stopped:
            return command(self.seq, 0)
        self.seq = (self.seq+1) & 65535
        why = None
        if permitted is not True or target is None:
            why = 'inhibit'
        elif not self.armed or not self.poses or self.frame_t is None:
            why = 'missing_data'
        elif (not math.isfinite(now_ms) or not 0 <= now_ms-self.poses[-1][0] <= MAX_REPORT_MS
              or (self.last_packet is not None and not 0 < now_ms-self.last_packet < 120)):
            why = 'stale_report_or_clock'
        elif not 0 <= now_ms-self.frame_t <= MAX_FRAME_MS-self.tx_ms:
            why = 'stale_frame'
        if why:
            self.stopped = True
            self._invalidate(why)
            self.last = dict(mode=0, reason=why, correction=None)
            return command(self.seq, 0)
        latest = self.poses[-1][1]
        age = math.ceil(now_ms-self.frame_t+self.tx_ms)
        if approach is None:
            mode, xyz = 2, target
            corr = self.gate.correction(latest)
        else:
            team, expected = approach
            mode, corr = 1, None
            xyz = local_approach(self.tokens, team, expected, self.frame_pose, latest, target[2]*.001)
            if self.basis_start is not None or self.pending is not None:
                xyz = (0, 0, 0)
            self.gate.reset('local_servo')
        raw = command(self.seq, mode, xyz, age, corr)
        self.last_packet = now_ms
        self.last = dict(seq=self.seq, mode=mode, age_ms=age, target=xyz,
                         reason=self.gate.reason, correction=corr)
        if corr is not None:
            self.pending = self.seq
            self.pending_shift = PoseShift(latest, corr)
            self.gate.reset('await_feedback')
        return raw
