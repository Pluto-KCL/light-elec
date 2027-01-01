"""Optional advisory worker and append-only run data. Never sends packets.
Submit snapshots from one VehicleLink on its owner thread. Recreate on rearm.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path

from predictive import PushPlanner


class PlanningWorker:
    """At most one running job plus the latest waiting snapshot.

    Access submit/latest only on the control thread. Background work receives a
    detached snapshot and never accesses VehicleLink. Drop late results.
    """
    def __init__(self, team, **options):
        self.planner = PushPlanner(team, **options)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='push-preview')
        self.job = self.scene = None
        self.dropped = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def submit(self, scene):
        if scene is None or scene['team'] != self.planner.team:
            raise ValueError('need a snapshot for this team')
        if self.scene and scene['t_ms'] <= self.scene['t_ms']:
            return False
        if self.job is not None:
            if self.job.done():
                self.job.result()  # do not hide a failed planner
            elif self.job.cancel():
                self.dropped += 1
        self.scene = scene
        self.job = self.pool.submit(self.planner.decide, scene)
        return True

    def latest(self, link, now_ms, *, scene_checked=False):
        """Nonblocking. Require an independent, current clearance check even for advice."""
        loop, r = link.loop, self.scene
        if (not r or not self.job.done() or scene_checked is not True
                or not r['scene_checked'] or r['team'] != link.team
                or loop.frame_t != r['t_ms'] or loop.epoch != r['epoch']
                or loop.stopped or not loop.armed or loop.pending is not None
                or loop.basis_start is not None or not r['now_ms'] <= now_ms <= r['expires_ms']):
            return None
        return self.job.result()


class TraceWriter:
    """One JSONL row per exposure. Call from a recorder thread or offline.

    Optional sensors are independently timestamped: four uint16 counts (FL, FR,
    RL, RR), gyro_z_rad_s and battery_mv. Never synthesize these from pose reports.
    An outcome is an observed label, not a feature used by the planner.
    """
    def __init__(self, path):
        self.file = Path(path).open('x', encoding='utf-8')
        self.last = -math.inf

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.file.close()

    def write(self, scene, *, sensors=None, outcome=None, decision=None, applied=None):
        t = scene['t_ms']
        if not math.isfinite(t) or t <= self.last:
            raise ValueError('trace needs one row per new exposure')
        if sensors is not None:
            counts = sensors['counts']
            if (not abs(sensors['sample_ms']-t) <= 20 or len(counts) != 4
                    or not all(type(c) is int and 0 <= c <= 65535 for c in counts)
                    or not math.isfinite(sensors['gyro_z_rad_s']) or not sensors['battery_mv'] > 0):
                raise ValueError('bad or unsynchronized sensor sample')
        record = dict(schema='push-trace-v1', scene=scene, sensors=sensors, outcome=outcome,
                      decision=decision)
        if applied is not None:
            from world_model import check_applied
            check_applied(scene, applied)
            record['applied'] = applied
        self.file.write(json.dumps(record, allow_nan=False, ensure_ascii=False)+'\n')
        self.file.flush()
        self.last = t
