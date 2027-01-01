"""Opponent association in the field frame. Positions in mm, timestamps in ms."""
from dataclasses import dataclass
from math import dist, hypot, isfinite

MAX_SPEED = 2000.  # gating assumption in mm/s, not a detection guarantee
MAX_GAP = 110
COAST_MS = 240


def validate_discs(discs):
    checked = []
    for b in discs:
        if (len(b) not in (3,5) or not all(type(v) in (int,float) and isfinite(v) for v in b)
                or b[2] < 0 or (len(b)==5 and hypot(*b[3:]) > MAX_SPEED)):
            raise ValueError('opponent must be a finite (x, y, radius[, vx, vy]) within the speed gate')
        checked.append(tuple(b))
    return checked


@dataclass
class _Track:
    uid: int
    xy: tuple
    r: float
    t: float
    v: tuple
    samples: list
    trusted: bool

    def position(self, t):
        dt = (t-self.t)/1000.
        return self.xy[0]+self.v[0]*dt, self.xy[1]+self.v[1]*dt

    def observe(self, t, b, ambiguous):
        self.xy, self.r, self.t = b[:2], b[2], t
        if ambiguous:
            self.samples.clear()
            self.v, self.trusted = (0.,0.), False
        self.samples.append((t, *b[:2]))
        self.samples = [q for q in self.samples[-5:] if t-q[0] <= 200]
        if len(b) == 5:
            self.v, self.trusted = b[3:], True
        elif len(self.samples) >= 3 and t-self.samples[0][0] >= 50:
            # Least-squares slope on actual exposures, even with uneven intervals.
            centre = sum(q[0] for q in self.samples)/len(self.samples)
            ss = sum((q[0]-centre)**2 for q in self.samples)
            v = tuple(1000*sum((q[0]-centre)*q[k] for q in self.samples)/ss for k in (1,2))
            if hypot(*v) > MAX_SPEED:
                self.samples = self.samples[-1:]
                self.v, self.trusted = (0.,0.), False
            elif hypot(*v) < 55 or dist(self.xy,self.samples[0][1:]) < 8:
                self.v, self.trusted = (0.,0.), True
            else:
                self.v = tuple(.6*u+.4*w for u,w in zip(v,self.v)) if self.trusted else v
                self.trusted = True
        else:
            self.v, self.trusted = (0.,0.), False


class OpponentTracker:
    """One stream per match. Only update with independently checked coverage."""
    def __init__(self):
        self.next_id = 0
        self.reset()

    def reset(self):
        self.epoch = self.last = None
        self.items = []
        self.report = []

    def update(self, row):
        t, epoch = row['t_ms'], row.get('epoch',0)
        now = row.get('now_ms',t)
        if (not isfinite(t) or not isfinite(now) or not t <= now <= t+MAX_GAP
                or row.get('scene_checked') is not True):
            self.reset()
            raise ValueError('opponent update requires a fresh, checked scene')
        if self.last is not None and (epoch != self.epoch or not 0 < t-self.last <= MAX_GAP):
            self.reset()
        observations = validate_discs(row.get('opponents', ()))
        self.last, self.epoch = t, epoch
        tracks = [q for q in self.items if t-q.t <= COAST_MS]
        choices = []
        for i,q in enumerate(tracks):
            for j,b in enumerate(observations):
                e = dist(q.position(t), b[:2])
                if e <= 32+MAX_SPEED*(t-q.t)/1000:
                    choices.append((e, i, j))
        taken, used = set(), set()
        for e,i,j in sorted(choices):
            if i in taken or j in used:
                continue
            # Do not turn a close assignment tie into a confident velocity.
            ambiguous = any((ii==i or jj==j) and (ii,jj)!=(i,j) and abs(d-e)<20
                            for d,ii,jj in choices)
            tracks[i].observe(t, observations[j], ambiguous or t-tracks[i].t > MAX_GAP)
            taken.add(i)
            used.add(j)
        for j,b in enumerate(observations):
            if j not in used:
                q = _Track(self.next_id,b[:2],b[2],t,(0.,0.),[],False)
                self.next_id += 1
                q.observe(t,b,False)
                tracks.append(q)
        self.items = tracks
        discs, self.report = [], []
        for q in tracks:
            missing = t-q.t
            # A missed opponent remains a larger obstacle during short dropouts.
            pad = (20. if not q.trusted else 0.) + missing*.5
            xy = q.position(now)
            discs.append((*xy, q.r+pad, *q.v))
            self.report.append(dict(uid=q.uid,xy=xy,velocity=q.v,radius_mm=q.r+pad,
                                    seen_ms=q.t,coasting=missing>0,confirmed=q.trusted,
                                    forecast_500ms=q.position(now+500)))
        return discs
