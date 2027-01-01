"""Causal opponent motion hypotheses for Scheme B. Positions in mm, times in ms.

Input is one confirmed OpponentTracker report and a checked frame timestamp.
No match state, controller identities, future positions or model weights.
"""
from collections import deque
from dataclasses import dataclass
from math import dist, exp, hypot, isfinite

MODES = ('stop', 'cross', 'push', 'return', 'brake', 'travel')
LABELS = {'stop':'停留', 'cross':'横移就位', 'push':'向得分区推进',
          'return':'退离得分区', 'brake':'减速转向', 'travel':'行驶'}
HORIZONS = (300, 600, 1000, 1500)


def clip(v, lo, hi):
    return min(hi, max(lo, v))


@dataclass(frozen=True)
class Intent:
    time: int
    stamp: int
    uid: int
    sign: int       # x direction of the other team's scoring zone
    xy: tuple
    velocity: tuple
    mode: str
    confidence: float  # consistency index, not a calibrated probability
    exit_x: float = 780.

    def point(self, seconds):
        if not isfinite(seconds) or not 0 <= seconds <= 1.5:
            raise ValueError('prediction horizon must be 0..1.5 s')
        x, y = self.xy
        vx, vy = self.velocity
        # When the target or the next turn is unknown, exponentially attenuate
        # extrapolation. Stable pushes have a longer persistence than crossovers.
        tau = {'stop': .08, 'brake': .24, 'push': 5.0, 'return': 2.65,
               'cross': 1.20, 'travel': 2.15}[self.mode]
        tau *= .52+.48*self.confidence
        dt = tau*(1.-exp(-seconds/tau))
        px, py = x+vx*dt, y+vy*dt
        if self.mode == 'push':
            # Do not extrapolate a pushed line straight through the goal wall.
            px = self.sign*min(max(self.sign*x, 1075.), self.sign*px)
        elif self.mode == 'return':
            px = self.sign*max(min(self.sign*x, self.exit_x), self.sign*px)
        return clip(px, -1360., 1360.), clip(py, -860., 860.)

    def closing(self, pos):
        x, y = self.xy[0]-pos[0], self.xy[1]-pos[1]
        return -(x*self.velocity[0]+y*self.velocity[1])/max(1., hypot(x,y))


class Behavior:
    """A small causal window over independently confirmed detections."""
    def __init__(self, team):
        if team not in ('red', 'white'):
            raise ValueError('unknown team')
        self.sign = 1 if team == 'red' else -1
        self.samples = deque(maxlen=10)
        self.reset()

    def reset(self):
        self.samples.clear()
        self.last = self.uid = self.current = None

    def update(self, now, stamp, reports, tracks=()):
        if (not all(type(t) in (int,float) and isfinite(t) for t in (now, stamp)) or stamp < 0
                or not 0 <= now-stamp <= 110 or len(reports) != 1):
            self.reset()
            return None
        q = reports[0]
        if (not isinstance(q,dict) or q.get('confirmed') is not True or q.get('coasting') is not False
                or not all(isinstance(q.get(k),(tuple,list)) for k in ('xy','velocity'))
                or q.get('seen_ms') != stamp or type(q.get('uid')) is not int):
            self.reset()
            return None
        xy, v = tuple(q['xy']), tuple(q['velocity'])
        if (len(xy)!=2 or len(v)!=2 or not all(type(d) in (int,float) and isfinite(d) for d in xy+v)
                or abs(xy[0])>1540 or abs(xy[1])>1040 or hypot(*v)>1000):
            self.reset()
            return None
        if self.uid != q['uid'] or (self.last is not None and
                (not 0 <= stamp-self.last <= 120 or now < self.samples[-1][0])):
            self.reset()
        if stamp == self.last:
            return self.current
        if self.samples:
            t, p, _ = self.samples[-1]
            if now <= t or dist(xy,p) > 32.+.70*(now-t):
                self.reset()
        self.last, self.uid = stamp, q['uid']
        self.samples.append((now,xy,v))
        while self.samples and now-self.samples[0][0]>400:
            self.samples.popleft()
        t, p, v0 = self.samples[0]
        if len(self.samples)<4 or now-t<110:
            self.current = None
            return None
        dt = (now-t)/1000.
        avg = ((xy[0]-p[0])/dt, (xy[1]-p[1])/dt)
        mismatch = dist(v, avg)
        trust = clip(1.-mismatch/390., .12, 1.) * min(1., dt/.23)
        # Keep rapid true braking. A short moving average reduces noisy angles.
        w = .40*trust if hypot(*v)>45 else 0.
        vx, vy = ((1.-w)*a+w*b for a,b in zip(v,avg))
        speed = hypot(vx,vy)
        if speed>390:
            vx, vy = vx*390/speed, vy*390/speed
        s = self.sign
        x, y = s*xy[0], xy[1]
        u = vx*s
        # A nearby observed puck heading into the appropriate goal supports a
        # push. Never use missing or stale labels to assert possession.
        if speed < 38:
            mode = 'stop'
        elif (x>690 or (x>520 and self.current and self.current.mode=='return')) and u < -55 and abs(vy)<125 and abs(y)<420 and speed<231:
            mode = 'return'
        elif speed < .55*hypot(*v0) and speed < 174:
            mode = 'brake'
        elif u>55 and abs(vy)<.85*u and speed<=224 and abs(y)<570 and (
            x>790 or any(80 < s*(q['xy'][0]-xy[0]) < 292
                         and abs(q['xy'][1]-y)<152 and 0<=now-q.get('seen',stamp)<=160
                         for q in tracks)):
            mode = 'push'
        elif abs(vy)>max(75., abs(vx)*1.35):
            mode = 'cross'
        else:
            mode = 'travel'
        # The retreat distance is relative to the observed reversal. Some
        # releases begin well short of the nominal 1075 mm push endpoint.
        exit_x=780.
        if mode=='return':
            exit_x=(self.current.exit_x if self.current and self.current.mode=='return'
                    else clip(x-230.,520.,870.))
        self.current = Intent(now, stamp, self.uid, s, xy, (vx,vy), mode, trust, exit_x)
        return self.current
