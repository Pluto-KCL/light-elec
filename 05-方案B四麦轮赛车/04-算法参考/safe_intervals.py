"""Continuous-time safe intervals against finite-horizon constant-velocity discs."""
from math import sqrt

EPS = 1e-6  # seconds, never permit a point on a closed collision interval


def merge(intervals):
    result = []
    for a,b in sorted(intervals):
        if b < a:
            continue
        if result and a <= result[-1][1]+EPS:
            result[-1] = result[-1][0], max(b,result[-1][1])
        else:
            result.append((a,b))
    return result


def complement(blocked, end):
    """Closed safe intervals after removing collisions including tangencies."""
    cursor, result = 0., []
    for a,b in merge(blocked):
        if b < 0 or a > end:
            continue
        if cursor <= a-EPS:
            result.append((cursor, a-EPS))
        cursor = max(cursor, b+EPS)
    if cursor <= end:
        result.append((cursor,end))
    return result


def first_departure(lo, hi, blocked):
    for a,b in blocked:
        if lo < a-EPS:
            break
        if lo <= b+EPS:
            lo = b+EPS
    return lo if lo <= hi else None


def _clip(lo, hi, base, slope, low, high):
    """Intersect [lo,hi] with low <= base + slope*t <= high."""
    if abs(slope) < 1e-13:
        return (lo, hi) if low-1e-10 <= base <= high+1e-10 else (1.,0.)
    a, b = (low-base)/slope, (high-base)/slope
    return max(lo, min(a,b)), min(hi, max(a,b))


def _inside(x,y,u,v,r,lo,hi):
    """Times for which |(x,y)+t*(u,v)| <= r on a closed interval."""
    if lo > hi:
        return None
    vv = u*u+v*v
    if vv < 1e-18:
        return (lo,hi) if x*x+y*y <= r*r+1e-6 else None
    mid = -(x*u+y*v)/vv
    gap = r*r-(x*v-y*u)**2/vv
    if gap < -1e-6:
        return None
    half = sqrt(max(0.,gap)/vv)
    a,b = max(lo,mid-half), min(hi,mid+half)
    return (a,b) if a <= b else None


class MovingField:
    """A forecast stops at the horizon or first wall, then holds its last disc."""
    def __init__(self, moving, end, horizon=1.5, pad=20.):
        self.end, self.segments = end, []
        self.vertices, self.edges = {}, {}
        for x,y,r,vx,vy in moving:
            stop = min(horizon,end)
            for p,v,bound in ((x,vx,1500-r),(y,vy,1000-r)):
                if v:
                    stop = max(0.,min(stop, ((bound if v>0 else -bound)-p)/v))
            # x,y are intercepts at absolute t=0, both before and after stopping.
            if stop > 0:
                self.segments.append((0.,stop,x,y,vx,vy,r+pad))
            if stop < end:
                self.segments.append((stop,end,x+vx*stop,y+vy*stop,0.,0.,r+pad))

    def occupied(self, p, radius):
        blocked = []
        for a,b,x,y,vx,vy,r in self.segments:
            band = _inside(x-p[0],y-p[1],vx,vy,r+radius,a,b)
            if band:
                blocked.append(band)
        return merge(blocked)

    def windows(self, p, radius):
        key = tuple(p), radius
        if key not in self.vertices:
            self.vertices[key] = complement(self.occupied(p,radius),self.end)
        return self.vertices[key]

    def forbidden(self, a, b, duration, radius):
        """All departure times causing a collision anywhere along a -> b.

        For departure d and edge time z the relative position is
        (a-o)-v*d + (u-v)*z. Its closest point on the common time span
        is at an endpoint or the perpendicular projection. Each such z
        is affine in d. Clip its domain, then solve one quadratic in d.
        This also handles waiting, crossing between waypoints and tangency.
        """
        if not self.segments:
            return ()
        key = tuple(a),tuple(b),duration,radius
        if key in self.edges:
            return self.edges[key]
        if duration < 0 or (not duration and tuple(a)!=tuple(b)):
            raise ValueError('invalid segment duration')
        if tuple(a)==tuple(b):
            result = merge((max(0.,l-duration),r) for l,r in self.occupied(a,radius))
            self.edges[key] = result
            return result
        ux,uy = (b[0]-a[0])/duration, (b[1]-a[1])/duration
        blocked = []
        for left,right,x,y,vx,vy,r in self.segments:
            radius_sum = r+radius
            if (min(a[0],b[0]) > max(x+vx*left,x+vx*right)+radius_sum or
                max(a[0],b[0]) < min(x+vx*left,x+vx*right)-radius_sum or
                min(a[1],b[1]) > max(y+vy*left,y+vy*right)+radius_sum or
                max(a[1],b[1]) < min(y+vy*left,y+vy*right)-radius_sum):
                continue
            px,py,wx,wy = a[0]-x,a[1]-y,ux-vx,uy-vy
            ww = wx*wx+wy*wy
            cases = [(0.,0.),(duration,0.),(left,-1.),(right,-1.)]
            if ww > 1e-18:
                cases.append((-(px*wx+py*wy)/ww,(vx*wx+vy*wy)/ww))
            for base,slope in cases:
                lo,hi = _clip(max(0.,left-duration),right,base,slope,0.,duration)
                lo,hi = _clip(lo,hi,base,1+slope,left,right)
                band = _inside(px+wx*base,py+wy*base,wx*slope-vx,wy*slope-vy,
                               radius_sum,lo,hi)
                if band:
                    blocked.append(band)
        result = merge(blocked)
        self.edges[key] = result
        return result

    def arrival_windows(self, goal, radius, tail=(), pending=()):
        """Filter goal arrivals by the turn, contact, push and retreat sweeps.

        tail consists of (offset, duration, start, end, swept radius).
        pending contains (stationary disc, radius, offset to contact).
        An opponent hitting a target before predicted contact invalidates it.
        """
        if not self.segments:
            return [(0.,self.end)]
        blocked = list(self.occupied(goal,radius))
        for offset,dt,a,b,r in tail:
            blocked.extend((l-offset,h-offset) for l,h in self.forbidden(a,b,dt,r))
        for p,r,delay in pending:
            hits = self.occupied(p,r)
            if hits:
                blocked.append((hits[0][0]-delay,self.end))
        return complement(blocked,self.end)
