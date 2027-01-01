"""V5 advisory planning. World mm (red goal -X), yaw rad CCW. No actuator/serial writes."""
from math import hypot,cos,sin,atan2,dist,pi,remainder,isfinite
from heapq import heappush, heappop

from push_model import Slip, contact_margin
from travel_time import DEFAULT_TIMING, SETUP_S
from match_config import DEFAULT_OPTIONS

def world(pose,local):
    x,y,yaw=pose;u,v=local
    return x+u*cos(yaw)-v*sin(yaw),y+u*sin(yaw)+v*cos(yaw)

def in_goal(team,p,margin=0):
    if team not in ('red','white') or margin<0:raise ValueError('team or margin')
    x,y=p;depth=(x if team=='white' else -x)-1100;pad=33.5+margin
    return pad<depth<400-pad and abs(y)<300-pad

def route(p,g, *, stage_mm=248.5, exit_mm=248.5):
    dx,dy=g[0]-p[0],g[1]-p[1];d=hypot(dx,dy)
    if d<1:raise ValueError('already at target')
    ux,uy=dx/d,dy/d
    def behind(a,b):return (a[0]-ux*b,a[1]-uy*b)
    return dict(yaw=atan2(uy,ux),stage=behind(p,stage_mm),
                contact=behind(p,168.5),finish=behind(g,168.5),
                exit=behind(g,exit_mm),distance=d,goal=g)

def distance_to_segment(p,a,b):
    x,y=b[0]-a[0],b[1]-a[1]
    t=max(0,min(1,((p[0]-a[0])*x+(p[1]-a[1])*y)/max(1e-9,x*x+y*y)))
    return dist(p,(a[0]+x*t,a[1]+y*t))
def legal(p,r):return abs(p[0])+r<1500 and abs(p[1])+r<1000


class _Roadmap:
    """Collision cache scoped to one observation, never reused across sensor frames."""

    def __init__(self, blocks, step=50, radius=205, *, cache=True):
        if not isfinite(step) or not isfinite(radius) or step <= 0 or radius <= 0:
            raise ValueError('step/radius')
        self.step, self.radius = step, radius
        self.blocks = tuple((x, y, r) for x, y, r in blocks)
        if any(not all(map(isfinite, b)) or b[2] < 0 for b in self.blocks):
            raise ValueError('invalid obstacle')
        self.cache = cache
        self.local = {}
        self.edges = {}
        self.component = None

    def clear(self, a, b):
        # Cached edges already passed the boundary check on this immutable
        # scene. The two heading searches share geometry, never time costs.
        if self.cache:
            known = self.edges.get((a, b))
            if known is not None:
                return known
        if not legal(a, self.radius) or not legal(b, self.radius):
            return False
        checks = self.blocks
        if self.cache:
            # A short edge cannot leave this expanded box. Long direct
            # connections always check every obstacle, even far from a.
            if dist(a, b) <= self.step * 1.5:
                if a not in self.local:
                    span = self.radius + self.step * 1.5
                    self.local[a] = [(x, y, r) for x, y, r in self.blocks
                                     if abs(a[0]-x) <= span+r and abs(a[1]-y) <= span+r]
                checks = self.local[a]
        ok = all(distance_to_segment((x, y), a, b) > self.radius+r for x, y, r in checks)
        if self.cache:
            self.edges[a, b] = ok
        return ok

    def _shortcut(self, path):
        """Keep the farthest visible waypoint of an already validated A* path."""
        if len(path) <= 2:
            return path
        result = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = len(path) - 1
            # Visibility need not be monotone along a detour. Check the full
            # segment for every skip. The original adjacent edge is known clear.
            while j > i + 1 and not self.clear(path[i], path[j]):
                j -= 1
            result.append(path[j])
            i = j
        return result

    def path(self, start, goal, *, simplify=True, metric=None):
        """Search in seconds, or use a distance-only metric for legacy comparisons."""
        if metric is None:
            return self._search(start, goal, simplify, None)
        result = self.timed_path(start, goal, (metric,), simplify=simplify)
        return result[0] if result else None

    def timed_path(self, start, goal, metrics, *, simplify=True):
        """Compare legal routes at each fixed heading. Return path, seconds, metric index."""
        paths = []
        for metric in metrics:
            path = self._search(start, goal, simplify, metric)
            if not path:
                # All headings use exactly the same graph and collision envelope.
                return None
            if path not in paths:
                paths.append(path)
            if len(path) == 2:
                break  # Straight travel attains the bound for every heading.
        if simplify and len(paths[0]) > 2:
            # The best grid path may cease to be best after greedy shortcuts.
            # Re-score the old V4.1 detour with the same time model as a fallback.
            other = self._search(start, goal, True, None)
            if other and other not in paths:
                paths.append(other)
        best = None
        for path in paths:
            length = sum(map(dist, path, path[1:]))
            for i, metric in enumerate(metrics):
                seconds = sum(metric(b[0]-a[0], b[1]-a[1]) for a,b in zip(path, path[1:]))
                # Resolve floating-point ties with distance, waypoint count and
                # finally a preference for keeping the current travel heading.
                key = round(seconds, 12), length, len(path), i
                if best is None or key < best[0]:
                    best = key, path, seconds, i
        return best[1:]

    def _search(self, start, goal, simplify, metric):
        start, goal = tuple(start), tuple(goal)
        if not self.clear(start, start) or not self.clear(goal, goal):
            return None
        if self.clear(start, goal):
            return [start, goal]
        # Only a fully exhausted search proves which grid vertices can
        # be reached. A different goal can still use a direct segment (above)
        # or a final connector of length <= 1.5 steps.
        if self.component and self.component[0] == start:
            if not any(dist(p, goal) <= self.step*1.5 and self.clear(p, goal)
                       for p in self.component[1]):
                return None
        # The fixed-heading time is a norm, so a direct segment is a lower
        # bound and the exact cost of a clear final connector, even off-grid.
        def estimate(p):
            return dist(p, goal) if metric is None else metric(goal[0]-p[0], goal[1]-p[1])

        q = [(estimate(start), 0, start)]
        cost, prev = {start: 0}, {start: None}
        step = self.step
        offsets = ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1))
        moves = [(dx*step, dy*step, step*hypot(dx, dy) if metric is None
                  else metric(dx*step, dy*step)) for dx,dy in offsets]
        while q:
            _, g, p = heappop(q)
            if g > cost[p]:
                continue
            if dist(p, goal) <= step * 1.5 and self.clear(p, goal):
                path = [goal]
                while p is not None:
                    path.append(p)
                    p = prev[p]
                path.reverse()
                return self._shortcut(path) if simplify else path
            for dx, dy, edge in moves:
                b = p[0]+dx, p[1]+dy
                v = g+edge
                if v >= cost.get(b, 1e20) or not self.clear(p, b):
                    continue
                prev[b], cost[b] = p, v
                heappush(q, (v+estimate(b), v, b))
        if self.cache:
            self.component = start, tuple(cost)
        return None


def astar(start, goal, blocks, step=50, radius=205, *, simplify=True,
          yaw=0., timing=DEFAULT_TIMING, slip=Slip()):
    """World mm, fixed yaw in radians. timing=None restores the V4.1 distance metric."""
    metric = timing.metric(yaw, slip) if timing is not None else None
    return _Roadmap(blocks, step, radius).path(start, goal, simplify=simplify, metric=metric)


def candidates(team, pos, tokens, seconds, golden=False, opponents=(), allow_pair=False, *,
               baseline=False, yaw=None, timing=DEFAULT_TIMING, slip=Slip(),
               stage_mm=248.5, exit_mm=248.5, radius=205.):
    """Rank straight pushes by an optimistic score/time bound, before A*."""
    if baseline:
        timing = None
    if yaw is not None and not isfinite(yaw):
        raise ValueError('invalid heading')
    if team not in ('red', 'white'):
        raise ValueError('team')
    if not isfinite(seconds) or seconds <= 0:
        return []
    if (len(pos) != 2 or not all(map(isfinite, pos)) or
            any(len(t['xy']) != 2 or not all(map(isfinite, t['xy'])) for t in tokens)):
        raise ValueError('invalid coordinates')
    opponents = tuple(opponents)
    if any(len(b) != 3 or not all(map(isfinite, b)) or b[2] < 0 for b in opponents):
        raise ValueError('invalid obstacle')
    options = []
    own = [i for i,t in enumerate(tokens) if t['team'] == team and not in_goal(team, t['xy'])]
    groups = [(i,) for i in own]
    if allow_pair and not golden:
        groups += [(i,j) for i in own for j in own if i < j and 67 <= dist(tokens[i]['xy'], tokens[j]['xy']) <= 92]
    for group in groups:
        items = [tokens[i] for i in group]
        p = tuple(sum(t['xy'][ax] for t in items)/len(items) for ax in (0, 1))
        probs = [t.get('probability', 0) for t in items]
        if not all(0 < pr <= 1 for pr in probs):
            continue
        if any(t.get('points') not in (None, 1, 2, 3, 5, 10) for t in items):
            continue
        score = sum((t.get('points') or 1) for t in items)
        offsets = [(t['xy'][0]-p[0], t['xy'][1]-p[1]) for t in items]
        for y in (0, 100, -100, 200, -200):
            goal = (-1280 if team == 'red' else 1280, y)
            if dist(p, goal) < 1:
                continue
            r = route(p, goal, stage_mm=stage_mm, exit_mm=exit_mm)
            c, s = cos(r['yaw']), sin(r['yaw'])
            if any(abs(u*c+v*s) > 6 for u,v in offsets):
                continue
            if not all(in_goal(team, (goal[0]+u, goal[1]+v), 25) for u,v in offsets):
                continue
            if not all(legal(r[k], radius) for k in ('stage', 'contact', 'finish', 'exit')):
                continue
            if any(distance_to_segment((x, y0), r['stage'], goal) <= radius+rad for x,y0,rad in opponents):
                continue
            if any(distance_to_segment(t['xy'], r['stage'], goal) < 168
                   for i,t in enumerate(tokens) if i not in group):
                continue
            if timing is None:
                eta = dist(pos, r['stage'])/300 + r['distance']/160 + 2.0
            else:
                # The lower bound must allow either turn order. Never combine
                # different headings on individual edges without paying a turn.
                dx, dy = r['stage'][0]-pos[0], r['stage'][1]-pos[1]
                approaches = timing.approaches(yaw, r['yaw'], slip)
                heading, turn_at, direct = min(approaches, key=lambda a: a[2](dx, dy))
                travel_s = direct(dx, dy)
                turn_s = timing.turn_seconds(yaw, r['yaw'])
                push_s = timing.push_seconds(r['distance'], slip)
                eta = travel_s + turn_s + push_s + SETUP_S
                r.update(travel_yaw=heading, turn_at=turn_at, travel_s=travel_s,
                         turn_s=turn_s, push_s=push_s, setup_s=SETUP_S)
            if eta > seconds:
                continue
            if baseline:
                factor = .75 if len(items) == 2 else 1.
            else:
                # Project each disc onto the same flat face at the end of the push.
                lateral = [-u*s+v*c for u, v in offsets]
                if not all(in_goal(team, (goal[0]-s*b, goal[1]+c*b), 25) for b in lateral):
                    continue
                margin, factor = contact_margin(lateral, [u*c+v*s for u,v in offsets])
                if factor <= 0:
                    continue
                r.update(edge_mm=margin, contact_factor=factor)
            merit = (1 if golden else score)*min(probs)*factor
            options.append(dict(r, indices=group, eta=eta, value=merit/eta, merit=merit))
    return sorted(options, key=lambda r: -r['value'])


def choose(team, pos, tokens, seconds, opponents=(), golden=False, allow_pair=False, yaw=None,
           *, baseline=False, simplify=True, timing=DEFAULT_TIMING, slip=Slip(),
           options=DEFAULT_OPTIONS):
    """Plan from a checked snapshot. options=None selects the V4.2 single-step reference."""
    if options is not None and timing is not None and not baseline:
        from strategy import plan_match
        return plan_match(team, pos, tokens, seconds, opponents, golden, allow_pair,
                          yaw, timing, slip, options, simplify)
    if baseline:
        timing = None
    opponents = tuple(opponents)
    plans = candidates(team, pos, tokens, seconds, golden, opponents, allow_pair,
                       baseline=baseline, yaw=yaw, timing=timing, slip=slip)
    if not plans:
        return None
    grid = _Roadmap([*opponents, *((*t['xy'], 34) for t in tokens)], cache=not baseline)
    best = None
    for opt in (plans[:5] if baseline else plans):
        # The direct time underestimates travel even with anisotropic speed.
        # Do not discard a reachable sixth option.
        if not baseline and best and opt['value'] < best['value']-1e-12:
            break
        if timing is None:
            turn = abs(remainder(opt['yaw']-yaw, 2*pi))/.9 if yaw is not None else pi/.9
            lower = opt['eta'] + turn
        else:
            lower = opt['eta']
        if not baseline and (lower > seconds or (best and opt['merit']/lower < best['value']-1e-12)):
            continue
        # Only simplify travel to the staging point, before scoring its ETA.
        if timing is None:
            path = grid.path(pos, opt['stage'], simplify=simplify and not baseline)
            if not path:
                continue
            walk = sum(dist(a, b) for a,b in zip(path, path[1:]))
            eta = opt['eta'] + (walk-dist(pos, opt['stage']))/300 + turn
        else:
            choices = tuple(timing.approaches(yaw, opt['yaw'], slip))
            result = grid.timed_path(pos, opt['stage'], [c[2] for c in choices], simplify=simplify)
            if result is None:
                continue
            path, travel_s, index = result
            heading, turn_at, _ = choices[index]
            eta = travel_s + opt['turn_s'] + opt['push_s'] + opt['setup_s']
            opt = dict(opt, travel_s=travel_s, travel_yaw=heading, turn_at=turn_at)
        if eta <= seconds and (best is None or opt['merit']/eta > best['value']):
            best = dict(opt, path=path, eta=eta, value=opt['merit']/eta)
    return best


def align(x,y,yaw_error):
    """Local forward/lateral token offset mm, desired minus actual yaw in rad. Return mm/s, mm/s, mrad/s.
    Approach only; stop for replanning outside final window. No reverse without rear observation."""
    if not all(map(isfinite,[x,y,yaw_error])) or not 150<=x<=340 or abs(y)>85:return (0,0,0)
    da=remainder(yaw_error,2*pi)
    vx=min(100,max(0,1.6*(x-168.5))) if abs(y)<10 and abs(da)<.07 else 0
    return (round(vx),round(max(-80,min(80,1.6*y))),round(max(-500,min(500,da*1600))))
