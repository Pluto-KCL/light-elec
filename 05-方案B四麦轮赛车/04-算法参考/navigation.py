"""V5 static clearance costs and safe-interval A* for a fixed body heading."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import ceil, dist, hypot

from planner import distance_to_segment
from safe_intervals import first_departure

STEP = 50
MOVES = tuple((x*STEP,y*STEP) for x,y in
              ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)))


def wall_gap(p, radius):
    return min(1500-abs(p[0]), 1000-abs(p[1]))-radius


class ClearanceMap:
    """One scene. Cache geometry, never the time of a dynamic collision."""
    def __init__(self, discs, options):
        self.discs = tuple(discs)
        self.radius = options.radius
        self.buffer = options.clearance
        self.weight = options.risk_weight
        self.near, self.edges = {}, {}
        self.component = None

    def gap(self, a, b, discs=None):
        best = min(wall_gap(a,self.radius),wall_gap(b,self.radius))
        if best <= 0:
            return best
        for x,y,r in self.discs if discs is None else discs:
            best = min(best,distance_to_segment((x,y),a,b)-self.radius-r)
            if best <= 0:
                break
        return best

    def edge(self, a, b):
        """Return risk seconds per second of motion. None means a hard collision."""
        key = a,b
        if key in self.edges:
            return self.edges[key]
        length = dist(a,b)
        if length <= 75.000001:
            if a not in self.near:
                span = self.radius+self.buffer+75.000001
                self.near[a] = [(x,y,r) for x,y,r in self.discs
                                if abs(x-a[0])<=span+r and abs(y-a[1])<=span+r]
            gap = self.gap(a,b,self.near[a])
            if gap <= 0:
                value = None
            elif gap >= self.buffer or not self.weight:
                value = 0.
            else:
                value = self.weight*(1-gap/self.buffer)**2
        else:
            # Hard check over the entire segment, including non-grid endpoints.
            gap = self.gap(a,b)
            if gap <= 0:
                value = None
            elif gap >= self.buffer or not self.weight:
                value = 0.
            else:
                # Avoid charging a long segment for one brief close passage.
                n = ceil(length/STEP)
                prev, total = a, 0.
                for i in range(1,n+1):
                    pt = b if i==n else (a[0]+(b[0]-a[0])*i/n,a[1]+(b[1]-a[1])*i/n)
                    rate = self.edge(prev,pt)
                    if rate is None:
                        value = None
                        break
                    total += rate
                    prev = pt
                else:
                    value = total/n
        self.edges[key] = value
        return value

    def map_component(self, start):
        # Only a complete, timeless flood proves disconnection. A missed
        # deadline or occupied time window is never a connectivity proof.
        if self.component and self.component[0] == start:
            return
        seen, work = {start}, [start]
        while work:
            a = work.pop()
            for dx,dy in MOVES:
                b = a[0]+dx,a[1]+dy
                if b not in seen and self.edge(a,b) is not None:
                    seen.add(b)
                    work.append(b)
        self.component = start,tuple(seen)

    def can_reach(self,start,goal):
        if not self.component or self.component[0]!=start or self.edge(start,goal) is not None:
            return True
        return any(dist(p,goal)<=STEP*1.5 and self.edge(p,goal) is not None
                   for p in self.component[1])

    def simplify(self, path, metric):
        """Retain line-of-sight cuts only when travel plus risk does not increase."""
        if len(path) <= 2:
            return path
        costs = [0.]
        for a,b in zip(path,path[1:]):
            dt = metric(b[0]-a[0],b[1]-a[1])
            costs.append(costs[-1]+dt*(1+self.edge(a,b)))
        result, i = [path[0]], 0
        while i < len(path)-1:
            a = path[i]
            for j in range(len(path)-1,i+1,-1):
                b = path[j]
                rate = self.edge(a,b)
                if rate is None:
                    continue
                cost = metric(b[0]-a[0],b[1]-a[1])*(1+rate)
                if cost <= costs[j]-costs[i]+1e-10:
                    break
            else:
                j = i+1
            result.append(path[j])
            i = j
        return result


@dataclass(slots=True, eq=False)
class _Label:
    p: tuple
    arrival: float
    until: float
    risk: float
    departure: float = 0.
    parent: object = None
    dead: bool = False


def _extract(node):
    states = []
    while node is not None:
        states.append(node)
        node = node.parent
    states.reverse()
    path = [q.p for q in states]
    schedule = [(0. if i==0 else q.arrival,
                 states[i+1].departure if i+1<len(states) else q.arrival)
                for i,q in enumerate(states)]
    travel = sum(max(0.,b.arrival-b.departure) for b in states[1:])
    wait = max(0.,states[-1].arrival-travel-states[0].arrival)
    return dict(path=path, schedule=schedule, travel_s=travel, wait_s=wait,
                risk_s=states[-1].risk, arrival_s=states[-1].arrival)


def navigate(grid, field, start, goal, metric, *, deadline, initial_turn=0.,
             tail=(), pending=(), simplify=True):
    """A* on (point, safe interval). All times are relative to this observation.

    Waiting is allowed only within one safe interval. Tail windows include the
    whole post-arrival action. A shortcut is returned only after re-scheduling.
    """
    start, goal = tuple(start),tuple(goal)
    if (deadline < initial_turn or grid.edge(start,start) is None
            or grid.edge(goal,goal) is None):
        return None
    radius = grid.radius
    dynamic = bool(field.segments)
    # A goal isolated by static discs cannot be opened by any future
    # opponent motion. Compute this proof once, ignoring all moving discs.
    if dynamic and grid.edge(start,goal) is None and grid.component is None:
        grid.map_component(start)
    if not grid.can_reach(start,goal):
        return None
    source = field.windows(start,radius)
    target = field.arrival_windows(goal,radius,tail,pending)
    if not source or source[0][0]>0 or source[0][1]<initial_turn or not target:
        return None
    earliest = initial_turn+metric(goal[0]-start[0],goal[1]-start[1])
    if earliest > min(deadline,target[-1][1])+1e-10:
        return None

    def run(chain=None):
        first = _Label(start, initial_turn, source[0][1], 0.)
        serial = count()
        q = [(initial_turn,0.,next(serial),first,0)]
        fronts = {(start,0): [first]}
        best, limit = None, float('inf')
        moves = [(dx,dy,metric(dx,dy)) for dx,dy in MOVES]
        heuristic = {goal:0.}

        def connect(cur, b, dt, final, k):
            nonlocal best,limit
            p = cur.p
            if cur.arrival+dt > deadline+1e-10:
                return
            if not final and chain is None and not dynamic:
                prior = fronts.get((b,0))
                if prior and any(n.arrival <= cur.arrival+dt+1e-10 and n.risk <= cur.risk+1e-10
                                 for n in prior):
                    return
            h = heuristic.get(b)
            if h is None:
                h = heuristic[b] = metric(goal[0]-b[0],goal[1]-b[1])
            if (cur.arrival+dt+h > deadline+1e-10 or cur.arrival+cur.risk+dt+h >= limit-1e-10):
                return
            rate = grid.edge(p,b)
            if rate is None:
                return
            risk = cur.risk+dt*rate
            windows = target if final else field.windows(b,radius)
            blocked = field.forbidden(p,b,dt,radius) if dynamic else ()
            for index,(left,right) in enumerate(windows):
                lo = max(cur.arrival,left-dt)
                hi = min(cur.until,right-dt,deadline-dt-h)
                if lo > hi+1e-10:
                    continue
                depart = first_departure(lo,max(lo,hi),blocked)
                if depart is None:
                    continue
                arrival = depart+dt
                cost = arrival+risk
                if cost+h >= limit-1e-10:
                    continue
                if final:
                    limit = cost
                    best = _Label(b,arrival,right,risk,depart,cur)
                    continue
                key = (b,index) if chain is None else (k,index)
                labels = fronts.setdefault(key,[])
                # Keep earlier arrivals if a subsequent safe window is tight.
                # Waiting is possible in this same interval; never compare
                # arrivals separated by a moving obstacle's occupied interval.
                if any(n.arrival <= arrival+1e-10 and n.risk <= risk+1e-10 for n in labels):
                    continue
                new = _Label(b,arrival,right,risk,depart,cur)
                for n in labels:
                    if arrival <= n.arrival+1e-10 and risk <= n.risk+1e-10:
                        n.dead = True
                labels[:] = [n for n in labels if not n.dead]
                labels.append(new)
                # Retain earliest arrival and best risk-adjusted arrival to
                # bound the work on small embedded computers.
                if len(labels)>2:
                    early = min(labels,key=lambda n:n.arrival)
                    cheap = min(labels,key=lambda n:n.arrival+n.risk)
                    for n in labels:
                        n.dead = n is not early and n is not cheap
                    labels[:] = [n for n in labels if not n.dead]
                if not new.dead:
                    heappush(q,(cost+h,h,next(serial),new,k))

        while q:
            f,_,_,node,k = heappop(q)
            if f >= limit-1e-10:
                break
            if node.dead:
                continue
            x,y = node.p
            if chain is not None:
                b = chain[k+1]
                connect(node,b,metric(b[0]-x,b[1]-y),k+1==len(chain)-1,k+1)
                continue
            if node is first or dist(node.p,goal) <= 1.5*STEP:
                connect(node,goal,metric(goal[0]-x,goal[1]-y),True,k+1)
            if node.arrival+node.risk+metric(goal[0]-x,goal[1]-y) >= limit-1e-10:
                continue
            for dx,dy,dt in moves:
                b = x+dx,y+dy
                if b != goal:
                    connect(node,b,dt,False,k+1)
        return _extract(best) if best else None

    result = run()
    if not result:
        if not dynamic:
            grid.map_component(start)
        return None
    if simplify and len(result['path'])>2:
        shorter = grid.simplify(result['path'],metric)
        if len(shorter)<len(result['path']):
            revised = run(shorter)
            if revised and (revised['arrival_s']+revised['risk_s'] <=
                            result['arrival_s']+result['risk_s']+1e-9):
                result = revised
    path = result['path']
    result['gap_mm'] = min(grid.gap(a,b) for a,b in zip(path,path[1:]))
    return result
