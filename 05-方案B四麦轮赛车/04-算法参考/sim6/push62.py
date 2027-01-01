"""V6.2 observation-only swept-lane scorer. Field distances in mm, times in s.

The weights express relative preference, not fitted scoring probabilities.
This module has no simulator, motor, serial, image or model dependencies.
"""
from dataclasses import dataclass
from math import atan2, cos, dist, hypot, isfinite, sin

import planner
from push_model import Slip
from travel_time import MecanumTiming


@dataclass(frozen=True)
class Options:
    companions: bool = True
    anticipate: bool = True
    extra_lines: bool = True
    limit: int = 10

    def __post_init__(self):
        if type(self.limit) is not int or not 1 <= self.limit <= 32:
            raise ValueError('invalid candidate search limit')


def clamp(v, low, high):
    return min(high, max(low, v))


def opponent_at(obs, t):
    """Do not extrapolate a noisy velocity past 1.5 seconds."""
    x, y = obs[:2]
    vx, vy = obs[3:] if len(obs) == 5 else (0., 0.)
    dt = min(1.5, max(t, 0.)) * min(1., 390./max(1., hypot(vx, vy)))
    return x+vx*dt, y+vy*dt


def closest(start, end, speed, obs, t0=0., horizon=1.5):
    """Minimum simultaneous centre distance on the short constant-velocity part."""
    length = dist(start, end)
    dt = min(max(0., horizon-t0), length/speed)
    x, y = opponent_at(obs, t0)
    if not dt:
        return dist(start, (x,y)), t0
    u, v = opponent_at(obs, t0+dt)
    dx, dy = start[0]-x, start[1]-y
    vx = (end[0]-start[0])*speed/length - (u-x)/dt
    vy = (end[1]-start[1])*speed/length - (v-y)/dt
    s = clamp(-(vx*dx+vy*dy)/max(1.e-9, vx*vx+vy*vy), 0., dt)
    return hypot(dx+s*vx, dy+s*vy), t0+s


def corridor(team, origin, angle, length, tracks):
    """Project a 172 mm blade and two wings. Each token contributes at most once.

    origin = car centre at staging. length = distance to the final car centre.
    A captured row can transfer some thrust laterally to a piece ahead. Only a
    supporting pair that can actually meet while translating may extend the lane.
    """
    c, d = cos(angle), sin(angle)
    gx = origin[0] + (length+168.5)*c
    gy = origin[1] + (length+168.5)*d
    candidates = []
    for q in tracks:
        x, y = q['xy']
        dx, dy = x-origin[0], y-origin[1]
        u, w = c*dx+d*dy, -d*dx+c*dy
        if not (153 < u < length+168.5 and abs(w)<158):
            continue
        if planner.in_goal(team, (x,y)):
            continue
        candidates.append((u, q['uid'], w, q))
    influence = []
    forecasts = []
    for u, uid, w, q in sorted(candidates):
        e = abs(w)
        # Central capture, then a steep loss of retention outside the wing tips.
        direct = max(0., .97-.0025*min(e,46.)-.0135*max(0.,e-46.))
        support = 0.
        for u0, w0, k in influence:
            shift = abs(w-w0)
            if shift < 65 and u-u0 > 12:
                support = max(support, k*(1.-(shift/66.)**2))
        contact = max(direct, .66*support)
        if contact <= .06:
            continue
        influence.append((u,w,contact))
        px, py = gx-w*d, gy+w*c
        depth = (px if team=='white' else -px)
        # Soft margin near lines. Do not count a piece predicted outside the goal.
        edge = min(depth-1133.5, 1466.5-depth, 266.5-abs(py))
        margin = clamp(edge/46., 0., 1.)
        # Dense collisions reduce confidence in retention of a single piece.
        carry = contact*margin*min(1., (length+168.5-u)/67.)
        carry *= max(.52, 1.-.052*max(0,len(influence)-3))
        forecasts.append((uid, q['team']==team, q['points'], carry, contact))
    return forecasts


def candidate_lines(team, q, tracks, extra=True):
    """Explore straight, oblique and laterally offset pushes toward own goal."""
    sign = -1 if team=='red' else 1
    x, y = q['xy']
    base = clamp(y, -186., 186.)
    lines = [(0., base)]
    if extra:
        lines += [(0., 0.), (0., -164.), (0., 164.)]
        # Side-by-side capture with the anchor displaced toward one wing.
        for dy in (-32., 32.):
            lines.append((dy, clamp(y+dy, -172., 172.)))
    for dy, gy in dict.fromkeys(lines):
        py = y + dy
        gx = sign*1240.
        angle = atan2(gy-py, gx-x)
        c, d = cos(angle), sin(angle)
        behind = 294.
        for r in tracks:
            dx, ry = r['xy'][0]-x, r['xy'][1]-py
            if abs(-d*dx+c*ry) < 242.:
                back = -(dx*c+ry*d)
                if back < 780.:
                    behind = max(behind, 268.+back)
        stage = (x-c*behind, py-d*behind)
        finish = (gx-c*168.5, gy-d*168.5)
        if planner.legal(stage,196) and planner.legal(finish,196):
            yield stage, finish, angle


def score_lane(team, pos, stage, finish, angle, anchor, tracks, opponent, now,
               failed, left, options, golden):
    """Score a proposed push before A*. Travel cost is a conservative ranking proxy."""
    length = dist(stage,finish)
    items = corridor(team,stage,angle,length,tracks)
    k = anchor['uid']
    main = next((v for uid,own,_,v,_ in items if uid==k and own),0.)
    if main <= .035:
        return None
    own, wrong, extra, driven = [], [], 0., []
    projected = 0.
    other_mass = 0.
    main_value = 1 if golden else anchor['points']
    for uid, ours, pts, w, contact in items:
        if contact>=.32 or uid==k:
            driven.append(uid)
        if ours:
            projected += pts*w
            if w>=.32 or uid==k:
                own.append(uid)
            if uid!=k:
                extra += (1 if golden else pts)*w*(.32 if failed.get(uid,0)>now else 1.)
        else:
            if w>=.32:
                wrong.append(uid)
            other_mass += w
    base = main_value*(.65+.35*main)
    bonus = 0.
    if options.companions:
        bonus = .93*min(extra,10.) + .24*max(0.,extra-10.) - .27*other_mass
    value = max(.2*base, base+bonus)
    if golden:
        value = min(1.6, value)
    travel = dist(pos,stage)/281.
    push = length/165.
    seconds = travel+push+1.25
    if left < seconds:
        value *= max(.09, min(1.,left/seconds)**3)
    if failed.get(k,0)>now:
        value *= .07
    r = max(0., opponent[2]-188.)
    clearance = planner.distance_to_segment(opponent[:2],stage,finish)-r
    # The existing controller already discounts a presently occupied lane.
    if clearance < 365:
        value *= .08
    risk, eta = 0., 0.
    if options.anticipate:
        approach, eta = closest(pos,stage,275.,opponent)
        # Avoid treating the extrapolation at t+1.5 s as a new stationary
        # obstacle at the far end of an 8 s push. Only overlapping times count.
        conflict = clamp((422+r-approach)/95.,0.,1.)
        risk = .45*conflict
        if travel < 1.5:
            gap, crossing = closest(stage,finish,165.,opponent,travel)
            near = clamp((443+r-gap)/115.,0.,1.)
            if near > risk:
                risk, eta = near, crossing
        value *= 1.-.65*risk
    result = dict(anchor=k, own=sorted(own), wrong=sorted(wrong),
                  driven=sorted(driven), projected=round(projected,3),
                  lead=round(main*main_value,3), extra=round(extra,3),
                  load=round(other_mass,3), risk=round(risk,3),
                  approach_s=round(eta,3), duration_s=round(seconds,3),
                  lane_mm=round(clearance,1))
    # Diminishing return for a long, risky attempt at a crowded gate.
    return value**.76/(seconds+1.), result


def choose(team, pos, tracks, opponent, yaw, now, failed, left, *,
           options=Options(), timing=MecanumTiming(520.,.94), golden=False):
    """A single priority target is tracked for control. Companion IDs are predictions."""
    if team not in ('red','white') or len(pos)!=2 or not all(map(isfinite, (*pos,yaw,left,now))):
        raise ValueError('invalid planning input')
    if (not tracks or not opponent or left<=0 or len(opponent) not in (3,5)
            or not all(map(isfinite,opponent)) or opponent[2]<0):
        return None
    sign = -1 if team=='red' else 1
    if len({q['uid'] for q in tracks}) != len(tracks):
        raise ValueError('duplicate track id')
    if any(q['team'] not in ('red','white') or len(q['xy'])!=2 or
           not isfinite(q.get('seen',now)) or q.get('seen',now)>now or
           not all(map(isfinite,q['xy'])) or q['points'] not in (1,2,3,5,10)
           for q in tracks):
        return None
    tracks = sorted(tracks, key=lambda q:q['uid'])
    obstacles = [(*q['xy'],34.) for q in tracks]+[opponent[:3]]
    graph = planner._Roadmap(obstacles,radius=185.)
    if not graph.clear(pos,pos):
        return None
    candidates = []
    for q in tracks:
        x,y = q['xy']
        if (q['team']!=team or planner.in_goal(team,(x,y)) or abs(y)>795.
                or x*sign < -1010. or not 0<=now-q.get('seen',now)<=180):
            continue
        for stage,finish,heading in candidate_lines(team,q,tracks,options.extra_lines):
            if not graph.clear(stage,stage):
                continue
            ranked = score_lane(team,pos,stage,finish,heading,q,tracks,opponent,
                                now,failed,left,options,golden)
            if ranked:
                rank, info = ranked
                candidates.append((rank,q['uid'],stage,finish,heading,info))
    metric = timing.metric(yaw, Slip())
    for rank,k,stage,finish,heading,info in sorted(candidates,key=lambda x:-x[0])[:options.limit]:
        path = graph.path(pos,stage,metric=metric)
        if path:
            info['rank'] = round(rank,6)
            info['choices'] = len(candidates)
            return dict(path=path,finish=finish,yaw=heading,planner='sweep',
                        travel_yaw=heading,uid=[k],forecast=info)
    return None


def meter_approach(pose, cmd, opponent):
    """Scale only the commanded translation on closing approaches.

    The original hard stop and yield are evaluated before this function.
    Leave retreating and stationary commands unchanged.
    """
    u,v,w = cmd
    dx,dy = opponent[0]-pose[0], opponent[1]-pose[1]
    gap = hypot(dx,dy)
    if gap>=560 or gap<1 or not (u or v):
        return cmd
    c,d = cos(pose[2]),sin(pose[2])
    radial = ((u*c-v*d)*dx+(u*d+v*c)*dy)/gap
    if radial<=5.:
        return cmd
    other = 0. if len(opponent)==3 else clamp(-(opponent[3]*dx+opponent[4]*dy)/gap,-310.,310.)
    closing = radial+other
    if closing<=10 and gap>400:
        return cmd
    scale = clamp((gap-364.)/(40.+.25*max(0.,closing)), .12 if gap>=378. else 0., 1.)
    return (round(u*scale), round(v*scale), w)
