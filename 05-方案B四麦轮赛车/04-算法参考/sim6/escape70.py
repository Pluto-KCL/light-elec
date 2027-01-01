"""Search for a usable staging interval and a short way out of blocked pockets."""
from math import cos, sin, sqrt, dist, pi
import planner
from .push62 import candidate_lines, closest


def pocket_lines(team,anchor,obstacles):
    """First free interval behind a puck, even with another row farther back.

    The original 'behind every puck' estimate can put the staging point past
    the wall. Intersect the backward ray with each inflated observed disc.
    A* must still verify approach connectivity from the actual pose.
    """
    for origin,finish,angle in candidate_lines(team,anchor,()):
        u,v=cos(angle),sin(angle)
        base=origin[0]+294*u,origin[1]+294*v
        blocked=[]
        for x,y,r in obstacles:
            dx,dy=base[0]-x,base[1]-y
            reach=185.+r+9.
            off=abs(dx*v-dy*u)
            if off<reach:
                centre=dx*u+dy*v
                half=sqrt(max(0.,reach*reach-off*off))
                if centre+half>=268.:
                    blocked.append((centre-half,centre+half))
        step=268.
        for low,high in sorted(blocked):
            if step<low:
                break
            if step<=high:
                step=high+1.
        stage=(base[0]-step*u,base[1]-step*v)
        if planner.legal(stage,196.) and dist(stage,finish)>100.:
            yield stage,finish,angle


DIRECTIONS=tuple((cos(i*pi/8),sin(i*pi/8)) for i in range(16))


def exit_goal(team,pos,tracks,other,history,left):
    """Receding-horizon release, with a hard opponent and wall exclusion.

    A blocked start already overlaps the virtual safety discs of movable pucks.
    Moving away can brush those pucks; a recovery is never a clear A* route.
    A recent history discourages the A-B-A cycling of a pure clearance score.
    """
    if left<1. or not other:
        return None
    rocks=[t['xy'] for t in tracks]
    secured=[t['xy'] for t in tracks if t['team']==team and planner.in_goal(team,t['xy'])]
    pending=[t for t in tracks if t['team']==team and not planner.in_goal(team,t['xy'])]
    if not pending:
        return None
    # Evaluate only a small beam of short, low-speed translations. Stop as
    # soon as a clear planning origin is reachable with one more translation.
    beam=[(0.,pos,())]
    seen=tuple(history)
    best=None
    for depth in range(1,4 if left>8. else 2):
        next_beam=[]
        for penalty,centre,path in beam:
            for ux,uy in DIRECTIONS:
                q=centre[0]+246.*ux,centre[1]+246.*uy
                if not planner.legal(q,205.) or any(dist(q,v)<125. for v in (pos,*path)):
                    continue
                gap=planner.distance_to_segment(other[:2],centre,q)
                if gap<max(408.,other[2]+204.):
                    continue
                if not path and closest(centre,q,157.,other)[0]<387.:
                    continue
                if any(planner.distance_to_segment(r,centre,q)<min(209.,dist(r,centre))-.1
                       for r in secured):
                    continue
                clearance=min((dist(q,p) for p in rocks),default=500.)
                minimum=min((planner.distance_to_segment(p,centre,q) for p in rocks),default=500.)
                cycle=sum(130.*max(0.,1.-dist(q,p)/185.) for p in seen)
                cost=penalty+cycle+.9*max(0.,186.-minimum)+13.
                # Prefer a place from which the next high-value staging point
                # can be reached directly. No speculative route is executed.
                free=clearance>248.
                merit=0.
                if free:
                    sign=1 if team=='white' else -1
                    merit=max(t['points']/(1.+dist(q,(t['xy'][0]-sign*290.,
                                                        t['xy'][1]))/535.) for t in pending)
                rank=min(clearance,335.)-cost+(115. if free else 0.)+merit*9.
                trail=path+(q,)
                if best is None or rank>best[0]:
                    best=(rank,trail,free)
                next_beam.append((rank,cost,q,trail))
        if not next_beam or (best and best[2]):
            break
        beam=[(c,q,t) for r,c,q,t in sorted(next_beam,reverse=True)[:4]]
    return (best[1][0],len(best[1])) if best else None
