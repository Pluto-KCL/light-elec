"""Find a short, checked clearance move when a stationary give-way is unsafe."""
from math import atan2, cos, dist, pi, sin
import planner


def clearance(pose, intent, tracks, phase, goal=None):
    if phase not in ('travel','recover','release','scan') or not intent:
        return None
    pos=pose[:2]
    gap=dist(pos,intent.xy)
    if not 383<=gap<=660 or intent.confidence<.40:
        return None
    closing=intent.closing(pos)
    backing=intent.mode=='return' and closing>=62
    if not backing and not (closing>175 and intent.mode in ('travel','cross')):
        return None
    if phase in ('recover','release') and goal and dist(goal,intent.xy)>gap+60:
        return None
    # A stationary car at this position is on the forecast sweep. Compare
    # escape endpoints only if their entire segment is clear of tracked pieces.
    future=[intent.point(t) for t in (.24,.48,.76,1.02)]
    if min(dist(p,pos) for p in future)>(354 if backing else 316):
        return None
    angle=atan2(pos[1]-intent.xy[1],pos[0]-intent.xy[0])
    tracks=tuple(tracks)
    best=None
    for k in (0,1,-1,2,-2,3,-3):
        a=angle+k*pi/8
        d=(cos(a),sin(a))
        q=(pos[0]+178*d[0],pos[1]+178*d[1])
        if (not planner.legal(q,196.) or dist(q,intent.xy)<=gap+72 or
          any(planner.distance_to_segment(obj['xy'],pos,q)<min(225.,dist(obj['xy'],pos))-.01
              for obj in tracks)):
            continue
        separation=min(dist((pos[0]+r*d[0],pos[1]+r*d[1]),o)
                       for r,o in zip((10,45,86,121),future))
        merit=separation+.18*dist(q,future[-1])
        if best is None or merit>best[0]:
            best=merit,q
    return best[1] if best else None
