"""V7.1 competition decisions from player-visible observations only."""
from math import cos, sin, dist, hypot
from intent71 import clip
from .push62 import opponent_at


def stake(team, pose, angle, tracks, now):
    """Points close to the front of our blade. One credit per visible puck."""
    c,s = cos(angle),sin(angle)
    value = 0.
    for q in tracks:
        if q['team']!=team or not 0<=now-q.get('seen',now)<=160:
            continue
        dx,dy = q['xy'][0]-pose[0], q['xy'][1]-pose[1]
        along,across = dx*c+dy*s, abs(dy*c-dx*s)
        if 96<=along<=405 and across<=140:
            value += q['points']*q.get('probability',1.)*clip((170-across)/85.,.30,1.)
    return value


def retain(pose, intent, value, remaining, *, stalled=False):
    """Bounded stationary observation, never an instruction to press harder."""
    if (intent is None or intent.confidence < .44 or value < 1.5
            or remaining<5 or intent.mode not in ('stop','brake','return','cross','travel')):
        return 0
    gap = dist(pose[:2],intent.xy)
    # Someone approaching quickly, or already inside our buffer, gets priority.
    if not 352<=gap<615 or intent.closing(pose)>37:
        return 0
    if dist(pose[:2],intent.point(.55))<gap-20:
        return 0
    # Waiting costs time but abandoning committed pieces costs the approach
    # as well. Use at most 12% of the available clock and three seconds.
    budget = min(3000, 1280+int(275*value), int(120*remaining))
    return min(1120,budget) if stalled else budget


def reserve(pose,cmd,opponent,intent,phase,*,fixed=False):
    """Only reduce translation on an intersecting, closing approach.

    A rival near its scoring zone may reverse towards the field. Leave space
    near its expected return lane, including while we release or back off.
    """
    u,v,w = cmd
    if not (u or v) or intent is None or phase not in ('travel','recover','release'):
        return cmd
    x,y,a = pose
    dx,dy = opponent[0]-x,opponent[1]-y
    gap = hypot(dx,dy)
    if gap>855:
        return cmd
    c,s = cos(a),sin(a)
    vx,vy = u*c-v*s,u*s+v*c
    if dx*vx+dy*vy<=0:
        return cmd
    # Do not create motion inside the original yield guard.
    if gap<378:
        return 0,0,w
    near_goal = (not fixed and intent.sign*opponent[0]>858 and abs(opponent[1])<402
                 and intent.mode in ('push','return','brake','stop'))
    closest = gap
    for t in (.24,.48,.75,1.05):
        ox,oy = opponent_at(opponent,t) if fixed else intent.point(t)
        q = (x+vx*t,y+vy*t)
        closest = min(closest,dist(q,(ox,oy)))
        if near_goal:
            back = max(774.,intent.sign*opponent[0]-152.*t)
            closest = min(closest,dist(q,(intent.sign*back,opponent[1])))
    if not near_goal and phase=='travel' and not fixed:
        # The V6.2 approach meter already covers a stationary or retreating
        # obstacle. Avoid a second stop in the 378..420 mm hysteresis band.
        if intent.closing(pose)<72 or closest>=358:
            return cmd
    if closest>=408:
        return cmd
    # Reserve at least stopping distance plus the rival's possible motion.
    closing = max(0., intent.closing(pose))
    if fixed:
        closing = max(0.,-(opponent[3]*dx+opponent[4]*dy)/gap) if len(opponent)==5 else 0.
    if near_goal:
        closing = max(139.,closing)
    margin = (380. if near_goal else 361.) + min(172.,closing*(1.03 if near_goal else .48))
    scale = clip((gap-margin)/max(60., .49*hypot(u,v)), 0., 1.)
    return round(u*scale),round(v*scale),w


def availability(team,pos,tracks,intent,now):
    """Discount an anchor only when the rival's observed sweep gets there first.

    The board and the hard obstacle circles are unchanged. Return a decision
    copy of the per-piece confidence and an audit of the applied reductions.
    """
    if (not intent or intent.confidence<.50 or intent.mode in ('stop','brake')
            or not 0<=now-intent.stamp<=110 or not 0<=now-intent.time<=40):
        return tracks,{}
    future=[(t,intent.point(t)) for t in (.3,.6,1.,1.5)]
    if dist(intent.xy,future[-1][1])<65.:
        return tracks,{}
    weighted=[]
    cuts={}
    for q in tracks:
        xy=q['xy']
        own=dist(pos,xy)
        if (q['team']!=team or not 0<=now-q.get('seen',now)<=160 or
                own<275 or dist(intent.xy,xy)>790):
            weighted.append(q)
            continue
        # The rival must enter a 214 mm contact envelope before our quickest
        # straight approach. Uncertainty increases with the prediction horizon.
        advance=dist(intent.xy,xy)
        risk=max(clip((214.-dist(o,xy))/76.,0.,1.)
                 *clip((advance-dist(o,xy))/78.,0.,1.)
                 *clip(((own-182.)/336.-t+.12)/.45,0.,1.)
                 *(1.-.26*t) for t,o in future)
        cut=.72*intent.confidence*risk
        if cut<.075:
            weighted.append(q)
            continue
        cuts[q['uid']]=round(cut,4)
        weighted.append(dict(q,probability=q.get('probability',1.)*(1.-cut)))
    return weighted,cuts
