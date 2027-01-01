"""V2 offline planning. World mm (red goal -X), yaw rad CCW. No actuator/serial writes."""
from math import hypot,cos,sin,atan2,dist,ceil,pi,remainder,isfinite
from heapq import heappush,heappop

def world(pose,local):
    x,y,yaw=pose;u,v=local
    return x+u*cos(yaw)-v*sin(yaw),y+u*sin(yaw)+v*cos(yaw)

def in_goal(team,p,margin=0):
    if team not in ('red','white') or margin<0:raise ValueError('team or margin')
    x,y=p;depth=(x if team=='white' else -x)-1100;pad=33.5+margin
    return pad<depth<400-pad and abs(y)<300-pad

def route(p,g):
    dx,dy=g[0]-p[0],g[1]-p[1];d=hypot(dx,dy)
    if d<1:raise ValueError('already at target')
    ux,uy=dx/d,dy/d
    def behind(a,b):return (a[0]-ux*b,a[1]-uy*b)
    return dict(yaw=atan2(uy,ux),stage=behind(p,248.5),
                contact=behind(p,168.5),finish=behind(g,168.5),
                exit=behind(g,248.5),distance=d,goal=g)

def distance_to_segment(p,a,b):
    x,y=b[0]-a[0],b[1]-a[1]
    t=max(0,min(1,((p[0]-a[0])*x+(p[1]-a[1])*y)/max(1e-9,x*x+y*y)))
    return dist(p,(a[0]+x*t,a[1]+y*t))
def legal(p,r):return abs(p[0])+r<1500 and abs(p[1])+r<1000
def astar(start,goal,blocks,step=50,radius=205):
    """Conservative free-drive approximation. blocks are (x,y,r) inflated by robot radius here."""
    if step<=0 or radius<=0:raise ValueError('step/radius')
    def clear(a,b):
        return legal(a,radius) and legal(b,radius) and all(distance_to_segment((x,y),a,b)>radius+r for x,y,r in blocks)
    if not clear(start,start) or not clear(goal,goal):return None
    if clear(start,goal):return [start,goal]
    q=[(dist(start,goal),0,start)];cost={start:0};prev={start:None}
    while q:
        _,g,p=heappop(q)
        if g>cost[p]:continue
        if dist(p,goal)<=step*1.5 and clear(p,goal):
            path=[goal]
            while p is not None:path.append(p);p=prev[p]
            return path[::-1]
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            b=(p[0]+dx*step,p[1]+dy*step);v=g+step*hypot(dx,dy)
            if v>=cost.get(b,1e20) or not clear(p,b):continue
            prev[b]=p;cost[b]=v;heappush(q,(v+dist(b,goal),v,b))
    return None

def candidates(team,pos,tokens,seconds,golden=False,opponents=(),allow_pair=False):
    """tokens: team, xy tuple, points or None, confidence proxy. Opponents: (x,y,r).
    Pair mode targets two adjacent, already aligned tokens. Not a contact dynamics model."""
    if team not in ('red','white'):raise ValueError('team')
    if not isfinite(seconds) or seconds<=0:return []
    options=[]
    own=[i for i,t in enumerate(tokens) if t['team']==team and not in_goal(team,t['xy'])]
    groups=[(i,) for i in own]
    if allow_pair and not golden:
        groups += [(i,j) for i in own for j in own if i<j and 67<=dist(tokens[i]['xy'],tokens[j]['xy'])<=92]
    for group in groups:
        items=[tokens[i] for i in group]
        p=tuple(sum(t['xy'][ax] for t in items)/len(items) for ax in (0,1))
        probs=[t.get('probability',0) for t in items]
        if not all(0<pr<=1 for pr in probs):continue
        score=sum((t['points'] or 1) for t in items)
        for y in (0,100,-100,200,-200):
            g=(-1280 if team=='red' else 1280,y)
            if dist(p,g)<1:continue
            r=route(p,g);a=r['yaw'];unit=(cos(a),sin(a))
            offsets=[(t['xy'][0]-p[0],t['xy'][1]-p[1]) for t in items]
            if any(abs(u*unit[0]+v*unit[1])>6 for u,v in offsets):continue
            if not all(in_goal(team,(g[0]+u,g[1]+v),25) for u,v in offsets):continue
            if not all(legal(r[k],205) for k in ('stage','contact','finish','exit')):continue
            if any(distance_to_segment((x,y0),r['stage'],g)<=205+rad for x,y0,rad in opponents):continue
            # Swept half-width 125 + token radius + margin. Reject any unintentional contacts.
            if any(distance_to_segment(t['xy'],r['stage'],g)<168 for i,t in enumerate(tokens) if i not in group):continue
            walk=dist(pos,r['stage'])
            time=walk/300+r['distance']/160+2.0  # alignment/release allowance, add turn in choose
            if time>seconds:continue
            merit=(1 if golden else score)*min(probs)*(.75 if len(items)==2 else 1)
            options.append(dict(r,indices=group,eta=time,value=merit/time,merit=merit))
    return sorted(options,key=lambda r:-r['value'])
def choose(team,pos,tokens,seconds,opponents=(),golden=False,allow_pair=False,yaw=None):
    blocks=list(opponents)+[(*t['xy'],34) for t in tokens]
    plans=candidates(team,pos,tokens,seconds,golden,opponents,allow_pair)
    feasible=[]
    for opt in plans[:5]:
        path=astar(pos,opt['stage'],blocks)
        if not path:continue
        eta=opt['eta']+(sum(dist(a,b) for a,b in zip(path,path[1:]))-dist(pos,opt['stage']))/300
        eta+=abs(remainder(opt['yaw']-yaw,2*pi))/.9 if yaw is not None else pi/.9
        if eta<=seconds:feasible.append(dict(opt,path=path,eta=eta,value=opt['merit']/eta))
    return max(feasible,key=lambda r:r['value'],default=None)
def align(x,y,yaw_error):
    """Local forward/lateral token offset mm, desired minus actual yaw in rad. Return mm/s, mm/s, mrad/s.
    Approach only; stop for replanning outside final window. No reverse without rear observation."""
    if not all(map(isfinite,[x,y,yaw_error])) or not 150<=x<=340 or abs(y)>85:return (0,0,0)
    da=remainder(yaw_error,2*pi)
    vx=min(100,max(0,1.6*(x-168.5))) if abs(y)<10 and abs(da)<.07 else 0
    return (round(vx),round(max(-80,min(80,1.6*y))),round(max(-500,min(500,da*1600))))
