"""Offline geometry helper. World units mm. Not a collision checker or an actuator."""
from math import hypot,cos,sin,atan2

def world(pose,local):
    x,y,yaw=pose;u,v=local
    return (x+u*cos(yaw)-v*sin(yaw),y+u*sin(yaw)+v*cos(yaw))

def in_goal(team,p,margin=0):
    if team not in ('red','white') or margin<0:raise ValueError('team or margin')
    x,y=p
    depth=(x if team=='white' else -x)-1100
    pad=33.5+margin
    return pad<depth<400-pad and abs(y)<300-pad

def route(p,g):
    dx,dy=g[0]-p[0],g[1]-p[1];d=hypot(dx,dy)
    if d<1:raise ValueError('already at target')
    ux,uy=dx/d,dy/d
    def behind(a,b):return (a[0]-ux*b,a[1]-uy*b)
    return dict(yaw=atan2(uy,ux),stage=behind(p,248.5),
                contact=behind(p,168.5),finish=behind(g,168.5),
                exit=behind(g,248.5),distance=d,goal=g)

def candidates(team,pos,tokens,seconds,golden=False):
    """Each token: team, xy, points (or None), probability for the current conditions.
    Returns scored suggestions. Always check obstacles, turning and endpoint clearance separately.
    Include other team's tokens in tokens to reject occupied goal slots."""
    options=[]
    for i,t in enumerate(tokens):
        if t['team']!=team or in_goal(team,t['xy']):continue
        points=t['points'] or 1
        if not (0<=t['probability']<=1 and points>0):raise ValueError('probability or score')
        if not t['probability']:continue
        for y in (0,100,-100,200,-200):
            g=(-1280 if team=='red' else 1280,y)
            if not in_goal(team,g,25):continue
            if any(hypot(a['xy'][0]-g[0],a['xy'][1]-g[1])<90 for j,a in enumerate(tokens) if j!=i):continue
            r=route(t['xy'],g)
            if any(abs(r[k][0])>1310 or abs(r[k][1])>810 for k in ('stage','contact','finish','exit')):continue
            # Initial time estimate, replace straight-line assumption by measured route time.
            walk=hypot(pos[0]-r['stage'][0],pos[1]-r['stage'][1])
            cost=walk/320+r['distance']/170+2.0
            if cost>seconds:continue
            options.append(dict(r,index=i,eta=cost,value=(1 if golden else points)*t['probability']/cost))
    return sorted(options,key=lambda a:-a['value'])

if __name__=='__main__':
    assert not in_goal('red',(-1133.5,0)) and in_goal('red',(-1134,0))
    assert not in_goal('white',(1250,266.5)) and in_goal('white',(1280,0),25)
    assert not in_goal('white',(-1280,0))
    tests=[dict(team='red',xy=(0,0),points=10,probability=.6),
           dict(team='red',xy=(-700,100),points=1,probability=.9),
           dict(team='white',xy=(-1280,0),points=10,probability=.8)]
    reg=candidates('red',(0,0),tests,60)
    assert reg[0]['index']==0 and all(r['goal']!=(-1280,0) for r in reg)
    assert candidates('red',(0,0),tests,60,True)[0]['index']==1
    assert not candidates('red',(0,0),tests,1)
    assert abs(world((0,0,3.14159265/2),(100,0))[1]-100)<1e-5
    print('Goal, occupied slots, time, side and golden-goal checks passed.')
