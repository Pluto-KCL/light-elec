"""V7.0 score expectation and bounded look-ahead for the observed sweep lanes.

All lengths are mm. Inputs are immutable noisy detections. Nothing here uses the
referee, contact events, the opponent's plan, a random seed or physical state.
"""
from dataclasses import dataclass
from math import cos, sin, dist, hypot, isfinite, prod, remainder, tau

import planner
from push_model import Slip
from travel_time import MecanumTiming
from .push62 import candidate_lines, clamp, corridor, closest
from .escape70 import pocket_lines


@dataclass(frozen=True)
class Search:
    # 0 selects automatic depth. Fixed horizons use the same branch budget,
    # time feasibility check and scoring rule as the adaptive alternative.
    depth: int = 0
    beam: int = 5
    roots: int = 9
    branches: int = 4
    nodes: int = 64
    execution: bool = True

    def __post_init__(self):
        if type(self.execution) is not bool:
            raise ValueError('execution must be boolean')
        for v,lo,hi in ((self.depth,0,4),(self.beam,1,10),(self.roots,1,24),
                        (self.branches,1,10),(self.nodes,self.roots,256)):
            if type(v) is not int or not lo<=v<=hi:
                raise ValueError('invalid search budget')


@dataclass(frozen=True)
class Lane:
    uid: int
    stage: tuple
    finish: tuple
    angle: float
    release: tuple
    # (id, face value, conditional arrival weight)
    yields: tuple
    raw: float
    driven: tuple
    wrong: tuple
    jam: float
    losses: float
    egress: float
    push: float
    confidence: float
    opening: bool


@dataclass(frozen=True)
class Step:
    lane: Lane
    eta: float
    execute: float
    p_any: float
    probabilities: tuple
    gain: float
    cost: float
    risk: float
    future: bool
    exposure: float=0.

    @property
    def net(self):
        return self.gain-self.cost


@dataclass(frozen=True)
class Branch:
    steps: tuple
    elapsed: float
    credit: dict
    utility: float
    score: float
    reach: float=1.


def observe(team,pos,tracks,opponent,yaw,now,left):
    if (team not in ('red','white') or len(pos)!=2 or
            not all(map(isfinite,(*pos,yaw,now,left))) or now<0):
        raise ValueError('invalid pose or time')
    if not tracks or not opponent or left<=0 or len(opponent) not in (3,5):
        return False
    if not all(map(isfinite,opponent)) or opponent[2]<0:
        return False
    ids=set()
    for q in tracks:
        k=q['uid']
        if type(k) is not int or k<0 or k in ids:
            raise ValueError('invalid or duplicate track id')
        ids.add(k)
        if (q['team'] not in ('red','white') or q['points'] not in (1,2,3,5,10)
            or len(q['xy'])!=2 or not all(map(isfinite,q['xy']))
            or not 0<=now-q.get('seen',now)<=300 or not 0<=q.get('probability',1.)<=1):
            return False
    return True


def near_opening(tracks):
    # No reference to the round clock or to a simulator-only layout label.
    return sum(abs(t['xy'][0])<310 and abs(t['xy'][1])<310 for t in tracks)>=25


def horizon(left,available,*,opening=False,golden=False,risk=0.,ambiguity=1.,
            confidence=1.,forced=0):
    """An upper bound, not a promise of feasible continuation."""
    if golden:
        return 1,'gold'
    if available<2:
        return 1,'last_target'
    if forced:
        return min(available,forced),'fixed'
    if left<17.:
        return 1,'clock'
    if opening:
        return 1,'break'
    if risk>=.68 or confidence<.60:
        return 1,'uncertain'
    if left<32. or risk>.40 or confidence<.76:
        return 2,'short'
    if left<49. or ambiguity<.76:
        return min(3,available),'medium'
    return min(4,available),'close_values'


def make_lane(team,anchor,stage,finish,angle,tracks,quality,occupied,opening):
    length=dist(stage,finish)
    if length<1.:
        return None
    k=anchor['uid']
    items=corridor(team,stage,angle,length,tracks)
    if not any(i==k and own and p>.035 for i,own,v,p,touch in items):
        return None
    c,s=cos(angle),sin(angle)
    gx,gy=finish[0]+168.5*c,finish[1]+168.5*s
    # A puck already inside a goal can crowd an entry. No referee rules assign
    # a penalty for wrong-colour pucks: their small cost is congestion only.
    jam=losses=0.
    for q in occupied:
        d=dist((gx,gy),q['xy'])
        if d<180.:
            proximity=(180.-d)/180.
            jam+=proximity
            if q['team']==team:
                losses+=q['points']*.052*proximity
    own=[]
    wrong=[]
    driven=[]
    raw=foreign=0.
    for i,ours,v,p,touch in items:
        if touch>=.32 or i==k:
            driven.append(i)
        if ours:
            raw+=v*p
            # Conditional on completing the sweep. Edge contacts, lower quality
            # detections and weak chain transfers reduce the probability.
            keep=1. if i==k else .98-.10*(1-touch)
            q=clamp(p*quality[i]*keep*(1.-min(.16,.024*jam)),0.,1.)
            if q>0:
                own.append((i,v,q))
        else:
            foreign+=p
            if p>=.32:
                wrong.append(i)
    if not own:
        return None
    leave=(clamp(finish[0]-266*c,-1230.,1230.),clamp(finish[1]-266*s,-735.,735.))
    signed=1 if team=='white' else -1
    # Estimate lateral separation of two mirrored approaches at the pile.
    lateral=(stage[1]-stage[0]*s/c) if abs(c)>.30 else anchor['xy'][1]
    offset=clamp(signed*lateral/180.,-1.,1.)
    # A contested break often terminates before the pucks reach the goal.
    # The following are explicit priors, not fitted probabilities.
    clear=(.40+.115*offset+.04*abs(offset)) if opening else (.976-.008*min(9,len(driven)))
    clear*=1.-min(.12,.016*jam)
    return Lane(k,stage,finish,angle,leave,tuple(own),raw,tuple(sorted(driven)),
                tuple(sorted(wrong)),foreign,losses,clear,length/165.,quality[k],opening)


def crossing_factor(lane,opponent):
    """Estimate the side-to-side separation at the central pile, near staging."""
    c,s=cos(lane.angle),sin(lane.angle)
    x,y=opponent[:2]
    if abs(c)<.4 or x*c<135 or abs(y)>530. or abs(x)>790.:
        return None
    if len(opponent)==5:
        y+=clamp(opponent[4]*.36,-90.,90.)
    crossing=lane.stage[1]-lane.stage[0]*s/c
    separation=abs(y-crossing)
    # Cars need roughly 380 mm of centre separation to keep moving. A pass
    # closer than that can still work when the other car changes course.
    return .305+.385*clamp((separation-120.)/278.,0.,1.)


def evaluate(lane,pos,yaw,opponent,left,failed,now,credit,*,future=False,golden=False,
             refresh=False,execution=True):
    """Conditional mean of associated points given the current observation.

    Credit is conditional on reaching this stage. Each ID can only spend the
    entry probability not already consumed by a completed predecessor.
    """
    leg=dist(pos,lane.stage)
    turn=abs(remainder(lane.angle-yaw,tau))/1.35
    travel=max(leg/281.,.72*turn)
    eta=travel+lane.push+1.15
    if future:
        # Allow for a detour toward the next staging area. Only the root can
        # actually be executed; it will be checked by A* separately.
        eta+=min(2.0,leg/910.)
    ready=clamp((left/eta-.56)/.48,0.,1.)
    if ready<=0. or (future and eta>left):
        return None
    risk=0.
    cross=crossing_factor(lane,opponent) if refresh and not future else None
    if not future:
        r=max(0.,opponent[2]-188.)
        d=planner.distance_to_segment(opponent[:2],lane.stage,lane.finish)-r
        occupied=clamp((409.-d)/66.,0.,1.)
        gap,_=closest(pos,lane.stage,275.,opponent)
        risk=.46*clamp((425.+r-gap)/95.,0.,1.)
        if travel<1.5:
            gap,_=closest(lane.stage,lane.finish,165.,opponent,travel)
            risk=max(risk,clamp((448.+r-gap)/116.,0.,1.))
        # The other car can move away before a long approach finishes. Only
        # the first 1.5 seconds have a velocity forecast. For a later meeting
        # decay the static occupancy prior; a rechecked break already includes
        # crossing risk, so do not count the same opposition twice.
        u,v=cos(lane.angle),sin(lane.angle)
        along=(opponent[0]-lane.stage[0])*u+(opponent[1]-lane.stage[1])*v
        reach=travel+max(0.,along-385.)/165.
        if cross is None:
            risk=max(.86*occupied*min(1.,(1.5/max(1.5,reach))**1.6),risk)
    if failed.get(lane.uid,0)>now:
        risk=max(.21,risk)
    clear=lane.egress if cross is None else cross
    p=(clear if execution else 1.)*(1.-risk)*ready
    if future:
        p*=(.87 if execution else 1.)*(1.-credit.get(lane.uid,0.))
    probs=tuple((i,v,(1.-credit.get(i,0.))*w) for i,v,w in lane.yields)
    p_any=p*(1.-prod(1.-w for _,_,w in probs))
    gain=p_any if golden else p*sum(v*w for i,v,w in probs)
    cost=0. if golden else p*(lane.losses+.11*lane.jam)
    if gain<=0.:
        return None
    # A recently abandoned target has an opportunity cost. It is not an
    # observation that 92% of such pushes will fail to score.
    cooldown=.87*gain if failed.get(lane.uid,0)>now else 0.
    return Step(lane,eta,p,p_any,tuple((i,p*w) for i,v,w in probs),gain,cost,risk,future,cooldown)

def priority(step):
    # A small fixed overhead discourages a long series of low-value nudges.
    return (step.net-step.exposure)/(7.+step.eta)


def exposure(step,prize):
    """Opportunity cost of leaving the most valuable mobile piece to the break.

    This is a decision-only cost, never added to the predicted score. If the
    top prize comes along incidentally, only its unresolved mass is at risk.
    """
    if not step.lane.opening or step.lane.uid==prize[0]:
        return step
    direct=next((v for i,v,w in step.lane.yields if i==step.lane.uid),0.)
    missed=1.-dict(step.probabilities).get(prize[0],0.)
    risk=.59*max(0.,prize[1]-direct)*missed
    return Step(step.lane,step.eta,step.execute,step.p_any,step.probabilities,
                step.gain,step.cost,step.risk,step.future,step.exposure+risk)


def extend(node,step):
    level=len(node.steps)
    budget=dict(node.credit)
    for i,p in step.probabilities:
        # p includes the shared sweep-completion probability. On the branch
        # where this sweep completed, spend its *conditional* share.
        budget[i]=min(1.,budget.get(i,0.)+p/step.execute)
    return Branch(node.steps+(step,),node.elapsed+step.eta,
                  budget,node.utility+node.reach*(.68**level)*priority(step),
                  node.score+node.reach*step.gain,node.reach*step.execute)


def shortlist(steps,limit):
    """Reserve room for different targets before filling with alternate angles."""
    if len(steps)<=limit:
        return steps
    first=steps[:max(1,limit//2)]
    seen={v.lane.uid for v in first}
    rest=[]
    for s in steps[len(first):]:
        if s.lane.uid not in seen and len(first)<limit:
            first.append(s)
            seen.add(s.lane.uid)
        else:
            rest.append(s)
    return first+rest[:limit-len(first)]


def plan_tree(roots,depth,opponent,left,failed,now,settings):
    ranked=sorted(roots,key=priority,reverse=True)
    empty=Branch((),0.,{},0.,0.)
    beam=[extend(empty,v) for v in shortlist(ranked,settings.roots)]
    best={i.steps[0].lane:i for i in beam}
    expanded=len(beam)
    reached=1
    # Two alternatives per future anchor, ranked without the current opponent's
    # extrapolated position. Further moves are conditional hypotheses only.
    count={}
    pool=[]
    if depth>1:
        for a in sorted(roots,key=lambda q:-sum(v*p for _,v,p in q.lane.yields)/(q.lane.push+5)):
            i=a.lane.uid
            if count.get(i,0)<2:
                count[i]=count.get(i,0)+1
                pool.append(a.lane)
    for level in range(1,depth):
        children=[]
        for state in sorted(beam,key=lambda s:-s.utility)[:settings.beam]:
            if expanded>=settings.nodes:
                break
            if not settings.depth and state.reach<.20:
                continue
            last=state.steps[-1].lane
            banned={s.lane.uid for s in state.steps}
            left_now=left-state.elapsed-1.8
            if left_now<2.:
                continue
            options=[]
            for lane in pool:
                if lane.uid in banned:
                    continue
                s=evaluate(lane,last.release,last.angle,opponent,left_now,failed,
                           now+1000*(state.elapsed+1.8),state.credit,future=True,
                           execution=settings.execution)
                if s and s.net>0:
                    options.append(s)
            options.sort(key=priority,reverse=True)
            for candidate in shortlist(options,settings.branches):
                if expanded>=settings.nodes:
                    break
                child=extend(state,candidate)
                child=Branch(child.steps,child.elapsed+1.8,child.credit,child.utility,
                             child.score,child.reach)
                head=child.steps[0].lane
                if child.utility>best[head].utility:
                    best[head]=child
                children.append(child)
                expanded+=1
        if not children:
            break
        reached=level+1
        beam=children
        if expanded>=settings.nodes:
            break
    return sorted(best.values(),key=lambda b:-b.utility),expanded,reached


def describe(branch,choices,expanded,reached,cap,reason,rank,original,golden,refresh):
    s=branch.steps[0]
    line=s.lane
    own=sorted(i for i,_,p in line.yields if i==line.uid or p>=.32)
    seq=[]
    reach=1.
    for a in branch.steps:
        seq.append(dict(uid=a.lane.uid,eta=round(a.eta,3),expected=round(a.gain,4),
                        arrival=round(a.execute,5),reach=round(reach,6),
                        contribution=round(a.gain*reach,4),preview=a.future))
        reach*=a.execute
    return dict(anchor=line.uid,own=own,wrong=list(line.wrong),driven=list(line.driven),
                projected=round(line.raw,4),expected=round(s.gain,4),p_hit=round(s.p_any,5),
                p_finish=round(s.execute,5),risk=round(s.risk,5),cost=round(s.cost,4),
                net=round(s.net,4),duration_s=round(s.eta,3),opening=line.opening,
                unit='chance' if golden else 'points',choices=choices,expanded=expanded,
                cap=cap,depth=reached,selected=len(seq),reason=reason,search_rank=rank,
                changed=(line!=original and rank==1),greedy_uid=original.uid,sequence=seq,
                refresh=refresh,exposure=round(s.exposure,4),
                sequence_score=round(branch.score,4),sequence_s=round(branch.elapsed,3),
                utility=round(branch.utility,7))


def choose(team,pos,tracks,opponent,yaw,now,failed,left,*,settings=Search(),
           timing=MecanumTiming(520.,.94),golden=False,trace=None,refresh=False,pockets=False):
    """One checked route, one tracked anchor. Return None to request a fallback."""
    if not observe(team,pos,tracks,opponent,yaw,now,left):
        return None
    tracks=sorted(tracks,key=lambda t:t['uid'])
    obstacles=[(*q['xy'],34.) for q in tracks]+[opponent[:3]]
    graph=planner._Roadmap(obstacles,radius=185.)
    if not graph.clear(pos,pos):
        return None
    quality={q['uid']:q.get('probability',1.)*clamp(1.-max(0.,now-q.get('seen',now)-80)/320.,0.,1.)
             if now-q.get('seen',now)<=180 else 0.
             for q in tracks}
    opening=near_opening(tracks) or refresh
    occupied=[q for q in tracks if planner.in_goal(team,q['xy'])]
    roots=[]
    sign=1 if team=='white' else -1
    for q in tracks:
        x,y=q['xy']
        if (q['team']!=team or planner.in_goal(team,(x,y)) or abs(y)>795 or x*sign < -1010
                or now-q.get('seen',now)>180 or quality[q['uid']]<=0):
            continue
        lines=pocket_lines(team,q,obstacles) if pockets else candidate_lines(team,q,tracks)
        for stage,finish,angle in lines:
            if refresh and (dist(pos,stage)>304 or not graph.clear(pos,stage)):
                continue
            if not graph.clear(stage,stage):
                continue
            lane=make_lane(team,q,stage,finish,angle,tracks,quality,occupied,opening)
            if lane:
                step=evaluate(lane,pos,yaw,opponent,left,failed,now,{},golden=golden,
                              refresh=refresh,execution=settings.execution)
                if step:
                    roots.append(step)
    if not roots:
        return None
    if opening and not golden:
        prize=max(((q['uid'],q['points']*quality[q['uid']]) for q in tracks
                   if q['team']==team and abs(q['xy'][0])<340 and abs(q['xy'][1])<340
                   and failed.get(q['uid'],0)<=now),key=lambda k:k[1],default=(None,0))
        roots=[exposure(s,prize) for s in roots]
    roots.sort(key=priority,reverse=True)
    top=roots[0]
    rival=next((s for s in roots if s.lane.uid!=top.lane.uid),None)
    ambiguity=priority(rival)/max(1e-6,priority(top)) if rival else 0.
    n=len({s.lane.uid for s in roots})
    depth,reason=horizon(left,n,opening=opening,golden=golden,risk=top.risk,
                         ambiguity=ambiguity,confidence=top.lane.confidence,forced=settings.depth)
    ranked,expanded,reached=plan_tree(roots,depth,opponent,left,failed,now,settings)
    metric=timing.metric(yaw,Slip())
    if trace is not None:
        trace.update(roots=len(roots),expanded=expanded,depth=reached,cap=depth,reason=reason)
    for rank,branch in enumerate(ranked,1):
        lane=branch.steps[0].lane
        path=graph.path(pos,lane.stage,metric=metric)
        if not path:
            continue
        info=describe(branch,len(roots),expanded,reached,depth,reason,rank,top.lane,golden,refresh)
        info['pocket']=pockets
        return dict(path=path,finish=lane.finish,yaw=lane.angle,planner='sweep',
                    travel_yaw=lane.angle,uid=[lane.uid],forecast=info)
    return None
