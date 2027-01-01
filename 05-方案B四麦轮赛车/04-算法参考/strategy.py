"""V5 planning on observed positions. Future boards are hypothetical and read-only."""
from dataclasses import dataclass
from math import cos, sin, dist, hypot, isfinite

import planner
from navigation import ClearanceMap, navigate
from opponents import validate_discs
from safe_intervals import MovingField
from match_config import PlanningOptions


def _partition(opponents, cfg):
    fixed, moving = [], []
    for b in validate_discs(opponents):
        if len(b)==3 or not hypot(*b[3:]):
            fixed.append(b[:3])
        else:
            moving.append(b)
    field = MovingField(moving,120.,cfg.horizon,cfg.moving_pad)
    if moving and not cfg.sipp:
        # A conservative swept disc for the entire prediction, never silently
        # discard the opponent's velocity when disabling temporal search.
        for lo,hi,x,y,vx,vy,r in field.segments:
            mid = .5*(lo+hi)
            fixed.append((x+vx*mid,y+vy*mid,r+.5*(hi-lo)*hypot(vx,vy)))
        field = MovingField((),120.)
    return fixed,field


def _placed(opt, chips):
    """Final centres projected onto the flat pushing face, in original index order."""
    ids = opt['indices']
    centre = tuple(sum(chips[i]['xy'][k] for i in ids)/len(ids) for k in (0,1))
    c,s = cos(opt['yaw']),sin(opt['yaw'])
    points = []
    for i in ids:
        x,y = chips[i]['xy']
        lateral = -(x-centre[0])*s+(y-centre[1])*c
        points.append((opt['goal'][0]-s*lateral,opt['goal'][1]+c*lateral))
    return points


def _durations(opt, timing, slip):
    speed = min(100.,timing.wheel_mm_s)*slip.forward
    enter = dist(opt['stage'],opt['contact'])/speed
    leave = dist(opt['finish'],opt['exit'])/speed
    return enter,leave,max(.4,2.-enter-leave)


def _tail(opt, chips, timing, slip, cfg, order):
    """Stationary alignment, approach, push and predicted release after arrival."""
    enter,leave,settle = _durations(opt,timing,slip)
    pause = settle+(opt['turn_s'] if order=='stage' else 0.)
    radius = max(215.,cfg.radius)
    at, contact, finish = opt['stage'],opt['contact'],opt['finish']
    start_push = pause+enter
    tail = [(0.,pause,at,at,radius),(pause,enter,at,contact,radius),
            (start_push,opt['push_s'],contact,finish,radius),
            (start_push+opt['push_s'],leave,finish,opt['exit'],radius)]
    pending = []
    for i,placed in zip(opt['indices'],opt['placed']):
        pt = chips[i]['xy']
        pending.append((pt,34.,start_push))
        tail.append((start_push,opt['push_s'],pt,placed,34.))
        tail.append((start_push+opt['push_s'],leave,placed,placed,34.))
    return tail,pending


def _valid_action(opt, chips, fixed, cfg):
    """Exclude only the selected discs from contact; all others remain obstacles."""
    ids = opt['indices']
    others = fixed + [(*q['xy'],34.) for i,q in enumerate(chips) if i not in ids]
    radius = max(215.,cfg.radius)
    if any(not planner.legal(opt[k],radius) for k in ('stage','finish','exit')):
        return False
    # Contact, finish and exit lie on the segment stage -> finish.
    for x,y,r in others:
        if planner.distance_to_segment((x,y),opt['stage'],opt['finish']) <= radius+r:
            return False
        for i,q in zip(ids,opt['placed']):
            if planner.distance_to_segment((x,y),chips[i]['xy'],q) <= 34+r:
                return False
    return True


def _actions(team,pos,yaw,chips,seconds,fixed,timing,slip,cfg,pair,golden,grid):
    """Choose the best feasible stand-off per target and goal, not per scene."""
    stages = cfg.stages()
    release = max(248.5,cfg.radius+34+9.5)
    # Geometry on the shortest approach is common to every longer candidate.
    # Recompute the direct bound for each actual stand-off before time pruning.
    opts = planner.candidates(team,pos,chips,1e6,golden,fixed,pair,yaw=yaw,timing=timing,
                              slip=slip,stage_mm=stages[-1],exit_mm=release,radius=cfg.radius)
    for opt in opts:
        opt['placed'] = _placed(opt,chips)
        if not _valid_action(opt,chips,fixed,cfg):
            continue
        choices = tuple(timing.approaches(yaw,opt['yaw'],slip))
        # Preserve exactly horizontal/vertical coordinates on cardinal pushes.
        c,s = ((opt['contact'][j]-opt['stage'][j])/(stages[-1]-168.5) for j in (0,1))
        variants = []
        for stage in stages:
            extra = stage-stages[-1]
            point = opt['stage'][0]-extra*c,opt['stage'][1]-extra*s
            gap = grid.gap(point,point)
            if gap <= 0:
                continue
            leg = dict(opt,stage=point,stage_mm=stage,stage_gap_mm=gap)
            if extra and not _valid_action(leg,chips,fixed,cfg):
                continue
            dx,dy = point[0]-pos[0],point[1]-pos[1]
            heading,order,metric = min(choices,key=lambda a:a[2](dx,dy))
            move = metric(dx,dy)
            setup = sum(_durations(leg,timing,slip))
            lower = move+leg['turn_s']+leg['push_s']+setup
            if lower <= seconds:
                leg.update(travel_yaw=heading,turn_at=order,travel_s=move,setup_s=setup,
                           eta=lower,value=leg['merit']/lower)
                variants.append(leg)
        if variants:
            # A farther point close to a wall can be worse than the middle one.
            variants.sort(key=lambda q:-round(min(q['stage_gap_mm'],cfg.clearance),7))
            yield variants


def _finish(opt, leg, heading, order, seconds):
    eta = leg['travel_s']+leg['wait_s']+opt['turn_s']+opt['push_s']+opt['setup_s']
    if eta>seconds+1e-9:
        return None
    return dict(opt,**leg,eta=eta,travel_yaw=heading,turn_at=order,
                value=opt['merit']/(eta+leg['risk_s']))


def _exact(opt, grid, field, pos, yaw, chips, seconds, timing, slip, cfg, simplify):
    best = None
    for heading,order,metric in timing.approaches(yaw,opt['yaw'],slip):
        initial = opt['turn_s'] if order=='start' else 0.
        budget = seconds-opt['push_s']-opt['setup_s']-opt['turn_s']+initial
        if budget < initial-1e-9:
            continue
        tail,pending = _tail(opt,chips,timing,slip,cfg,order)
        leg = navigate(grid,field,pos,opt['stage'],metric,deadline=budget,
                       initial_turn=initial,tail=tail,pending=pending,simplify=simplify)
        if not leg:
            continue
        result = _finish(opt,leg,heading,order,seconds)
        if result and (best is None or result['value']>best['value']+1e-12):
            best = result
    if best:
        best['planner'] = 'sipp' if field.segments else 'clearance_astar'
    return best


def _preview(opt, grid, pos, yaw, seconds, timing, slip):
    """Fast conservative reachability for hypothetical moves 2 and 3 only."""
    start,goal = tuple(pos),opt['stage']
    paths = [[start,goal]]
    if grid.edge(start,goal) is None:
        # Two rectilinear elbows and offsets around the first obstructing disc.
        paths = [[start,(start[0],goal[1]),goal],[start,(goal[0],start[1]),goal]]
        dx,dy = goal[0]-start[0],goal[1]-start[1]
        length = max(1e-9,hypot(dx,dy))
        for x,y,r in grid.discs:
            if planner.distance_to_segment((x,y),start,goal) <= grid.radius+r:
                d = grid.radius+r+grid.buffer
                for s in (-1,1):
                    u,v = s*d*(-dy)/length,s*d*dx/length
                    paths.append([start,(x+u-d*dx/length,y+v-d*dy/length),
                                  (x+u+d*dx/length,y+v+d*dy/length),goal])
                break
    best = None
    for path in paths:
        rates = [grid.edge(a,b) for a,b in zip(path,path[1:])]
        if None in rates:
            continue
        for heading,order,metric in timing.approaches(yaw,opt['yaw'],slip):
            dt = [metric(b[0]-a[0],b[1]-a[1]) for a,b in zip(path,path[1:])]
            result = _finish(opt,dict(travel_s=sum(dt),wait_s=0.,risk_s=sum(
                u*v for u,v in zip(dt,rates))),heading,order,seconds)
            if result and (best is None or result['value']>best['value']):
                best = result
    return best


def _expand(team,node,remaining,fixed,field,timing,slip,cfg,pair,golden,simplify):
    """Reserve distinct targets before spending the beam on alternate goal slots."""
    chips,pos,yaw = node.chips,node.position,node.yaw
    grid = ClearanceMap(fixed + [(*q['xy'],34.) for q in chips],cfg)
    if grid.edge(pos,pos) is None:
        return []
    results, groups = [], {}
    for variants in _actions(team,pos,yaw,chips,remaining,fixed,timing,slip,cfg,pair,golden,grid):
        groups.setdefault(variants[0]['indices'],[]).append(variants)
    piles = [sorted(g,key=lambda arr:-arr[0]['value']) for g in groups.values()]
    piles.sort(key=lambda group:-group[0][0]['value'])
    for i in range(5):
        for group in piles:
            if i >= len(group):
                continue
            for opt in group[i]:
                if node.steps:
                    plan = _preview(opt,grid,pos,yaw,remaining,timing,slip)
                else:
                    plan = _exact(opt,grid,field,pos,yaw,chips,remaining,timing,slip,cfg,simplify)
                if plan:
                    results.append(plan)
                    if len(results) >= cfg.branches:
                        return results
                    break
    return results


@dataclass
class _Board:
    chips: list
    position: tuple
    yaw: float
    steps: tuple = ()
    elapsed: float = 0.
    merit: float = 0.
    risk: float = 0.

    def after(self,plan):
        # Never erase scored pieces. They still occupy space and cannot be
        # awarded again unless a later observation shows they have left.
        chips = list(self.chips)
        for i,point in zip(plan['indices'],plan['placed']):
            chips[i] = dict(chips[i],xy=point)
        return _Board(chips,plan['exit'],plan['yaw'],self.steps+(plan,),
                      self.elapsed+plan['eta'],self.merit+plan['merit'],self.risk+plan['risk_s'])


def plan_match(team,pos,tokens,seconds,opponents,golden,pair,yaw,timing,slip,cfg,simplify):
    if not isinstance(cfg,PlanningOptions):
        raise ValueError('expected PlanningOptions')
    if team not in ('red','white') or (yaw is not None and not isfinite(yaw)):
        raise ValueError('team or yaw')
    if not isfinite(seconds) or seconds<=0:
        return None
    if (len(pos)!=2 or not all(map(isfinite,pos))
            or any(len(q['xy'])!=2 or not all(map(isfinite,q['xy'])) for q in tokens)):
        raise ValueError('invalid coordinates')
    seconds = min(seconds,60. if golden else 120.)
    fixed,field = _partition(opponents,cfg)
    # Even after the forecast expires a previously moving vehicle is not free space.
    future = fixed+[(x,y,r) for _,_,x,y,vx,vy,r in field.segments if not vx and not vy]
    depth = 1 if golden else cfg.depth
    beam = [_Board(list(tokens),tuple(pos),yaw)]
    best,expanded = None,0

    def rank(state):
        # A soft time preference at equal merit. A one-step comparison uses
        # the original points-per-second objective with clearance cost.
        denom = state.elapsed+state.risk+(seconds if depth>1 else 0.)
        return state.merit/denom, -state.elapsed-state.risk

    for level in range(depth):
        children = []
        for node in beam:
            left = seconds-node.elapsed
            if left <= 0 or not any(q['team']==team and not planner.in_goal(team,q['xy'])
                                    for q in node.chips):
                continue
            choices = _expand(team,node,left,future if level else fixed,field,timing,slip,
                              cfg,pair and not golden,golden,simplify)
            expanded += len(choices)
            for plan in choices:
                successor = node.after(plan)
                if successor.elapsed > seconds+1e-9:
                    continue
                children.append(successor)
                if best is None or rank(successor)>rank(best):
                    best = successor
        if not children:
            break
        beam = sorted(children,key=rank,reverse=True)[:cfg.width]
    if best is None:
        return None
    steps = []
    for i,q in enumerate(best.steps):
        steps.append(dict(indices=q['indices'],uid=[tokens[j].get('uid',j) for j in q['indices']],
                          goal=q['goal'],placed=q['placed'],stage=q['stage'],eta=q['eta'],
                          merit=q['merit'],risk_s=q['risk_s'],estimated_only=bool(i)))
    return dict(best.steps[0],sequence=steps,sequence_eta_s=best.elapsed,
                sequence_merit=best.merit,sequence_risk_s=best.risk,
                sequence_value=rank(best)[0],expanded=expanded,
                forecast_horizon_s=cfg.horizon if field.segments else 0.)
