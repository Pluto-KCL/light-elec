"""Reproducible V5 checks. All matches and opponent motion here are synthetic."""
import argparse
from math import dist, pi
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter

from match_config import PlanningOptions
from navigation import ClearanceMap, navigate
from planner import choose, in_goal
from replay import replay
from safe_intervals import MovingField
from travel_time import DEFAULT_TIMING

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from bench_planner import describe, layout


def waypoint_gap(path,discs):
    from planner import distance_to_segment
    limit = min(min(1500-abs(x),1000-abs(y))-205 for x,y in path)
    for a,b in zip(path,path[1:]):
        for x,y,r in discs:
            limit = min(limit,distance_to_segment((x,y),a,b)-205-r)
    if limit <= 0:
        raise AssertionError('hard clearance violated')
    return limit


def compare_clearance(n):
    rng = random.Random(20261228)
    _,chips,_ = layout()[1]
    configs = (PlanningOptions(risk_weight=0.),PlanningOptions())
    # Use identical endpoint, wheel model, graph, obstacles, timing and shortcut
    # policy. Only the risk term changes in this comparison.
    goal = (89.,0.)
    data = [[],[]]
    for i in range(n):
        start = (rng.randint(1030,1160),rng.randint(-150,150))
        opponent = (rng.randint(505,580),rng.randint(-175,175),205)
        discs = [opponent]+[(*q['xy'],34) for q in chips]
        for j in (i%2,1-i%2):
            grid = ClearanceMap(discs,configs[j])
            t = perf_counter()
            out = navigate(grid,MovingField((),110),start,goal,DEFAULT_TIMING.metric(pi),
                           deadline=110)
            cpu = (perf_counter()-t)*1000
            if not out:
                raise AssertionError(('unreachable',i,j))
            pts = out['path']
            gap = waypoint_gap(pts,discs)
            if pts[0]!=start or pts[-1]!=goal or abs(gap-out['gap_mm'])>1e-6:
                raise AssertionError('geometry mismatch')
            data[j].append((gap,out['travel_s'],sum(map(dist,pts,pts[1:])),cpu))
    print(f'Clearance paired: {n} per profile, with risk vs without')
    for rows,cfg in zip(data,configs):
        gaps,times,lengths,cpu = zip(*rows)
        print(f'  weight={cfg.risk_weight} min/median gap {min(gaps):.4f}/{statistics.median(gaps):.2f} mm, '
              f'median travel {statistics.median(times):.3f} s, median distance {statistics.median(lengths):.2f} mm')
        describe('route',cpu)
    print('  increased gap',sum(b[0]>a[0]+1e-6 for a,b in zip(*data)),
          'decreased gap',sum(a[0]>b[0]+1e-6 for a,b in zip(*data)))


def timed_decisions(n):
    for name,chips,obs in layout():
        times = []
        for i in range(n+2):
            t = perf_counter()
            result = choose('red',(1050,0),chips,110,obs,yaw=pi)
            if i>=2:
                times.append((perf_counter()-t)*1000)
            if (result is not None)!=(name in ('one_car','straight')):
                raise AssertionError((name,result))
            if result:
                waypoint_gap(result['path'],obs+[(*q['xy'],34) for q in chips])
        describe('V5 '+name,times)


def demo_beam(depth):
    import json
    state = json.loads((HERE/'fixtures'/'beam_red.jsonl').read_text(encoding='utf8'))['scene']
    chips = state['tracks']
    pos,yaw = state['pose'][:2],state['pose'][2]
    # Same one-second reserve as the replay path. Each pass assumes perfect
    # placement, then replans from the new board; no points for predictions.
    budget = state['remaining_s']-1
    scored,used,order = 0,0.,[]
    while used < budget:
        q = choose('red',pos,chips,budget-used,yaw=yaw,options=PlanningOptions(depth=depth))
        if not q:
            break
        if q['expanded']>55:
            raise AssertionError('beam too wide')
        pos,yaw = q['exit'],q['yaw']
        used += q['eta']
        for i,xy in zip(q['indices'],q['placed']):
            if i in order or not in_goal('red',xy,25):
                raise AssertionError('invalid simulated scoring event')
            order.append(i)
            chips[i] = dict(chips[i],xy=xy)
            scored += chips[i]['points']
    print(f'Depth {depth}, perfect placement fixture only: {order}, {scored} points, {used:.3f}/{budget:.0f} s')
    return order,scored


def demo_crossing():
    lines = (HERE/'fixtures'/'crossing_red.jsonl').read_text(encoding='utf8').splitlines()
    out = list(replay(lines,'red',predict=True))
    waiting = [r for r in out if r['phase']=='wait']
    if not waiting or any(r['command']!=(0,0,0) for r in out):
        raise AssertionError('expected passive travel/wait advice')
    print('Crossing:',len(out),'frames,',len(waiting),'wait frames, first wait',
          waiting[0]['t_ms'],'ms, suggested wait',round(waiting[0]['suggestion']['wait_s'],4),
          's, final',out[-1]['phase'])


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n',type=int,default=100)
    args = ap.parse_args()
    if args.n<1:
        ap.error('positive sample count required')
    compare_clearance(args.n)
    timed_decisions(args.n)
    demo_beam(1)
    demo_beam(3)
    demo_crossing()
