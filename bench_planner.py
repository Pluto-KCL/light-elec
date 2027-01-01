"""方案 B 离线性能对照，运行 python -B bench_planner.py --n 50 --check 40。
固定 32 枚棋子，分别模拟直达、绕一辆对手车、密堆和封路。
在相同单子场景比较 V3.1、V4.0 原路径和 V4.1 简化路径，另计近场 0.5 s 动作预测。
用 --shortcuts-only --n 100 单独比较固定准备点的 A* 路径。
用 --timing-only --n 100 对照 V4.1 和 V4.2，按同一麦轮模型重新估时。
不统计视觉、串口、操作系统调度或车辆反应时间。须在目标板复测。
"""
import argparse
import math
from math import dist, pi
import platform
import random
import statistics
import sys
from time import perf_counter
from pathlib import Path

base=Path(__file__).resolve().parent
source=base if (base/'planner.py').is_file() else base/'05-方案B四麦轮赛车'/'04-算法参考'
if not (source/'planner.py').is_file():raise SystemExit('请将此脚本放在 V4.2 工程根目录或 04-算法参考 目录。')
sys.path.insert(0,str(source))
import planner as p
from push_model import local_step, Slip
from travel_time import DEFAULT_TIMING, MecanumTiming

def case(points):
  scores=[10]+[v for v in [5,3,3,2,2] for _ in range(2)]+[1]*5
  if len(points)!=32 or min(dist(x,y) for i,x in enumerate(points) for y in points[i+1:])<67:raise ValueError("invalid layout")
  return [dict(team=('red' if i%2==0 else 'white'),xy=xy,points=scores[i//2],probability=1.0) for i,xy in enumerate(points)]
def layout():
  far=[(x,y) for x in range(-1125,1126,150) for y in (755,-755)]
  tokens=case([(-200,0)]+far[:31])
  dense=case([(x,y) for y in (-180,-60,60,180) for x in range(-245,246,70)])
  blocked=case([(-200,0)]+[(500,y) for y in range(-800,801,160)]+[(x,y) for x in range(-1150,300,145) for y in (765,-765)])
  # Additional multi-target stress case is separate from the 32-disk baseline.
  trapped=[dict(team='red',points=2,probability=1,xy=(-120+110*(i%2),y))
           for i,y in enumerate(range(-680,681,210))]
  trapped.extend(dict(team='white',points=2,probability=1,xy=(600,y)) for y in range(-920,920,155))
  return [('straight',tokens,[]),('one_car',tokens,[(540,0,205)]),('dense',dense,[]),
          ('barrier',blocked,[]),('multi_barrier',trapped,[])]

def describe(label, times):
    high = sorted(times)[math.ceil(.95*len(times))-1]
    print(f'  {label}: median {statistics.median(times):.3f} p95 {high:.3f} max {max(times):.3f} ms',
          flush=True)


def common_fields(plan):
    return plan and {k:v for k,v in plan.items() if k not in ('edge_mm', 'contact_factor')}


def compare(name, tokens, obs, n):
    args = ('red', (1050, 0), tokens, 110, obs)
    ref = p.choose(*args, yaw=pi, baseline=True)
    short_ref = exhaustive((*args, False, False, pi))
    times = [[], [], []]
    for j in range(-4, n):
        for k in (j % 3, (j+1) % 3, (j+2) % 3):
            t = perf_counter()
            out = p.choose(*args, yaw=pi, baseline=(k == 0), simplify=(k == 2), timing=None)
            elapsed = 1000*(perf_counter()-t)
            if k < 2 and common_fields(out) != ref:
                raise AssertionError((name, j, out, ref))
            if k == 2 and out != short_ref:
                raise AssertionError((name, j, out, short_ref))
            if j >= 0:
                times[k].append(elapsed)
    opts = p.candidates(*args[:4], opponents=obs, timing=None)
    print(name, 'candidates', len(opts), 'vertices raw/simplified',
          len(ref['path']) if ref else 'none', len(short_ref['path']) if short_ref else 'none')
    for label, values in zip(['V3.1', 'V4.0', 'V4.1'], times):
        describe(label, values)


def path_stats(path, blocks):
    edges = list(zip(path, path[1:]))
    headings = [math.atan2(b[1]-a[1], b[0]-a[0]) for a,b in edges if a != b]
    bends = sum(abs(math.remainder(a-b, 2*pi)) > 1e-6 for a,b in zip(headings, headings[1:]))
    # Minimum free distance to any inflated disc, excluding the field boundary.
    gap = min(p.distance_to_segment((x,y), a, b)-205-r for a,b in edges for x,y,r in blocks)
    if gap <= 0 or not all(p.legal(q, 205) for q in path):
        raise AssertionError(('collision', path, gap))
    return sum(dist(a,b) for a,b in edges), len(path), bends, gap


def shortcuts(n):
    """Paired tests of one A* leg, keeping the target and the selection policy fixed."""
    _, chips, fixed = layout()[1]
    stage = p.route(chips[0]['xy'], (-1280, 0))['stage']
    discs = [(*q['xy'], 34) for q in chips]
    def pair(start, obs, k):
        blocks = obs + discs
        legs = [None, None]
        for mode in (k % 2, 1-k % 2):
            t = perf_counter()
            path = p.astar(start, stage, blocks, simplify=bool(mode), timing=None)
            elapsed = 1000*(perf_counter()-t)
            if path is not None:
                if (path[0], path[-1]) != (start, stage):
                    raise AssertionError(('endpoint', k))
                legs[mode] = (*path_stats(path, blocks), elapsed)
        raw, short = legs
        if bool(raw) != bool(short) or (raw and (short[0] > raw[0]+1e-8 or short[1] > raw[1])):
            raise AssertionError(('invalid shortcut', k, legs))
        return legs
    print('Fixed one_car to', stage, '(length mm, vertices, bends, obstacle gap mm)')
    labels = ('V4.0 raw', 'V4.1 simplified')
    for label, row in zip(labels, pair((1050, 0), fixed, 0)):
        print(' ', label, *(round(x, 3) for x in row[:4]))
    rng = random.Random(20261228)
    runs = []
    for k in range(n):
        start = (rng.randint(1030, 1160), rng.randint(-150, 150))
        obs = [(rng.randint(505, 580), rng.randint(-175, 175), 205)]
        result = pair(start, obs, k)
        if result[0]:
            runs.append(result)
    if not runs:
        raise AssertionError('no paired paths')
    saved = statistics.mean(100*(1-b[0]/a[0]) for a,b in runs)
    print(f'Paired travel: {len(runs)}/{n} feasible, mean length reduction {saved:.2f}%')
    for mode, label in enumerate(labels):
        lengths, sizes, bends, gaps, times = zip(*(r[mode] for r in runs))
        print(f'  {label} medians: length {statistics.median(lengths):.2f} mm, '
              f'vertices {statistics.median(sizes):g}, bends {statistics.median(bends):g}, '
              f'obstacle gap {statistics.median(gaps):.3f} mm (minimum {min(gaps):.4f} mm)')
        describe(label + ' per leg', times)


def time_compare(n, timing):
    """Re-time both planners' routes on one wheel model. No wall-clock speedup claim."""
    _, chips, _ = layout()[1]
    discs = [(*q['xy'], 34) for q in chips]
    rng = random.Random(20261228)
    totals = [[], []]
    compute = [[], []]
    changed = before = 0
    def rescore(plan, yaw):
        # Give the previous planner the better of the two rotation orders too.
        travel = min(timing.travel_seconds(plan['path'], h) for h in (yaw, plan['yaw']))
        return travel + timing.turn_seconds(yaw, plan['yaw']) + timing.push_seconds(plan['distance']) + 2.

    fixed = ('red', (1150,125), chips, 110, [(519,47,205)])
    for profile in (None,timing):
        candidate = p.choose(*fixed, yaw=pi, timing=profile, options=None)
        path = candidate['path']
        print('  fixed', 'V4.1' if profile is None else 'V4.2',
              'length mm', round(sum(map(dist,path,path[1:])),2),
              'common ETA s', round(rescore(candidate,pi),4))
    for j in range(n):
        start = rng.randint(1030,1160), rng.randint(-150,150)
        obs = [(rng.randint(505,580), rng.randint(-175,175), 205)]
        yaw = rng.uniform(-pi,pi)
        plans = [None,None]
        for k in (j%2,1-j%2):
            t = perf_counter()
            plans[k] = p.choose('red',start,chips,110,obs,yaw=yaw,timing=timing if k else None, options=None)
            compute[k].append((perf_counter()-t)*1000)
        old, new = plans
        if not old or not new or old['indices'] != new['indices'] or old['merit'] != new['merit']:
            raise AssertionError(('unpaired benchmark', j, old, new))
        for k, plan in enumerate(plans):
            path_stats(plan['path'], obs+discs)
            totals[k].append(rescore(plan, yaw))
        if (not math.isclose(new['eta'], totals[1][-1], rel_tol=1e-10)
                or totals[1][-1] > totals[0][-1]+1e-9):
            raise AssertionError(('time comparison', j, old, new))
        before += new['turn_at']=='start'
        changed += old['goal'] != new['goal']
    saving = [100*(a-b)/a for a,b in zip(*totals)]
    faster = sum(x>1e-7 for x in saving)
    print(f'  {n} paired, {faster} lower ETA, {changed} different goals, {before} turn first, '
          f'mean saving {statistics.mean(saving):.3f}%, median {statistics.median(saving):.3f}%, '
          f'max {max(saving):.3f}%')
    for k, version in enumerate(('V4.1','V4.2')):
        print(f'  {version} re-timed mean ETA {statistics.mean(totals[k]):.4f} s')
        describe(version+' choose', compute[k])


def timing_bench(n):
    for profile in (DEFAULT_TIMING, MecanumTiming(side_scale=.8)):
        print('Mecanum model, wheel mm/s',profile.wheel_mm_s,'side scale',profile.side_scale)
        time_compare(n, profile)


def local(n):
    # Near-contact case with nonzero lateral and angular error.
    obstacles = [(600., 400., 205., -40., -30.), (-500., 200., 34., 0., 0.)]
    times = []
    for j in range(-4, n):
        t = perf_counter()
        out = local_step((0, 0, .03), [(170, 11)], (60, 0, 0), (1280, 0), 0.,
                         obstacles, Slip(.92, .78))
        elapsed = 1000*(perf_counter()-t)
        if out is None or len(out['samples']) != 3:
            raise AssertionError('missing projection')
        if j >= 0:
            times.append(elapsed)
    describe('V4 local rollout', times)


def exhaustive(args, *, simplify=True):
    """No candidate cutoff, pruning or collision cache. Single pieces only."""
    team, start, chips, seconds, opponents, golden, pair, yaw = args
    blocks = list(opponents) + [(*c['xy'], 34) for c in chips]
    candidates = p.candidates(team, start, chips, seconds, golden, opponents, pair, timing=None)
    best = None
    for opt in candidates:
        path = p._Roadmap(blocks, cache=False).path(start, opt['stage'], simplify=simplify)
        if not path:
            continue
        length = sum(dist(a,b) for a,b in zip(path, path[1:]))
        eta = opt['eta'] + (length-dist(start, opt['stage']))/300
        eta += abs(math.remainder(opt['yaw']-yaw, 2*pi))/.9
        if eta <= seconds and (best is None or opt['merit']/eta > best['value']):
            best = dict(opt, path=path, eta=eta, value=opt['merit']/eta)
    return best


def check_random(n):
    rng=random.Random(41)
    wins = recovered = improved = 0
    for i in range(n):
        while True:
            xy=[(rng.randint(-235,115),rng.randint(-160,160))]
            while len(xy)<32:
                pt=(rng.randint(-1170,1130),rng.choice((-1,1))*rng.randint(492,909))
                if all(dist(pt,u)>=67 for u in xy):xy.append(pt)
            ex=rng.randint(455,660),rng.randint(-135,135),rng.randint(160,220)
            if min(dist(ex[:2],u) for u in xy)>ex[2]+34:break
        pose=(rng.randint(1071,1210),rng.randint(-140,140))
        args=('red',pose,case(xy),110,[ex] if i%3 else [],False,False,pi)
        prior = p.choose(*args, simplify=False, timing=None)
        if prior != exhaustive(args, simplify=False):
            raise AssertionError(('V4.0 exhaustive mismatch', i))
        out = p.choose(*args, timing=None)
        if out != exhaustive(args):
            raise AssertionError(('exhaustive mismatch', i))
        if prior and (not out or out['value'] < prior['value']-1e-12):
            raise AssertionError(('worse route', i))
        wins += out is not None
        recovered += int(out is not None and prior is None)
        improved += int(bool(prior and out['value'] > prior['value']+1e-12))
    print(f'Seeded layouts: {n}/{n} match exhaustive, {wins} feasible, '
          f'{recovered} newly feasible, {improved} higher value vs V4.0')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n',type=int,default=100)
    ap.add_argument('--check',type=int,default=40)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--shortcuts-only', action='store_true')
    mode.add_argument('--timing-only', action='store_true')
    args=ap.parse_args()
    if args.n<=0 or args.check<0:ap.error('n>0, check>=0')
    print(platform.processor(),platform.python_version(),args.n,'runs per case')
    if not args.shortcuts_only:timing_bench(args.n)
    if args.timing_only:sys.exit(0)
    shortcuts(args.n)
    if args.shortcuts_only:sys.exit(0)
    for a in layout():compare(*a,args.n)
    local(args.n)
    if args.check:check_random(args.check)

