"""方案 B 离线性能对照，运行 python -B bench_planner.py --n 50 --check 40。
固定 32 枚棋子，分别模拟直达、绕一辆对手车、密堆和封路。
在相同单子场景比较 V3.1 搜索策略和 V4，另计近场 0.5 s 动作预测。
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
if not (source/'planner.py').is_file():raise SystemExit('请将本文件与V4 的 planner.py 和 push_model.py 放在同一目录。')
sys.path.insert(0,str(source))
import planner as p
from push_model import local_step, Slip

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
    times = [[], []]
    for j in range(-4, n):
        for k in (j % 2, 1-j % 2):
            t = perf_counter()
            out = p.choose(*args, yaw=pi, baseline=(k == 0))
            elapsed = 1000*(perf_counter()-t)
            if common_fields(out) != ref:
                raise AssertionError((name, j, out, ref))
            if j >= 0:
                times[k].append(elapsed)
    opts = p.candidates(*args[:4], opponents=obs)
    print(name, 'candidates', len(opts), 'path vertices', len(ref['path']) if ref else 'none')
    for label, values in zip(['V3.1', 'V4'], times):
        describe(label, values)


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


def exhaustive(args):
    """No candidate cutoff, pruning or collision cache. Single pieces only."""
    team, start, chips, seconds, opponents, golden, pair, yaw = args
    blocks = list(opponents) + [(*c['xy'], 34) for c in chips]
    candidates = p.candidates(team, start, chips, seconds, golden, opponents, pair)
    best = None
    for opt in candidates:
        path = p._Roadmap(blocks, cache=False).path(start, opt['stage'])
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
        prior = p.choose(*args, baseline=True)
        out = p.choose(*args)
        if out != exhaustive(args):
            raise AssertionError(('exhaustive mismatch', i))
        if prior and (not out or out['value'] < prior['value']-1e-12):
            raise AssertionError(('worse route', i))
        wins += out is not None
        recovered += int(out is not None and prior is None)
        improved += int(bool(prior and out['value'] > prior['value']+1e-12))
    print(f'Seeded layouts: {n}/{n} match exhaustive, {wins} feasible, '
          f'{recovered} recovered after top 5, {improved} higher value')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--n',type=int,default=100)
    ap.add_argument('--check',type=int,default=40)
    args=ap.parse_args()
    if args.n<=0 or args.check<0:ap.error('n>0, check>=0')
    print(platform.processor(),platform.python_version(),args.n,'runs per case')
    for a in layout():compare(*a,args.n)
    local(args.n)
    if args.check:check_random(args.check)

