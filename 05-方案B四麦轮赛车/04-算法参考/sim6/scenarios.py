"""Reproducible V6.1 stress cases. Only the initial layout and Settings change."""
from dataclasses import replace
from functools import lru_cache
from math import dist, hypot, pi
from random import Random
from statistics import mean

from .rules import Settings, layout, R

WIDTHS = (600,510,440)
VARIANTS = ('auto','flat','sweep','v5')
NAMES = {'auto':'原混合策略','flat':'取消侧翼偏好','sweep':'仅开堆与分堆','v5':'仅 V5'}
NEAR = 100.
DENSE = 3
TAIL_MS = 500
MOVE_MM = 67.


def blocks(master,n):
    if type(n) is not int or not 1<=n<=10000 or type(master) is not int or not 0<=master<2**31:
        raise ValueError('随机组数需为 1 至 10000，总种子为非负 31 位整数')
    return Random(master).sample(range(2**31), n)


def params(seed, profile):
    if profile=='nominal':
        return Settings(seed=seed)
    if profile!='random':
        raise ValueError('profile')
    rng = Random(f'6.1/parameters/{seed}')
    def value(low,high):
        return round(rng.uniform(low,high),5)
    return Settings(seed=seed, friction=value(.16,.40),piece_g=value(22,45),
                    forward=value(.88,.99),lateral=value(.72,.94),
                    noise_mm=value(1,6),gyro_bias=value(-.008,.008),
                    dropout=value(0,.05),latency_ms=rng.choice((20,40,60,80)))


def matchup(base,variant,side):
    if variant not in VARIANTS or side not in (0,1):
        raise ValueError('variant or side')
    policy = 'auto' if variant=='flat' else variant
    return replace(base, **{('red','white')[side]:policy})


def matrix(master,n,widths=WIDTHS,variants=VARIANTS):
    for block,seed in enumerate(blocks(master,n)):
        for width in widths:
            for variant in variants:
                # Reuse the common reference for both colours, never double its sample size.
                for side in ((0,) if variant=='auto' else (0,1)):
                    yield block,seed,width,variant,side


def neighbours(points,ids,radius=NEAR):
    return {j for i in ids for j,q in enumerate(points) if j not in ids and dist(points[i],q)<=radius}


def component(points,ids):
    seen, stack = set(ids),list(ids)
    while stack:
        i = stack.pop()
        for j,q in enumerate(points):
            if j not in seen and dist(points[i],q)<=NEAR:
                stack.append(j)
                seen.add(j)
    return seen


@lru_cache(maxsize=1024)
def board(seed,width,rnd=0):
    """Same 600-mm centres and IDs, contracted then projected to disjoint disks."""
    if width not in WIDTHS:
        raise ValueError('width')
    original = layout(seed,rnd)
    if width==600:
        return tuple(original)
    limit = width/2-R
    points = [[v*limit/266.5 for v in q] for q in original]
    # Equal and opposite shifts with a small clearance so that no pair is
    # born in contact. Projection is deterministic and independent of team.
    for _ in range(1600):
        worst = 0.
        for i,(x,y) in enumerate(points):
            for k in range(i):
                q = points[k]
                dx,dy=x-q[0],y-q[1]
                if abs(dx)>=67.5 or abs(dy)>=67.5:
                    continue
                d = hypot(dx,dy)
                if d>=67.5:
                    continue
                worst = max(worst,67.5-d)
                if not d:
                    raise RuntimeError('重合棋心')
                a = .52*(67.5-d)/d
                x,y = x+dx*a,y+dy*a
                q[0] -= dx*a
                q[1] -= dy*a
            points[i] = [x,y]
        for p in points:
            p[0] = min(limit,max(-limit,p[0]))
            p[1] = min(limit,max(-limit,p[1]))
        if worst<.001 and all(dist(p,q)>67.49 for i,p in enumerate(points) for q in points[:i]):
            return tuple(map(tuple,points))
    raise RuntimeError(f'布棋未收敛，未替换种子 {seed}, {width}, {rnd}')


def geometry(points,width):
    ns = [len(neighbours(points,[i])) for i in range(32)]
    groups,remaining = [],set(range(32))
    while remaining:
        group = component(points,[min(remaining)])
        groups.append(len(group))
        remaining -= group
    return dict(fill=round(32*pi*R**2/width**2,6),neighbours=mean(ns),
                dense=sum(n>=DENSE for n in ns),largest=max(groups),
                min_gap=round(min(dist(p,q) for i,p in enumerate(points) for q in points[:i])-2*R,4))
