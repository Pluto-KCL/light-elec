"""Local 02 rulebook, sections 1-7. mm, g, integer net milliseconds."""
from dataclasses import dataclass
from math import dist, isfinite, pi
from random import Random

from planner import in_goal

TEAMS = ('red', 'white')
STARTS = ((-1310., -800., 0.), (1310., 800., pi))
R = 33.5
NAMES = ('帅车车马马炮炮相相仕仕兵兵兵兵兵', '将车车马马炮炮象象士士卒卒卒卒卒')
VALUES = (10, 5, 5, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1)
PIECES = tuple((t, name, v) for t, names in enumerate(NAMES)
               for name, v in zip(names, VALUES, strict=True))
REGULAR = 120000
GOLD = 60000
STEP = 10


@dataclass(frozen=True)
class Settings:
    seed: int = 2027
    masses: tuple = (1840, 1920)
    deductions: tuple = (0, 0)
    # Unmeasured parameters for host tests, never imported from a verified car.
    friction: float = .26
    piece_g: float = 32.
    forward: float = .94
    lateral: float = .84
    latency_ms: int = 40
    noise_mm: float = 2.
    gyro_bias: float = .003
    dropout: float = .01
    packet_loss: float = 0.
    depth: int = 3
    red: str = 'auto'
    white: str = 'auto'
    scene: str = 'match'
    max_gold: int = 4

    def __post_init__(self):
        def within(name, x, lo, hi, integer=False):
            if (type(x) not in (int, float) or not isfinite(x) or not lo <= x <= hi
                    or (integer and type(x) is not int)):
                raise ValueError(f'{name} 超出范围 {lo} … {hi}')
        within('seed', self.seed, 0, 2147483647, True)
        if len(self.masses) != 2 or len(self.deductions) != 2:
            raise ValueError('必须是红白两队')
        for x in self.masses:
            within('整车质量 g', x, 1, 2499, True)
        for x in self.deductions:
            within('裁判扣分', x, 0, 500, True)
        within('滑动摩擦系数', self.friction, .05, .8)
        within('棋子质量 g', self.piece_g, 5, 150)
        for x in (self.forward, self.lateral):
            within('位移比例', x, .3, 1.1)
        within('观测延迟', self.latency_ms, 0, 100, True)
        if self.latency_ms % 20:
            raise ValueError('观测延迟须为 20 ms 的整数倍')
        within('噪声', self.noise_mm, 0, 40)
        within('陀螺偏置', self.gyro_bias, -.1, .1)
        for x in (self.dropout, self.packet_loss):
            within('漏测或丢包率', x, 0, 1)
        within('搜索深度', self.depth, 1, 3, True)
        within('加赛轮次上限', self.max_gold, 1, 20, True)
        if any(t not in ('auto', 'idle', 'sweep', 'v5') for t in (self.red,self.white)):
            raise ValueError('策略选择错误')
        if self.scene not in ('match','drill'):
            raise ValueError('未知场景')


def layout(seed, round_no):
    """Independent, repeatable non-overlapping draws. No physical cover simulation."""
    rng = Random(seed + 10000000019 * round_no)
    points = []
    for _ in range(10000):
        p = (rng.uniform(-266.5, 266.5), rng.uniform(-266.5, 266.5))
        if all(dist(p, a) >= 67.5 for a in points):
            points.append(p)
            if len(points) == 32:
                return points
    raise RuntimeError('中央摆棋失败')


def drill():
    """Non-competition regression fixture with one clear approach per side."""
    result = []
    for s in (-1,1):
        result.append((s*515., s*144.))
        result.extend((x*104.,s*919.) for x in range(-7,8))
    return result


def valid_ids(positions, upper=()):
    return frozenset(i for i, p in enumerate(positions)
                     if i not in upper and in_goal(TEAMS[PIECES[i][0]], p))


def score(ids, deductions=(0, 0)):
    points = [-n for n in deductions]
    for i in set(ids):
        t, _, v = PIECES[i]
        points[t] += v
    return tuple(points)


def verdict(points, golden, masses, timed_out):
    """Return (winner index or None, reason). A tick is the tie resolution."""
    if not golden:
        if not timed_out:
            return None, 'running'
        if points[0] == points[1]:
            return None, 'extra'
        return int(points[1] > points[0]), 'regular'
    if bool(points[0]) != bool(points[1]):
        return int(bool(points[1])), 'gold'
    if not any(points) and not timed_out:
        return None, 'running'
    if masses[0] == masses[1]:
        return None, 'extra'
    return int(masses[1] < masses[0]), 'mass'
