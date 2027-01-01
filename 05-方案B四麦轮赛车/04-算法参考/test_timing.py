"""V4.2 checks against independent wheel equations, Dijkstra and unpruned choices."""
from heapq import heappop, heappush
import json
import math
from math import dist, pi
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import unittest

import planner as p
from protocol import config_values
from push_model import Slip, ZERO
from replay import replay
from travel_time import DEFAULT_TIMING, MecanumTiming


def reference_seconds(path, yaw, timing, slip=Slip()):
    """Use the four wheel displacements, not the planner's closed form."""
    c, s = math.cos(yaw), math.sin(yaw)
    total = 0.
    for a, b in zip(path, path[1:]):
        x, y = b[0]-a[0], b[1]-a[1]
        forward = (x*c + y*s)/slip.forward
        left = (y*c - x*s)/slip.lateral
        u = left/timing.side_scale
        wheels = (forward-u, forward+u, forward+u, forward-u)
        total += max(math.hypot(forward, left)/300, max(map(abs, wheels))/timing.wheel_mm_s)
    return total


def dijkstra(start, goal, blocks, step, yaw, timing, slip):
    """No heuristic or roadmap cache. Treat the exact off-grid goal as a vertex."""
    def clear(a, b):
        return (p.legal(a, 205) and p.legal(b, 205) and all(
            p.distance_to_segment((x,y), a, b) > 205+r for x,y,r in blocks))

    def cost(a, b):
        return reference_seconds((a,b), yaw, timing, slip)

    if clear(start, goal):
        return cost(start, goal)
    best = math.inf
    queue, costs = [(0., start)], {start: 0.}
    while queue:
        g, a = heappop(queue)
        if g >= best:
            break
        if g > costs[a]:
            continue
        if dist(a, goal) <= 1.5*step and clear(a, goal):
            best = min(best, g+cost(a, goal))
        for dx in (-step, 0, step):
            for dy in (-step, 0, step):
                b = a[0]+dx, a[1]+dy
                v = g+cost(a, b)
                if v < costs.get(b, math.inf) and clear(a, b):
                    costs[b] = v
                    heappush(queue, (v, b))
    return best


def chip(x=-200, y=0, team='red', points=10):
    return dict(team=team, xy=(x,y), points=points, probability=1.)


class TimingTests(unittest.TestCase):
    def test_calibration_and_invalid_data(self):
        template = json.loads((Path(__file__).parent/'vehicle.json').read_text(encoding='utf-8-sig'))
        with self.assertRaises(ValueError):
            MecanumTiming.from_vehicle(template)
        config = dict(template, actual_verified=True, wheel_diameter_mm=65, wheelbase_mm=160,
                      track_mm=210, cpr=[1250]*4, free_rpm=[300]*4, motor_sign=[1]*4,
                      encoder_sign=[1]*4, loaded_rpm_min=120, side_scale=.82)
        t = MecanumTiming.from_vehicle(config)
        self.assertAlmostEqual(t.wheel_mm_s, 32.5*.8*120*pi/30)
        self.assertEqual((t.arm_mm, t.side_scale), (185., .82))
        self.assertAlmostEqual(MecanumTiming.from_vehicle(dict(config, loaded_rpm_min=220)).wheel_mm_s, 520.)
        for fields in ({'loaded_rpm_min': None}, {'actual_verified': False},
                       {'free_rpm': [60]*4}, {'side_scale': 0}, {'cpr': [0]*4}):
            with self.assertRaises(ValueError):
                MecanumTiming.from_vehicle(dict(config, **fields))
        for fields in ({'wheel_mm_s': float('nan')}, {'arm_mm': 0}, {'side_scale': .3}):
            with self.assertRaises(ValueError):
                MecanumTiming(**fields)
        with self.assertRaises(ValueError):
            p.astar((0,0), (1,0), [], yaw=math.nan)

    def test_axis_diagonal_turn_and_cruise(self):
        t = MecanumTiming(side_scale=.8)
        self.assertAlmostEqual(t.metric(0)(300, 0), 1.)
        self.assertAlmostEqual(t.metric(0)(0, 300), 1.25)
        self.assertAlmostEqual(t.metric(pi/2)(300, 0), 1.25)
        self.assertAlmostEqual(t.metric(0)(150, 150), 1.125)
        self.assertAlmostEqual(t.metric(0, Slip(.9, .75))(270, 180), 2.)
        self.assertAlmostEqual(MecanumTiming(520).metric(0)(300, 300), math.sqrt(2))
        self.assertAlmostEqual(t.turn_seconds(pi-.03, -pi+.02), .05/.9)
        slow = MecanumTiming(90, .8, 180)
        self.assertAlmostEqual(slow.turn_seconds(0., 1.), 2.)
        self.assertAlmostEqual(slow.push_seconds(180, Slip(.8, 1.)), 2.5)

    def test_norm_and_inverse(self):
        rng = random.Random(420)
        for _ in range(400):
            t = MecanumTiming(rng.uniform(90,520), rng.uniform(.6,1.25))
            yaw, slip = rng.uniform(-pi,pi), Slip(rng.uniform(.75,1.15), rng.uniform(.65,1.05))
            a, b, c = [(rng.randint(-900,900), rng.randint(-700,700)) for _ in range(3)]
            path = [a,b,c]
            value = t.travel_seconds(path, yaw, slip)
            self.assertAlmostEqual(value, reference_seconds(path, yaw, t, slip))
            self.assertLessEqual(t.travel_seconds([a,c], yaw, slip), value+1e-10)

    def test_raw_astar_vs_dijkstra(self):
        rng = random.Random(42)
        for i in range(30):
            t = MecanumTiming(rng.uniform(170,500), rng.uniform(.55,1.15))
            slip = Slip(.92,.78)
            yaw = rng.uniform(-pi,pi)
            start = (-1090.5, rng.randint(-250, 250))
            goal = (1020.25, rng.randint(-250, 250))
            blocks = [(0, 0, 205)] + [(rng.randint(-650,650),rng.randint(-680,680),34)
                                       for _ in range(4)]
            if i % 10 == 0:
                blocks.extend((400,y,34) for y in range(-900,1000,180))
            ref = dijkstra(start, goal, blocks, 125, yaw, t, slip)
            path = p.astar(start, goal, blocks, 125, yaw=yaw, timing=t, slip=slip, simplify=False)
            if math.isinf(ref):
                self.assertIsNone(path)
            else:
                self.assertEqual((path[0], path[-1]), (start,goal))
                self.assertAlmostEqual(reference_seconds(path, yaw, t, slip), ref, places=9)

    def test_detours_rescore_original_and_check_clearance(self):
        rng = random.Random(4200)
        for i in range(60):
            t = MecanumTiming(300, .82)
            yaw = rng.uniform(-pi, pi)
            blocks = [(rng.randint(-680,680),rng.randint(-630,630),rng.choice([34,100,205]))
                      for _ in range(6)]
            args = (-1140.5, 20), (1130.25, 0), blocks
            old = p.astar(*args, timing=None)
            path = p.astar(*args, timing=t, yaw=yaw)
            self.assertEqual(old is None, path is None)
            if not path:
                continue
            self.assertEqual((path[0], path[-1]), args[:2])
            self.assertLessEqual(reference_seconds(path, yaw, t), reference_seconds(old, yaw, t)+1e-9)
            for a,b in zip(path, path[1:]):
                self.assertTrue(p.legal(a,205) and p.legal(b,205))
                for x,y,r in blocks:
                    self.assertGreater(p.distance_to_segment((x,y), a, b), 205+r)

    def test_longer_route_can_finish_earlier(self):
        args = (1150,125), (48.5,0.), [(519,47,205),(-200,0,34)]
        old = p.astar(*args, timing=None)
        new = p.astar(*args, yaw=pi)
        self.assertGreater(sum(map(dist,new,new[1:])), sum(map(dist,old,old[1:])))
        self.assertAlmostEqual(reference_seconds(old, pi, DEFAULT_TIMING), 1976.5/300)
        self.assertAlmostEqual(reference_seconds(new, pi, DEFAULT_TIMING), 1926.5/300)

    def test_order_and_deadline(self):
        t = MecanumTiming(300, .8)
        for start, order in [((1050, 0), 'start'), ((50, 630), 'stage')]:
            plan = p.choose('red', start, [chip()], 55, yaw=pi/2, timing=t, options=None)
            self.assertEqual(plan['turn_at'], order)
            self.assertEqual(plan['travel_yaw'], pi/2 if order=='stage' else plan['yaw'])
            self.assertAlmostEqual(plan['travel_s'], reference_seconds(plan['path'], plan['travel_yaw'], t))
            self.assertAlmostEqual(plan['eta'], sum(plan[k] for k in ('travel_s','push_s','turn_s','setup_s')))
            self.assertAlmostEqual(plan['value'], plan['merit']/plan['eta'])
        args = ('red',(1050,0),[chip()])
        obs = [(540,0,205)]
        out = p.choose(*args, 50, obs, yaw=pi, options=None)
        self.assertIsNotNone(p.choose(*args, out['eta'], obs, yaw=pi, options=None))
        self.assertIsNone(p.choose(*args, out['eta']-1e-5, obs, yaw=pi, options=None))
        self.assertIsNotNone(p.choose(*args, 14, obs, yaw=pi, timing=None, options=None))
        self.assertIsNone(p.choose(*args, 14, obs, yaw=pi, options=None))
        unknown = p.choose(*args, 50, obs, options=None)
        self.assertAlmostEqual(unknown['turn_s'], pi/.9)
        self.assertEqual(unknown['travel_yaw'], unknown['yaw'])

    def test_pruning_matches_full_candidate_enumeration(self):
        # Generate geometry without any time cutoff, use both turn orders and
        # independently evaluate every route with the four wheel equations.
        rng = random.Random(4201)
        for i in range(32):
            team = 'red' if i%2 else 'white'
            sign = 1 if team=='red' else -1
            start = (1050*sign, rng.randint(-200,200))
            yaw = rng.uniform(-pi,pi)
            chips = [chip(-200*sign,0,team,5), chip(100*sign,530,team,3)]
            if i % 4 == 0:
                chips[0] = chip(-200*sign,-38,team,3)
                chips.append(chip(-200*sign,38,team,5))
            obs = [(530*sign, rng.randint(-160,160), 200)] if i%3 else []
            golden, pair, seconds = i%7 == 0, i%4 == 0, rng.randint(12,29)
            t, slip = MecanumTiming(rng.uniform(205,430),.83), Slip(.93,.86)
            out = p.choose(team,start,chips,seconds,obs,golden,pair,yaw,timing=t,slip=slip, options=None)
            blocks = [*obs, *((*q['xy'],34) for q in chips)]
            expected = []
            opts = p.candidates(team,start,chips,1e6,golden,obs,pair,timing=None)
            for opt in opts:
                headings = (yaw, opt['yaw'])
                graph = p._Roadmap(blocks,cache=False)
                costs = [t.metric(h,slip) for h in headings] + [None]
                paths = [graph._search(start,opt['stage'],True,f) for f in costs]
                for path in paths:
                    if not path:
                        continue
                    travel = min(reference_seconds(path,h,t,slip) for h in headings)
                    turn = abs(math.remainder(opt['yaw']-yaw,2*pi))/.9
                    eta = travel + turn + opt['distance']/(160*.93) + 2
                    if eta <= seconds:
                        expected.append(opt['merit']/eta)
            if expected:
                self.assertIsNotNone(out)
                self.assertAlmostEqual(out['value'], max(expected))
            else:
                self.assertIsNone(out)

    @unittest.skipUnless(shutil.which('gcc'), 'GCC required for the C cross-check')
    def test_motion_inverse(self):
        # Use the original static inverse() in the same translation unit. No device I/O.
        program = r'''
#include "motion.c"
#include <stdio.h>
int main(void) {
    Config cfg = {0};
    Vec v = {0};
    float wheels[4];
    while (scanf("%f %f %f %f %f %f %f", &cfg.r, &cfg.k, &cfg.ky, &cfg.limit,
                 &v.x, &v.y, &v.w) == 7) {
        printf("%.9g", inverse(cfg, v, wheels));
        for (int i=0; i<4; ++i) printf(" %.9g", wheels[i]);
        puts("");
    }
    return 0;
}
'''
        rng = random.Random(4203)
        lines, expected = [], []
        for i in range(512):
            cfg = dict(actual_verified=True, wheel_diameter_mm=rng.uniform(55,85),
                       wheelbase_mm=rng.uniform(140,200), track_mm=rng.uniform(150,235),
                       cpr=[1250]*4, free_rpm=[320]*4, motor_sign=[1]*4, encoder_sign=[1]*4,
                       loaded_rpm_min=rng.uniform(35,250), side_scale=rng.uniform(.65,1.1))
            t = MecanumTiming.from_vehicle(cfg)
            r, k, ky, limit, *_ = config_values(cfg)
            if i%2 == 0:
                slip = Slip(rng.uniform(.7,1.1), rng.uniform(.6,1.1))
                yaw = rng.uniform(-pi,pi)
                dx, dy = rng.uniform(-1200,1200), rng.uniform(-750,750)
                u = (math.cos(yaw)*dx+math.sin(yaw)*dy)/slip.forward
                v = (math.cos(yaw)*dy-math.sin(yaw)*dx)/slip.lateral
                base = math.hypot(u,v)/300
                command = (u/base/1000, v/base/1000, 0.)
                target = t.metric(yaw,slip)(dx,dy)
            else:
                angle = rng.uniform(-pi,pi)
                base = abs(angle)/.9
                command = (0., 0., angle/base)
                target = t.turn_seconds(0,angle)
            lines.append(' '.join(map(str,(r,k,ky,limit,*command))))
            expected.append((target,base,limit))
        with tempfile.TemporaryDirectory() as work:
            src = Path(work)/'inverse.c'
            src.write_text(program, encoding='ascii')
            exe = Path(work)/'inverse.exe'
            subprocess.run(['gcc','-I',str(Path(__file__).resolve().parent),'-std=c99',
                            '-O2','-Wall','-Wextra','-Werror',str(src),'-lm','-o',str(exe)],
                           check=True, timeout=30)
            result = subprocess.run([str(exe)], text=True, capture_output=True, timeout=10,
                                    input='\n'.join(lines)+'\n', check=True)
        values = result.stdout.splitlines()
        self.assertEqual(len(values),len(expected))
        for line,(target,base,limit) in zip(values,expected):
            gain, *wheels = map(float,line.split())
            self.assertLessEqual(max(map(abs,wheels)), limit+1e-5)
            self.assertTrue(math.isclose(target, gain*base, rel_tol=2e-6))

    def test_replay_modes(self):
        fixture = Path(__file__).parent/'fixtures'/'time_detour_red.jsonl'
        lines = fixture.read_text(encoding='utf-8').splitlines()
        for predict in (False,True):
            def run(**options):
                return next(replay(lines, 'red', predict=predict, options=None, **options))
            old = run(timing=None)['suggestion']
            result = run()
            new = result['suggestion']
            self.assertNotIn('travel_s', old)
            self.assertAlmostEqual(new['travel_s'], 1926.5/300)
            self.assertNotEqual(old['path'], new['path'])
            self.assertEqual(old['stage'], new['stage'])
            self.assertGreater(run(slip=Slip(.92,.78))['suggestion']['eta'], new['eta'])
            if predict:
                self.assertEqual((result['phase'], result['command']), ('travel', ZERO))
            else:
                self.assertEqual(run(baseline=True),run(baseline=True, timing=None))


if __name__=='__main__':
    unittest.main()
