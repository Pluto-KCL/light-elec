"""Deterministic regression tests for global planning and local model rollouts."""
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

import planner
from predictive import PushPlanner
from push_model import Slip, ZERO, advance, body, contact_margin, local_step, rollout, slip_delta
from replay import replay, summary


def token(x, y=0, team='white', points=5, uid=0):
    return dict(team=team, points=points, uid=uid, xy=(x, y), probability=1.,
                refined=True, last_seen_ms=0)


def scene(t=0, x=0, y=0, px=250, py=0, **kw):
    q = dict(token(px, py), last_seen_ms=t)
    return dict(dict(t_ms=t, pose=(x, y, 0), tracks=[q], scene_checked=True,
                     twist=ZERO, opponents=[], remaining_s=40), **kw)


class GlobalTests(unittest.TestCase):
    def test_blocked_top_five(self):
        # The obstacle rules out every staging pose of the 10-point piece.
        chips = [token(0, team='red', points=10), token(-150, 565, 'red', 1), token(430)]
        args = ('red', (1050, 0), chips, 110)
        self.assertIsNone(planner.choose(*args, yaw=math.pi, baseline=True))
        self.assertEqual(planner.choose(*args, yaw=math.pi)['indices'], (1,))

    def test_grid_exact_clearance_and_refresh(self):
        rng = random.Random(26)
        for _ in range(25):
            blocks = [(rng.randint(-850, 850), rng.randint(-700, 700),
                       rng.choice((34, 95, 205))) for _ in range(7)]
            a, b = planner._Roadmap(blocks), planner._Roadmap(blocks, cache=False)
            for y in (-660, -250, 0, 500):
                self.assertEqual(a.path((-1120, 0), (1120, y)), b.path((-1120, 0), (1120, y)))
        self.assertEqual(len(planner.astar([-600, 0], [600, 0], [])), 2)
        self.assertGreater(len(planner.astar([-600, 0], [600, 0], [(0, 0, 100)])), 2)
        self.assertFalse(planner._Roadmap([(0, 239, 34)]).clear((-500, 0), (500, 0)))

    def test_exhaustion_does_not_poison_reachable_goal(self):
        wall = [(0, y, 34) for y in range(-900, 1000, 180)]
        blocks = wall + [(-650, 0, 90)]
        grid = planner._Roadmap(blocks)
        start = (-650, -550)
        self.assertIsNone(grid.path(start, (650, 0)))
        self.assertIsNotNone(grid.component)
        self.assertIsNone(grid.path(start, (700, -220)))
        around = grid.path(start, (-650, 550))
        self.assertGreater(len(around), 2)
        self.assertEqual(around, planner.astar(start, (-650, 550), blocks, timing=None))
        self.assertIsNotNone(grid.path((920, 550), (650, -200)))

    def test_distance_bounds_match_all_routes(self):
        # Independently enumerate every valid route without branch-and-bound pruning.
        for y in (-390, -100, 0, 250):
            chips = [token(-50, y, points=3), token(580, 510, points=5)]
            start = (-780, 0)
            opponents = [(-400, -340, 50)]
            expected = []
            for opt in planner.candidates('white', start, chips, 45, opponents=opponents, timing=None):
                blocks = opponents+[(*q['xy'], 34) for q in chips]
                path = planner.astar(start, opt['stage'], blocks, timing=None)
                if path:
                    eta = (sum(map(math.dist, path[:-1], path[1:]))/300 + opt['distance']/160
                           + 2 + abs(opt['yaw'])/.9)
                    if eta <= 45:
                        expected.append(opt['merit']/eta)
            out = planner.choose('white', start, chips, 45, opponents, yaw=0, timing=None)
            self.assertTrue(expected)
            self.assertAlmostEqual(max(expected), out['value'])

    def test_pair_margin_and_golden(self):
        values = []
        for spacing in (68, 82, 92):
            chips = [token(0, -spacing/2), token(0, spacing/2)]
            plan = planner.choose('white', (-500, 0), chips, 60, allow_pair=True, yaw=0)
            self.assertEqual(plan['indices'], (0, 1))
            values.append(plan['contact_factor'])
            self.assertIsNone(planner.choose('white', (-500, 0), chips, 60, golden=True, allow_pair=True))
        self.assertGreater(values[0], values[1])
        self.assertGreater(values[1], values[2])
        self.assertEqual(contact_margin([-33, 33], [6, -6])[1], 0)
        self.assertGreater(contact_margin([-34, 34], [0, 0])[1],
                           contact_margin([-34, 34], [2, -2])[1])

    def test_invalid_inputs(self):
        for b in [(0, 0, -2), (0, math.inf, 2)]:
            with self.assertRaises(ValueError):
                planner.choose('white', (0, 0), [token(300)], 60, [b])
        with self.assertRaises(ValueError):
            planner.choose('white', (0, 0), [token(math.nan)], 60)
        with self.assertRaises(ValueError):
            planner.astar((0, 0), (800, 0), [], step=math.nan)


class ShortcutTests(unittest.TestCase):
    def test_farthest_visible_and_non_monotone(self):
        grid = planner._Roadmap([(480, 0, 34)])
        path = [(0, 0), (0, 300), (700, 300), (900, 720), (1050, 0)]
        original = path[:]
        self.assertTrue(all(grid.clear(a, b) for a, b in zip(path, path[1:])))
        self.assertFalse(grid.clear(path[0], path[2]))
        self.assertTrue(grid.clear(path[0], path[3]))
        self.assertEqual(grid._shortcut(path), [path[0], path[3], path[-1]])
        self.assertEqual(path, original)

    def test_tangent_endpoints_and_barrier(self):
        start, goal = (-1120.25, 0), (1000.5, 0)
        for mode in (False, True):
            def solve(blocks, end=goal):
                return planner.astar(start, end, blocks, simplify=mode)
            self.assertEqual(solve([]), [start, goal])
            self.assertEqual(solve([], start), [start, start])
            self.assertIsNone(solve([], (1295, 0)))
            self.assertIsNone(solve([(*start, 34)]))
            self.assertIsNone(solve([(*goal, 34)]))
            self.assertIsNone(solve([(0, y, 34) for y in range(-900, 1000, 180)]))
            tangent = solve([(370, 239, 34)])
            self.assertGreater(len(tangent), 2)
            for a, b in zip(tangent, tangent[1:]):
                self.assertGreater(planner.distance_to_segment((370, 239), a, b), 239)
            self.assertEqual(solve([(370, 239.01, 34)]), [start, goal])

    def test_random_subsequence_and_clearance(self):
        rng = random.Random(411)
        detours = 0
        for i in range(100):
            start, goal = (-1110.5, rng.randint(-470, 470)), (1080.25, rng.randint(-470, 470))
            obstacles = [(rng.randint(-710, 710), rng.randint(-680, 680),
                          rng.choice((34, 100, 205))) for _ in range(6)]
            step, radius = ((50, 205), (65, 190))[i % 2]
            args = start, goal, obstacles, step, radius
            raw = planner.astar(*args, simplify=False, timing=None)
            short = planner.astar(*args, timing=None)
            if raw is None:
                self.assertIsNone(short)
                continue
            detours += len(raw) > 2
            self.assertEqual((short[0], short[-1]), (start, goal))
            self.assertLessEqual(sum(map(math.dist, short, short[1:])),
                                 sum(map(math.dist, raw, raw[1:])) + 1e-8)
            original = iter(raw)
            self.assertTrue(all(v in original for v in short))
            for a, b in zip(short, short[1:]):
                # Check every obstacle without the roadmap or its locality cache.
                self.assertTrue(planner.legal(a, radius) and planner.legal(b, radius))
                for x, y, r in obstacles:
                    self.assertGreater(planner.distance_to_segment((x, y), a, b), radius+r)
        self.assertGreater(detours, 20)

    def test_stage_geometry_eta_and_budget(self):
        chips = [token(-200, team='red', points=10)]
        def plan(seconds=110, **options):
            return planner.choose('red', (1050, 0), chips, seconds, [(540, 0, 205)],
                                  yaw=math.pi, timing=None, **options)
        raw, short = plan(simplify=False), plan()
        self.assertEqual(plan(baseline=True)['path'], raw['path'])
        for k in ('indices', 'stage', 'contact', 'goal', 'finish', 'exit', 'yaw', 'merit'):
            self.assertEqual(raw[k], short[k])
        self.assertEqual(short['path'][-1], (48.5, 0.))
        self.assertLess(len(short['path']), len(raw['path']))
        self.assertGreater(len(short['path']), 2)
        walk = sum(map(math.dist, short['path'], short['path'][1:]))
        self.assertAlmostEqual(short['eta'], walk/300 + short['distance']/160 + 2.)
        self.assertLess(short['eta'], raw['eta'])
        self.assertAlmostEqual(short['value'], short['merit']/short['eta'])
        limit = (short['eta']+raw['eta'])/2
        self.assertEqual(plan(limit), short)
        self.assertIsNone(plan(limit, simplify=False))

    def test_replay_switch_with_and_without_prediction(self):
        fixture = Path(__file__).parent / 'fixtures' / 'detour_red.jsonl'
        lines = fixture.read_text(encoding='utf-8').splitlines()
        for predict in (False, True):
            def run(**options):
                return next(replay(lines, 'red', predict=predict, timing=None, **options))
            raw, short = run(simplify=False), run()
            self.assertLess(len(short['suggestion']['path']), len(raw['suggestion']['path']))
            if predict:
                self.assertEqual(short['phase'], 'travel')
                self.assertEqual(short['command'], ZERO)
            else:
                self.assertEqual(run(baseline=True)['suggestion']['path'], raw['suggestion']['path'])


class ModelTests(unittest.TestCase):
    def test_slew_and_slip(self):
        q, v = advance(ZERO, ZERO, (150, -30, 420), Slip())
        self.assertEqual(v, (16, -16, 80))
        self.assertAlmostEqual(q[2], .0016)
        for scale in (0, 1.8, math.nan):
            with self.assertRaises(ValueError):
                Slip(scale)
        a = rollout(ZERO, [(168.5, 0)], ZERO, (160, 0, 0))
        b = rollout(ZERO, [(168.5, 0)], ZERO, (160, 0, 0), slip=Slip(.8, .9))
        self.assertEqual([s['dt_ms'] for s in a['samples']], [100, 300, 500])
        self.assertAlmostEqual(a['samples'][-1]['pose'][0], 65.6)
        self.assertAlmostEqual(b['samples'][-1]['pieces'][0][0], 168.5+65.6*.8)
        self.assertIsNone(rollout(ZERO, [(168.5, 0)], ZERO, (-1, 0, 0)))

    def test_world_rotation_and_wrap(self):
        self.assertEqual(body(ZERO, (12, -4)), (12., -4.))
        d = slip_delta((0, 0, math.pi-.01), (100, -30, -math.pi+.01), Slip(.8, .5))
        self.assertAlmostEqual(d[0], -20)
        self.assertAlmostEqual(d[1], 15)
        z = rollout((0, 0, math.pi/2), [(0, 168.5)], ZERO, (160, 0, 0))
        self.assertAlmostEqual(z['samples'][-1]['pieces'][0][1], 234.1)

    def test_contact_approach_and_yaw(self):
        for a in (-.3, -.08, .08, .3):
            out = local_step(ZERO, [(248, 0)], ZERO, (1280, 0), a)
            self.assertEqual(out['command'][0], 0)
            self.assertGreater(a*out['command'][2], 0)
        align = local_step(ZERO, [(248, -25)], ZERO, (1280, 0), 0)
        self.assertLess(align['command'][1], 0)
        self.assertEqual(align['command'][0], 0)
        r = rollout(ZERO, [(254, 0)], ZERO, (100, 0, 0))
        self.assertEqual(r['samples'][-1]['pieces'][0], (254, 0))
        self.assertIsNone(local_step(ZERO, [(160, 0)], ZERO, (1280, 0), 0))

    def test_obstacles_between_samples_and_wings(self):
        pieces = [(168.5, 0)]
        self.assertIsNone(rollout(ZERO, pieces, ZERO, ZERO, [(0, -300, 34, 0, 6000)]))
        self.assertIsNone(rollout(ZERO, [(168.5, 57)], ZERO, ZERO))
        self.assertIsNone(rollout(ZERO, [(169, 23), (169, -23)], ZERO, ZERO))
        self.assertIsNone(rollout((1270, 0, 0), [(1438.5, 0)], ZERO, (100, 0, 0)))
        with self.assertRaises(ValueError):
            rollout(ZERO, pieces, ZERO, ZERO, [(0, 0, -1, 0, 0)])
        # The opponent can hit a stationary target outside the car's body disk.
        self.assertIsNone(rollout(ZERO, [(310, 0)], ZERO, ZERO, [(340, 0, 20, 0, 0)]))

    def test_braking_and_zero_not_equivalent(self):
        z = rollout(ZERO, [(168.5, 0)], (160, 0, 0), ZERO)
        self.assertAlmostEqual(z['samples'][-1]['pose'][0], 14.4)
        self.assertEqual(z['samples'][-1]['twist'], ZERO)
        self.assertIsNone(rollout(ZERO, [(168.5, 0)], (160, 0, 0), ZERO, [(258, 0, 34, 0, 0)]))


class SessionTests(unittest.TestCase):
    def test_compact_synthetic_fixture(self):
        raw = (Path(__file__).parent/'fixtures'/'push_white.jsonl').read_text(encoding='utf8')
        out = summary(replay(raw.splitlines(), 'white', predict=True, slip=Slip(.92, .78)))
        self.assertEqual(out['frames'], 299)
        self.assertEqual(out['reasons']['verify_goal'], 1)
        self.assertGreater(out['phases']['push'], 0)
        self.assertEqual(out['first_preview']['command'], (0, 64, 0))

    def test_handoff_and_locked_uid(self):
        p = PushPlanner('white')
        travel = p.decide(scene(x=-500))
        self.assertEqual(travel['phase'], 'travel')
        self.assertEqual(travel['command'], ZERO)
        self.assertEqual(p.decide(scene(40))['phase'], 'approach')
        # A* now rejects the initial pose because the pusher touches the disk.
        near = scene(80, x=81.5)
        self.assertIsNone(planner.choose('white', (81.5, 0), near['tracks'], 40))
        self.assertEqual(p.decide(near)['phase'], 'push')
        self.assertEqual(p.decide(scene(120, x=85, px=253.5))['phase'], 'push')
        lost = p.decide(scene(160, x=85, tracks=[]))
        self.assertEqual(lost['reason'], 'unconfirmed_target')
        self.assertEqual(lost['command'], ZERO)
        self.assertIsNone(p.lock)

    def test_drop_stale_conflict_and_discontinuities(self):
        changes = [dict(t_ms=0), dict(t_ms=120), dict(now_ms=151), dict(epoch=1),
                   dict(team='red'), dict(expires_ms=37), dict(scene_checked=False),
                   dict(remaining_s=.5), dict(tracks=[dict(token(250), refined=False, last_seen_ms=40)]),
                   dict(tracks=[token(250)]), dict(tracks=[dict(token(250, team='red'), last_seen_ms=40)]),
                   dict(tracks=[dict(token(250), uid=1, last_seen_ms=40)]),
                   dict(tracks=[dict(token(250), last_seen_ms=40), token(270, uid=1)])]
        for change in changes:
            with self.subTest(change=change):
                p = PushPlanner('white')
                self.assertGreater(p.decide(scene())['command'][0], 0)
                z = p.decide(dict(scene(40), **change))
                self.assertEqual(z['phase'], 'hold')
                self.assertEqual(z['command'], ZERO)
                self.assertIsNone(p.lock)

    def test_delayed_contact_does_not_rewrite_observations(self):
        p = PushPlanner('white')
        p.decide(scene())
        row = scene(40, x=81.5, now_ms=120, pose_now=(94., 0., 0.),
                    pose_ms=120, twist=(160, 0, 0))
        before = json.dumps(row)
        result = p.decide(row)
        self.assertEqual(result['phase'], 'push')
        self.assertEqual(result['projection_ms'], 80)
        self.assertGreater(result['command'][0], 0)
        self.assertEqual(before, json.dumps(row))
        # Excessive jump, even if timestamps are plausible.
        self.assertEqual(p.decide(scene(80, x=82, now_ms=140, pose_now=(150, 0, 0)))['reason'],
                         'contact_uncertain')

    def test_processing_clock_and_report_break(self):
        p = PushPlanner('white')
        p.decide(scene(now_ms=75))
        self.assertEqual(p.decide(scene(40, now_ms=70))['reason'], 'clock_break')
        self.assertEqual(p.decide(scene(80, now_ms=140, pose_now=ZERO, pose_ms=80))['reason'], 'pose_time')

    def test_missing_observation_after_delayed_contact(self):
        p = PushPlanner('white')
        p.decide(scene())
        self.assertEqual(p.decide(scene(40, x=81.5, now_ms=120,
                                        pose_now=(94., 0., 0.), tracks=[]))['command'], ZERO)

    def test_crossing_opponent_and_no_velocity(self):
        p = PushPlanner('white')
        self.assertEqual(p.decide(scene(twist=None))['reason'], 'need_velocity')
        r = p.decide(scene(40, opponents=[(0, 480, 120, 0, -950)]))
        self.assertEqual(r['reason'], 'no_safe_rollout')

    def test_prediction_never_injects_pose_or_certifies_goal(self):
        p = PushPlanner('white', slip=Slip(.8, 1.))
        row = scene(x=850, px=1100)
        before = json.dumps(row)
        p.decide(row)
        self.assertEqual(before, json.dumps(row))
        r = p.decide(scene(40, x=991.5, px=1160))
        self.assertEqual(r['phase'], 'push')
        self.assertAlmostEqual(r['bias_mm'][0], -28.3)
        self.assertEqual(p.decide(scene(80, x=1031.5, px=1200))['reason'], 'verify_goal')
        p = PushPlanner('white', slip=Slip(1.2, 1.))
        p.decide(row)
        self.assertNotEqual(p.decide(scene(40, x=974, px=1142.5))['reason'], 'verify_goal')

    def test_raw_replay_and_lost_visual_evidence(self):
        def line(i, **extra):
            r = dict(t_ms=40*i, pose=ZERO, tokens=[dict(x_mm=250, y_mm=0, team='white', refined=True)],
                     remaining_s=40, scene_checked=True, twist=ZERO)
            return json.dumps(dict(r, **extra))
        raw = [line(i) for i in range(3)]+[line(3, tokens=[])]
        rows = list(replay(raw, 'white', predict=True))
        self.assertEqual([z['phase'] for z in rows], ['hold', 'hold', 'approach', 'hold'])
        self.assertFalse(rows[-1]['tracks'][0]['refined'])
        conflict = [line(i, tokens=[dict(x_mm=250, y_mm=0, team='white', refined=True, conflict=True)])
                    for i in range(4)]
        self.assertTrue(all(r['suggestion'] is None for r in replay(conflict, 'white', predict=True)))
        with self.assertRaises(ValueError):
            list(replay([raw[0]]*2, 'white', predict=True))
        demo = Path(__file__).with_name('demo.jsonl').read_text(encoding='utf-8-sig').splitlines()
        self.assertEqual(list(replay(demo, 'red', pair=True, baseline=True))[-1]['suggestion']['uid'], [0, 1])
        self.assertEqual(list(replay(demo, 'red', pair=True, predict=True))[-1]['phase'], 'travel')


class IntegrationTests(unittest.TestCase):
    def ready(self):
        from vehicle_link import Frame, VehicleLink
        from feedback_demo import fake_report
        link = VehicleLink('white', tx_ms=5)
        link.report(fake_report(0, ZERO), 0)
        for t in (20, 40, 60):
            link.report(fake_report(t, ZERO), t)
            frame = Frame(t, [dict(x_mm=250, y_mm=0, team='white', refined=True)], {}, [], None)
            self.assertTrue(link.accept(frame, t))
        return link

    def test_detached_snapshot_and_independent_clearance(self):
        link = self.ready()
        self.assertFalse(link.planning_snapshot(60, 40)['scene_checked'])
        self.assertFalse(link.planning_snapshot(60, 40, scene_checked=True)['scene_checked'])
        snap = link.planning_snapshot(60, 40, scene_checked=True, opponents=[])
        self.assertTrue(snap['scene_checked'])
        snap['tracks'][0]['xy'] = (0, 0)
        self.assertEqual(link.objects[0]['xy'], (250, 0))
        self.assertFalse(link.planning_snapshot(116, 40, scene_checked=True, opponents=[])['scene_checked'])
        link.status['opponent_boxes'] = 1
        self.assertFalse(link.planning_snapshot(60, 40, scene_checked=True, opponents=[])['scene_checked'])
        link.opponents_world = [(320, 180)]
        self.assertFalse(link.planning_snapshot(60, 40, scene_checked=True, opponents=[])['scene_checked'])
        snap = link.planning_snapshot(60, 40, scene_checked=True, opponents=[(320, 180, 200)])
        self.assertTrue(snap['scene_checked'])
        link.loop.pending = 1
        self.assertFalse(link.planning_snapshot(60, 40, scene_checked=True, opponents=[])['scene_checked'])

    def test_record_replay_and_sensor_time(self):
        from planning_worker import TraceWriter
        link = self.ready()
        snap = link.planning_snapshot(60, 40, scene_checked=True, opponents=[])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'session.jsonl'
            with TraceWriter(path) as writer:
                sensors = dict(sample_ms=60, counts=[65535, 0, 1, 2], gyro_z_rad_s=.002, battery_mv=11900)
                with self.assertRaises(ValueError):
                    writer.write(snap, sensors=dict(sensors, sample_ms=39))
                writer.write(snap, sensors=sensors, outcome={'scored':False},
                             decision={'command':[-100, -100, -100]})
                with self.assertRaises(ValueError):
                    writer.write(snap)
            with self.assertRaises(FileExistsError):
                TraceWriter(path)
            raw = path.read_text(encoding='utf-8').splitlines()
            result = list(replay(raw, 'white', predict=True))[0]
            self.assertEqual(result['phase'], 'approach')
            self.assertGreater(result['command'][0], 0)
            with self.assertRaises(ValueError):
                list(replay(raw, 'red', predict=True))

    def test_background_worker_does_not_send_or_reuse(self):
        from planning_worker import PlanningWorker
        link = self.ready()
        snap = link.planning_snapshot(60, 40, scene_checked=True, opponents=[])
        with PlanningWorker('white') as w:
            self.assertTrue(w.submit(snap))
            self.assertFalse(w.submit(snap))
            w.job.result(timeout=3)  # test harness only, no wait in latest()
            self.assertIsNone(w.latest(link, 60))
            self.assertEqual(w.latest(link, 60, scene_checked=True)['phase'], 'approach')
            self.assertIsNone(w.latest(link, 116, scene_checked=True))
            link.loop.epoch += 1
            self.assertIsNone(w.latest(link, 60, scene_checked=True))
            self.assertEqual(link.loop.last, {})
            self.assertEqual(link.packet(65, (0, 0, 0))[4], 0)
            self.assertIsNone(w.latest(link, 65, scene_checked=True))


if __name__ == '__main__':
    unittest.main()
