"""V5 regression tests. No model fitting, serial writes or live actuation."""
import json
from dataclasses import replace
from math import hypot, pi, dist
from pathlib import Path
import random
import tempfile
import unittest

from match_config import DEFAULT_OPTIONS, PlanningOptions
from navigation import ClearanceMap, navigate
from opponents import OpponentTracker
from planner import choose, distance_to_segment, in_goal
from predictive import PushPlanner
from push_model import Slip, ZERO, local_step, rollout
from replay import replay
from safe_intervals import MovingField, complement, first_departure
from travel_time import DEFAULT_TIMING
from world_model import FEATURES, SCHEMA, ResidualModel, examples
from planning_worker import TraceWriter

HERE = Path(__file__).resolve().parent


def fixture(name):
    return (HERE/'fixtures'/f'{name}_red.jsonl').read_text(encoding='utf-8').splitlines()


def chip(x=-200,y=0,points=5,uid=0,team='red'):
    return dict(team=team,points=points,probability=1.,xy=(x,y),uid=uid,refined=True,last_seen_ms=0)


def plan(start=(1050,0),chips=None,obs=(),seconds=60,**kw):
    return choose('red',start,chips if chips is not None else [chip()],seconds,obs,
                  yaw=kw.pop('yaw',pi),**kw)


def nav(start,goal,static=(),moving=(),*,cfg=DEFAULT_OPTIONS,**kw):
    return navigate(ClearanceMap(static,cfg),MovingField(moving,20,cfg.horizon,cfg.moving_pad),
                    start,goal,DEFAULT_TIMING.metric(0.),deadline=kw.pop('deadline',20.),**kw)


def collides(field,a,b,start,dt,radius):
    """Independent closest-approach oracle, no use of forbidden departure solver."""
    for lo,hi,x,y,vx,vy,r in field.segments:
        left,right = max(start,lo), min(start+dt,hi)
        if left > right:
            continue
        u = (b[0]-a[0])/dt if dt else 0.
        v = (b[1]-a[1])/dt if dt else 0.
        dx = a[0]+(left-start)*u-x-vx*left
        dy = a[1]+(left-start)*v-y-vy*left
        fx,fy = u-vx,v-vy
        t = min(right-left,max(0.,-(dx*fx+dy*fy)/max(1e-18,fx**2+fy**2)))
        if hypot(dx+fx*t,dy+fy*t) <= r+radius:
            return True
    return False


class ClearanceTests(unittest.TestCase):
    def test_larger_envelope_without_target_exemption(self):
        for radius in (205,215,225,255):
            cfg = PlanningOptions(radius=radius)
            result = plan(options=cfg)
            self.assertGreater(result['stage_mm'],radius+34)
            self.assertLessEqual(result['stage_mm'],325)
            self.assertGreater(result['gap_mm'],0)
            if radius >= 215:
                self.assertIsNone(plan(options=replace(cfg,adaptive=False)))
        self.assertEqual(plan()['stage_mm'],289.)
        self.assertEqual(plan()['contact'],(-31.5,0.))

    def test_wall_fallback_by_target(self):
        for x,d in [(995,268.75),(1025,248.5)]:
            result = plan((1090,560),[chip(x)])
            self.assertEqual(result['stage_mm'],d)
            self.assertGreater(result['gap_mm'],0.)
            self.assertEqual(result['path'][-1],result['stage'])
        self.assertIsNone(plan((1090,560),[chip(1040)]))
        result = plan((1090,560),[chip(1025,points=10),chip(-150,-380,1,1)],
                      options=PlanningOptions(depth=1))
        self.assertEqual(result['indices'],(0,))

    def test_risk_cost_and_real_deadline(self):
        args = (-750,0),(750,0),[(0,240,34)]
        raw = nav(*args,cfg=PlanningOptions(risk_weight=0))
        cautious = nav(*args)
        self.assertEqual(raw['gap_mm'],1.)
        self.assertGreaterEqual(cautious['gap_mm'],50.)
        self.assertGreater(cautious['travel_s'],raw['travel_s'])
        tight = nav(*args,deadline=5.)
        self.assertEqual(tight['travel_s'],5.)
        self.assertGreater(tight['risk_s'],0.)
        self.assertIsNone(nav(*args,deadline=4.99))

    def test_tangent_and_shortcut(self):
        grid = ClearanceMap([(370,239,34)],DEFAULT_OPTIONS)
        self.assertIsNone(grid.edge((-1150,0),(980,0)))
        self.assertIsNone(grid.edge((1295,0),(800,0)))
        self.assertIsNone(grid.edge((370,0),(375,0)))
        self.assertIsNotNone(grid.edge((370,-.01),(375,-.01)))
        self.assertIsNone(nav((-800,0),(800,0),[(0,y,34) for y in range(-900,901,160)]))

    def test_failed_deadline_does_not_cache_unreachable(self):
        grid = ClearanceMap([(0,0,34)],DEFAULT_OPTIONS)
        field = MovingField([],20.)
        args = grid,field,(-800,0),(800,0),DEFAULT_TIMING.metric(0.)
        self.assertIsNone(navigate(*args,deadline=2.))
        self.assertIsNotNone(navigate(*args,deadline=16.))

    def test_invalid_settings(self):
        for params in (dict(radius=204),dict(risk_weight=-.1),dict(clearance=float('nan')),
                       dict(depth=4),dict(width=0),dict(horizon=.1)):
            with self.assertRaises(ValueError):
                PlanningOptions(**params)
        with self.assertRaises(ValueError):
            rollout(ZERO,[(220,0)],ZERO,ZERO,envelope=200.)
        self.assertIsNone(rollout((0,760,0),[(220,760)],ZERO,ZERO,envelope=250.))


class BeamTests(unittest.TestCase):
    def test_three_push_sequence_keeps_discs(self):
        data = json.loads(fixture('beam')[0])['scene']
        prior = json.dumps(data)
        multi = plan(chips=data['tracks'],seconds=48)
        greedy = plan(chips=data['tracks'],seconds=48,options=PlanningOptions(depth=1))
        self.assertEqual(multi['indices'],(1,))
        self.assertEqual(greedy['indices'],(0,))
        self.assertEqual([s['uid'] for s in multi['sequence']],[[1],[0],[2]])
        self.assertLessEqual(multi['expanded'],55)
        self.assertEqual(multi['sequence_merit'],20)
        self.assertAlmostEqual(multi['sequence_eta_s'],sum(s['eta'] for s in multi['sequence']))
        self.assertLessEqual(multi['sequence_eta_s'],48)
        self.assertEqual([s['estimated_only'] for s in multi['sequence']],[False,True,True])
        placed = [p for s in multi['sequence'] for p in s['placed']]
        self.assertTrue(all(in_goal('red',p,25) for p in placed))
        self.assertGreater(min(dist(a,b) for i,a in enumerate(placed) for b in placed[i+1:]),67)
        self.assertEqual(prior,json.dumps(data))

    def test_uid_pair_no_redouble_and_golden(self):
        chips = [chip(0,-34,3,11),chip(0,34,5,17),chip(-1280,200,10,22)]
        p = plan(chips=chips,allow_pair=True)
        self.assertEqual(p['sequence'][0]['uid'],[11,17])
        self.assertEqual(len(p['sequence']),1)
        self.assertIsNone(plan(chips=chips,allow_pair=True,golden=True))
        items = [chip(),chip(100,450,1,123)]
        golden = plan(chips=items,allow_pair=True,golden=True)
        self.assertEqual(len(golden['sequence']),1)
        self.assertEqual(len(golden['indices']),1)
        self.assertEqual(golden['merit'],1.)
        self.assertIsNone(plan(chips=items,seconds=1.))

    def test_replan_new_observation(self):
        raw = json.loads(fixture('beam')[0])['scene']
        session = PushPlanner('red')
        first = session.decide(raw)
        self.assertEqual(first['suggestion']['uid'],[1])
        raw['t_ms'] = raw['now_ms'] = 40
        raw['tracks'] = [dict(q,last_seen_ms=40) for q in raw['tracks'] if q['uid']!=1]
        next_step = session.decide(raw)
        self.assertNotIn(1,next_step['suggestion']['uid'])
        self.assertEqual(next_step['command'],ZERO)

    def test_v42_compatibility(self):
        q = plan(options=None)
        self.assertNotIn('sequence',q)
        self.assertEqual(q['stage'],(48.5,0.))
        self.assertIn('travel_s',q)
        self.assertNotIn('travel_s',plan(timing=None))
        self.assertNotIn('sequence',plan(baseline=True))


class OpponentTests(unittest.TestCase):
    def row(self,t,discs,**extra):
        return dict(dict(t_ms=t,now_ms=t,opponents=discs,scene_checked=True),**extra)

    def test_association_irregular_times_and_lag(self):
        tr = OpponentTracker()
        for t in (0,36,81,123):
            discs = [(500-.4*t,0,180),(-500,.5*t,150)]
            out = tr.update(self.row(t,discs[::-1] if t==36 else discs,now_ms=t+20))
        self.assertAlmostEqual(out[0][3],-400)
        self.assertAlmostEqual(out[1][4],500)
        self.assertAlmostEqual(out[0][0],500-.4*143)
        self.assertEqual([q['uid'] for q in tr.report],[0,1])
        self.assertTrue(all(q['confirmed'] for q in tr.report))

    def test_coast_clock_and_basis(self):
        tr = OpponentTracker()
        tr.update(self.row(0,[(300,0,150,200,0)]))
        last = tr.update(self.row(55,[]))[0]
        self.assertGreater(last[2],150)
        self.assertAlmostEqual(last[0],311.)
        self.assertTrue(tr.report[0]['coasting'])
        for t in (120,180,240,270):
            tr.update(self.row(t,[]))
        self.assertFalse(tr.items)
        tr.update(self.row(300,[(300,0,150,200,0)]))
        self.assertFalse(tr.update(self.row(340,[],epoch=1)))
        with self.assertRaises(ValueError):
            tr.update(self.row(360,[],scene_checked=False))
        self.assertFalse(tr.report)
        with self.assertRaises(ValueError):
            tr.update(self.row(390,[(0,0,100,3000,0)]))

    def test_no_velocity_from_noise_or_identity_tie(self):
        tr = OpponentTracker()
        for t,y in ((0,0),(40,1),(80,-1),(120,2)):
            out = tr.update(self.row(t,[(200,y,100)]))
        self.assertEqual(out[0][-2:],(0.,0.))
        tr.reset()
        tr.update(self.row(140,[(100,0,30,200,0),(140,0,30,-200,0)]))
        tr.update(self.row(180,[(120,0,30)]))
        self.assertFalse(tr.report[0]['confirmed'])

    def test_vision_coverage_is_not_authorization(self):
        from vehicle_link import VehicleLink
        link = VehicleLink('red',tx_ms=5)
        self.assertIsNone(link.visual_opponent_discs(260))
        link.status = dict(opponent_supported=True,opponent_boxes=1)
        self.assertIsNone(link.visual_opponent_discs(260))
        link.opponents_world = [(300,400)]
        self.assertEqual(link.visual_opponent_discs(260),[(300,400,260)])
        self.assertIsNone(link.planning_snapshot(0,30,scene_checked=True,
                                                 opponents=link.visual_opponent_discs(260)))
        with self.assertRaises(ValueError):
            link.visual_opponent_discs(0)


class IntervalTests(unittest.TestCase):
    def test_closed_tangency_and_interval_split(self):
        field = MovingField([(-500,239,34,500,0)],5,2.,0.)
        spans = field.windows((0,0),205)
        self.assertEqual(len(spans),2)
        self.assertLess(spans[0][1],1.)
        self.assertGreater(spans[1][0],1.)
        self.assertEqual(complement([(0,1),(1,4)],3),[])
        self.assertIsNone(first_departure(0,1,[(0.,1.)]))
        self.assertGreater(first_departure(0,2,[(0.,1.)]),1.)

    def test_forbidden_vs_continuous_relative_motion(self):
        rng = random.Random(5101)
        checked = hits = 0
        for i in range(2000):
            m = (rng.uniform(-1000,1000),rng.uniform(-700,700),rng.uniform(25,230),
                 rng.uniform(-1600,1600),rng.uniform(-1600,1600))
            f = MovingField([m],9,1.5)
            a = (rng.uniform(-1100,1100),rng.uniform(-750,750))
            b = (rng.uniform(-1100,1100),rng.uniform(-750,750)) if i%5 else a
            dt = rng.uniform(.03,4)
            bands = f.forbidden(a,b,dt,205)
            for t in [0.,1.5]+[rng.uniform(0,5) for _ in range(23)]:
                expected = collides(f,a,b,t,dt,205)
                self.assertEqual(expected,any(l<=t<=h for l,h in bands))
                hits += expected
                checked += 1
        self.assertEqual((checked,hits),(50000,5496))

    def test_crossing_between_nodes_and_wall_stop(self):
        f = MovingField([(0,500,30,0,-1000)],5,1.5,0.)
        self.assertFalse(f.occupied((-500,0),205))
        self.assertFalse(f.occupied((500,0),205))
        self.assertTrue(any(l<=0<=h for l,h in f.forbidden((-500,0),(500,0),1.,205)))
        wall = MovingField([(1200,0,100,500,0)],6,1.5,0.)
        self.assertEqual(wall.segments[-1][2],1400.)
        self.assertFalse(wall.windows((1250,0),205))

    def test_wait_vs_blocked_swept_envelope(self):
        moving = [(700,600,120,0,-1000)]
        r = plan(obs=moving)
        self.assertEqual(r['planner'],'sipp')
        self.assertAlmostEqual(r['wait_s'],.63396958,places=6)
        self.assertAlmostEqual(r['eta'],r['travel_s']+r['turn_s']+r['push_s']+
                               r['setup_s']+r['wait_s'])
        self.assertIsNone(plan(obs=moving,options=PlanningOptions(sipp=False)))
        self.assertIsNone(plan(obs=moving,seconds=11.))
        self.assertIsNone(plan(obs=[(1050,0,120,0,500)]))

    def test_future_push_and_initial_spin_must_be_clear(self):
        # Reaching a stage cannot justify pushing into a future occupied goal.
        self.assertIsNone(plan(obs=[(-1290,600,120,0,-400)]))
        f = MovingField([(0,600,100,0,-600)],12)
        self.assertFalse(f.arrival_windows((600,0),205,pending=[((0,0),34,2.)]))
        self.assertIsNone(nav((0,0),(700,0),moving=[(0,600,100,0,-600)],initial_turn=1.))
        self.assertIsNone(nav((0,0),(700,0),moving=[(0,600,100,0,-600)],deadline=.5))

    def test_replay_wait_and_replan(self):
        out = list(replay(fixture('crossing'),'red',predict=True))
        self.assertEqual(len(out),30)
        self.assertEqual(out[2]['opponent_tracks'][0]['velocity'],(0.,-1000.))
        self.assertEqual(out[2]['phase'],'wait')
        self.assertEqual(out[-1]['phase'],'travel')
        self.assertTrue(all(r['command']==ZERO for r in out))
        old = list(replay(fixture('crossing'),'red',options=None))
        self.assertNotIn('opponent_tracks',old[2])

    def test_schedule_is_collision_free_after_simplifying(self):
        rng = random.Random(502)
        feasible = 0
        for i in range(55):
            moving = [(rng.randint(-200,200),rng.randint(420,720),rng.randint(60,190),
                       rng.randint(-350,350),rng.randint(-1200,-150))]
            f = MovingField(moving,20.)
            start,goal = (-630.5,rng.randint(-230,230)),(600.2,rng.randint(-230,230))
            r = nav(start,goal,moving=moving,initial_turn=.22)
            if not r:
                continue
            feasible += 1
            self.assertEqual((r['path'][0],r['path'][-1]),(start,goal))
            self.assertEqual(len(r['path']),len(r['schedule']))
            self.assertAlmostEqual(r['arrival_s'],.22+r['wait_s']+r['travel_s'])
            for j,(pt,(arr,dep)) in enumerate(zip(r['path'],r['schedule'])):
                self.assertGreaterEqual(dep,arr)
                self.assertFalse(collides(f,pt,pt,arr,dep-arr,205))
                if j:
                    previous = r['schedule'][j-1][1]
                    dt = arr-previous
                    self.assertGreaterEqual(dt,0.)
                    self.assertFalse(collides(f,r['path'][j-1],pt,previous,dt,205))
        self.assertGreater(feasible,30)


    def test_mixed_full_decisions(self):
        # Independent continuous collision checks on 32-disc layouts, both
        # teams, three envelopes, motion, residual slip and changing deadlines.
        from strategy import _partition, _tail
        rng = random.Random(4321)
        values = [10,5,5,3,3,3,3,2,2,2,2,1,1,1,1,1]
        feasible = moving = 0
        for i in range(120):
            team = 'red' if i%2 else 'white'
            other = 'white' if i%2 else 'red'
            sign = 1 if i%2 else -1
            points = [(rng.randint(-235,115),rng.randint(-160,160))]
            while len(points)<32:
                pt = (rng.randint(-1170,1130),rng.choice((-1,1))*rng.randint(492,909))
                if all(dist(pt,u)>=67 for u in points):
                    points.append(pt)
            ex = (sign*rng.randint(455,660),rng.randint(-135,135),rng.randint(160,220))
            if i%3==1:
                ex = (*ex,rng.randint(-120,120),rng.choice([-1,1])*rng.randint(30,1100))
            obs = [ex] if i%3 else []
            start = (sign*rng.uniform(1071,1210),rng.uniform(-140,140))
            yaw = rng.uniform(-pi,pi)
            chips = [chip(x,y,values[j//2],j,other if j%2 else team)
                     for j,(x,y) in enumerate(points)]
            cfg = PlanningOptions(radius=rng.choice((205,215,225)),clearance=rng.choice((35,50)))
            slip = Slip(.92,.78)
            seconds = rng.randint(14,90)
            q = choose(team,start,chips,seconds,obs,False,True,yaw,options=cfg,slip=slip)
            if not q:
                continue
            feasible += 1
            self.assertLessEqual(q['expanded'],55)
            self.assertLessEqual(q['sequence_eta_s'],seconds+1e-8)
            used = set()
            for step in q['sequence']:
                self.assertTrue(all(in_goal(team,g,25) for g in step['placed']))
                self.assertFalse(used.intersection(step['indices']))
                used.update(step['indices'])
            fixed,field = _partition(obs,cfg)
            moving += bool(field.segments)
            path,times = q['path'],q['schedule']
            self.assertEqual((path[0],path[-1]),(start,q['stage']))
            for j,(pt,(arr,dep)) in enumerate(zip(path,times)):
                self.assertFalse(collides(field,pt,pt,arr,dep-arr,cfg.radius))
                self.assertLess(abs(pt[0])+cfg.radius,1500)
                self.assertLess(abs(pt[1])+cfg.radius,1000)
                if j:
                    a,t = path[j-1],times[j-1][1]
                    self.assertFalse(collides(field,a,pt,t,arr-t,cfg.radius))
                    for x,y,r in fixed+[(*u,34) for u in points]:
                        self.assertGreater(distance_to_segment((x,y),a,pt),r+cfg.radius)
            tail,pending = _tail(q,chips,DEFAULT_TIMING,slip,cfg,q['turn_at'])
            for offset,dt,a,b,r in tail:
                self.assertFalse(collides(field,a,b,q['arrival_s']+offset,dt,r))
            for pt,r,lag in pending:
                self.assertFalse(collides(field,pt,pt,0,q['arrival_s']+lag,r))
        self.assertGreater(feasible,60)
        self.assertGreater(moving,25)


class ResidualTests(unittest.TestCase):
    def trace(self):
        records = []
        for t in range(0,501,50):
            scene = dict(t_ms=t,team='white',scene_checked=True,twist=ZERO,pose=ZERO,
                         tracks=[dict(chip(210,0,3,0,'white'),last_seen_ms=t)])
            act = dict(source='controller_confirmed',t_ms=t,since_ms=0,command=list(ZERO),
                       uid=[0],run_id='test',slip=[1.,1.])
            truth = dict(source='independent',t_ms=t,observed_xy=[[211,2]],lost=False,uid=[0])
            records.append(dict(schema='push-trace-v1',scene=scene,applied=act,outcome=truth,
                                decision=dict(command=[160,0,0],samples=[{'bad':True}])))
        return records

    def test_no_labels_from_forecasts(self):
        lines = [json.loads(row) for row in fixture('crossing')]
        self.assertFalse(list(examples(lines)))
        valid = list(examples(self.trace()))
        self.assertEqual(len(valid),1)
        self.assertEqual(valid[0]['label_mm'],(1.,2.))
        for section,key,value in [('scene','epoch',4),('scene','scene_checked',False),
                                  ('scene','simulation',{}),('applied','source','proposal'),
                                  ('applied','command',[100,0,0]),('applied','since_ms',20),
                                  ('applied','run_id','other'),('applied','uid',[1])]:
            rows = self.trace()
            rows[3][section][key] = value
            self.assertFalse(list(examples(rows)))
        for key,value in [('source','forecast'),('lost',True),('uid',[1]),('simulated',True)]:
            rows = self.trace()
            rows[-1]['outcome'][key] = value
            self.assertFalse(list(examples(rows)))

    def test_trace_requires_confirmed_actions(self):
        record = self.trace()[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'trace.jsonl'
            with TraceWriter(path) as writer:
                with self.assertRaises(ValueError):
                    writer.write(record['scene'],applied={'source':'planner'})
                writer.write(record['scene'],applied=record['applied'])
            self.assertEqual(json.loads(path.read_text(encoding='utf-8'))['applied'],record['applied'])

    def test_loader_and_abstention_without_fitting(self):
        n = len(FEATURES)
        # Handwritten constants only test schema, inference and rejection.
        sample = dict(schema=SCHEMA,features=list(FEATURES),min=[1]+[-2]*(n-1),max=[1]+[2]*(n-1),
                      weights=[[-2.]+[0.]*(n-1),[0.]*n],validation_rmse_mm=[2.,1.],separate_runs=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'test.json'
            def load(obj):
                path.write_text(json.dumps(obj),encoding='utf-8')
                return ResidualModel.load(path)
            for bad in ({'schema':'no'},{'features':[]},{'weights':[[]]},
                        {'validation_rmse_mm':[1.,2.]},{'separate_runs':False}):
                with self.assertRaises(ValueError):
                    load(dict(sample,**bad))
            model = load(sample)
            self.assertEqual(model.predict(ZERO,[(200,0)],ZERO,ZERO,Slip()),(-2.,0.))
            self.assertIsNone(model.predict(ZERO,[(1000,0)],ZERO,ZERO,Slip()))
            args = (ZERO,[(220,0)],ZERO,(1280,0),0.)
            nominal = local_step(*args)
            corrected = local_step(*args,residual_model=model)
            self.assertEqual(corrected['samples'],nominal['samples'])
            self.assertAlmostEqual(corrected['model_penalty_mm'],2.)
            self.assertNotIn('model_penalty_mm',nominal)
            self.assertIsNone(local_step(*args,obstacles=[(0,0,150,0,0)],residual_model=model))
            large = load(dict(sample,weights=[[50]+[0.]*(n-1),[0.]*n]))
            self.assertIsNone(large.predict(ZERO,[(200,0)],ZERO,ZERO,Slip()))
        with self.assertRaises(ValueError):
            list(replay(fixture('beam'),'red',residual_model=model))


if __name__=='__main__':
    unittest.main()
