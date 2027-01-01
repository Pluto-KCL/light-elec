"""V6.2 planner, safety, accounting and extraction checks."""
from dataclasses import replace
from math import dist, pi
from pathlib import Path
import tempfile
import unittest

import planner
from sim6 import batch
from sim6.agent import ZERO
from sim6.match62 import JointPilot, JointMatch
from sim6.protocol62 import DEFAULT, spec, load
from sim6.push62 import (Options, candidate_lines, choose, closest, corridor, meter_approach,
                          opponent_at, score_lane)
from sim6.rules import Settings
from sim6.stats62 import difference, forecast_quality, overlap, unit
from sim6.scenarios import params


def piece(uid, x, y, points=3, team='white'):
    return dict(uid=uid, team=team, xy=(x,y), points=points, probability=.98, seen=200)


class Scoring(unittest.TestCase):
    def setUp(self):
        self.pos=(-900.,-550.)
        self.other=(1180.,800.,188.,0.,0.)
        self.a=piece(16,0,-30,5)
        self.b=piece(17,0,38,5)
        self.c=piece(18,0,425,5)
        self.board=[self.a,self.b,self.c]

    def plan(self, tracks, **opts):
        return choose('white',self.pos,tracks,self.other,0.,250,{},100.,options=Options(**opts))

    def test_companion_reward_and_wrong_colour(self):
        def score(group, active=True):
            return score_lane('white',self.pos,(-294.,0.),(1071.5,0.),0.,group[0],group,
                              self.other,250,{},100.,Options(companions=active),False)
        single,ref=score([self.a])
        both,info=score([self.a,self.b])
        wrong,f=score([self.a,dict(self.b,team='red')])
        self.assertGreater(both,single)
        self.assertLess(wrong,single)
        self.assertEqual(f['wrong'],[17])
        self.assertEqual(info['own'],[16,17])
        self.assertEqual(info['driven'],[16,17])
        self.assertEqual(score([self.a,self.b],False)[0],single)
        self.assertGreater(info['projected'],ref['projected'])

    def test_no_points_twice_or_behind(self):
        tokens=[self.a,self.c,piece(19,-450,0),piece(20,1165,0)]
        result=corridor('white',(-294.,0.),0.,1365.5,tokens)
        self.assertEqual([r[0] for r in result],[16])

    def test_mirror_symmetry(self):
        red=[dict(q,xy=tuple(-v for v in q['xy']),team='red') for q in self.board]
        a=corridor('white',(-294.,0.),0.,1365.5,self.board)
        b=corridor('red',(294.,0.),pi,1365.5,red)
        self.assertEqual(len(a),len(b))
        for x,y in zip(a,b):
            self.assertEqual(x[:3],y[:3])
            self.assertAlmostEqual(x[3],y[3])

    def test_primary_only_for_following(self):
        p=self.plan(self.board)
        self.assertEqual(len(p['uid']),1)
        self.assertEqual(p['uid'][0],p['forecast']['anchor'])
        self.assertIn(p['uid'][0],p['forecast']['own'])
        self.assertEqual(self.plan(list(reversed(self.board))),p)
        self.assertTrue(planner.legal(p['finish'],196))
        self.assertTrue(planner.legal(p['path'][-1],196))
        for start,end in zip(p['path'],p['path'][1:]):
            self.assertGreater(planner.distance_to_segment(self.other[:2],start,end),373.)
            for q in self.board:
                self.assertGreater(planner.distance_to_segment(q['xy'],start,end),219.)

    def test_new_lines_and_fallback(self):
        standard=list(candidate_lines('white',self.a,self.board,False))
        extended=list(candidate_lines('white',self.a,self.board))
        self.assertTrue(set(standard)<set(extended))
        self.assertIsNone(self.plan([]))
        self.assertIsNone(self.plan([dict(self.a,team='red')]))
        self.assertIsNone(self.plan([dict(self.a,seen=65)]))
        self.assertIsNone(self.plan([dict(self.a,xy=(float('nan'),20))]))
        self.assertIsNone(self.plan([piece(17,1240,0)]))
        self.assertIsNone(choose('white',self.pos,self.board,None,0.,250,{},110))
        with self.assertRaises(ValueError):
            self.plan([self.a,self.a])

    def test_first_plan_continuity(self):
        a=JointPilot(Settings(),1,False,lambda *args: None)
        a.left=119.
        p=a._sweep(self.pos,self.board,[self.other],0.,250)
        self.assertEqual(p['planner'],'sweep')
        self.assertEqual(a.forecast['anchor'],p['uid'][0])
        self.assertGreater(a.forecast['choices'],1)

class Traffic(unittest.TestCase):
    def test_crossing_times(self):
        other=(500.,-300.,188.,0.,300.)
        gap,t=closest((200.,0.),(900.,0.),300.,other)
        self.assertAlmostEqual(gap,0.,places=6)
        self.assertAlmostEqual(t,1.)
        gap,_=closest((200.,0.),(900.,0.),300.,other,1.)
        self.assertGreater(gap,200)
        gap,_=closest((200.,0.),(260.,0.),300.,other)
        self.assertGreater(gap,300)
        self.assertEqual(opponent_at(other,8.),opponent_at(other,1.5))
        self.assertEqual(opponent_at((10,20,188),1.),(10,20))

    def test_no_bonus_for_a_crossing(self):
        o=(380.,-150.,188.,0.,280.)
        a=piece(16,420.,0.,10)
        def rate(anticipate):
            return score_lane('white',(0.,0.),(120.,0.),(1071.5,0.),0.,a,[a],o,250,{},
                              45,Options(anticipate=anticipate),False)
        self.assertLess(rate(True)[0],rate(False)[0])
        self.assertGreater(rate(True)[1]['risk'],0)
        self.assertEqual(rate(False)[1]['risk'],0)

    def test_only_reduce_commands(self):
        pose=(0.,0.,0.)
        closer=(405.,0.,188.,-160.,0.)
        slow=meter_approach(pose,(188,0,50),closer)
        self.assertLess(slow[0],188)
        self.assertEqual(slow[2],50)
        self.assertEqual(meter_approach(pose,(-120,0,0),closer),(-120,0,0))
        self.assertEqual(meter_approach(pose,ZERO,closer),ZERO)
        self.assertEqual(meter_approach(pose,(160,110,30),(802,0,188)),(160,110,30))
        for yaw in (0,pi/3,pi/2,pi):
            for u in range(-240,241,40):
                for v in range(-200,201,40):
                    x,y,w=meter_approach((0,0,yaw),(u,v,-230),closer)
                    self.assertLessEqual(x*x+y*y,u*u+v*v)
                    self.assertEqual(w,-230)
                    self.assertGreaterEqual(x*u+y*v,0)

    def pilot(self):
        events=[]
        p=JointPilot(Settings(),1,False,lambda *args: events.append(args))
        p.phase='travel'
        p.route=[(40.,0.)]
        p.depart=[0]
        p.goal=(1071.5,0.)
        p.travel=p.heading=0.
        p.kind='sweep'
        p.ids=[16]
        p.orig=[(410,0)]
        p.forecast={'anchor':16}
        return p, events

    def test_fresh_required_and_original_yield(self):
        from types import SimpleNamespace
        p,events=self.pilot()
        ob=SimpleNamespace(tracks={16:piece(16,410,0,10)},other=[],last=220)
        self.assertEqual(p.act(240,(0,0,0),ob,95),ZERO)
        ob.other=[(340.,0.,188.,-120.,0.)]
        self.assertEqual(p.act(400,(0,0,0),ob,95),ZERO)
        self.assertFalse(events)
        self.assertEqual(p.act(240,(0,0,0),ob,95),ZERO)
        self.assertEqual(events[-1][0],'wait')
        self.assertEqual(p.blocked,240)
        self.assertEqual(p.stats['diverted'],0)

    def test_preemptive_replan(self):
        from types import SimpleNamespace
        p,events=self.pilot()
        o=SimpleNamespace(tracks={16:piece(16,410,0,10)},
                          other=[(480.,-130.,188.,-300.,50.)],last=220)
        # A fast diagonal crossing that reaches the corridor inside the time window.
        self.assertEqual(p.act(240,(0,0,0),o,95),ZERO)
        self.assertEqual(p.phase,'scan')
        self.assertGreater(p.failed[16],240)
        self.assertEqual(p.stats['diverted'],1)
        self.assertEqual(events[-1][0],'replan')
        self.assertFalse(p.ids)
        self.assertIsNone(p.forecast)


class Audit(unittest.TestCase):
    def test_arms_and_seeds(self):
        signup=spec(62029,200,[440],('auto','flat','joint','duel','single','static','straight','coast'))
        self.assertEqual(signup['count'],3000)
        self.assertEqual(len({batch.case_name(k) for k in batch.keys(signup)}),3000)
        with self.assertRaises(ValueError):
            spec(1,3,variants=['joint','joint'])
        with self.assertRaises(ValueError):
            spec(1,3,widths=[200])
        with self.assertRaises(ValueError):
            spec(1,3,variants=['nothing'])
        with self.assertRaises(ValueError):
            Options(limit=0)

    def test_common_physics_no_strategy_leak(self):
        base=params(1839,'random')
        for side in (0,1):
            match=JointMatch(base,None,440,'duel',side)
            match.epoch=0
            match.controllers()
            self.assertEqual(match.cfg,base)
            self.assertIsInstance(match.pilots[side],JointPilot)
            self.assertNotIsInstance(match.pilots[1-side],JointPilot)
            self.assertFalse(match.pilots[1-side].lane_prior)
            self.assertEqual(match.pair[side],'joint')
            self.assertEqual(match.pair[1-side],'flat')

    def test_movement_and_scoring_are_distinct(self):
        f=dict(driven=[1,2,18],own=[1,2],wrong=[18],projected=7.)
        a=dict(forecast=f,near=4,moved=[1,2,18,22],helped=[1],wrong=[22],gain=5)
        q=forecast_quality([a,dict(near=4)])
        self.assertEqual(q['all']['n'],1)
        self.assertEqual(q['all']['moved']['precision'],1)
        self.assertEqual(q['all']['owned']['precision'],.5)
        self.assertEqual(q['dense']['wrong']['common'],0)
        self.assertEqual(q['dense']['mae'],2)
        self.assertNotIn('loose',q)
        self.assertIsNone(overlap([], 'a','b')['precision'])

    def test_pair_grouped_by_seed(self):
        a=[dict(seed=i,team=j,sc=3*j+i) for i in range(12) for j in range(2)]
        b=[dict(r,sc=r['sc']-1) for r in a]
        self.assertEqual(difference(a,b,'sc'),[1.,1.,1.])
        self.assertEqual(len(unit(a,'sc')),12)
        with self.assertRaises(ValueError):
            difference(a,b[::-1],'sc')
        with self.assertRaises(ValueError):
            unit(a[::-1],'sc')

    def test_real_game_replay_and_batch_roundtrip(self):
        from sim6.results62 import replay_page, study
        from sim6 import output
        import gzip
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            meta=spec(62040,1,[440],['duel'],'python','nominal')
            result=[]
            for key in batch.keys(meta):
                row,data=batch.game(key,'nominal',None,keep=True)
                output.audit(data)
                self.assertEqual(row['duration'],120000)
                self.assertEqual(row['pair'][row['side']],'joint')
                self.assertTrue(any(a.get('forecast') for a in row['actions']))
                self.assertTrue(all('forecast' not in a for a in row['actions'] if a['team']!=row['side']))
                data['study']=study(row)
                page=replay_page(data)
                self.assertIn('paint62(f)',page)
                self.assertIn('table62',page)
                result.append(row)
            (root/'manifest.json').write_bytes(batch.encode(meta))
            def dump():
                with gzip.open(root/'games.jsonl.gz','wb') as z:
                    for r in result:z.write(batch.encode(r)+b'\n')
            dump()
            self.assertEqual(batch.encode(load(root)[1]),batch.encode(result))
            result[0]['pair'].reverse()
            dump()
            with self.assertRaises(ValueError):
                load(root)


class Retention(unittest.TestCase):
    def test_final_ids_count_once(self):
        from sim6.retention62 import classify
        def pushed(target,kept,shared=(),mode='sweep'):
            return dict(held=kept,targets=[target],shared=shared,helped=kept,near=4,
                        mode=mode,wrong=[],gain=1)
        t=dict(team=0,held=23,sc=25,actions=[pushed(0,[0,1]),pushed(1,[1,2],[2]),
                                           pushed(4,[3],mode='spread')])
        result=classify(t)
        self.assertEqual([result[k] for k in ('target','extra','both','other')],[10,8,5,2])
        self.assertEqual((result['clean'],result['duplicates']),(3,5))
        self.assertEqual((result['n'],result['dense_sc'],result['dense_extra']),(1,10,5))
        with self.assertRaises(ValueError):
            classify(dict(t,held=24))
        with self.assertRaises(ValueError):
            classify(dict(t,team=1))

    def test_zero_opportunity_and_sparse_denom(self):
        from sim6.retention62 import classify, ratio_change
        self.assertEqual(classify(dict(team=1,actions=[],sc=5,held=0))['other'],5)
        self.assertEqual(ratio_change([(0,0)],[(1,1)]),[None]*3)
        self.assertEqual(ratio_change([(1,2),(0,0)],[(0,1),(0,1)]),[.5,None,None])
        with self.assertRaises(ValueError):
            ratio_change([(1,1)],[])

    def test_paired_ratio_uses_whole_seed(self):
        from sim6.retention62 import ratio_change
        x=[(i%4,i+1) for i in range(13)]+[(0,0)]
        self.assertEqual(ratio_change(x,x),[0,0,0])
        self.assertEqual(ratio_change([(1,2)]*12,[(1,4)]*12),[.25]*3)


if __name__=='__main__':
    unittest.main()
