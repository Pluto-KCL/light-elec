"""V7.0 invariants: no hidden state, distinct score credits and bounded look-ahead."""
import copy
from dataclasses import replace
import gzip
import math
from pathlib import Path
import tempfile
import unittest

import planner
from bench62 import sample
from sim6 import batch
from sim6.decision70 import (Branch, Search, choose, evaluate, extend, horizon,
                            plan_tree, priority, Lane, Step)
from sim6.match70 import ExpectedPilot, ExpectedMatch
from sim6.rules import Settings
from sim6.series70 import spec, game, load, validate
from sim6.match62 import JointPilot


def token(k,x,y,score=5,side='white',p=.98,stamp=980):
    return dict(uid=k,xy=(x,y),team=side,points=score,probability=p,seen=stamp)


def scenario():
    return [token(20,0,1),token(21,0,73,3),token(2,0,-68,1,'red'),
            token(26,-12,390,2),token(22,-12,-392,3),token(23,240,242,5)]


def search(board=None,*,seconds=100.,enemy=(-965.,-680.,188.),gold=False,config=Search()):
    return choose('white',(955.,664.),scenario() if board is None else board,enemy,
                  math.pi,1000,{},seconds,settings=config,golden=gold)


class ScoreTests(unittest.TestCase):
    def test_read_only_and_order(self):
        board=scenario()
        saved=copy.deepcopy(board)
        answer=search(board)
        self.assertIsNotNone(answer)
        self.assertEqual(board,saved)
        self.assertEqual(answer,search(board[::-1]))
        self.assertNotIn(2,answer['forecast']['own'])
        self.assertEqual(answer['uid'],[answer['forecast']['anchor']])

    def test_probability_and_already_goal(self):
        q=token(16,0,0,10)
        for t in (token(17,1220,0),token(0,-1200,0,1,'red')):
            self.assertIsNone(search([t]))
        f=search([q])['forecast']
        p=search([dict(q,probability=.4)])['forecast']
        self.assertLess(p['expected'],f['expected'])
        self.assertLessEqual(f['p_hit'],f['p_finish'])
        self.assertAlmostEqual(f['p_hit']*10,f['expected'],places=3)
        self.assertEqual(f['depth'],1)

    def test_unusable_observations(self):
        q=token(16,0,0)
        for patch in (dict(xy=(math.nan,0)),dict(seen=1001),dict(seen=819),
                      dict(probability=float('nan')),dict(probability=-1.),
                      dict(points=0),dict(team='unknown')):
            self.assertIsNone(search([dict(q,**patch)]))
        self.assertIsNone(search([q],enemy=(0,1,-10)))
        self.assertIsNone(search([q],enemy=()))
        self.assertIsNone(search([q],seconds=.01))
        with self.assertRaises(ValueError):
            search([q,q])

    def test_golden_optimizes_any_goal(self):
        f=search(gold=True,config=Search(depth=4))['forecast']
        self.assertEqual((f['unit'],f['cap'],f['depth']),('chance',1,1))
        self.assertAlmostEqual(f['expected'],f['p_hit'],places=3)
        self.assertTrue(0<=f['expected']<=1)

    def test_danger_reduces_ev(self):
        q=token(16,0,0,10)
        free=search([q])['forecast']
        blocked=search([q],enemy=(655.,0.,188.))['forecast']
        self.assertLess(blocked['expected'],free['expected'])
        self.assertGreater(blocked['risk'],free['risk'])

    def test_first_approach_clear(self):
        a=search()
        obstacles=[(*q['xy'],34.) for q in scenario()]+[(-965.,-680.,188.)]
        grid=planner._Roadmap(obstacles,radius=185.)
        self.assertGreaterEqual(len(a['path']),2)
        for u,v in zip(a['path'],a['path'][1:]):
            self.assertTrue(grid.clear(u,v))


class DepthTests(unittest.TestCase):
    def test_live_choice_changes_with_preview(self):
        from bench70 import snapshot
        args=snapshot(412995323,1,'中盘')
        first=choose(*args,settings=Search(depth=1))['forecast']
        best=choose(*args)['forecast']
        self.assertTrue(best['changed'])
        self.assertEqual(first['anchor'],best['greedy_uid'])
        self.assertNotEqual(first['anchor'],best['anchor'])
        self.assertGreater(best['selected'],1)
        self.assertEqual([s['uid'] for s in best['sequence'] if not s['preview']],
                         [best['anchor']])
        self.assertAlmostEqual(best['sequence_score'],
                        sum(t['contribution'] for t in best['sequence']),places=3)
        self.assertGreater(best['sequence_score'],best['expected'])

    def test_explicit_priors_and_opportunity(self):
        from sim6.decision70 import exposure
        lane=Lane(1,(0,0),(800.,0.),0.,(530.,0.),((1,5,.8),(2,10,.25)),6.5,
                  (1,2),(),0.,0.,.40,5.,1.,True)
        args=((-500.,0.),0.,(500.,700.,188.),90.,{},0,{})
        a=evaluate(lane,*args)
        b=evaluate(lane,*args,execution=False)
        self.assertAlmostEqual(a.gain,6.5*.40)
        self.assertAlmostEqual(a.gain,.4*b.gain)
        self.assertAlmostEqual(a.p_any,.4*(1-.2*.75))
        scored=exposure(a,(2,10))
        self.assertAlmostEqual(scored.exposure,.59*5*(1-.4*.25))
        self.assertEqual(a.gain,scored.gain)
        self.assertLess(priority(scored),priority(a))
        self.assertEqual(exposure(a,(1,5)),a)
        self.assertLess(evaluate(lane,*args,future=True).gain,a.gain)

    def test_low_reach_truncates_only_adaptive(self):
        near=Lane(1,(0,0),(800.,0.),0.,(530.,0.),((1,5,.8),),4.,
                  (1,),(),0.,0.,.18,5.,1.,False)
        other=replace(near,uid=2,yields=((2,5,.8),),driven=(2,))
        rival=(500.,700.,188.)
        args=((-500.,0.),0.,rival,90.,{},0,{})
        roots=[evaluate(q,*args) for q in (near,other)]
        fixed=plan_tree(roots,2,rival,90.,{},0,Search(depth=2))
        auto=plan_tree(roots,2,rival,90.,{},0,Search())
        self.assertEqual(auto[2],1)
        self.assertEqual(fixed[2],2)
        self.assertLess(auto[1],fixed[1])

    def test_clock_boundary(self):
        self.assertEqual([horizon(t,5)[0] for t in (16.99,17,31.99,32,48.99,49)],
                         [1,2,2,3,3,4])
        self.assertEqual(horizon(90.,5,risk=.68)[0],1)
        self.assertEqual(horizon(90.,5,confidence=.60)[0],2)
        self.assertEqual(horizon(90.,5,confidence=.76)[0],4)
        self.assertEqual(horizon(90.,5,ambiguity=.76)[0],4)

    def test_dynamic_depth_and_limits(self):
        self.assertEqual([horizon(t,6)[0] for t in (10,23,40,92)],[1,2,3,4])
        for key in (dict(risk=.95),dict(opening=True),dict(confidence=.3),
                    dict(golden=True,forced=4)):
            self.assertEqual(horizon(110,6,**key)[0],1)
        self.assertEqual(horizon(110,6,forced=1)[0],1)
        self.assertEqual(horizon(110,6,ambiguity=.45)[0],3)
        self.assertEqual(horizon(110,2)[0],2)
        for cfg in (dict(depth=5),dict(roots=0),dict(beam=True),
                    dict(branches=11),dict(roots=10,nodes=9)):
            with self.assertRaises(ValueError):
                Search(**cfg)

    def test_depth_and_real_node_limit(self):
        f=search(config=Search(depth=4,nodes=10))['forecast']
        self.assertLessEqual(f['expanded'],10)
        self.assertLessEqual(f['depth'],2)
        deep=search(config=Search(depth=4))['forecast']
        self.assertGreaterEqual(deep['depth'],3)
        self.assertGreaterEqual(deep['selected'],2)
        self.assertLessEqual(deep['sequence_s'],100.)
        self.assertEqual(len(set(s['uid'] for s in deep['sequence'])),deep['selected'])
        self.assertTrue(all(s['preview']==bool(i) for i,s in enumerate(deep['sequence'])))

    def test_probability_budget(self):
        a=Lane(1,(0,0),(800.,0.),0.,(530.,0.),((1,10,.9),(2,5,.6)),12.,(1,2),(),
               0.,0.,.96,5.,1.,False)
        z=Branch((),0.,{},0.,0.)
        args=((-500.,0.),0.,(500.,700.,188.),90.,{},0)
        one=evaluate(a,*args,z.credit)
        node=extend(z,one)
        two=evaluate(replace(a,uid=2),*args,node.credit,future=True)
        both=extend(node,two)
        self.assertTrue(two.gain<one.gain)
        self.assertLessEqual(both.score,15.)
        self.assertAlmostEqual(both.score,one.gain+one.execute*two.gain)
        self.assertAlmostEqual(both.reach,one.execute*two.execute)
        self.assertAlmostEqual(node.credit[1],.9)
        self.assertLessEqual(both.score,10*both.credit[1]+5*both.credit[2])
        self.assertEqual(z.credit,{})
        self.assertEqual(evaluate(a,*args,{1:1.,2:1.},future=True),None)

    def test_greedy_and_adaptive(self):
        pos,tracks,o,yaw,now=sample(831158660,440,0)
        f=choose('red',pos,tracks,o[0],yaw,now,{},115.)['forecast']
        self.assertEqual((f['depth'],f['reason']),(1,'break'))
        subset=tracks[:8]+tracks[-2:]
        def plan(n):
            return choose('red',pos,subset,o[0],yaw,now,{},115.,settings=Search(depth=n))
        self.assertEqual(plan(1)['forecast']['depth'],1)
        self.assertGreater(plan(0)['forecast']['depth'],1)
        self.assertGreater(plan(4)['forecast']['expanded'],plan(1)['forecast']['expanded'])


class Routes(unittest.TestCase):
    def test_gap_in_front_of_back_row(self):
        from sim6.escape70 import pocket_lines
        from sim6.push62 import candidate_lines
        anchor=token(1,550,0,side='red')
        pieces=[anchor,token(18,1200,0,3)]
        barriers=[(*q['xy'],34.) for q in pieces]
        self.assertFalse(list(candidate_lines('red',anchor,pieces)))
        choices=list(pocket_lines('red',anchor,barriers))
        self.assertTrue(choices)
        for stage,finish,ang in choices:
            self.assertTrue(planner.legal(stage,196.))
            self.assertGreater(min(math.dist(stage,t['xy']) for t in pieces),219.)

    def test_escape_avoids_repeat_and_other(self):
        from sim6.escape70 import exit_goal
        origin=(-598.,104.)
        enemy=(332.,-261.,188.,0.,0.)
        pts=[(-214,253),(-342,-84),(-477,286),(-671,-90),(-543,-93),(-430,-95),(-846,260)]
        tracks=[token(j,*p,side='red') for j,p in enumerate(pts)]
        way,count=exit_goal('red',origin,tracks,enemy,[(-394.,104.)],56)
        self.assertTrue(1<=count<=3)
        self.assertTrue(planner.legal(way,205))
        self.assertGreater(math.dist(way,(-394.,104.)),105.)
        self.assertGreater(planner.distance_to_segment(enemy[:2],origin,way),408.)
        self.assertIsNone(exit_goal('red',origin,tracks,enemy,[],.9))
        self.assertIsNone(exit_goal('red',origin,tracks,None,[],22))

    def test_shared_planner_parameters(self):
        from sim6.match70 import PAIRS
        for v,pair in PAIRS.items():
            for i in (0,1):
                m=ExpectedMatch(Settings(),None,440,v,i)
                m.epoch=0
                m.controllers()
                self.assertEqual(m.pair[i],pair[0])
                self.assertEqual(m.pair[1-i],pair[1])
                self.assertEqual(m.cfg,Settings())
                if v=='duel7':
                    self.assertIsInstance(m.pilots[i],ExpectedPilot)
                    self.assertIs(type(m.pilots[1-i]),JointPilot)

    def test_suspect_detection_stops(self):
        from types import SimpleNamespace
        a=ExpectedPilot(Settings(),0,False,None)
        obs=SimpleNamespace(other=[(650.,0.,188.)],last=189)
        self.assertEqual(a.act(300,(-1000.,-800.,0.),obs,118.),(0,0,0))
        obs.other=[]
        self.assertEqual(a.act(200,(-1000.,-800.,0.),obs,118.),(0,0,0))


class Experiment(unittest.TestCase):
    def test_no_action_or_embedded_markup(self):
        from sim6.results70 import compact,safe_json
        row=dict(side=0,case='example',block=1,seed=2027,width=440,variant='v7',
                 actions=[],score=[0,1],winner=1,reason='regular',stats={'contacts':0})
        self.assertEqual(compact(row)[-1],[])
        self.assertNotIn('<',safe_json(dict(tag='</script><script>')))
        with self.assertRaises(ValueError):
            safe_json([float('nan')])

    def test_locked_pairing(self):
        from sim6.series70 import FULL
        m=spec(70701,2,[600,510,440],FULL)
        self.assertEqual(m['count'],2*3*len(FULL)*2)
        self.assertEqual(len({batch.case_name(k) for k in batch.keys(m)}),m['count'])
        for key in ({'variants':['v7','v7']},{'variants':['auto']},{'widths':[10]},{'widths':[]}):
            with self.assertRaises(ValueError):
                spec(0,2,**key)

    def test_paired_errors(self):
        from sim6.stats70 import quality
        def arm(k):
            f=dict(expected=2.,projected=12.,p_hit=.8,p_finish=.9)
            a=dict(forecast=f,gain=k,exit='到达推送终点')
            return dict(actions=[a])
        result=quality([arm(2),arm(4)]*12,lambda j,a:True)
        self.assertEqual(result['n'],24)
        self.assertEqual(result['mae'],1)
        self.assertEqual(result['mae_change'],[-8.]*3)
        self.assertEqual(result['brier'],.04)
        self.assertIsNone(quality([arm(2),arm(2)],lambda j,a:False))

    def test_observed_match_and_audit(self):
        from sim6 import output
        from sim6.results70 import study,replay_page
        m=spec(70040,1,[440],['duel7'],'python','nominal')
        records=[]
        for key in batch.keys(m):
            row,data=game(key,'nominal',None,True)
            output.audit(data)
            validate(row,key)
            records.append(row)
            self.assertEqual(row['duration'],120000)
            self.assertTrue(any('expected' in a.get('forecast',{}) for a in row['actions']))
            self.assertTrue(all(a['team']==row['side'] for a in row['actions']
                                if 'expected' in a.get('forecast',{})))
            data['study']=study(row)
            body=replay_page(data)
            self.assertIn('table70',body)
            self.assertIn('highlight70(f);',body)
        with tempfile.TemporaryDirectory() as path:
            p=Path(path)
            (p/'manifest.json').write_bytes(batch.encode(m))
            def save():
                with gzip.open(p/'games.jsonl.gz','wb') as f:
                    for row in records:
                        f.write(batch.encode(row)+b'\n')
            save()
            self.assertEqual(batch.encode(load(p)[1]),batch.encode(records))
            first=next(a['forecast'] for a in records[0]['actions'] if 'expected' in a.get('forecast',{}))
            first['p_hit']=2.
            save()
            with self.assertRaises(ValueError):
                load(p)
            (p/'manifest.json').write_bytes(batch.encode(dict(m,policy='incorrect')))
            with self.assertRaisesRegex(ValueError,'源码'):
                load(p)


if __name__=='__main__':
    unittest.main()
