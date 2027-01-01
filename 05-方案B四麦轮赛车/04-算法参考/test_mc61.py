"""V6.1 density, pairing, event accounting and whole-game checks."""
import csv
import gzip
import json
from math import dist
from pathlib import Path
import tempfile
import unittest

from sim6.batch import case_name, manifest, game, load, run, check, encode
from sim6.engine import simulate
from sim6.measure import connected, Attempt, MeasuredMatch
from sim6.scenarios import (board,blocks,matrix,params,geometry,neighbours,component,WIDTHS)
from sim6.rules import layout, Settings
from sim6.settle61 import verify_quiet
from sim6.statistics61 import contrast, group, push_stats, quantile, publish


class Layout(unittest.TestCase):
    def test_initial_layout(self):
        for s in (0,42,2027):
            for turn in (0,1):
                self.assertEqual(board(s,600,turn),tuple(layout(s,turn)))

    def test_clearance(self):
        for seed in blocks(61027,100):
            for width in WIDTHS:
                ps=board(seed,width)
                self.assertEqual(len(ps),32)
                for i,p in enumerate(ps):
                    self.assertLessEqual(max(map(abs,p))+33.5,width/2)
                    self.assertTrue(all(dist(p,q)>67.49 for q in ps[:i]))

    def test_counterbalanced(self):
        roles=list(matrix(10,4))
        self.assertEqual(len(roles),84)
        self.assertEqual(len({case_name(k) for k in roles}),84)
        for w in WIDTHS:
            for seed in blocks(10,4):
                cohort=[k for k in roles if k[2]==w and k[1]==seed]
                self.assertEqual(len(cohort),7)
                self.assertEqual(len({params(k[1],'random') for k in cohort}),1)
                self.assertEqual({k[4] for k in cohort if k[3]=='flat'},{0,1})

    def test_holdout(self):
        self.assertTrue(set(blocks(61027,100)).isdisjoint(blocks(61028,100)))
        self.assertEqual(manifest(61028,100,widths=(440,),variants=('auto','flat','staged'))['count'],500)

    def test_validation(self):
        for opts in [dict(variants=['v5']),dict(widths=[]),dict(widths=[440,440]),dict(profile='?')]:
            with self.assertRaises(ValueError):
                manifest(1,1,**opts)
        with self.assertRaises(ValueError):
            blocks(1,0)
        with self.assertRaises(ValueError):
            board(1,200)

    def test_neighbour_graph(self):
        pts=[(0,0),(100,0),(199,0),(300,0)]
        self.assertEqual(neighbours(pts,[0]),{1})
        self.assertEqual(component(pts,[0]),{0,1,2})
        self.assertEqual(component(pts,[0,3]),set(range(4)))
        self.assertEqual(connected([0],[{1},{0,2},{1},set()]),{0,1,2})
        self.assertEqual(connected([0],[set(),{2},{1},set()]),{0})

    def test_packing(self):
        for w in WIDTHS:
            g=geometry(board(2027,w),w)
            self.assertGreaterEqual(g['min_gap'],.49)
            self.assertGreater(g['fill'],.31)
            self.assertLess(g['fill'],.59)


class Push(unittest.TestCase):
    def setUp(self):
        self.start=[(0.,0.)]*32
        self.end=list(self.start)
        class Bench:
            contacts=[{0},{1}]
            faces=[{0},set()]
            def xy(inner):
                return self.start
        self.w=Bench()
        self.a=Attempt(self.w,1000,0,[0],'sweep',0)
        self.a.observe(self.w,[{0,1,16},{1}],1010,False)
        self.a.stop(1600,'到达推送终点')

    def test_no_credit_without_link_or_colour(self):
        for k in (0,1,2,16):
            self.end[k]=(-1190,0)
        a=self.a.finish(self.end,2100)
        self.assertEqual(a['target'],[0])
        self.assertEqual(a['gain'],15)
        self.assertEqual(a['clean_gain'],10)
        self.assertEqual(a['board_delta'],20)
        self.assertEqual(a['wrong'],[16])
        self.assertEqual(a['shared'],[1])

    def test_one_diameter(self):
        self.start[0]=(-1080.,0)
        self.end[0]=(-1134.,0)
        a=self.a.finish(self.end,2100)
        self.assertEqual(a['gain'],0)
        self.assertEqual(a['board_delta'],10)
        self.end[0]=(-1147.,0)
        self.assertEqual(self.a.finish(self.end,2100)['gain'],10)

    def test_empty(self):
        s=push_stats([])
        self.assertIsNone(s['rate'])
        self.assertIsNone(s['per'])
        self.assertEqual(s['n'],0)

    def test_boundary_conservative(self):
        self.assertEqual(verify_quiet([[(20.,5.)]]*100+[[(20.14,5.)]]),.14)
        with self.assertRaises(RuntimeError):
            verify_quiet([[(20.,5.)]]*100+[[(20.31,5.)]])
        with self.assertRaises(RuntimeError):
            verify_quiet([[(-1133.4,5.)]]*100+[[(-1133.55,5.)]])
        with self.assertRaises(RuntimeError):
            verify_quiet([[(-1133.4,5.)]]*100+[[(-1133.46,5.)]])

    def test_bootstrap(self):
        self.assertEqual(contrast([2.]*25),[2.,2.,2.])
        self.assertEqual(contrast([1,3]),[2.,None,None])
        self.assertEqual(contrast([(0,0)]*19,proportion=True),[None]*3)
        self.assertEqual(contrast([(1,2)]*13,proportion=True),[.5,.5,.5])
        self.assertEqual(quantile([0,10],.1),1.)


class Cases(unittest.TestCase):
    def test_physics_observation_is_passive(self):
        cfg=Settings()
        normal=simulate(cfg,'python')
        probe=MeasuredMatch(cfg,None,600,'auto',0)
        observed=probe.run()
        for field in ('frames','events','rounds'):
            self.assertEqual(normal[field],observed[field])

    def test_stage_first(self):
        seed=blocks(61028,1)[0]
        standard=game((0,seed,440,'auto',0),'random',None)
        staged=game((0,seed,440,'staged',1),'random',None)
        first=lambda row:next(a for a in row['actions'] if a['team']==1)
        self.assertEqual(first(standard),first(staged))
        self.assertEqual(staged['variant'],'staged')

    def test_single_batch_and_resume(self):
        with tempfile.TemporaryDirectory() as temp:
            folder=Path(temp)
            m=manifest(61027,1,drive='python',widths=(440,),variants=('auto',))
            run(folder,m,1)
            before=(folder/'games.jsonl.gz').read_bytes()
            run(folder,m,1,resume=True)
            self.assertEqual(before,(folder/'games.jsonl.gz').read_bytes())
            with self.assertRaises(ValueError):
                run(folder,dict(m,master=42),1,resume=True)
            meta,rows=load(folder)
            self.assertEqual(len(rows),1)
            reused=folder/'copy'
            run(reused,m,1,reference=folder)
            self.assertEqual(load(reused)[1],rows)
            self.assertEqual(len(group(rows)[440,'auto']),2)
            page=publish(folder,meta,rows)
            self.assertNotIn('__STATS__',page.read_text(encoding='utf8'))
            for f in folder.glob('*.csv'):
                with f.open(encoding='utf-8-sig') as src:
                    table=list(csv.reader(src))
                    self.assertTrue(all(len(q)==len(table[0]) for q in table))
            with self.assertRaises(ValueError):
                check(dict(rows[0],duration=10))
            with gzip.open(folder/'games.jsonl.gz','wb') as stream:
                stream.write(encode(dict(rows[0],seed=-1))+b'\n')
            with self.assertRaises(ValueError):
                load(folder)

    def test_stationary(self):
        seed=blocks(61027,1)[0]
        r=game((0,seed,440,'solo',1),'random',None)
        self.assertEqual(r['config']['red'],'idle')
        self.assertEqual(r['config']['white'],'auto')
        self.assertTrue(all(a['team']==1 for a in r['actions']))
        self.assertEqual(r['stats']['distance_mm'][0],0)

    def test_real_settling_regression(self):
        from shutil import which
        from sim6.drive import controller
        if not which('gcc'):
            self.skipTest('需要 GCC')
        seed=blocks(61028,100)[45]
        with controller('c') as dll:
            r=game((45,seed,440,'flat',0),'random',dll)
        self.assertEqual(r['duration'],120000)
        if 'settle_review_mm' in r:
            self.assertLess(r['settle_review_mm'],.25)


if __name__=='__main__':
    unittest.main()
