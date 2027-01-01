"""V7.1 integration tests for physical simulation, log review and paired statistics."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import tempfile
import unittest

from arena71 import replay_page, single
from intent71 import Behavior, HORIZONS
from review_log71 import review
from sim6 import batch, series71 as series, stats71, trial70
from sim6.agent import ZERO
from sim6.match71 import ContestPilot, assess
from sim6.rules import Settings


class Online(unittest.TestCase):
    def setUp(self):
        self.events=[]
        self.p=ContestPilot(Settings(),0,False,lambda *a:self.events.append(a))
        self.pose=(0,0,0)
        self.obs=SimpleNamespace(last=-1,tracker=SimpleNamespace(report=[]),other=[],tracks={})

    def feed(self,t,x=-370,vx=0):
        self.obs.last=t
        self.obs.tracker.report=[dict(uid=1,confirmed=True,coasting=False,seen_ms=t,
                xy=(x,0),velocity=(vx,0))]
        self.obs.other=[(x,0,188,vx,0)]
        self.obs.tracks={0:dict(team='red',points=5,uid=0,xy=(-188,0),seen=t,probability=1.)}
        self.p.update(t,self.obs)

    def test_stale_override_and_loss_clear(self):
        for t in range(0,361,40):
            self.feed(t)
        self.assertIsNotNone(self.p.intent)
        self.p.phase='recover'
        self.p.until=3000
        self.p.goal=(700,100)
        self.assertEqual(self.p.act(480,self.pose,self.obs,80),ZERO)
        self.assertIsNone(self.p.intent)
        self.obs.other=[]
        self.assertEqual(self.p.act(500,self.pose,self.obs,80),ZERO)

    def test_watch_is_bounded_and_respects_clearing(self):
        for t in range(0,441,40):
            self.feed(t)
        p=self.p
        p.phase='push'
        p.heading=3.14159
        p.ids=[0]
        p.goal=(-1200.,0)
        p.blocked=0
        p.remaining=100
        p.recover(440,self.pose,self.obs,'对手占道',yield_lane=True)
        self.assertEqual(p.phase,'push')
        self.assertTrue(440 < p.hold_until <=3000)
        for t in range(480,3301,40):
            self.feed(t)
            self.assertEqual(p.act(t,self.pose,self.obs,95),ZERO)
            if p.phase=='recover':
                break
        self.assertEqual(p.phase,'recover')
        self.assertEqual(p.stats['holds'],1)
        self.assertGreater(p.stats['retain_ms'],0)

    def test_frozen_guard_if_golden(self):
        self.p.golden=True
        for t in range(0,481,40):
            self.feed(t)
        self.p.phase='push'
        self.p.ids=[0]
        self.p.blocked=0
        self.p.recover(480,self.pose,self.obs,'对手占道',yield_lane=True)
        self.assertEqual(self.p.phase,'recover')
        self.assertEqual(self.p.stats['holds'],0)

    def test_read_only_and_unchecked(self):
        lines=(Path(__file__).parent/'fixtures'/'crossing_red.jsonl').read_text(encoding='utf8').splitlines()
        bad=json.loads(lines[10])
        bad['scene']['scene_checked']=False
        lines[10]=json.dumps(bad)
        out=list(review(iter(lines),'red'))
        self.assertEqual(out[9]['intent'],'cross')
        self.assertEqual(out[10]['status'],'unchecked')
        self.assertFalse(out[10]['trace_mm'])
        self.assertFalse(out[11]['intent'])
        self.assertEqual(out[-1]['intent'],'cross')
        with self.assertRaises(ValueError):
            list(review(lines[:4]+lines[:1],'red'))

    def test_assessment_after_reset(self):
        samples=[dict(t=0,mode='cross',forecasts=[(0,0)]*4,baseline=[(3,4)]*4)]
        frames=[dict(t=t,round=0,cars=[dict(p=(7,8)),dict(p=(0,0))]) for t in HORIZONS]
        data=dict(frames=frames,events=[dict(t=600,kind='reset',round=0)])
        e=assess(samples,data,0)
        self.assertEqual(e['cross'],[[1,0.,5.]]+[[0,0.,0.]]*3)

    def test_colour_pairs_not_independent(self):
        new={(n,i):dict(net=2*n+i,win=i,contact=i) for n in range(10) for i in (0,1)}
        old={k:dict(net=0,win=0,contact=0) for k in new}
        results=stats71.paired([(new,old)])
        self.assertEqual(results['win'],[.5,.5,.5])
        self.assertEqual(results['net'][0],9.5)
        del old[0,0]
        with self.assertRaises(ValueError):
            stats71.paired([(new,old)])


class Integration(unittest.TestCase):
    def test_real_round_and_replay(self):
        row,data=single(2027,440,'head','white',drive='python')
        self.assertEqual(row['pair'],['guard','rival'])
        self.assertEqual(row['side'],1)
        self.assertGreater(len(data['predictions']),350)
        self.assertTrue(all(len(q['forecasts'])==4 for q in data['predictions']))
        page=replay_page(row,data)
        self.assertIn('forecast71',page)
        self.assertNotIn('__ARENA_JSON__',page)
        self.assertNotIn('src="https://',page)
        key=(0,2027,440,'head',1)
        bad=deepcopy(row)
        bad['pair'].reverse()
        with self.assertRaises(ValueError):series.validate(bad,key)
        bad=deepcopy(row)
        next(iter(bad['errors'].values()))[0][1]=-1.
        with self.assertRaises(ValueError):series.validate(bad,key)

    def test_original_controller_byte_equivalence(self):
        key=(0,2027,440,'guard',1)
        self.assertEqual(batch.encode(series.game(key,'random',None)),
                         batch.encode(trial70.game(key,'random',None)))

    def test_resume_and_invalid_configuration(self):
        for variants in ((),('rival','rival'),('auto',)):
            with self.assertRaises(ValueError):series.spec(22,1,variants=variants)
        with tempfile.TemporaryDirectory() as name:
            folder=Path(name)
            spec=series.spec(71310,1,variants=('rival',),drive='python')
            series.run(folder,spec,1)
            m,rows=series.load(folder)
            self.assertEqual(len(rows),2)
            self.assertEqual(stats71.summary(m,rows)['games'],2)
            before=(folder/'games.jsonl.gz').read_bytes()
            series.run(folder,spec,1,resume=True)
            self.assertEqual((folder/'games.jsonl.gz').read_bytes(),before)
            with self.assertRaises(ValueError):
                series.run(folder,dict(spec,master=1),1,resume=True)
            with self.assertRaises(ValueError):
                series.run(folder,dict(spec,contest='invalid'),1,resume=True)


if __name__=='__main__':
    unittest.main()
