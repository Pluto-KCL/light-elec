"""The second trial must preserve old observations, scores and control policies."""
import copy
import json
import tempfile
from pathlib import Path
import unittest

import lab70
from sim6 import batch,series70,guard70,trial70
from sim6.match70 import ExpectedPilot
from sim6.match62 import JointPilot
from sim6.rules import Settings
from sim6.results70 import compact,study,replay_page


class GuardTests(unittest.TestCase):
    def test_change_allowed(self):
        board=lab70.frame(0,'high')
        original=copy.deepcopy(board)
        greedy=lab70.calculate(board,75,'greedy')
        p=lab70.calculate(board,75,'guard')
        f=p['forecast']
        self.assertEqual(board,original)
        self.assertNotEqual(p['uid'],greedy['uid'])
        self.assertEqual(f['alternative'],greedy['uid'][0])
        self.assertEqual(f['guard'],'allow')
        self.assertGreater(f['depth'],1)
        self.assertFalse(f['sequence'][1]['uid'] in f['driven'])
        self.assertEqual(f['extra_nodes'],greedy['forecast']['expanded'])
        self.assertLessEqual(f['expanded'],51)
        self.assertAlmostEqual(f['alt_expected'],greedy['forecast']['expected'])

    def test_kept_immediate_choice(self):
        for scene,reason in ((1,'points'),(2,'detour')):
            args=lab70.frame(scene,'high')
            one=lab70.calculate(args,75,'greedy')
            p=lab70.calculate(args,75,'guard')
            f=p['forecast']
            self.assertEqual(f['guard'],reason)
            self.assertGreater(f['depth'],1)
            self.assertEqual(f['selected'],1)
            self.assertFalse(f['changed'])
            self.assertEqual(f['sequence_score'],f['expected'])
            for k in ('path','uid','finish','yaw'):
                self.assertEqual(p[k],one[k])
            for k in ('net','expected','p_hit','risk','sequence'):
                self.assertEqual(f[k],one['forecast'][k])

    def test_observation_and_clock(self):
        for q,depth in [('high',4),('mid',2),('low',1)]:
            f=lab70.calculate(lab70.frame(0,q),75,'guard')['forecast']
            self.assertEqual(f['cap'],depth)
        self.assertIsNone(lab70.calculate(lab70.frame(0,'old'),75,'guard'))
        short=lab70.calculate(lab70.frame(0,'high'),20,'guard')['forecast']
        self.assertEqual((short['depth'],short['extra_nodes']),(1,0))
        packed=lab70.calculate(lab70.frame(3,'high'),100,'guard')['forecast']
        self.assertEqual((packed['cap'],packed['reason']),(1,'break'))

    def test_guard_branches(self):
        p=lab70.calculate(lab70.frame(0,'high'),75,'guard')
        g=copy.deepcopy(p)
        self.assertEqual(guard70.veto(p,g),'')
        def check(code,**patch):
            proposal=copy.deepcopy(p)
            proposal['forecast'].update(patch)
            self.assertEqual(guard70.veto(proposal,g),code)
        f=p['forecast']
        check('reach',sequence=[f['sequence'][0]])
        check('moved',driven=[f['sequence'][1]['uid']])
        check('points',net=f['net']-.5)
        check('time',duration_s=f['duration_s']+8)
        check('risk',p_hit=f['p_hit']-.1)
        check('risk',risk=f['risk']+.1)

    def test_trace_and_golden(self):
        args=lab70.frame(0,'high')
        for golden in (False,True):
            trace={}
            f=guard70.choose(*args,trace=trace,golden=golden)['forecast']
            self.assertEqual(f['expanded'],trace['expanded'])
            if golden:
                self.assertEqual(f['cap'],1)
                self.assertAlmostEqual(f['p_hit'],f['expected'],places=3)
                self.assertEqual(f['extra_nodes'],0)

    def test_no_global_mutation(self):
        self.assertNotIn('guard',series70.PAIRS)
        with self.assertRaises(ValueError):
            series70.spec(123,2,variants=['guard'])
        for v,old in guard70.ALIASES.items():
            for side in (0,1):
                m=guard70.GuardMatch(Settings(),None,440,old,side)
                m.epoch=0
                m.controllers()
                self.assertIsInstance(m.pilots[side],guard70.GuardPilot)
                self.assertNotIsInstance(m.pilots[1-side],guard70.GuardPilot)
                self.assertEqual(m.pair[1-side],guard70.PAIRS[v][1])
                if v=='guard62':
                    self.assertIs(type(m.pilots[1-side]),JointPilot)
                if v=='guard1':
                    self.assertIs(type(m.pilots[1-side]),ExpectedPilot)
                    self.assertEqual(m.pilots[1-side].search.depth,1)

    def test_audit_keeps_both_roles(self):
        key=(0,2027,440,'guard1',1)
        row,d=trial70.game(key,'nominal',None,True)
        self.assertEqual(row['pair'],['greedy','guard'])
        self.assertEqual(row['pair'],d['case']['pair'])
        self.assertEqual(row['variant'],'guard1')
        d['study']=study(row)
        self.assertIn('受限改选',replay_page(d))
        self.assertTrue(all(a['team']==1 for a in d['study']['pushes']))
        self.assertTrue(all(a['team']==1 for a in row['actions']
                            if a.get('forecast',{}).get('guard')))
        self.assertEqual(len(compact(row)[-1]),len(d['study']['pushes']))
        f=next(a['forecast'] for a in row['actions'] if a.get('forecast',{}).get('guard'))
        f['extra_nodes']=15
        with self.assertRaises(ValueError):
            trial70.validate(row,key)

    def test_trial_isolation(self):
        m=trial70.spec(70816,1,variants=['guard'])
        self.assertNotEqual(m['guard'],m['policy'])
        self.assertEqual(m['count'],2)
        self.assertEqual(m['policy'],series70.fingerprint())
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'manifest.json').write_bytes(batch.encode(dict(m,guard='mismatch')))
            with self.assertRaisesRegex(ValueError,'核对'):
                trial70.run(root,m,1,resume=True)
        for variants in ([],['guard','guard'],['missing']):
            with self.assertRaises(ValueError):
                trial70.spec(611,1,variants=variants)


class LogAdapter(unittest.TestCase):
    fixtures=Path(__file__).resolve().parent/'fixtures'

    def test_recorded_logs(self):
        from review_log70 import proposals
        lines=(self.fixtures/'v70_mid_white.jsonl').read_text('utf8').splitlines()
        rows=list(proposals(lines,'white'))
        self.assertEqual([r['status'] for r in rows],['suggestion']*4+['unchecked'])
        self.assertEqual(rows[0]['proposal']['forecast']['depth'],4)
        self.assertEqual(rows[0]['proposal']['forecast']['guard'],'allow')
        self.assertFalse(any('command' in r for r in rows))
        self.assertIsNone(rows[-1]['proposal'])
        other=(self.fixtures/'crossing_red.jsonl').read_text('utf8').splitlines()
        self.assertEqual(len(list(proposals(other,'red'))),30)
        with self.assertRaisesRegex(ValueError,'参测方'):
            list(proposals(other,'white'))

    def test_tracking_and_unknown(self):
        from review_log70 import proposals
        row=dict(t_ms=0,pose=[900,0,0],tokens=[dict(x_mm=-900,y_mm=0,team='white',
                 points=5,refined=True)],remaining_s=55,scene_checked=True,opponents=[[-950,640,188]])
        rows=[json.dumps(dict(row,t_ms=i*40)) for i in range(5)]
        x=list(proposals(rows,'white'))
        self.assertEqual([r['status'] for r in x[:2]],['unconfirmed_tracks']*2)
        self.assertIsNotNone(x[-1]['proposal'])
        no_other=json.dumps(dict(row,t_ms=200,opponents=[]))
        self.assertEqual(list(proposals(rows+[no_other],'white'))[-1]['status'],'opponent_unconfirmed')

    def test_broken_scene_data(self):
        from review_log70 import proposals
        line=(self.fixtures/'v70_mid_white.jsonl').read_text('utf8').splitlines()[0]
        record=json.loads(line)
        for patch,expected in [(dict(now_ms=1150),'stale'),(dict(pose_ms=850),'pose'),
                (dict(opponents=[[0,0,-5]]),'opponent_invalid'),
                (dict(opponents=[[500,0,188],[700,0,188]]),'opponent_unconfirmed')]:
            obj=copy.deepcopy(record)
            obj['scene'].update(patch)
            self.assertEqual(next(proposals([json.dumps(obj)],'white'))['status'],expected)
        with self.assertRaisesRegex(ValueError,'时间'):
            list(proposals([line,line],'white'))


class FollowupTests(unittest.TestCase):
    def test_denominators_and_replanning(self):
        from sim6.stats70 import followup
        f=dict(depth=2,changed=True,sequence=[{'uid':1},{'uid':3}])
        a=dict(plan_ms=71000,forecast=f,helped=[3],targets=[1])
        b=dict(plan_ms=88000,forecast=f,helped=[],targets=[2])
        c=dict(plan_ms=103000,targets=[3],helped=[3])
        rows=followup([dict(actions=[a,b,c]),dict(actions=[a])])
        self.assertEqual([x['n'] for x in rows],[3,2,1])
        self.assertEqual([rows[0][k] for k in ('preview','checked','same','entered','share')],
                         [3,2,1,2,.5])
        self.assertFalse(followup([dict(actions=[])]))

    def test_first_execution_difference(self):
        from sim6.tables70 import divergences
        a=dict(mode='sweep',plan_ms=10,start_ms=30,stop_ms=60,check_ms=70,targets=[2],
               helped=[],exit='失败',gain=0)
        b=dict(a,targets=[1])
        g=dict(seed=1,team=1,block=1,case='001-440-greedy-W',diff=1,actions=[a,b])
        v=dict(g,case='001-440-v7-W',actions=[a,a],diff=-1)
        sample=list(divergences({(440,'v7'):[v],(440,'greedy'):[g]}))[0]
        self.assertEqual(sample[7:9],[1,'目标不同'])
        self.assertEqual(sample[-1],-2)
        with self.assertRaises(ValueError):
            list(divergences({(440,'v7'):[v],(440,'greedy'):[dict(g,team=0)]}))


if __name__=='__main__':
    unittest.main()
