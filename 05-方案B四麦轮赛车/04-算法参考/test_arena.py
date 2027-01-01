"""V6 match referee, rigid contacts, motor loop and replay regression tests."""
import csv
import json
import math
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from sim6.agent import Observer
from sim6.drive import controller, Drive
from sim6.engine import Match, simulate
from sim6.output import audit, save
from sim6.rules import (PIECES, STARTS, GOLD, REGULAR, R, Settings, layout, score,
                        valid_ids, verdict)
from sim6.world import World


class Rules(unittest.TestCase):
    def test_seeds(self):
        self.assertEqual(layout(10,0),layout(10,0))
        self.assertNotEqual(layout(10,0),layout(10,1))
        for s in range(160):
            ps = layout(s,0)
            self.assertEqual(len(ps),32)
            for j,p in enumerate(ps):
                self.assertLessEqual(max(map(abs,p))+R,300)
                self.assertTrue(all(math.dist(p,q)>=67. for q in ps[:j]))

    def test_values(self):
        self.assertEqual(score(range(32)),(45,45))
        self.assertEqual(score([0,0,1,17],(5,0)),(10,5))
        for team in (0,1):
            self.assertEqual(sorted(v for t,_,v in PIECES if t==team),
                             [1]*5+[2]*4+[3]*4+[5]*2+[10])

    def test_goals(self):
        self.assertFalse(valid_ids([(1250,0)]*16+[(-1250,0)]*16))
        for s in (-1,1):
            for x,y in ((1133.5,0),(1466.5,0),(1200,266.5),(1200,-266.5)):
                self.assertFalse(valid_ids([(x*s,y)]*32))
            pile = [(1133.501*s,266.499)]*32
            self.assertEqual(len(valid_ids(pile)),16)
            self.assertEqual(len(valid_ids(pile,upper={0,16})),15)

    def test_reentry(self):
        m = Match(Settings(),None)
        m.world = World(m.cfg)
        for x,points in [(-1200,10),(-1101,0),(-1250,10)]:
            m.world.pucks[0].position = (x,0)
            self.assertEqual(m.tally(), (points,0))
        self.assertEqual([e['kind'] for e in m.events],['goal','out','goal'])

    def test_verdict(self):
        for a,b in ((10,0),(0,10)):
            self.assertEqual(verdict((a,b),False,(1700,1600),False),(None,'running'))
            self.assertEqual(verdict((a,b),True,(1700,1600),False),(int(a<b),'gold'))
        self.assertEqual(verdict((5,5),False,(1700,1600),True),(None,'extra'))
        self.assertEqual(verdict((10,1),True,(1700,1600),False),(1,'mass'))
        self.assertEqual(verdict((0,0),True,(1700,1600),True),(1,'mass'))
        self.assertEqual(verdict((0,0),True,(1700,1700),True),(None,'extra'))

    def test_bad_config(self):
        for bad in [dict(seed=-1),dict(latency_ms=99),dict(masses=(1500,2500)),
                    dict(dropout=-1),dict(depth=4),dict(white='?'),dict(friction=float('nan')),
                    dict(piece_g=0),dict(max_gold=0),dict(forward=0)]:
            with self.assertRaises(ValueError):
                Settings(**bad)


class Physics(unittest.TestCase):
    def setUp(self):
        self.cfg = Settings(masses=(1840,1840))
        self.w = World(self.cfg)

    def test_starts(self):
        for i,b in enumerate(self.w.cars):
            side = 1 if i else -1
            for shape in b.shapes:
                box = shape.cache_bb()
                for x,y in ((box.left,box.bottom),(box.right,box.top)):
                    self.assertLessEqual(abs(x-side*1300),150)
                    self.assertLessEqual(abs(y-side*800),150)

    def test_flat_bar(self):
        b = self.w.cars[0]
        b.position = (-1080,0)
        p = self.w.pucks[0]
        p.position = (-860,0)
        for _ in range(145):
            self.w.step([(200,0,0),(0,0,0)])
        self.assertIn(0,self.w.contacts[0])
        self.assertGreater(p.position.x,-680)
        self.assertAlmostEqual(p.position.x-b.position.x,168.5,delta=.2)
        self.assertAlmostEqual(p.position.y,0,delta=.1)

    def test_glancing_and_disk_contact(self):
        a,b = self.w.pucks[:2]
        a.position,b.position = (-1080,0),(-970,30)
        a.velocity = (800,0)
        for _ in range(25):
            self.w.step([(0,0,0)]*2)
        self.assertGreater(b.position.x,-965)
        self.assertGreater(b.position.y,31)
        self.assertGreater(math.dist(a.position,b.position),66.8)

    def test_wall_and_stop(self):
        p = self.w.pucks[0]
        p.position,p.velocity = (-1430,100),(-620,0)
        self.w.freeze()
        self.w.settle()
        self.assertGreaterEqual(p.position.x,-1466.7)
        self.assertLess(p.velocity.length,.1)
        self.assertEqual(self.w.cars[0].position,STARTS[0][:2])

    def test_friction(self):
        xs = []
        for friction in (.15,.5):
            w = World(Settings(friction=friction))
            p = w.pucks[0]
            p.position,p.velocity = (-1120,400),(525,0)
            w.freeze()
            w.settle()
            xs.append(p.position.x)
        self.assertGreater(xs[0],xs[1]+40)

    def test_jam_and_reset(self):
        w = self.w
        w.cars[0].position,w.cars[1].position = (-1030,0),(-510,0)
        for _ in range(350):
            w.step([(175,0,0)]*2)
        self.assertTrue(w.hit)
        self.assertGreater(w.jam_ms,2000)
        old = w.xy()
        self.assertTrue(w.reset_cars())
        self.assertEqual(w.xy(),old)
        self.assertEqual(w.jam_ms,0)
        w.pucks[0].position=STARTS[0][:2]
        self.assertFalse(w.reset_cars())

    def test_observation_delay(self):
        obs = Observer(Settings(latency_ms=60,noise_mm=0,dropout=0),0,0,0)
        pt = tuple(self.w.pucks[0].position)
        for t in (0,20,40):
            self.assertIsNone(obs.poll(t,STARTS[0],self.w))
            self.w.pucks[0].position=(-870,40)
        self.assertEqual(obs.poll(60,STARTS[0],self.w),(0,0,0))
        self.assertEqual(obs.tracks[0]['xy'],pt)
        self.assertEqual(obs.last,0)

    def test_sensor_loss(self):
        obs = Observer(Settings(latency_ms=0,dropout=1),0,0,0)
        obs.poll(0,STARTS[0],self.w)
        self.assertFalse(obs.tracks)
        self.assertEqual(obs.missed,32)


class Motor(unittest.TestCase):
    def verify_stop(self, name):
        with controller(name) as lib:
            for age,ticks in ((0,12),(120,4)):
                d = Drive(lib,0)
                self.assertTrue(d.send((300,0,0),age))
                for i in range(ticks-1):
                    d.step(0)
                    self.assertTrue(d.armed)
                d.step(0)
                self.assertFalse(d.armed)
                self.assertFalse(d.send((0,0,0),0))

    def test_model_stop(self):
        self.verify_stop('python')

    @unittest.skipUnless(shutil.which('gcc'),'GCC unavailable')
    def test_c_stop(self):
        self.verify_stop('c')

    @unittest.skipUnless(shutil.which('gcc'),'GCC unavailable')
    def test_motor_signs(self):
        with controller('c') as lib:
            for k in range(3):
                d = Drive(lib,1)
                cmd = [0,0,0]
                cmd[k] = 120 if k<2 else 450
                for t in range(60):
                    if not t%2:
                        d.send(cmd,0)
                    d.step(0)
                self.assertGreater(d.speed[k],cmd[k]*(.00085 if k==2 else .85))
                for i in range(3):
                    if i!=k:
                        self.assertAlmostEqual(d.speed[i],0,delta=.5)


class WholeMatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = simulate(Settings())

    def test_regular(self):
        d = self.result
        self.assertTrue(d['simulation'])
        self.assertEqual(d['rounds'][0]['ms'],REGULAR)
        self.assertTrue(all(v['v5_calls'] and v['sweep'] for v in d['rounds'][0]['stats']['controllers']))
        self.assertTrue(any(e['kind']=='goal' for e in d['events']))
        self.assertTrue(audit(d))

    def test_corrupt_frame(self):
        row = self.result['frames'][3]
        with patch.dict(row,score=(95,95)):
            with self.assertRaises(ValueError):
                audit(self.result)

    def test_exports(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save(self.result,tmp)
            csv_file = path.with_name('终场判分.csv')
            with csv_file.open(encoding='utf-8-sig') as f:
                self.assertEqual(len(list(csv.reader(f))),1+32*len(self.result['rounds']))
            json_file = path.with_name('全场数据.json')
            data = json.loads(json_file.read_text(encoding='utf8'))
            audit(data)
            self.assertIn(json_file.read_text(encoding='utf8'),path.read_text(encoding='utf8'))
            self.assertNotEqual(path,save(self.result,tmp))

    def test_repeatable(self):
        self.assertEqual(self.result,simulate(Settings()))

    def test_v5_drill(self):
        d = simulate(Settings(scene='drill',red='v5',white='idle'))
        self.assertEqual(d['rounds'][0]['score'],(10,0))
        self.assertTrue(d['rounds'][0]['stats']['controllers'][0]['v5'])
        self.assertEqual(d['rounds'][0]['stats']['controllers'][0]['sweep'],0)
        audit(d)

    def test_golden(self):
        d = simulate(Settings(scene='drill',seed=44))
        self.assertEqual(d['rounds'][0]['score'],(10,10))
        self.assertEqual(d['reason'],'gold')
        self.assertLess(d['rounds'][-1]['ms'],GOLD)
        self.assertTrue(d['frames'][-1]['valid'])
        audit(d)

    def test_mass_after_comms_loss(self):
        d = simulate(Settings(packet_loss=1),drive='python')
        self.assertEqual(d['reason'],'mass')
        self.assertEqual(d['winner'],0)
        self.assertEqual(d['rounds'][-1]['ms'],GOLD)
        self.assertEqual(sum(e['kind']=='halt' for e in d['events']),4)
        self.assertNotEqual(d['frames'][0]['pieces'],d['frames'][-1]['pieces'])
        audit(d)

    def test_deductions_at_end(self):
        d = simulate(Settings(red='idle',white='idle',deductions=(5,0)),drive='python')
        self.assertEqual(d['winner'],1)
        self.assertEqual(d['frames'][-2]['score'],(0,0))
        self.assertEqual(d['frames'][-1]['score'],(-5,0))
        audit(d)

    def test_equal_mass_pending(self):
        d = simulate(Settings(red='idle',white='idle',masses=(1800,1800),max_gold=2),
                     drive='python')
        self.assertIsNone(d['winner'])
        self.assertEqual(d['reason'],'pending')
        self.assertEqual(len(d['rounds']),3)
        audit(d)


if __name__=='__main__':
    unittest.main()
