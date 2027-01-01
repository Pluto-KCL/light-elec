"""Offline regression and boundary tests for the causal V7.1 predictor."""
import math
import unittest

from intent71 import Behavior, Intent, HORIZONS
from sim6.contest71 import reserve, retain, stake, availability
from sim6.clear71 import clearance


def report(t, x, y, u, v, uid=0, **kw):
    return [dict(dict(seen_ms=t, xy=(x,y), velocity=(u,v), uid=uid,
                      confirmed=True, coasting=False),**kw)]


def stream(model, x=300, y=0, u=160, v=0, pieces=()):
    for t in range(0,361,40):
        item=report(t,x+(t-360)*u/1000.,y+(t-360)*v/1000.,u,v)
        out=model.update(t+40,t,item,pieces)
    return out


class Intents(unittest.TestCase):
    def test_no_actions_on_invalid_time_or_coasting(self):
        for now, stamp, r in [(399,400,report(400,0,0,0,0)),
             (511,400,report(400,0,0,0,0)),(440,400,[]),
             (440,400,report(400,0,0,0,0)*2),(440,400,report(400,0,0,0,0,coasting=True)),
             (440,400,report(400,0,0,0,0,confirmed=False)),
             (440,400,report(400,float('nan'),0,0,0))]:
            b=Behavior('red')
            self.assertIsNotNone(stream(b))
            self.assertIsNone(b.update(now,stamp,r))
            self.assertFalse(b.samples)

    def test_single_exposure_not_counted_twice(self):
        b=Behavior('red')
        p=stream(b)
        self.assertIs(p,b.update(420,360,report(360,300,0,160,0)))
        self.assertEqual(len(b.samples),10)
        self.assertIsNone(b.update(440,400,report(400,306,0,160,0,uid=5)))

    def test_id_jump_rewind_and_drop(self):
        for stamp,x in [(400,900),(800,300),(240,310)]:
            b=Behavior('red')
            stream(b)
            self.assertIsNone(b.update(stamp+40,stamp,report(stamp,x,0,0,0)))
            self.assertEqual(len(b.samples),1)

    def test_push_and_return_mirror(self):
        for team,s in [('red',1),('white',-1)]:
            b=Behavior(team)
            p=stream(b,300*s,0,s*165,0,[dict(xy=(450*s,0),seen=360)])
            self.assertEqual(p.mode,'push')
            self.assertGreater(p.point(1)[0]*s,400)
            q=stream(b,850*s,80,-s*158,0)
            self.assertEqual(q.mode,'return')
            self.assertTrue(q.exit_x<=q.point(1.5)[0]*s<780)
            self.assertEqual(q.point(0),q.xy)
            for h in (-1,1.6,float('nan')):
                with self.assertRaises(ValueError): q.point(h)

    def test_cross_stop_and_limit(self):
        p=stream(Behavior('white'),0,820,0,310)
        self.assertEqual(p.mode,'cross')
        self.assertTrue(all(p.point(t/1000)[1]<=860 for t in HORIZONS))
        self.assertEqual(stream(Behavior('red'),0,0,0,0).mode,'stop')
        self.assertEqual(stream(Behavior('red'),0,0,160,0).mode,'travel')

    def test_prediction_is_immutable(self):
        b=Behavior('red')
        p=stream(b)
        first=p.point(.6)
        stream(b,x=-400)
        self.assertEqual(p.point(.6),first)


class Competition(unittest.TestCase):
    def test_escape_only_on_stationary_conflict(self):
        p=stream(Behavior('red'),938,0,-151,0)
        q=clearance((520,0,0),p,(),'travel')
        self.assertLess(q[0],510)
        self.assertIsNone(clearance((520,0,0),p,(),'push'))
        self.assertIsNone(clearance((576,0,0),p,(),'travel'))
        self.assertIsNone(clearance((520,0,0),p,(),'release',(310,0)))
        self.assertIsNone(clearance((520,0,0),p,[{'xy':(460,0)}],'travel'))

    def test_exposure_preserves_coordinates_and_detections(self):
        p=stream(Behavior('red'),0,0,280,0)
        tracks=[dict(uid=i,xy=(x,0),team=team,probability=.95,seen=360)
                for i,(x,team) in enumerate([(248,'red'),(248,'white'),(-292,'red')])]
        view,cuts=availability('red',(1170,160),tracks,p,400)
        self.assertEqual(set(cuts),{0})
        self.assertLess(view[0]['probability'],tracks[0]['probability'])
        self.assertEqual([q['xy'] for q in view],[q['xy'] for q in tracks])
        self.assertEqual([q['probability'] for q in tracks],[.95]*3)
        self.assertEqual(availability('red',(40,10),tracks,p,400),(tracks,{}))
        self.assertEqual(availability('red',(1170,160),tracks,p,850),(tracks,{}))

    def test_preserve_zero_and_retreat(self):
        p=stream(Behavior('red'),960,0,-155,0)
        o=(*p.xy,188,*p.velocity)
        for phase in ('travel','release','recover','push'):
            for cmd in [(0,0,0),(-140,0,-20),(0,0,120)]:
                self.assertEqual(reserve((500,0,0),cmd,o,p,phase),cmd)
        self.assertEqual(reserve((500,0,0),(265,0,-90),o,p,'travel'),(0,0,-90))

    def test_braking_rotation_invariant(self):
        p=stream(Behavior('red'),960,0,-155,0)
        o=(*p.xy,188,*p.velocity)
        for theta in (0,math.pi/2,-math.pi/2,math.pi):
            cmd=(round(240*math.cos(theta)),round(-240*math.sin(theta)),124)
            self.assertEqual(reserve((505,0,theta),cmd,o,p,'release'),(0,0,124))

    def test_value_excludes_wrong_stale_and_behind(self):
        points=[dict(xy=(x,y),team=team,seen=t,points=5) for x,y,team,t in
                [(155,0,'red',0),(150,0,'white',300),(-180,0,'red',300),
                 (190,0,'red',300),(190,180,'red',300)]]
        self.assertEqual(stake('red',(0,0),0,points,400),5)
        still=stream(Behavior('white'),-370,0,0,0)
        self.assertGreater(retain((0,0,0),still,5,60),0)
        for pos,val,left in [((0,0),1,45),((0,0),10,1),((-120,0),5,60)]:
            self.assertEqual(retain(pos,still,val,left),0)
        self.assertEqual(retain((0,0),stream(Behavior('red'),400,0,-220,0),5,60),0)


if __name__=='__main__':
    unittest.main()
