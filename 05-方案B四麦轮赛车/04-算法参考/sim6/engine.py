"""Fixed-step two-car match. The referee alone reads ground truth for scoring."""
from dataclasses import asdict
from math import dist, isfinite, remainder, tau
from random import Random

from protocol import POSE_GAIN
from .agent import Observer, Pilot, ZERO
from .drive import Drive, controller
from .rules import (REGULAR, GOLD, STEP, PIECES, Settings, score, valid_ids,
                    verdict)
from .world import World, pm


def pair(p):
    return [round(v,1) for v in p[:2]]


def pose(p):
    return [*pair(p),round(remainder(p[2],tau),5)]


class Match:
    world_factory = World

    def __init__(self, cfg, dll, progress=None):
        self.cfg, self.dll, self.progress = cfg,dll,progress
        self.events, self.frames, self.rounds = [],[],[]
        self.old = frozenset()
        self.rnd = self.ms = 0

    def emit(self, kind, team, note, ids=None):
        self.events.append(dict(round=self.rnd,t=self.ms,kind=kind,team=team,
                                note=note,ids=ids or [],frame=len(self.frames)))

    def controllers(self):
        self.drives = [Drive(self.dll,i) for i in range(2)]
        self.eyes = [Observer(self.cfg,i,self.rnd,self.epoch) for i in range(2)]
        self.pilots = [Pilot(self.cfg,i,self.rnd>0,self.emit) for i in range(2)]
        self.cmds = [ZERO,ZERO]

    def tally(self):
        ids = valid_ids(self.world.xy())
        for k in sorted(ids ^ self.old):
            t,n,v = PIECES[k]
            if k in ids:
                self.emit('goal',t,f'{n} 入区 +{v}',[k])
            else:
                self.emit('out',t,f'{n} 出区 −{v}',[k])
        self.old = ids
        return score(ids)

    def record(self, points, end=False):
        cars = []
        for b,d,a,o,cmd in zip(self.world.cars,self.drives,self.pilots,self.eyes,self.cmds):
            cars.append(dict(p=pose((*b.position,b.angle)), est=pose(d.pose),
                             phase=('end' if end else 'halt' if not d.armed else
                                    'idle' if a.strategy=='idle' else
                                    'wait' if a.blocked is not None else a.phase),
                             mode=a.kind, ids=a.ids.copy(),
                             route=[pair(p) for p in a.route+([a.goal] if a.goal else [])],
                             speed=round(b.velocity.length,1), w=[round(s,2) for s in d.wheels],
                             cmd=cmd, age=self.ms-o.last if o.last>=0 else None,
                             touch=sorted(self.world.contacts[a.i])))
        # Four decimals make the rule boundary independently auditable. Exact
        # float coordinates are retained for any piece close to a goal line.
        positions = []
        for x,y in self.world.xy():
            near = min(abs(abs(x)-1133.5),abs(abs(x)-1466.5),abs(abs(y)-266.5))<.001
            positions.append([x,y] if near else [round(x,4),round(y,4)])
        self.frames.append(dict(round=self.rnd,t=self.ms,score=points,cars=cars,
                                angle=[round(remainder(b.angle,tau),4) for b in self.world.pucks],
                                pieces=positions,valid=sorted(self.old),end=end))

    def decisions(self, limit):
        for i,(d,o,a) in enumerate(zip(self.drives,self.eyes,self.pilots)):
            if not d.armed:
                self.cmds[i] = ZERO
                continue
            delta = o.poll(self.ms,d.pose,self.world)
            age = self.ms-o.last if o.last>=0 else 0
            cmd = a.act(self.ms,d.pose,o,(limit-self.ms)/1000)
            self.cmds[i] = cmd
            lost = self.rng[i].random() < self.cfg.packet_loss
            self.stats['lost'][i] += int(lost)
            if d.send(cmd,age,delta,lost) and delta:
                for j,v in enumerate(delta):
                    o.corrections[j] += round(v)*POSE_GAIN

    def accumulate(self):
        for i,(a,o) in enumerate(zip(self.pilots,self.eyes)):
            for k,v in dict(a.stats,missed=o.missed).items():
                self.stats['controllers'][i][k] = self.stats['controllers'][i].get(k,0)+v

    def single(self, rnd):
        self.rnd, self.ms, self.epoch = rnd,0,0
        limit = GOLD if rnd else REGULAR
        self.world = w = self.world_factory(self.cfg,rnd)
        self.rng = [Random(self.cfg.seed*5003+i+rnd*41) for i in range(2)]
        self.stats = dict(contacts=0, wall_hits=[0,0], resets=0, lost=[0,0],
                          controllers=[{},{}], distance_mm=[0.,0.], max_error_mm=[0.,0.])
        self.controllers()
        self.old = frozenset()
        self.emit('start',None, f'金球加赛 {rnd}' if rnd else '常规赛开始')
        self.record((0,0))
        bumper, walls = False,set()
        settle = 0
        judge = (None,'running')
        while self.ms < limit:
            if self.progress and self.ms % 1000 == 0:
                self.progress(rnd, self.ms, limit, score(self.old))
            before = [b.position for b in w.cars]
            active = [d.armed for d in self.drives]
            if self.ms % 20 == 0:
                self.decisions(limit)
            twists = [d.step(b.angular_velocity+self.cfg.gyro_bias)
                      for b,d in zip(w.cars,self.drives)]
            w.step(twists)
            self.ms += STEP
            for i,(b,d) in enumerate(zip(w.cars,self.drives)):
                self.stats['distance_mm'][i] += dist(b.position,before[i])
                e = dist(b.position,d.pose[:2])
                if not isfinite(e):
                    raise ArithmeticError('非有限位姿')
                self.stats['max_error_mm'][i] = max(e,self.stats['max_error_mm'][i])
                if active[i] and not d.armed:
                    self.emit('halt',i,'控制器保护停车')
            if w.hit and not bumper:
                self.stats['contacts'] += 1
                self.emit('contact',None,'两车接触')
            for i in w.walls-walls:
                self.stats['wall_hits'][i] += 1
            bumper, walls = w.hit,w.walls.copy()
            points = self.tally() if rnd or self.ms < limit else None
            if rnd:
                judge = verdict(points,True,self.cfg.masses,self.ms>=limit)
                if judge[1]!='running':
                    w.freeze()
                    break
            if self.ms == limit:
                w.freeze()
                settle = w.settle()
                self.tally()
                points = score(self.old,self.cfg.deductions)
                if any(self.cfg.deductions):
                    self.emit('penalty',None,'裁判扣分 %d / %d'%tuple(self.cfg.deductions))
                judge = verdict(points,False,self.cfg.masses,True)
                break
            if (w.jam_ms >= 2000 and self.ms%20==0 and all(d.armed for d in self.drives)
                    and all(a.strategy!='idle' for a in self.pilots)):
                self.record(points)
                if not w.reset_cars():
                    self.emit('review',None,'复位区被占，需要裁判确认')
                    judge = (None,'review')
                    break
                self.accumulate()
                self.epoch += 1
                self.stats['resets'] += 1
                self.controllers()
                bumper, walls = False,set()
                self.emit('reset',None,'互卡停表，原棋局复位')
            if self.ms%100==0 or self.events[-1]['frame']==len(self.frames):
                self.record(points)
        self.accumulate()
        self.emit('end',judge[0],dict(regular='常规赛结束',extra='平局，重布加赛',
                  gold='金球决胜',mass='按检录质量决胜',review='等待裁判')[judge[1]])
        self.record(points,True)
        for key in ('distance_mm','max_error_mm'):
            self.stats[key] = [round(x,2) for x in self.stats[key]]
        self.rounds.append(dict(round=rnd,ms=self.ms,settle_ms=settle,score=points,
                                raw=score(self.old),winner=judge[0],reason=judge[1],
                                stats=self.stats))
        return judge

    def run(self):
        for rnd in range(self.cfg.max_gold+1):
            winner, reason = self.single(rnd)
            if reason != 'extra':
                break
        else:
            reason = 'pending'
        return dict(version='V6.0', simulation=True, cfg=asdict(self.cfg),
                    drive='motion.c' if self.dll else 'python', engine=pm.version,
                    roster=PIECES, winner=winner, reason=reason, rounds=self.rounds,
                    events=self.events, frames=self.frames)


def simulate(cfg=Settings(), drive='auto', progress=None):
    with controller(drive) as dll:
        return Match(cfg,dll,progress).run()
