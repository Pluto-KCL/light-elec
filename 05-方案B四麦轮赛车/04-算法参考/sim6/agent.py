"""Per-team synthetic observation pipeline and simulation-only advisory follower."""
from collections import deque
from math import atan2, cos, dist, hypot, pi, remainder, sin, sqrt, tau
from random import Random

import planner
from match_config import PlanningOptions
from opponents import OpponentTracker
from push_model import Slip
from travel_time import MecanumTiming
from .rules import PIECES, TEAMS, STARTS

ZERO = (0, 0, 0)


def clip(x, cap):
    return max(-cap, min(cap, x))


def offset(p, a, d):
    return (p[0]+cos(a)*d, p[1]+sin(a)*d)


class Observer:
    """Detection-level synthetic camera with its own noise stream, not rendered YOLO.

    Positions have persistent synthetic IDs and global coverage. No contact sensor,
    physics velocities or current board are exposed to the decision policy.
    """
    def __init__(self, cfg, index, rnd, epoch):
        self.cfg, self.index = cfg, index
        self.rng = Random(cfg.seed*1000003 + index*17 + rnd*293 + epoch*7129)
        self.queue = deque()
        self.last = -1
        self.tracks = {}
        self.other = []
        self.tracker = OpponentTracker()
        self.missed = 0
        self.corrections = [0., 0., 0.]

    def poll(self, now, pose, world):
        noise = self.cfg.noise_mm
        rng = self.rng
        def sample(b):
            return tuple(x + rng.gauss(0., noise) for x in b.position)
        if now % 40 == 0:
            me = world.cars[self.index]
            x,y = sample(me)
            delta = (x-pose[0], y-pose[1], 1000*remainder(
                     me.angle + rng.gauss(0, noise*.0004)-pose[2], tau))
            seen = {}
            for i,b in enumerate(world.pucks):
                found = rng.random() >= self.cfg.dropout
                xy = sample(b)
                if found:
                    seen[i] = xy
                else:
                    self.missed += 1
            self.queue.append((now, delta, tuple(self.corrections), seen,
                               sample(world.cars[1-self.index])))
        if not self.queue or self.queue[0][0]+self.cfg.latency_ms > now:
            return None
        stamp, delta, base, seen, other = self.queue.popleft()
        self.last = stamp
        for i,p in seen.items():
            t,_,v = PIECES[i]
            self.tracks[i] = dict(uid=i, team=TEAMS[t], points=v, probability=.98,
                                  xy=p, seen=stamp)
        self.tracks = {i:q for i,q in self.tracks.items() if stamp-q['seen'] <= 200}
        self.other = self.tracker.update(dict(t_ms=stamp, now_ms=now, scene_checked=True,
                                              opponents=[(*other, 188.)]))
        # Remove corrections already applied since this exposure.
        dx,dy,da = (d+b-a for d,b,a in zip(delta,base,self.corrections))
        if hypot(round(dx),round(dy))>120 or abs(round(da))>149:
            return None
        return round(dx),round(dy),round(da)


class Pilot:
    """Replan after each push. The dense-pile fallback is confined to this simulator."""
    # V6.1 can disable only the lane ranking prior for a paired ablation.
    lane_prior = True
    def __init__(self, cfg, i, golden, emit):
        self.i, self.cfg, self.golden = i, cfg, golden
        self.team = TEAMS[i]
        self.sign = -1 if i == 0 else 1
        self.strategy = cfg.white if i else cfg.red
        self.options = PlanningOptions(depth=cfg.depth)
        self.timing = MecanumTiming(520., .94)
        # Nominal prior, not fitted to the selected disturbance profile.
        self.slip = Slip(.94, .84)
        self.emit = emit
        self.phase = 'start'
        self.kind = ''
        self.route = []
        self.ids = []
        self.retry_at = 0
        self.blocked = None
        self.last_check = None
        self.no_route = 0
        self.failed = {}
        self.goal = None
        self.stats = dict(v5_calls=0, v5=0, sipp=0, sweep=0, spread=0, recover=0, waits=0)
        self.target = None
        self.heading = STARTS[i][2]
        self.start_ms = 0

    def log(self, kind, text):
        self.emit(kind, self.i, text, self.ids.copy())

    def go(self, pose, target, angle, speed):
        x,y,a = pose
        self.target = target
        dx,dy = target[0]-x, target[1]-y
        d = hypot(dx,dy)
        err = remainder(angle-a, tau)
        v = min(speed, 3.5*d, sqrt(960*d))
        if d < 3:
            v = 0
        scale = v/max(.01,d)
        u = (dx*cos(a)+dy*sin(a))*scale
        l = (dy*cos(a)-dx*sin(a))*scale
        return round(u), round(l), round(1000*clip(3.7*err,1.35))

    def _sweep(self, pos, tracks, other, a, now):
        # Set up outside the selected row. Deliberately allow multiple *piece*
        # contacts during the push, never an intentional push against a car.
        s = self.sign
        opts = []
        for q in tracks:
            x,y = p = q['xy']
            if (q['team'] != self.team or planner.in_goal(self.team,p)
                    or abs(y)>795 or x*s < -1010):
                continue
            gy = clip(y, 186)
            goal = (s*1240, gy)
            angle = atan2(gy-y, goal[0]-x)
            c,d = cos(angle),sin(angle)
            behind = 294.
            for r in tracks:
                dx,dy = r['xy'][0]-x,r['xy'][1]-y
                if abs(-d*dx+c*dy)<242 and -(dx*c+dy*d)<780:
                    behind = max(behind, 268.-dx*c-dy*d)
            stage = offset(p,angle,-behind)
            if not planner.legal(stage,196):
                continue
            finish = offset(goal,angle,-168.5)
            if not planner.legal(finish,196):
                continue
            lane = (1. if y*s>140 else .34 if y*s>0 else .15) if self.lane_prior else 1.
            if self.failed.get(q['uid'],0)>now:
                lane *= .07
            if other and planner.distance_to_segment(other[0][:2], stage, finish)<365:
                lane *= .08
            rank = lane*(q['points']**.62)*(1+min(235,abs(y))/245 if self.lane_prior else 1.)
            rank /= 350+dist(stage,pos)+dist(stage,finish)
            opts.append((-rank,q,stage,finish,angle))
        blocks = [(*q['xy'],34.) for q in tracks]
        if other:
            blocks.append(other[0][:3])
        for _,q,stage,finish,angle in sorted(opts,key=lambda q:q[0])[:8]:
            path = planner.astar(pos,stage,blocks,radius=185,yaw=a,timing=self.timing)
            if path:
                return dict(path=path, finish=finish, yaw=angle,
                            planner='sweep', travel_yaw=angle, uid=[q['uid']])
        # A long row can seal off every straight approach. Disperse a short
        # section from outside the pile; the physical result is observed anew.
        for _,q,_,_,_ in sorted(opts,key=lambda z:z[0]):
            x,y = q['xy']
            if abs(x)>920 or abs(y)>500:
                continue
            for side in (s,-s):
                angle = atan2(-side,.72*s)
                for reach in (340,505,680):
                    stage = offset((x,y),angle,-reach)
                    finish = offset((x,y),angle,12)
                    if other and planner.distance_to_segment(other[0][:2],stage,finish)<395:
                        continue
                    path = planner.astar(pos,stage,blocks,radius=185,yaw=a,timing=self.timing)
                    if path:
                        return dict(path=path,finish=finish,yaw=angle,planner='spread',
                                    travel_yaw=angle,uid=[q['uid']])
        return None

    def plan(self, now, pose, obs, left):
        pos = pose[:2]
        tracks = [obs.tracks[k] for k in sorted(obs.tracks)]
        if not tracks or not obs.other:
            self.retry_at = now+300
            return
        plan = None
        if self.strategy != 'sweep':
            self.stats['v5_calls'] += 1
            plan = planner.choose(self.team, pos, tracks, left, obs.other, self.golden,
                                  True, pose[2], options=self.options,
                                  slip=self.slip, timing=self.timing)
            if plan:
                plan['uid'] = [tracks[j]['uid'] for j in plan['indices']]
        if not plan and self.strategy != 'v5':
            plan = self._sweep(pos,tracks,obs.other,pose[2],now)
        if not plan:
            self.no_route += 1
            # If a just-released piece traps the planner's safety circle,
            # make one short low-speed clearance manoeuvre before retrying.
            if self.strategy != 'v5' and any(dist(q['xy'],pos)<243 for q in tracks):
                self.recover(now, pose, obs, '近棋挡住准备路线')
            elif self.strategy != 'v5' and self.no_route >= 3:
                self.no_route = 0
                self.recover(now,pose,obs,'移出堵塞通道')
            else:
                self.retry_at = now+720
                self.phase = 'scan'
            return
        self.no_route = 0
        self.start_ms = now
        self.phase = 'travel'
        self.ids = plan['uid']
        self.orig = [obs.tracks[k]['xy'] for k in self.ids]
        self.kind = plan['planner']
        self.stats[self.kind if self.kind in ('spread','sweep') else 'v5'] += 1
        if self.kind == 'sipp':
            self.stats['sipp'] += 1
        self.goal = plan['finish']
        self.route = list(plan['path'][1:])
        schedule = plan.get('schedule', [(0,0)]*len(plan['path']))
        self.depart = [q[1] for q in schedule[:-1]]
        self.heading, self.travel = plan['yaw'], plan['travel_yaw']
        self.last_check = None
        self.log('plan', {'sipp':'V5 动态规划', 'clearance_astar':'V5 净空路径',
                          'sweep':'开堆推送', 'spread':'侧向分堆'}[self.kind])

    def release(self, now, pose, reason):
        self.log('release', reason)
        for k in self.ids:
            self.failed[k] = now+12500
        self.phase = 'release'
        self.until = now+2400
        self.route = []
        self.goal = offset(pose, self.heading, -266)
        self.goal = (clip(self.goal[0],1230),clip(self.goal[1],735))
        self.last_check = None

    def recover(self, now, pose, obs, reason, *, yield_lane=False):
        self.stats['recover'] += 1
        self.log('recover', reason)
        self.phase = 'recover'
        self.until = now+2000
        self.route = []
        self.heading = pose[2]
        self.blocked = self.last_check = None
        blocks = [(*q['xy'],34.) for q in obs.tracks.values()]
        blocks += [q[:3] for q in obs.other]
        def merit(p):
            gap = min([1500-abs(p[0]),1000-abs(p[1])] +
                      [dist(p,(x,y))-r for x,y,r in blocks])
            swept = min([500]+[planner.distance_to_segment((x,y),pose[:2],p)-r
                              for x,y,r in blocks])
            return min(350,gap) + 4*min(swept,180)
        self.goal = max((offset(pose,i*pi/8,215) for i in range(16)),key=merit)
        if yield_lane and obs.other:
            # Clear the strip perpendicular to the shared approach. A simple
            # alternating back-off avoids two identical controllers oscillating.
            ox,oy = obs.other[0][:2]
            dx,dy = pose[0]-ox,pose[1]-oy
            side = self.sign if abs(dy)<45 else (1 if dy>0 else -1)
            self.goal = (clip(pose[0]+clip(dx*.3,110),1220),clip(pose[1]+side*440,738))
            self.until = now+3500
        for k in self.ids:
            self.failed[k] = now+6000

    def act(self, now, pose, obs, left):
        pos,a = pose[:2],pose[2]
        if self.strategy == 'idle' or obs.last < 0:
            return ZERO
        if self.phase == 'start':
            # Start centres lie outside V5's 205 mm navigation envelope.
            to = (self.sign*1070,self.sign*672)
            if dist(pos,to)>32:
                return self.go(pose,to,self.heading,315)
            self.phase = 'scan'
        if self.phase in ('release','recover'):
            if dist(pos,self.goal)>16 and now < self.until:
                return self.go(pose,self.goal,self.heading,167)
            self.retry_at = now+(1100 if self.phase=='recover' else 180)
            self.phase = 'scan'
            self.goal = self.target = None
            self.ids = []
            self.kind = ''
        if self.phase == 'scan':
            if now >= self.retry_at:
                self.plan(now,pose,obs,left)
            return ZERO
        # Independent close-range yield. A path computed against an old
        # observation is advisory only, including its predicted departure time.
        other = obs.other[0] if obs.other else None
        dest = self.route[0] if self.route else self.goal
        if other and dest:
            ox,oy = other[:2]
            gap = dist(pos,(ox,oy))
            dot = (ox-pos[0])*(dest[0]-pos[0])+(oy-pos[1])*(dest[1]-pos[1])
            if gap < (420 if self.blocked is not None else 378) and dot > 0:
                if self.blocked is None:
                    self.blocked = now
                    self.stats['waits'] += 1
                    self.log('wait','让行')
                yields = self.i == (now//12000)%2
                if now-self.blocked > (360 if yields else 2550):
                    self.recover(now,pose,obs,'对手占道',yield_lane=True)
                self.last_check = None
                return ZERO
        self.blocked = None
        if any(k not in obs.tracks or now-obs.tracks[k]['seen']>180 for k in self.ids):
            self.recover(now,pose,obs,'丢失目标')
            return ZERO
        if not self.last_check:
            self.last_check = now, pos, a
        elif now-self.last_check[0] > 1650:
            _,p,b = self.last_check
            if dist(p,pos)<30 and abs(remainder(a-b,tau)) < .14:
                self.recover(now,pose,obs,'位置停滞')
                return ZERO
            self.last_check = now,pos,a
        if self.phase == 'travel':
            if any(dist(obs.tracks[k]['xy'],p)>85 for k,p in zip(self.ids,self.orig)):
                self.log('replan','目标已移动，重新规划')
                self.phase = 'scan'
                self.route, self.ids, self.goal, self.kind = [],[],None,''
                self.retry_at = now+160
                return ZERO
            while self.route and dist(pos,self.route[0]) < (12 if len(self.route)==1 else 28):
                self.route.pop(0)
                self.depart.pop(0)
            if self.route:
                if (now-self.start_ms)/1000 < self.depart[0]:
                    self.last_check = None
                    return self.go(pose,pos,self.travel,0)
                return self.go(pose,self.route[0],self.travel,336)
            self.phase = 'align'
        if self.phase == 'align':
            if abs(remainder(self.heading-a,tau)) > .035:
                return self.go(pose,pos,self.heading,0)
            self.phase = 'push'
            self.log('push','开始推送')
        if self.phase == 'push':
            if dist(pos,self.goal) < 14 or all(
                planner.in_goal(self.team,obs.tracks[k]['xy'],45) for k in self.ids):
                self.release(now,pose,'到达推送终点')
                return ZERO
            if now-self.start_ms > 25500:
                self.release(now,pose,'本次路线超时')
                return ZERO
            return self.go(pose,self.goal,self.heading,188 if self.kind=='sweep' else 160)
        return ZERO
