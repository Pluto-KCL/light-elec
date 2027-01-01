"""V7.1 pilots, offline observations and independent forecast scoring."""
from math import dist
from intent71 import Behavior, HORIZONS, LABELS
from .agent import ZERO
from .clear71 import clearance
from .contest71 import reserve, retain, stake, availability
from .guard70 import GuardPilot, NAMES as BASE_NAMES
from .match70 import ExpectedMatch
from .measure import MeasuredMatch
from .push62 import opponent_at

NAMES = {**BASE_NAMES,'rival':'V7.1 行为预测与竞争决策','safe':'只留退路',
         'pace':'不折减受争抢棋子','hold':'只保留在推棋子','fixed':'固定等待与匀速避让'}
NEW = {'rival','fixed','safe','hold','pace'}
PAIRS = {'rival':('rival','auto'), 'rival62':('rival','joint'),
         'head':('rival','guard'), 'rival1':('rival','greedy'),
         'rivalFlat':('rival','flat'), 'safe':('safe','auto'),
         'hold':('hold','auto'), 'fixed':('fixed','auto'),
         'fixed62':('fixed','joint'), 'fixedHead':('fixed','guard'),
         'pace':('pace','auto'),'pace62':('pace','joint'),'paceHead':('pace','guard'),
         'mirror':('rival','rival')}


class ContestPilot(GuardPilot):
    def __init__(self, cfg, i, golden, emit, profile='rival', samples=None):
        super().__init__(cfg,i,golden,emit)
        self.behavior = Behavior(self.team)
        self.intent = None
        self.profile = profile
        self.samples = samples
        self.hold_until = self.pause_since = None
        self.held_at = -1
        self.stall_origin = None
        self.stats.update(observed=0, predicted=0, reserve_ms=0, retain_ms=0,
                          holds=0, saved_push=0, stalled_holds=0, contested=0, contest_plans=0, exposed_anchor=0, evade=0)
        self.evade_after=0

    def _sweep(self,pos,tracks,other,a,now):
        cuts={}
        if self.profile=='rival' and not self.golden:
            tracks,cuts=availability(self.team,pos,tracks,self.intent,now)
        plan=super()._sweep(pos,tracks,other,a,now)
        if cuts:
            self.stats['contested']+=len(cuts)
            if plan and self.forecast and 'expected' in self.forecast:
                self.stats['contest_plans']+=1
                self.stats['exposed_anchor']+=int(plan['uid'][0] in cuts)
                self.forecast.update(contested=sorted(cuts.items()),intent=self.intent.mode)
        return plan

    def update(self, now, obs):
        tracker = getattr(obs,'tracker',None)
        reports = getattr(tracker,'report',()) if len(obs.other)==1 else ()
        self.intent = p = self.behavior.update(now,obs.last,reports,obs.tracks.values())
        if now%200 or self.golden:
            return
        self.stats['observed']+=1
        if p is None:
            return
        self.stats['predicted']+=1
        if self.samples is not None:
            other = obs.other[0]
            self.samples.append(dict(t=now, mode=p.mode, confidence=round(p.confidence,3),
                xy=list(other[:2]), forecasts=[p.point(t/1000.) for t in HORIZONS],
                baseline=[opponent_at(other,t/1000.) for t in HORIZONS]))

    def act(self, now, pose, obs, left):
        self.update(now,obs)
        self.remaining = left
        if not obs.other or not 0<=obs.last<=now or now-obs.last>110:
            self.hold_until = self.pause_since = self.stall_origin = None
            return ZERO
        if self.hold_until is not None:
            if (self.intent and now<self.hold_until and self.phase=='push'
                    and self.blocked is not None and left>3
                    and dist(pose[:2],self.intent.xy)>=350
                    and (self.profile=='fixed' or self.intent.closing(pose)<=45)
                    and all(k in obs.tracks and now-obs.tracks[k]['seen']<=180 for k in self.ids)):
                dest = self.goal
                other = obs.other[0]
                dot = sum((dest[j]-pose[j])*(other[j]-pose[j]) for j in range(2))
                stalled=self.stall_origin is not None
                if (stalled and dist(other[:2],self.stall_origin)<83 or
                        dist(pose[:2],other[:2])<420 and dot>0):
                    self.stats['retain_ms']+=20
                    return ZERO
            self.hold_until=None
            if self.stall_origin is not None:
                moved=dist(obs.other[0][:2],self.stall_origin)
                self.stall_origin=None
                if moved<50 or not self.intent:
                    self.recover(now,pose,obs,'位置停滞')
                    return ZERO
                self.last_check=None
        if (self.profile in ('rival','pace','safe') and self.intent and not self.golden
                and obs.last==self.intent.stamp and now>=self.evade_after and left>1.5):
            free=clearance(pose,self.intent,obs.tracks.values(),self.phase,self.goal)
            if free is not None:
                self.recover(now,pose,obs,'预测交会，提前退出通道',yield_lane=True)
                self.goal=free
                self.until=now+1580
                self.evade_after=now+2700
                self.stats['evade']+=1
                return ZERO
        cmd=super().act(now,pose,obs,left)
        if self.pause_since is not None and (self.phase!='push' or self.blocked is None):
            if self.phase=='push' and cmd[:2]!=(0,0):
                self.stats['saved_push']+=1
            self.pause_since=None
        if self.profile!='hold' and not self.golden:
            slower=reserve(pose,cmd,obs.other[0],self.intent,self.phase,
                           fixed=self.profile=='fixed')
            self.stats['reserve_ms']+=20*int(slower!=cmd)
            cmd=slower
        return cmd

    def recover(self, now, pose, obs, reason, *, yield_lane=False):
        # When the line is valuable and the rival is stopping or clearing, a
        # brief stationary observation can save the entire approach. Recheck
        # the hard guard on every resumption. Only one extension per push.
        stalled = reason=='位置停滞'
        if (self.phase=='push' and (stalled or yield_lane) and self.intent
                and self.profile!='safe' and not self.golden and self.held_at!=self.start_ms
                and all(k in obs.tracks and now-obs.tracks[k]['seen']<=180 for k in self.ids)):
            value=stake(self.team,pose,self.heading,obs.tracks.values(),now)
            ms=retain(pose,self.intent,value,self.remaining,stalled=stalled)
            if self.profile=='fixed':
                ms=(1120 if stalled else 2200) if (value>=1.5 and self.remaining>=5
                    and 352<=dist(pose[:2],self.intent.xy)<615) else 0
            start=now if self.blocked is None else self.blocked
            if ms>now-start:
                self.held_at=self.start_ms
                self.pause_since=now
                self.blocked=start
                self.hold_until=start+ms
                self.stall_origin=self.intent.xy if stalled else None
                self.stats['holds']+=1
                self.stats['stalled_holds']+=int(stalled)
                self.log('watch',f'{LABELS[self.intent.mode]} · 保留当前推线，停车观察至多 {self.hold_until-now} ms')
                return
        self.stall_origin=self.hold_until=self.pause_since=None
        super().recover(now,pose,obs,reason,yield_lane=yield_lane)


def assess(samples,data,side):
    """Score after the game. An epoch change invalidates all crossing forecasts."""
    frames={f['t']:f['cars'][1-side]['p'][:2] for f in data['frames'] if not f['round']}
    resets=[e['t'] for e in data['events'] if not e['round'] and e['kind']=='reset']
    scores={}
    for sample in samples:
        t=sample['t']
        group=scores.setdefault(sample['mode'],[[0,0.,0.] for _ in HORIZONS])
        for j,h in enumerate(HORIZONS):
            if t+h not in frames or any(t<r<=t+h for r in resets):
                continue
            target=frames[t+h]
            group[j][0]+=1
            group[j][1]+=dist(sample['forecasts'][j],target)
            group[j][2]+=dist(sample['baseline'][j],target)
    return {k:[[n,round(x,3),round(y,3)] for n,x,y in v] for k,v in scores.items()}


class ContestMatch(ExpectedMatch):
    def __init__(self,base,dll,width,variant,side):
        MeasuredMatch.__init__(self,base,dll,width,'auto',side)
        self.experiment=variant
        self.pair=PAIRS[variant][::1 if side==0 else -1]
        self.samples=[]

    def controllers(self):
        super().controllers()
        for i,name in enumerate(self.pair):
            if name in NEW:
                self.pilots[i]=ContestPilot(self.cfg,i,self.rnd>0,self.emit,name,
                               self.samples if self.side==i and not self.rnd else None)
            elif name=='guard':
                self.pilots[i]=GuardPilot(self.cfg,i,self.rnd>0,self.emit)

    def run(self):
        data=MeasuredMatch.run(self)
        data.update(version='V7.1',predictions=self.samples)
        data['case'].update(variant=self.experiment,pair=list(self.pair),
                            description=NAMES[self.pair[self.side]])
        return data

    def summary(self,data):
        return dict(super().summary(data),errors=assess(self.samples,data,self.side))
