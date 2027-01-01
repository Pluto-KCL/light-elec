"""Offline V7.0 participant. The other pilot keeps the unmodified V6.1/6.2 code."""
from dataclasses import replace
from math import dist
from .agent import ZERO
from .match62 import JointPilot, LABEL
from .measure import MeasuredMatch
from .decision70 import Search, choose, horizon, near_opening
from .escape70 import exit_goal


PROFILES={'v7':Search(),'greedy':Search(depth=1),'deep':Search(depth=4),'frozen':Search(),
          'nominal':Search(execution=False),'plain':Search()}
# A row contains a single observation of the listed contender, except 'auto'.
PAIRS={'joint':('joint','auto'), 'v7':('v7','auto'), 'duel7':('v7','joint'),
       'greedy':('greedy','auto'), 'deep':('deep','auto'),
       'flat7':('v7','flat'), 'duel':('joint','flat'),
       'greedy7':('v7','greedy'), 'deep7':('v7','deep'),
       'frozen':('frozen','auto'),'freeze7':('frozen','joint'),
       'nominal':('nominal','auto'),'plain':('plain','auto')}
NAMES={**LABEL, 'v7':'期望得分 · 动态深度', 'greedy':'期望得分 · 单推',
       'deep':'期望得分 · 固定四层','frozen':'关闭开局复选',
       'nominal':'关闭执行概率折减','plain':'关闭补充准备点和脱困搜索'}


def flank_possible(other):
    # Only a lateral pass offers enough space to reconsider both lines.
    y=other[1]+(max(-90.,min(90.,.36*other[4])) if len(other)==5 else 0.)
    return 115.<abs(y)<450.


class ExpectedPilot(JointPilot):
    def __init__(self,cfg,i,golden,emit,profile='v7'):
        super().__init__(cfg,i,golden,emit)
        self.search=PROFILES[profile]
        self.escape=profile!='plain'
        self.rechecked=profile=='frozen'
        self.refresh=False
        self.trail=[]
        self.stats.update(pocket=0,exit_moves=0,exit_depth=0)
        self.stats.update(ev=0,ev_nodes=0,ev_changed=0,ev_retry=0,rechecks=0,
                          depth1=0,depth2=0,depth3=0,depth4=0)

    def act(self,now,pose,obs,left):
        # The approach around the pile can take seven seconds. Use a fresh
        # observation once before entering the opening lane, never during a push.
        if (not self.rechecked and not self.golden and self.phase=='travel'
            and len(self.route)==1 and self.forecast and self.forecast.get('opening')
            and obs.other and 0<=obs.last<=now and now-obs.last<=110 and left>90
            and self.blocked is None and dist(pose[:2],self.route[0])<105
            and flank_possible(obs.other[0])
            and 190<self.sign*obs.other[0][0]<790 and abs(obs.other[0][1])<530
            and dist(pose[:2],obs.other[0][:2])>485 and near_opening(obs.tracks.values())):
            self.stats['rechecks']+=1
            self.rechecked=self.refresh=True
            self.log('replan','临近推线，按最新对手位置复选')
            self.route,self.ids,self.goal,self.kind=[],[],None,''
            self.phase='scan'
            self.plan(now,pose,obs,left)
            self.refresh=False
            return ZERO
        return super().act(now,pose,obs,left)

    def plan(self,now,pose,obs,left):
        # The clearance planner remains the first choice when it finds a safe
        # isolated lane. Respect its native depth limit of three.
        tracks=tuple(obs.tracks.values())
        n=sum(q['team']==self.team for q in tracks)
        cap,_=horizon(left,n,opening=near_opening(tracks),golden=self.golden,
                      forced=self.search.depth)
        self.options=replace(self.options,depth=min(3,cap))
        super().plan(now,pose,obs,left)
        if self.phase=='travel':
            self.trail.clear()

    def recover(self,now,pose,obs,reason,*,yield_lane=False):
        super().recover(now,pose,obs,reason,yield_lane=yield_lane)
        if (not self.escape or yield_lane or reason not in ('近棋挡住准备路线','移出堵塞通道')
                or not obs.other or self.left<4.):
            return
        alt=exit_goal(self.team,pose[:2],list(obs.tracks.values()),obs.other[0],
                      self.trail,self.left)
        self.trail=(self.trail+[pose[:2]])[-5:]
        if alt:
            self.goal,depth=alt
            self.stats['exit_moves']+=1
            self.stats['exit_depth']+=depth
            self.until=now+2400

    def _sweep(self,pos,tracks,other,a,now):
        trace={}
        p=choose(self.team,pos,tracks,other[0],a,now,self.failed,self.left,
                 settings=self.search,timing=self.timing,golden=self.golden,trace=trace,
                 refresh=self.refresh)
        self.stats['ev_nodes']+=trace.get('expanded',0)
        if not p and self.escape and not self.refresh and self.left>4.:
            trace={}
            p=choose(self.team,pos,tracks,other[0],a,now,self.failed,self.left,
                     settings=self.search,timing=self.timing,golden=self.golden,
                     trace=trace,pockets=True)
            self.stats['ev_nodes']+=trace.get('expanded',0)
            self.stats['pocket']+=int(bool(p))
        if not p:
            # Same recovery policy and fallback as V6.2. Never invent a forecast
            # for an independent V5, V6.2 or dispersal action.
            self.stats['ev_retry']+=1
            return super()._sweep(pos,tracks,other,a,now)
        self.forecast=f=p.pop('forecast')
        self.stats['ev']+=1
        self.stats['depth'+str(f['depth'])]+=1
        self.stats['ev_changed']+=f['changed']
        return p


class ExpectedMatch(MeasuredMatch):
    def __init__(self,base,dll,width,variant,side):
        super().__init__(base,dll,width,'auto',side)
        self.experiment=variant
        pair=PAIRS[variant]
        self.pair=pair if side==0 else pair[::-1]

    def controllers(self):
        super().controllers()
        for i,profile in enumerate(self.pair):
            if profile=='flat':
                self.pilots[i].lane_prior=False
            elif profile=='joint':
                self.pilots[i]=JointPilot(self.cfg,i,self.rnd>0,self.emit)
            elif profile in PROFILES:
                self.pilots[i]=ExpectedPilot(self.cfg,i,self.rnd>0,self.emit,profile)

    def emit(self,kind,team,note,ids=None):
        f=None
        if team is not None and kind in ('plan','push'):
            f=getattr(self.pilots[team],'forecast',None)
            if f and 'expected' in f:
                name='选线' if kind=='plan' else '起推'
                val=f"{f['expected']:.1%}" if self.rnd else f"{f['expected']:.2f} 分"
                note=f"{name} · 预计 {val} · 搜索 {f['depth']} 层"
            elif f:
                note='V6.2 联合'+('选线' if kind=='plan' else '起推')
        super().emit(kind,team,note,ids)
        if f:
            self.events[-1]['forecast']=f
            if not self.rnd and kind=='push':
                self.active[team].row['forecast']=f

    def summary(self,data):
        return dict(super().summary(data),variant=self.experiment,pair=list(self.pair))

    def run(self):
        data=super().run()
        data.update(version='V7.0')
        data['case'].update(variant=self.experiment,pair=list(self.pair),
                            description=NAMES[self.pair[self.side]])
        return data
