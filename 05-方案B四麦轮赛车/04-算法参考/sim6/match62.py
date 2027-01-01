"""V6.2 pilots in the unchanged V6.1 physical environment and referee."""
from math import dist

from .agent import Pilot, ZERO
from .measure import MeasuredMatch
from .push62 import Options, choose, closest, meter_approach

PROFILES = {'joint': Options(), 'single': Options(companions=False),
            'static': Options(anticipate=False), 'straight': Options(extra_lines=False),
            'coast': Options()}
PAIRS = {'joint': ('joint','auto'), 'duel': ('joint','flat'),
         'single': ('single','auto'), 'static': ('static','auto'),
         'straight': ('straight','auto'), 'coast': ('coast','auto')}
LABEL = {'auto':'原混合策略', 'flat':'取消侧翼偏好', 'joint':'多棋联合',
         'single':'只看主目标', 'static':'关闭抢道预测', 'straight':'只试原方向',
         'coast':'无提前减速'}


class JointPilot(Pilot):
    def __init__(self, cfg, i, golden, emit, profile='joint'):
        super().__init__(cfg, i, golden, emit)
        self.settings = PROFILES[profile]
        self.safe = profile!='coast'
        self.lane_prior = False
        self.forecast = None
        self.left = 0.
        self.divert_until = 0
        self.stats.update(joint=0, fallback=0, diverted=0, slow_ms=0)

    def plan(self, now, pose, obs, left):
        self.forecast = None
        self.left = left
        super().plan(now, pose, obs, left)

    def _sweep(self, pos, tracks, other, a, now):
        p = choose(self.team, pos, tracks, other[0], a, now, self.failed, self.left,
                   options=self.settings, timing=self.timing, golden=self.golden)
        if p:
            self.forecast = p.pop('forecast')
            self.stats['joint'] += 1
            return p
        # V6.1 flat retains the original dispersal option when no sweep is available.
        self.stats['fallback'] += 1
        return super()._sweep(pos, tracks, other, a, now)

    def act(self, now, pose, obs, left):
        if not obs.other or obs.last < 0 or not 0 <= now-obs.last <= 110:
            return ZERO
        # Recheck the opponent from a fresh observation just before entering a lane.
        # Let the stock close-range yield and recovery dominate inside its guard.
        if (self.settings.anticipate and self.forecast and self.phase=='travel'
                and len(self.route)==1 and self.blocked is None and now>=self.divert_until
                and left>6 and dist(pose[:2],self.route[0])<100.):
            stage = self.route[0]
            o = obs.other[0]
            gap, eta = closest(stage, self.goal, 166., o, dist(pose[:2],stage)/220.)
            if (dist(pose[:2],o[:2])>420 and gap<362 and .12<eta<1.18
                    and len(o)==5 and dist(o[3:],ZERO[:2])>85):
                self.stats['diverted'] += 1
                self.log('replan','预判通道交会，重选推线')
                self.failed[self.ids[0]] = now+2900
                self.phase = 'scan'
                self.route, self.ids, self.goal, self.kind = [], [], None, ''
                self.retry_at = now+200
                self.divert_until = now+3400
                self.forecast = self.last_check = None
                return ZERO
        cmd = super().act(now, pose, obs, left)
        if self.safe and cmd!=ZERO:
            slowed = meter_approach(pose,cmd,obs.other[0])
            if slowed!=cmd and dist(pose[:2],obs.other[0][:2])>=378:
                # Prefer rolling above the stall band when the opponent is receding.
                toward = obs.other[0]
                vx,vy=toward[3:5] if len(toward)==5 else ZERO[:2]
                if (toward[0]-pose[0])*vx+(toward[1]-pose[1])*vy>=0:
                    slowed=tuple(round(.68*v+.32*w) for v,w in zip(slowed,cmd))
            self.stats['slow_ms'] += 20*(slowed!=cmd)
            cmd = slowed
        return cmd


class JointMatch(MeasuredMatch):
    def __init__(self, base, dll, width, variant, side):
        super().__init__(base, dll, width, 'auto', side)
        self.experiment = variant
        pair = PAIRS[variant]
        self.pair = pair if side==0 else pair[::-1]

    def controllers(self):
        super().controllers()
        for i,profile in enumerate(self.pair):
            if profile=='flat':
                self.pilots[i].lane_prior = False
            elif profile in PROFILES:
                self.pilots[i] = JointPilot(self.cfg,i,self.rnd>0,self.emit,profile)

    def emit(self, kind, team, note, ids=None):
        info = None
        if team is not None and kind in ('plan','push'):
            info = getattr(self.pilots[team],'forecast',None)
            if info:
                note = ('联合选线' if kind=='plan' else '联合起推')+f" · 预计己棋 {len(info['own'])} 枚"
        super().emit(kind,team,note,ids)
        if info:
            self.events[-1]['forecast'] = info
            if not self.rnd and kind=='push':
                self.active[team].row['forecast'] = info

    def summary(self, data):
        return dict(super().summary(data), variant=self.experiment, pair=list(self.pair))

    def run(self):
        data = super().run()
        data.update(version='V6.2')
        data['case'].update(variant=self.experiment, pair=list(self.pair),
                            description=LABEL[self.pair[self.side]])
        return data
