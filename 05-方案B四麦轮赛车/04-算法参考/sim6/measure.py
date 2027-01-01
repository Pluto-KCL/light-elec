"""V6.1 observational hooks. All decisions still receive only V6 synthetic observations."""
from collections import Counter
from dataclasses import asdict
from math import dist

from planner import in_goal
from .rules import PIECES, STEP, TEAMS, valid_ids
from .engine import Match
from .world import World, PUCK
from .scenarios import (board, geometry, neighbours, component, matchup, MOVE_MM,
                        TAIL_MS, NAMES)


class ObservedWorld(World):
    """Read contact topology without changing impulses, filters or collision types."""
    def __init__(self, cfg, rnd, points, after_step):
        super().__init__(cfg,rnd,positions=points)
        self.after_step = after_step
        self.links = [set() for _ in self.pucks]
        self.faces = [set(),set()]
        self.space.on_collision(PUCK,PUCK,begin=self._join,separate=self._split)

    def _join(self, arb, space, data):
        i,j = (self.by_body[s.body] for s in arb.shapes)
        self.links[i].add(j)
        self.links[j].add(i)

    def _split(self, arb, space, data):
        if arb.is_removal:  # teardown, never a live puck separation
            return
        i,j = (self.by_body[s.body] for s in arb.shapes)
        self.links[i].discard(j)
        self.links[j].discard(i)

    def _touch(self, arb, space, data):
        car,disk = arb.shapes
        i,k = self.cars.index(car.body),self.by_body[disk.body]
        self.contacts[i].add(k)
        # Only B03 beam and wings start at x >= 131 mm in the car frame.
        if car in self.bar:
            self.faces[i].add(k)

    def step(self, twists):
        self.faces[0].clear()
        self.faces[1].clear()
        if not hasattr(self,'bar'):
            self.bar = {s for b in self.cars for s in b.shapes
                        if min(v.x for v in s.get_vertices()) >= 130.99}
        super().step(twists)
        self.after_step()

    def reset_cars(self):
        good = super().reset_cars()
        if good and hasattr(self,'bar'):
            del self.bar
        return good


def connected(seeds,links):
    """Contemporaneous contact chain, not a union of unrelated past collisions."""
    found = set(seeds)
    pending = list(found)
    while pending:
        for v in links[pending.pop()]:
            if v not in found:
                found.add(v)
                pending.append(v)
    return found


def points(ids):
    return sum(PIECES[k][2] for k in ids)


def packed(ids):
    return sorted(ids)


class Attempt:
    def __init__(self, world, t, i, ids, mode, planned):
        self.i,self.ids,self.t = i,set(ids),t
        self.start = world.xy()
        self.before = valid_ids(self.start)
        self.end = None
        self.reason = ''
        self.linked,self.direct,self.front,self.rival = (set() for _ in range(4))
        self.seen_ms = self.contact_ms = self.pause_ms = 0
        self.first_ms = None
        self.row = dict(team=i,mode=mode,targets=packed(ids),plan_ms=planned,start_ms=t,
                        near=len(neighbours(self.start,ids)),cluster=len(component(self.start,ids)),
                        target_points=points(ids),target_y=round(self.start[ids[0]][1],2))

    def observe(self,world,chains,t,waiting):
        i = self.i
        now = chains[i]
        self.linked.update(now)
        self.direct.update(world.contacts[i])
        self.front.update(world.faces[i])
        self.rival.update(chains[1-i])
        if self.end is None:
            self.contact_ms += STEP * bool(world.contacts[i])
            self.seen_ms += STEP * bool(now & self.ids)
            self.pause_ms += STEP * waiting
        if self.first_ms is None and now:
            self.first_ms = t-self.t

    def stop(self,t,reason):
        if self.end is None:
            self.end,self.reason = t,reason

    def finish(self,xy,t):
        self.stop(t,'终场')
        owner = TEAMS[self.i]
        after = valid_ids(xy)
        own = {k for k in range(32) if PIECES[k][0]==self.i}
        moved = {k for k in self.linked if dist(self.start[k],xy[k])>=MOVE_MM}
        new = (after-self.before)&own
        helped = new & moved
        wrong = {k for k in moved-own if in_goal(owner,xy[k]) and not in_goal(owner,self.start[k])}
        lost = (self.before-after)&own
        target = self.ids & helped
        # Record competing contact explicitly. Do not assume the last toucher scored.
        ambiguous = helped & self.rival
        signed = 1 if self.i else -1
        progress = sum((xy[k][0]-self.start[k][0])*signed for k in self.ids)/len(self.ids)
        self.row.update(stop_ms=self.end,check_ms=t,exit=self.reason,wait_ms=self.pause_ms,
                        contact_ms=self.contact_ms,linked_target_ms=self.seen_ms,first_ms=self.first_ms,
                        front=packed(self.front),touch=packed(self.direct),linked=packed(self.linked),
                        moved=packed(moved),new=packed(new),helped=packed(helped),
                        target=packed(target),wrong=packed(wrong),lost=packed(lost),
                        shared=packed(ambiguous),rival_contact=packed(self.linked & self.rival),
                        gain=points(helped),clean_gain=points(helped-ambiguous),
                        board_delta=points(new)-points(lost),progress=round(progress,2),
                        carried_other=len(moved-own),goal_other=points((after-self.before)-own))
        return self.row


class MeasuredMatch(Match):
    """Record regular-time pushes only. Tie-break outcomes are kept separately."""
    def __init__(self, base, dll, width, variant, side):
        self.width,self.variant,self.side = width,variant,side
        super().__init__(matchup(base,variant,side),dll)
        self.active = [None,None]
        self.planned = [0,0]
        self.actions = []
        self.elapsed = [Counter(),Counter()]

    def world_factory(self,cfg,rnd):
        pts = board(cfg.seed,self.width,rnd)
        if rnd:
            return World(cfg,rnd,positions=pts)
        return ObservedWorld(cfg,rnd,pts,self.tick)

    def controllers(self):
        super().controllers()
        if self.variant=='flat':
            self.pilots[self.side].lane_prior = False

    def close(self,i,t):
        a = self.active[i]
        if a is not None:
            self.actions.append(a.finish(self.world.xy(),t))
            self.active[i] = None

    def emit(self,kind,team,note,ids=None):
        if not self.rnd:
            if kind=='plan':
                self.close(team,self.ms)
                self.planned[team] = self.ms
            elif kind=='push':
                if self.active[team] is not None:
                    raise AssertionError('overlapping pushes')
                self.active[team] = Attempt(self.world,self.ms,team,ids,
                                            self.pilots[team].kind,self.planned[team])
            elif kind in ('recover','release','halt') and self.active[team]:
                self.active[team].stop(self.ms,note)
            elif kind in ('reset','end','review'):
                for i in range(2):
                    if self.active[i]:
                        self.active[i].stop(self.ms,'终场' if kind=='end' else note)
                        self.close(i,self.ms)
        super().emit(kind,team,note,ids)

    def tick(self):
        t = self.ms+STEP
        w = self.world
        if self.active[0] or self.active[1]:
            chains = [connected(s,w.links) if s else set() for s in w.contacts]
        for i in (0,1):
            p = self.pilots[i]
            phase = 'halt' if not self.drives[i].armed else 'wait' if p.blocked is not None else p.phase
            self.elapsed[i][phase] += STEP
            a = self.active[i]
            if a:
                a.observe(w,chains,t,phase=='wait')
                if a.end is not None and t-a.end>=TAIL_MS and t<120000:
                    self.close(i,t)

    def summary(self,data):
        reg = data['rounds'][0]
        last = next(f for f in data['frames'] if not f['round'] and f['end'])
        valid = set(last['valid'])
        events = [e for e in data['events'] if not e['round']]
        teams = []
        for i in (0,1):
            seen = set()
            for a in self.actions:
                if a['team']==i:
                    a['held'] = packed(valid.intersection(a['helped']))
                    a['held_points'] = points(a['held'])
                    seen.update(a['held'])
            log = [e for e in events if e['team']==i]
            goals = [e['t'] for e in log if e['kind']=='goal']
            teams.append(dict(time=dict(self.elapsed[i]),first_goal_ms=min(goals,default=None),
                              entries=len(goals),exits=sum(e['kind']=='out' for e in log),
                              plans=sum(e['kind']=='plan' for e in log),
                              replans=sum(e['kind']=='replan' for e in log),
                              held_unique=points(seen),halt=any(e['kind']=='halt' for e in log)))
        return dict(config=asdict(self.cfg),drive=data['drive'],width=self.width,
                    variant=self.variant,side=self.side,geometry=geometry(board(self.cfg.seed,self.width),self.width),
                    score=reg['score'],duration=reg['ms'],winner=data['winner'],reason=data['reason'],
                    rounds=len(data['rounds']),frames=len(data['frames']),stats=reg['stats'],
                    teams=teams,actions=sorted(self.actions,key=lambda a:(a['start_ms'],a['team'])))

    def run(self):
        data = super().run()
        data.update(version='V6.1',case=dict(width=self.width,variant=self.variant,
                    side=self.side,description=NAMES[self.variant]))
        return data
