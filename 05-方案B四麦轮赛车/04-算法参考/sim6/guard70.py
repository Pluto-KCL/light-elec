"""V7.0 guarded look-ahead. Layer on the frozen first trial without changing it.

Only observations that were available to choose() enter the comparison.
The second search, if needed, sees exactly the same pose, obstacles and clock.
"""
from math import dist
from .decision70 import Search, choose as original
from .match62 import JointPilot
from .match70 import ExpectedPilot,ExpectedMatch,PAIRS as BASE,NAMES as BASE_NAMES

ALIASES={'guard':'v7','guard62':'duel7','guard1':'greedy7','guardFlat':'flat7'}
PAIRS={**BASE,**{k:('guard',BASE[base][1]) for k,base in ALIASES.items()}}
NAMES={**BASE_NAMES,'guard':'期望得分 · 受限改选'}
DYNAMIC=Search(beam=4,branches=3,nodes=42)
ONE=Search(depth=1)


def rate(f):
    return (f['net']-f['exposure'])/(7.+f['duration_s'])


def path_mm(p):
    return sum(dist(a,b) for a,b in zip(p['path'],p['path'][1:]))


def veto(proposed,now):
    """A reason to keep the immediate choice, or '' for an admissible change."""
    f=proposed['forecast']
    g=now['forecast']
    if len(f['sequence'])<2 or f['sequence'][1]['reach']<.58:
        return 'reach'
    if f['sequence'][1]['uid'] in f['driven']:
        return 'moved'
    if f['net'] < g['net']-min(.25,.03*max(0.,g['net'])):
        return 'points'
    if rate(f)<.965*rate(g):
        return 'time'
    if f['p_hit']<g['p_hit']-.04 or f['risk']>g['risk']+.05:
        return 'risk'
    if path_mm(proposed)>path_mm(now)+220.:
        return 'detour'
    return ''


def choose(team,pos,tracks,opponent,yaw,now,failed,left,*,trace=None,**kwargs):
    """Compare the feasible look-ahead winner with the feasible one-step line."""
    args=(team,pos,tracks,opponent,yaw,now,failed,left)
    m={}
    plan=original(*args,settings=DYNAMIC,trace=m,**kwargs)
    if trace is not None:
        trace.update(m)
    if not plan:
        return None
    f=plan['forecast']
    f.update(guard='same',extra_nodes=0)
    if f['depth']==1 or (not f['changed'] and f['search_rank']==1):
        return plan
    extra={}
    one=original(*args,settings=ONE,trace=extra,**kwargs)
    count=extra.get('expanded',0)
    f['extra_nodes']=count
    f['expanded']+=count
    if trace is not None:
        trace['expanded']=f['expanded']
    if one is None:
        # Both passes share the same root set. Never replace a reachable
        # candidate with an unreachable proposal.
        f.update(guard='only_route',changed=False)
        return plan
    g=one['forecast']
    f['greedy_uid']=g['anchor']
    if (plan['uid'],plan['finish'],plan['path'])==(one['uid'],one['finish'],one['path']):
        f['changed']=False
        return plan
    reason=veto(plan,one)
    if not reason and f['search_rank']==1:
        f.update(guard='allow',changed=True,alternative=g['anchor'],
                 alt_expected=g['expected'],alt_rate=round(rate(g),7))
        return plan
    # Keep the actual reached depth of the search. Only the executable first
    # push from the one-step pass survives. No preview credit is carried over.
    g.update(guard=reason or 'reachable',changed=False,greedy_uid=g['anchor'],
             alternative=f['anchor'],alt_expected=f['expected'],alt_rate=round(rate(f),7),
             cap=f['cap'],depth=f['depth'],reason=f['reason'],expanded=f['expanded'],
             extra_nodes=count)
    return one


class GuardPilot(ExpectedPilot):
    """Same safety interlocks, V5 clearances, recheck and V6.2 fallback."""
    def _sweep(self,pos,tracks,other,a,now):
        for pocket in (False,True):
            if pocket and (not self.escape or self.refresh or self.left<=4.):
                break
            trace={}
            p=choose(self.team,pos,tracks,other[0],a,now,self.failed,self.left,
                     timing=self.timing,golden=self.golden,trace=trace,
                     refresh=self.refresh,pockets=pocket)
            self.stats['ev_nodes']+=trace.get('expanded',0)
            if p:
                self.stats['pocket']+=int(pocket)
                self.forecast=f=p.pop('forecast')
                self.stats['ev']+=1
                self.stats['depth'+str(f['depth'])]+=1
                self.stats['ev_changed']+=f['changed']
                return p
        self.stats['ev_retry']+=1
        return JointPilot._sweep(self,pos,tracks,other,a,now)


class GuardMatch(ExpectedMatch):
    """Replace only the challenger, keeping the V7.0 reference opponents intact."""
    def controllers(self):
        super().controllers()
        i=self.side
        self.pilots[i]=GuardPilot(self.cfg,i,self.rnd>0,self.emit)
