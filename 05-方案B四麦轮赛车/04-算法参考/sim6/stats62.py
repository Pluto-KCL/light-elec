"""V6.2 matched, colour-counterbalanced match statistics. No training."""
from collections import Counter
from statistics import mean

from .match62 import PAIRS, LABEL
from .scenarios import DENSE
from .statistics61 import (contrast, group, num, overview, push_stats, ratio)

BASE = {'auto':('auto','auto'), 'flat':('flat','auto')}
MATCHUPS = {**BASE, **PAIRS}
ARMS = {k:LABEL[a]+' 对 '+LABEL[b] for k,(a,b) in MATCHUPS.items()}


def average(values):
    values=list(values)
    return num(mean(values)) if values else None


def unit(teams, key):
    """A sample is one seed, with both colours and all its outcomes kept together."""
    blocks=[]
    for i in range(0,len(teams),2):
        a,b=teams[i:i+2]
        if (a['team'],b['team'])!=(0,1) or a['seed']!=b['seed']:
            raise ValueError('种子与颜色错位')
        blocks.append((a[key]+b[key])/2.)
    return blocks


def difference(a, b, key):
    if len(a)!=len(b) or any(t['seed']!=u['seed'] or t['team']!=u['team']
                              for t,u in zip(a,b,strict=True)):
        raise ValueError('未按种子和颜色成对')
    x,y=unit(a,key),unit(b,key)
    return contrast([p-q for p,q in zip(x,y,strict=True)])


def annotate(rows):
    games={r['case']:r for r in rows}
    if len(games)!=len(rows):
        raise ValueError('重复局次')
    groups=group(rows)
    for teams in groups.values():
        for t in teams:
            r=games[t['case']]
            i=t['team']
            c=r['stats']['controllers'][i]
            t.update(contacts=r['stats']['contacts'], hit=int(r['stats']['contacts']>0),
                     walls=r['stats']['wall_hits'][i],resets=r['stats']['resets'],
                     diverted=c.get('diverted',0), joint=c.get('joint',0),
                     fallback=c.get('fallback',0), wait=t['time'].get('wait',0)/1000,
                     slow_s=c.get('slow_ms',0)/1000,
                     attempts=len(t['actions']),reviewed=int('settle_review_mm' in r))
    return groups


def overlap(actions, pred, actual):
    chosen=sum(len(a['forecast'][pred]) for a in actions)
    realized=sum(len(a[actual]) for a in actions)
    common=sum(len(set(a['forecast'][pred]) & set(a[actual])) for a in actions)
    return dict(predicted=chosen,actual=realized,common=common,
                precision=num(ratio(common,chosen)),recall=num(ratio(common,realized)))


def forecast_quality(items):
    all_actions=[a for a in items if a.get('forecast')]
    out={}
    for key,used in (('all',all_actions),
                     ('dense',[a for a in all_actions if a['near']>=DENSE]),
                     ('loose',[a for a in all_actions if a['near']<DENSE])):
        if not used:
            continue
        residual=[a['forecast']['projected']-a['gain'] for a in used]
        out[key]=dict(n=len(used),moved=overlap(used,'driven','moved'),
                      owned=overlap(used,'own','helped'),wrong=overlap(used,'wrong','wrong'),
                      estimated=average(a['forecast']['projected'] for a in used),
                      achieved=average(a['gain'] for a in used),bias=average(residual),
                      mae=average(abs(x) for x in residual),
                      with_others=sum(len(a['forecast']['own'])>=2 for a in used),
                      realized_multi=sum(len(a['helped'])>=2 for a in used))
    return out


def compare(a,b):
    keys=('sc','opp','diff','win','hit','first_success','first_block','attempts','wait')
    diffs={k:difference(a,b,k) for k in keys}
    diffs.update(up=sum(t['diff']>u['diff'] for t,u in zip(a,b,strict=True)),
                 down=sum(t['diff']<u['diff'] for t,u in zip(a,b,strict=True)),
                 equal=sum(t['diff']==u['diff'] for t,u in zip(a,b,strict=True)))
    return diffs


def arm(teams):
    result=overview(teams)
    attacks=[x for t in teams for x in t['actions'] if x['mode']!='spread']
    later=[x for t in teams for x in t['actions'][1:] if x['mode']!='spread']
    result.update(win=contrast(unit(teams,'win')), diff=contrast(unit(teams,'diff')),
                  hit=contrast(unit(teams,'hit')),
                  mean_contacts=average(t['contacts'] for t in teams),
                  walls=sum(t['walls'] for t in teams),resets=sum(t['resets'] for t in teams),
                  attempts=average(t['attempts'] for t in teams),
                  plans62=sum(t['joint'] for t in teams), fallback=sum(t['fallback'] for t in teams),
                  diverted=sum(t['diverted'] for t in teams),slow_s=average(t['slow_s'] for t in teams),
                  red=average(t['sc'] for t in teams if t['team']==0),
                  white=average(t['sc'] for t in teams if t['team']==1),
                  attack=push_stats(attacks),dense=push_stats([x for x in attacks if x['near']>=DENSE]),
                  later=push_stats(later),dense_later=push_stats([x for x in later if x['near']>=DENSE]),
                  forecast=forecast_quality(attacks))
    return result


def summary(meta,rows):
    groups=annotate(rows)
    result=dict(meta=meta,arms=ARMS,actions=sum(len(r['actions']) for r in rows),
                frames=sum(r['frames'] for r in rows),games=len(rows),
                reviewed={r['case']:r['settle_review_mm'] for r in rows if 'settle_review_mm' in r},
                reasons=dict(Counter(r['reason'] for r in rows)),widths={})
    for w in meta['widths']:
        subsets={v:groups[w,v] for v in meta['variants']}
        if any(len(ts)!=2*meta['n'] for ts in subsets.values()):
            raise ValueError('车局数不完整')
        # Do not describe a head-to-head against flat as a comparison at a fixed auto opponent.
        refs=[('joint',v) for v in subsets if v!='joint' and MATCHUPS[v][1]=='auto']
        refs.append(('flat','auto'))
        diffs={f'{a}-{b}':compare(subsets[a],subsets[b]) for a,b in refs if a in subsets and b in subsets}
        tab=dict(arms={v:arm(ts) for v,ts in subsets.items()},diffs=diffs)
        reviewed={t['block'] for ts in subsets.values() for t in ts if t['reviewed']}
        if reviewed and len(reviewed)<meta['n']:
            trimmed={v:[t for t in ts if t['block'] not in reviewed] for v,ts in subsets.items()}
            tab['sensitivity']=dict(omitted=sorted(reviewed),
                  direct={v:contrast(unit(ts,'diff')) for v,ts in trimmed.items()},
                  adjusted={f'{a}-{b}':difference(trimmed[a],trimmed[b],'diff')
                            for a,b in refs if a in trimmed and b in trimmed})
        result['widths'][str(w)]=tab
    return result
