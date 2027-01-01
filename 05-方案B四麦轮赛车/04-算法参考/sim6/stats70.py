"""Paired, colour-balanced V7.0 analysis. No fitting or policy updates."""
from collections import Counter
from statistics import mean
from .guard70 import PAIRS
from .rules import PIECES
from .statistics61 import num, contrast, ratio, push_stats
from .stats62 import annotate, average, compare, difference, unit
from .scenarios import DENSE


def records(rows):
    games={row['case']:row for row in rows}
    if len(games)!=len(rows):
        raise ValueError('重复场次')
    groups=annotate(rows)
    for (w,v),ts in groups.items():
        for t in ts:
            g=games[t['case']]
            i=t['team']
            if (g['pair'][i],g['pair'][1-i])!=PAIRS[v]:
                raise ValueError('对阵分组错误')
            ctrl=g['stats']['controllers'][i]
            actions=t['actions']
            ev=[a for a in actions if 'expected' in a.get('forecast',{})]
            dense=[a for a in actions[1:] if a['mode']!='spread' and a['near']>=DENSE]
            held={k for a in actions for k in a['held']}
            t.update(ev=ev,covered=len(ev),nodes=ctrl.get('ev_nodes',0),
                     scan_recover=(t['time'].get('recover',0)+t['time'].get('scan',0))/1000.,
                     extra=ctrl.get('pocket',0),escape=ctrl.get('exit_moves',0),
                     leader=int(any(PIECES[k][2]==10 for k in held)),
                     took_lead=int(bool(actions) and any(PIECES[k][2]==10 for k in actions[0]['targets'])),
                     active=ctrl.get('ev',0),rescans=ctrl.get('rechecks',0),
                     changed=ctrl.get('ev_changed',0),
                     dense=dense,first_stuck=int(bool(actions) and actions[0]['exit']=='位置停滞'),
                     first_start=actions[0]['start_ms'] if actions else None,
                     dense_points=sum(a['gain'] for a in dense),
                     dense_multi=sum(len(a['helped'])>=2 for a in dense),
                     n_dense=len(dense),n_multi=sum(len(a['helped'])>=2 for a in actions))
    return groups


def errors(a):
    g=a['gain']
    f=a['forecast']
    pred=f['expected']
    return (pred,f['projected'],g,pred-g,abs(pred-g),abs(f['projected']-g),
            f['p_hit'],int(g>0),(f['p_hit']-int(g>0))**2,
            f['p_finish'],int(a['exit']=='到达推送终点'))


METRICS=('expected','raw','gain','bias','mae','raw_mae','probability','rate','brier',
         'p_finish','finish')


def quality(ts,which):
    # Error comparisons use identical executed actions and all pushes of a seed.
    samples=[]
    per=[]
    for t in ts:
        items=[errors(a) for i,a in enumerate(t['actions'])
               if 'expected' in a.get('forecast',{}) and which(i,a)]
        samples.extend(items)
        per.append((sum(r[4]-r[5] for r in items),len(items)))
    if not samples:
        return None
    blocks=[(a+b,n+m) for (a,n),(b,m) in zip(per[::2],per[1::2],strict=True)]
    return dict(n=len(samples),**dict(zip(METRICS,map(average,zip(*samples)),strict=True)),
                mae_change=contrast(blocks,proportion=True))


TIME_BANDS=((49,121,'≥49 秒'),(32,49,'32 至 <49 秒'),(17,32,'17 至 <32 秒'),
            (0,17,'<17 秒'))


def followup(ts):
    """Descriptive checks. A changed target can be correct after a re-observation."""
    data=[]
    for t in ts:
        actions=t['actions']
        for j,a in enumerate(actions):
            f=a.get('forecast',{})
            if 'sequence' not in f:
                continue
            nxt=actions[j+1] if j+1<len(actions) else None
            preview=f['sequence'][1]['uid'] if len(f['sequence'])>1 else None
            checked=preview is not None and nxt is not None
            data.append(((120000-a['plan_ms'])/1000.,f,preview is not None,
                         checked,checked and preview in nxt['targets'],
                         preview is not None and preview in a['helped']))
    def group(lo,hi,label):
        items=[x for x in data if lo<=x[0]<hi]
        if not items:
            return None
        n=len(items)
        npreview,checked,same,entered=(sum(x[i] for x in items) for i in range(2,6))
        return dict(label=label,n=n,depth=average(x[1]['depth'] for x in items),
                    changed=sum(x[1]['changed'] for x in items),preview=npreview,checked=checked,
                    same=same,entered=entered,share=num(ratio(same,checked)))
    return [row for band in ((0,121,'合计'),*TIME_BANDS) if (row:=group(*band))]


def arm(ts):
    ev=[a['forecast'] for t in ts for a in t['ev']]
    dense=push_stats([a for t in ts for a in t['dense']])
    def avg(key):
        return average(t[key] for t in ts)
    def ci(key):
        return contrast(unit(ts,key))
    def total(key):
        return sum(t[key] for t in ts)
    counts={key:[sum(f[key]==d for f in ev) for d in (1,2,3,4)]
            for key in ('depth','cap','selected')}
    return dict(n=len(ts),wins=total('win'),win=ci('win'),diff=ci('diff'),mean=avg('sc'),
                opponent=avg('opp'),hit=ci('hit'),contacts=total('contacts'),walls=total('walls'),
                resets=total('resets'),stops=total('stops'),first_success=ci('first_success'),
                first_points=avg('first_points'),first_block=avg('first_block'),first_stuck=avg('first_stuck'),
                leader=avg('leader'),took_lead=avg('took_lead'),
                first_n=sum(bool(t['actions']) for t in ts),first_start=average(
                     t['first_start']/1000. for t in ts if t['first_start'] is not None),
                red=average(t['sc'] for t in ts if t['team']==0),
                white=average(t['sc'] for t in ts if t['team']==1),
                attempts=total('attempts'),plans=total('plans'),active=total('active'),
                covered=len(ev),coverage=num(ratio(len(ev),total('attempts'))),
                rechecks=total('rescans'),changes=total('changed'),nodes=avg('nodes'),
                escape=total('escape'),pocket=total('extra'),recover=avg('recover'),
                scan_recover=avg('scan_recover'),
                mean_nodes=average(f['expanded'] for f in ev),
                mean_depth=average(f['depth'] for f in ev),
                mean_selected=average(f['selected'] for f in ev),
                change_rate=average(f['changed'] for f in ev),
                reroutes=sum(f['search_rank']>1 for f in ev),count=counts,
                triggers=dict(Counter(f['reason'] for f in ev)),
                followup=followup(ts),
                dense=dict(n=dense['n'],points=dense['per'],rate=dense['rate'],
                           multi=num(ratio(dense['multi'],dense['n'])),
                           wrong=num(ratio(dense['wrong'],dense['n']))),
                quality={k:quality(ts,f) for k,f in (
                    ('all',lambda i,a:True),('first',lambda i,a:i==0),('later',lambda i,a:i>0),
                    ('dense',lambda i,a:i>0 and a['near']>=DENSE))},
                geometric=average(abs(a['gain']-a['forecast']['projected'])
                                  for t in ts for a in t['actions'] if a.get('forecast')))


def contrasts(groups):
    values={}
    for name,ref in [('v7','joint'),('v7','greedy'),('v7','deep'),
                     ('v7','frozen'),('v7','plain'),('v7','nominal'),('flat7','duel'),
                     ('guard','v7'),('guard','greedy'),('guard','joint'),('guard','deep')]:
        if name in groups and ref in groups:
            if PAIRS[name][1]!=PAIRS[ref][1]:
                raise ValueError('不得相减不同对手的成绩')
            a,b=groups[name],groups[ref]
            d=compare(a,b)
            for k in ('nodes','first_points','first_stuck','dense_points','dense_multi','n_dense','n_multi',
                      'leader','took_lead','scan_recover','recover'):
                d[k]=difference(a,b,k)
            values[name+'-'+ref]=d
    return values


def summary(meta,rows,groups=None):
    groups=records(rows) if groups is None else groups
    out={}
    for w in meta['widths']:
        arms={v:groups[w,v] for v in meta['variants']}
        if any(len(t)!=2*meta['n'] for t in arms.values()):
            raise ValueError('缺少换色对局')
        out[str(w)]=dict(arms={v:arm(ts) for v,ts in arms.items()},diffs=contrasts(arms))
        for v,ts in arms.items():
            if PAIRS[v][0]=='guard':
                fs=[a['forecast'] for t in ts for a in t['ev']]
                out[str(w)]['arms'][v]['guard']=dict(
                    reasons=dict(Counter(f['guard'] for f in fs)),
                    second=sum(f['extra_nodes']>0 for f in fs),
                    extra=sum(f['extra_nodes'] for f in fs))
    return dict(meta=meta,widths=out,games=len(rows),frames=sum(r['frames'] for r in rows),
                actions=sum(len(r['actions']) for r in rows),
                reasons=dict(Counter(r['reason'] for r in rows)),
                reviewed=[r['case'] for r in rows if 'settle_review_mm' in r])
