"""Descriptive subgroup checks for V7.1. Do not use these as acceptance tests."""
from collections import Counter
from statistics import mean
from intent71 import HORIZONS
from .stats71 import observation
from .statistics61 import num


def matched(rows):
    """Return one record per same-width, same-seed, same-colour, same-opponent match."""
    lookup={(r['width'],r['seed'],r['side'],r['variant']):r for r in rows}
    for r in rows:
        if r['variant'] not in ('rival','rival62'):
            continue
        i=r['side']
        old=lookup.get((r['width'],r['seed'],i,r['variant'].replace('rival','guard')))
        if old is None:
            continue
        if old['config']!=r['config'] or old['pair'][1-i]!=r['pair'][1-i]:
            raise ValueError('对照环境不同')
        a,b=observation(r),observation(old)
        pairs=[e[HORIZONS.index(1000)] for e in r['errors'].values()]
        count=sum(g[0] for g in pairs)
        yield dict(w=r['width'],seed=r['seed'],v=r['variant'],side=i,lag=r['config']['latency_ms'],
                   net=a['net']-b['net'],own=a['own']-b['own'],opp=a['other']-b['other'],
                   contact=a['contact']-b['contact'],first=a['first']-b['first'],
                   interrupted=a['first_block']-b['first_block'],win=a['win']-b['win'],
                   tie=int(r['reason']=='mass')-int(old['reason']=='mass'),
                   mae=sum(g[1] for g in pairs)/count if count else None,
                   cv=sum(g[2] for g in pairs)/count if count else None)


def breakdown(rows):
    """Averages over the two preselected common opponents, balanced within colour."""
    pairs=list(matched(rows))
    result=[]
    for w in sorted({p['w'] for p in pairs}):
        candidates=[p for p in pairs if p['w']==w]
        groups=[('合计','红白',candidates)]
        groups+=[('参测颜色',('红','白')[i],[q for q in candidates if q['side']==i]) for i in (0,1)]
        groups+=[('相机延时',str(lag)+' ms',[q for q in candidates if q['lag']==lag])
                 for lag in sorted({p['lag'] for p in candidates})]
        for field,label,g in groups:
            if not g or {q['v'] for q in g}!={'rival','rival62'}:
                continue
            counts=Counter(p['seed'] for p in g)
            if set(counts.values())!={2 if field=='参测颜色' else 4}:
                raise ValueError('子组缺少双方对阵')
            def avg(k):
                values=[p[k] for p in g if p[k] is not None]
                return num(mean(values)) if values else None
            result.append(dict(width=w,group=field,bucket=label,seeds=len({p['seed'] for p in g}),
                      comparisons=len(g),win_turn=sum(p['win']>0 for p in g),
                      loss_turn=sum(p['win']<0 for p in g),
                      improved=sum(p['net']>0 for p in g),worse=sum(p['net']<0 for p in g),
                      flat=sum(p['net']==0 for p in g),
                      **{k:avg(k) for k in ('net','own','opp','contact','first','interrupted','win','tie','mae','cv')}))
    return result


def csv_rows(groups):
    yield ['布棋边长mm','分组','取值','布局组数','同对手配对数','负转胜','胜转负','净分提高局',
           '净分降低局','净分不变局','净分差','己方得分差','对手得分差','接触率差',
           '首推保留分差','首推占道中断率差','胜率差','按质量判胜比例差','1秒行为误差mm','1秒匀速误差mm']
    for q in groups:
        yield [q[k] for k in ('width','group','bucket','seeds','comparisons','win_turn','loss_turn',
              'improved','worse','flat','net','own','opp','contact','first','interrupted','win','tie','mae','cv')]
