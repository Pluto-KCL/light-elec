"""Post-hoc diagnostics. Deduplicate scoring IDs within one car/game, not across games."""
from .measure import points
from .rules import TEAMS
from .scenarios import DENSE
from .statistics61 import contrast, export, group, ids, num, quantile, resamples
from .stats62 import MATCHUPS

DETAIL = '终场得分拆分.csv'
PAIRED = '密堆与终场配对差.csv'
FIELDS = [
    ('sc','终场分'), ('target','仅目标分'), ('extra','仅附带分'), ('both','两类都有分'),
    ('other','未关联分'), ('clean','仅附带且无共同接触分'), ('duplicates','逐推终场保留重复分'),
    ('dense_extra','密堆后续仅附带分'), ('dense_sc','密堆后续关联终场分'),
    ('n','密堆后续推数'), ('multi','密堆后续多枚入门推数'),
    ('wrong','密堆后续含异色入门推数'), ('ok','密堆后续成功推数'), ('gain','密堆后续关联分合计'),
]
RATIOS = [('multi','密堆后续多枚入门率'), ('wrong','密堆后续含异色入门率'),
          ('ok','密堆后续关联入门率'), ('gain','密堆后续每推关联分')]


def classify(team):
    """Only count a piece in a role if its entry was associated with that push.

    Multiple entries of a scoring ID are common. Neither touch order nor loss
    and re-entry imply causal credit. The 'both' bucket keeps ambiguity visible.
    """
    main, extra, shared, dense = set(),set(),set(),set()
    total = n = multi = wrong = ok = gain = 0
    for i,a in enumerate(team['actions']):
        kept=set(a['held'])
        if not kept <= set(a['helped']) or any(k//16!=team['team'] for k in kept):
            raise ValueError('终场保留棋的归属错误')
        total += points(kept)
        main.update(kept.intersection(a['targets']))
        extra.update(kept.difference(a['targets']))
        shared.update(kept.intersection(a['shared']))
        if i and a['mode']!='spread' and a['near']>=DENSE:
            dense.update(kept)
            n+=1
            multi+=len(a['helped'])>=2
            wrong+=bool(a['wrong'])
            ok+=bool(a['gain'])
            gain+=a['gain']
    unique=points(main|extra)
    if unique!=team['held'] or unique>team['sc']:
        raise ValueError('去重保留分与记录不一致')
    target,bonus,both=main-extra,extra-main,main&extra
    return dict(sc=team['sc'],target=points(target),extra=points(bonus),both=points(both),
                other=team['sc']-unique,clean=points(bonus-shared),duplicates=total-unique,
                dense_extra=points(dense&bonus),dense_sc=points(dense),n=n,multi=multi,
                wrong=wrong,ok=ok,gain=gain,sets=(target,bonus,both))


def ratio_change(a,b):
    """Paired cluster bootstrap for two pooled ratios. Keep zero-exposure seeds."""
    if len(a)!=len(b) or not a:
        raise ValueError('缺少配对观测')
    x,n=zip(*a)
    y,m=zip(*b)
    if not (sum(n) and sum(m)):
        return [None]*3
    delta=sum(x)/sum(n)-sum(y)/sum(m)
    if min(sum(k>0 for k in n),sum(k>0 for k in m))<10:
        return [num(delta),None,None]
    draws=[]
    for take in resamples(len(a)):
        p=sum(map(n.__getitem__,take))
        q=sum(map(m.__getitem__,take))
        if p and q:
            draws.append(sum(map(x.__getitem__,take))/p-sum(map(y.__getitem__,take))/q)
    return [num(delta),num(quantile(draws,.025)),num(quantile(draws,.975))]


def compare(a,b):
    def merge(col,key,weight):
        return [(t[key]+u[key],t[weight]+u[weight] if weight else 2)
                for t,u in zip(col[::2],col[1::2],strict=True)]
    for metrics,weight in ((FIELDS,None),(RATIOS,'n')):
        for key,label in metrics:
            x,y=merge(a,key,weight),merge(b,key,weight)
            dx=sum(n for _,n in x)
            dy=sum(n for _,n in y)
            vx=num(sum(k for k,_ in x)/dx) if dx else None
            vy=num(sum(k for k,_ in y)/dy) if dy else None
            if weight:
                result=ratio_change(x,y)
            else:
                result=contrast([(p[0]-q[0])/2 for p,q in zip(x,y,strict=True)])
            yield [label,'按推' if weight else '按车局',len(x),dx,dy,vx,vy,*result]


def diagnostic(label,rows):
    if any(any(r['config']['deductions']) for r in rows):
        raise ValueError('终场分拆分仅用于无裁判扣分试验')
    groups=group(rows)
    records={}
    detail,paired=[],[]
    for (w,v),teams in groups.items():
        out=records[w,v]=[]
        for t in teams:
            d=classify(t)
            out.append(d)
            detail.append([label,w,v,t['case'],t['block'],t['seed'],TEAMS[t['team']],
                           *[d[k] for k,_ in FIELDS],*[ids(sorted(s)) for s in d['sets']]])
    for (w,v),teams in groups.items():
        if v=='joint' or MATCHUPS[v][1]!='auto' or (w,'joint') not in groups:
            continue
        if [(t['seed'],t['team']) for t in groups[w,'joint']]!=[(t['seed'],t['team']) for t in teams]:
            raise ValueError('终场分拆分未按颜色与种子配对')
        for line in compare(records[w,'joint'],records[w,v]):
            paired.append([label,w,'joint',v,*line])
    return detail,paired


def publish(root, batches):
    export(root/DETAIL,['批次','布棋边长mm','对阵','场次','组号','种子','参测色',
           *[name for _,name in FIELDS],'仅目标编号','仅附带编号','两类都有编号'],
           (r for detail,_ in batches for r in detail))
    export(root/PAIRED,['批次','布棋边长mm','参测策略','参照策略','指标','分母口径','种子组数',
           '参测分母','参照分母','参测值','参照值','配对差','95%下界','95%上界'],
           (r for _,paired in batches for r in paired))
