"""V6.1 paired contrasts. Team results and event proportions have different units."""
import csv
import json
import math
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
from statistics import mean, median

from .scenarios import DENSE
from .opposition import NAMES

COLOUR = ('红','白')
MODE = {'sweep':'开堆','spread':'侧向分堆','sipp':'V5 动态','clearance_astar':'V5 净空'}
PHASES = {'start':'出发','scan':'选棋','travel':'接近','align':'对齐','push':'推送',
          'wait':'让行','release':'退出','recover':'调整','halt':'停车'}
VERDICT = {'regular':'常规赛','gold':'金球','mass':'检录质量'}
B = 3000


def ratio(a,b):
    return a/b if b else None


def num(x):
    return None if x is None else round(x,5)


def quantile(values,p):
    seq = sorted(values)
    if not seq:
        return None
    h = (len(seq)-1)*p
    i = int(h)
    return seq[i]+(seq[math.ceil(h)]-seq[i])*(h-i)


@lru_cache(maxsize=2)
def resamples(n):
    # Identical resampling indices for related metrics. Both colours, all
    # treatments and all pushes of a seed must stay together.
    rng = Random(6102701)
    return [rng.choices(range(n),k=n) for _ in range(B)]


def contrast(groups, *, proportion=False):
    """One numerator/denominator pair per seed, or one paired score difference."""
    if not groups:
        return [None]*3
    n=len(groups)
    if proportion:
        xs,ds=zip(*groups)
        val=ratio(sum(xs),sum(ds))
    else:
        val=mean(groups)
    if n<10 or val is None:
        return [num(val),None,None]
    if proportion and sum(d>0 for d in ds)<10:
        return [num(val),None,None]
    sample=[]
    if n<=512:
        indices=resamples(n)
    else:
        rng=Random(6102701)
        indices=(rng.choices(range(n),k=n) for _ in range(B))
    for take in indices:
        if proportion:
            den=sum(map(ds.__getitem__,take))
            if den:
                sample.append(sum(map(xs.__getitem__,take))/den)
        else:
            sample.append(sum(map(groups.__getitem__,take))/n)
    return [num(val),num(quantile(sample,.025)),num(quantile(sample,.975))]


def target_front(a):
    return bool(set(a['targets']).intersection(a['front']))


def target_link(a):
    return bool(set(a['targets']).intersection(a['linked']))


def as_team(r,i):
    a=[x for x in r['actions'] if x['team']==i]
    t=r['teams'][i]
    c=r['stats']['controllers'][i]
    first=a[0] if a else {}
    return dict(case=r['case'],block=r['block'],seed=r['seed'],width=r['width'],
                variant=r['variant'],team=i,sc=r['score'][i],opp=r['score'][1-i],
                diff=r['score'][i]-r['score'][1-i],win=int(r['winner']==i),
                reason=r['reason'],actions=a,plans=t['plans'],first=t['first_goal_ms'],
                first_success=int(bool(first.get('gain'))),first_points=first.get('gain',0),
                first_bar=int(bool(set(first.get('front',[]))&set(first.get('helped',[])))),
                first_clean=int(bool(first.get('clean_gain'))),
                first_block=int(first.get('exit')=='对手占道'),
                held=t['held_unique'],entries=t['entries'],exits=t['exits'],time=t['time'],
                v5=c['v5'],calls=c['v5_calls'],sipp=c['sipp'],recover=c['recover'],
                travel=r['stats']['distance_mm'][i],error=r['stats']['max_error_mm'][i],
                stops=int(t['halt']),replans=t['replans'])


def group(rows):
    out=defaultdict(list)
    for r in rows:
        for i in ((0,1) if r['variant']=='auto' else [r['side']]):
            out[r['width'],r['variant']].append(as_team(r,i))
    for teams in out.values():
        teams.sort(key=lambda t:(t['block'],t['team']))
        if len(teams)%2 or any((t['block'],t['team'])!=(j//2+1,j%2) for j,t in enumerate(teams)):
            raise ValueError('配对不完整')
    return out


def paired(teams,base):
    if len(teams)!=len(base):
        raise ValueError('样本数不一致')
    for a,b in zip(teams,base):
        if (a['seed'],a['team'])!=(b['seed'],b['team']):
            raise ValueError('未按种子和颜色配对')
    def metric(key):
        return contrast([(teams[i][key]+teams[i+1][key]-base[i][key]-base[i+1][key])/2
                         for i in range(0,len(teams),2)])
    return dict(score=metric('sc'),margin=metric('diff'),victory=metric('win'),
                first_success=metric('first_success'),first_points=metric('first_points'),
                first_block=metric('first_block'),first_clean=metric('first_clean'),first_bar=metric('first_bar'),
                changed=sum((a['sc'],a['opp'])!=(b['sc'],b['opp']) for a,b in zip(teams,base)))


def push_stats(actions):
    n=len(actions)
    count=lambda test:sum(bool(test(a)) for a in actions)
    success=count(lambda a:a['gain'])
    grouped=Counter(a['exit'] for a in actions)
    front=count(target_front)
    link=count(target_link)
    target=count(lambda a:a['target'])
    return dict(n=n,success=success,rate=num(ratio(success,n)),
                face_value=num(ratio(sum(a['target_points'] for a in actions),n)),
                abs_y=num(ratio(sum(abs(a['target_y']) for a in actions),n)),
                bar_success=count(lambda a:set(a['front'])&set(a['helped'])),
                multi=count(lambda a:len(a['helped'])>1),
                retained=count(lambda a:a['held']),no_rival=count(lambda a:a['clean_gain']),
                direct=front,link=link,target=target,only_extra=count(lambda a:a['gain'] and not a['target']),
                missed=n-link,linked_no_target=link-target,
                wrong=count(lambda a:a['wrong']),co_contact=count(lambda a:a['shared']),
                moved_total=sum(len(a['moved']) for a in actions),
                moved_own=sum(len(a['moved'])-a['carried_other'] for a in actions),
                moved_rival=sum(a['carried_other'] for a in actions),
                helpful=sum(len(a['helped']) for a in actions),
                wrong_total=sum(len(a['wrong']) for a in actions),
                saved=sum(len(a['held']) for a in actions),lost=sum(len(a['lost']) for a in actions),
                wait_exit=grouped['对手占道'],stuck=grouped['位置停滞'],
                exits=dict(grouped),failure_exits=dict(Counter(a['exit'] for a in actions if not a['gain'])),
                points=sum(a['gain'] for a in actions),points_kept=sum(a['held_points'] for a in actions),
                clean_points=sum(a['clean_gain'] for a in actions),
                per=num(ratio(sum(a['gain'] for a in actions),n)),
                elapsed=num(sum(a['stop_ms']-a['start_ms'] for a in actions)/1000),
                progress=num(ratio(sum(a['progress'] for a in actions),n)))


def sampled(teams,kind='all'):
    def select(a,i):
        if kind=='all':
            return True
        if kind=='attack':
            return a['mode']!='spread'
        if kind=='dense_attack':
            return a['mode']!='spread' and a['near']>=DENSE
        if kind=='loose_attack':
            return a['mode']!='spread' and a['near']<DENSE
        if kind=='later_attack':
            return a['mode']!='spread' and i>0
        if kind=='first':
            return i==0
        if kind=='later':
            return i!=0
        if kind=='dense':
            return a['near']>=DENSE
        if kind=='loose':
            return a['near']<DENSE
        if kind=='dense_first':
            return not i and a['near']>=DENSE
        if kind=='loose_first':
            return not i and a['near']<DENSE
        if kind=='dense_later':
            return i>0 and a['near']>=DENSE
        if kind=='loose_later':
            return i>0 and a['near']<DENSE
        if kind=='near0':
            return a['near']==0
        if kind=='near12':
            return a['near'] in (1,2)
        if kind=='near34':
            return a['near'] in (3,4)
        if kind=='near5':
            return a['near']>=5
        return a['mode']==kind
    grouped=defaultdict(list)
    for t in teams:
        grouped[t['block']].extend(a for i,a in enumerate(t['actions']) if select(a,i))
    result=push_stats([a for block in grouped.values() for a in block])
    result['groups']=sum(bool(x) for x in grouped.values())
    result['ci']=contrast([(sum(bool(a['gain']) for a in x),len(x))
                           for x in grouped.values()],proportion=True)
    return result


def overview(teams):
    n=len(teams)
    scores=[t['sc'] for t in teams]
    times=[t['first']/1000 for t in teams if t['first'] is not None]
    pushes=sampled(teams)
    return dict(n=n,mean=num(mean(scores)),med=median(scores),p10=num(quantile(scores,.1)),
                p90=num(quantile(scores,.9)),opp=num(mean(t['opp'] for t in teams)),
                first_success=num(mean(t['first_success'] for t in teams)),
                first_bar=num(mean(t['first_bar'] for t in teams)),
                first_block=num(mean(t['first_block'] for t in teams)),
                first_clean=num(mean(t['first_clean'] for t in teams)),
                margin=num(mean(t['diff'] for t in teams)),wins=sum(t['win'] for t in teams),
                zero=scores.count(0),idle=sum(not t['actions'] for t in teams),
                stopped=sum(t['stops'] for t in teams),
                first_med=num(median(times)) if times else None,first_n=len(times),
                by20=sum(t<=20 for t in times),plans=sum(t['plans'] for t in teams),
                v5=sum(t['v5'] for t in teams),v5calls=sum(t['calls'] for t in teams),
                v5used=sum(t['v5']>0 for t in teams),out=sum(t['exits'] for t in teams),
                entered=sum(t['entries'] for t in teams),
                phases={k:num(sum(t['time'].get(k,0) for t in teams)/n/1000) for k in PHASES},
                pushes=pushes)


SLICES={'all':'全部推送','attack':'进攻推送','first':'首推','later':'后续推送','later_attack':'后续进攻',
        'dense_attack':'进攻 ≥3 邻棋','loose_attack':'进攻 ≤2 邻棋','dense':'局部密堆 ≥3','loose':'局部 ≤2',
        'dense_first':'首推 ≥3','loose_first':'首推 ≤2','dense_later':'后续 ≥3',
        'loose_later':'后续 ≤2','near0':'无邻棋','near12':'1 至 2 邻棋','near34':'3 至 4 邻棋',
        'near5':'至少 5 邻棋',**MODE}


def summarize(meta,rows):
    groups=group(rows)
    summary=dict(meta=meta,frames=sum(r['frames'] for r in rows),
                 reviews={r['case']:r['settle_review_mm'] for r in rows if 'settle_review_mm' in r},
                 actions=sum(len(r['actions']) for r in rows),
                 rounds=dict(Counter(r['reason'] for r in rows)),
                 pushes=sum(a['gain']>0 for r in rows for a in r['actions']),
                 names=NAMES,phases=PHASES,slices=SLICES,charts={})
    for w in meta['widths']:
        base=groups[w,'auto']
        geo=[r['geometry'] for r in rows if r['variant']=='auto' and r['width']==w]
        avg={k:num(mean(a[k] for a in geo)) for k in geo[0]}
        tab=dict(geometry=avg,strategies={},detail={})
        for v in meta['variants']:
            teams=groups[w,v]
            tab['strategies'][v]=dict(overview(teams),delta=paired(teams,base))
            tab['detail'][v]={k:sampled(teams,k) for k in SLICES}
            # A spread is a setup manoeuvre. Report the next attempt
            # separately and do not award its result to the preceding action.
            turns=[(a,t['actions'][j+1] if j+1<len(t['actions']) else None)
                   for t in teams for j,a in enumerate(t['actions']) if a['mode']=='spread']
            tab['strategies'][v]['follow']=dict(
                spreads=len(turns),next_attempt=sum(b is not None for _,b in turns),
                next_attack=sum(b is not None and b['mode']!='spread' for _,b in turns),
                next_scored=sum(b is not None and bool(b['gain']) for _,b in turns))
        ref=max(meta['widths'])
        tab['vs']=paired(base,groups[ref,'auto'])
        if 'solo' in meta['variants']:
            solo=groups[w,'solo']
            tab['solo_vs']=paired(solo,groups[ref,'solo'])
            # Difference of differences. Keep all four games from the same
            # seed and both colours together in each bootstrap draw.
            delta=[a['first_success']-b['first_success']-c['first_success']+d['first_success']
                   for a,b,c,d in zip(base,groups[ref,'auto'],solo,groups[ref,'solo'],strict=True)]
            tab['interaction']=contrast([(x+y)/2 for x,y in zip(delta[::2],delta[1::2])])
        reviewed={r['block'] for r in rows if r['width']==w and 'settle_review_mm' in r}
        if reviewed and len(reviewed)<meta['n']:
            tab['omit_reviewed']={}
            for v in meta['variants']:
                clean=[t for t in groups[w,v] if t['block'] not in reviewed]
                tab['omit_reviewed'][v]=paired(clean,[t for t in base if t['block'] not in reviewed])
        if 'staged' in meta['variants'] and 'flat' in meta['variants']:
            tab['staged_vs_flat']=paired(groups[w,'staged'],groups[w,'flat'])
        # Red/white rows of the baseline are the same game. Keep paired
        # pressure comparisons by block; do not infer independent colours.
        tab['ref']=ref
        summary['charts'][w]=tab
    return summary


def export(path,head,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        writer=csv.writer(file)
        writer.writerow(head)
        writer.writerows(rows)


def ids(seq):
    return ' '.join(str(k+1) for k in seq)


def write_tables(folder,meta,rows,stats):
    groups=group(rows)
    def games():
        for r in rows:
            c,g,s=r['config'],r['geometry'],r['stats']
            yield [r['case'],r['block'],r['seed'],r['width'],g['fill'],g['neighbours'],g['dense'],
                   g['largest'],g['min_gap'],NAMES[r['variant']],('双方' if r['variant']=='auto' else COLOUR[r['side']]),
                   *r['score'],COLOUR[r['winner']],VERDICT[r['reason']],r['rounds'],r['frames'],s['contacts'],s['resets'],
                   *[c[k] for k in ('friction','piece_g','forward','lateral','latency_ms','noise_mm','gyro_bias','dropout')],
                   r.get('settle_review_mm')]
    export(folder/'01-逐场结果.csv',['局次','组','种子','布棋边长mm','占用率','平均邻棋数','密堆棋子数','最大连通堆',
           '最小间隙mm','试验策略','参测方','常规红分','常规白分','胜方','判定','轮次','核验帧','车车接触','复位',
           '平面摩擦','棋重g','纵向比例','横向比例','延迟ms','噪声mm','陀螺偏置','漏测率','额外停表复核幅度mm'],games())
    def teams():
        for w in meta['widths']:
            for v in meta['variants']:
                for t,b in zip(groups[w,v],groups[w,'auto']):
                    a=t['actions']
                    yield [t['case'],t['block'],w,NAMES[v],COLOUR[t['team']],t['sc'],t['opp'],t['win'],
                           t['sc']-b['sc'],t['diff']-b['diff'],t['first'],t['entries'],t['exits'],
                           t['plans'],len(a),sum(x['gain']>0 for x in a),t['held'],t['calls'],t['v5'],t['sipp'],
                           t['replans'],t['recover'],t['stops'],t['travel'],t['error'],
                           *[t['time'].get(k,0)/1000 for k in PHASES]]
    export(folder/'02-参测车.csv',['局次','组','布棋边长mm','策略','参测方','得分','对手分','最终胜',
           '对照得分差','对照净胜分差','首次入区ms','入区数','出区数','计划数','推送数','有新增关联入区次数',
           '终场关联去重分','V5请求','V5采用','SIPP采用','目标移动重选','调整','保护停','里程mm','最大位置误差mm',
           *[x+'秒' for x in PHASES.values()]],teams())
    def attempts():
        for r in rows:
            seq=[0,0]
            for a in r['actions']:
                i=a['team']
                seq[i]+=1
                v=r['variant'] if r['side']==i else 'auto'
                yield [r['case'],r['block'],r['width'],COLOUR[i],int(i==r['side'] or r['variant']=='auto'),
                       NAMES[v],seq[i],MODE[a['mode']],a['plan_ms'],a['start_ms'],a['stop_ms'],a['check_ms'],
                       a['exit'],a['near'],a['cluster'],a['target_y'],a['target_points'],
                       a['first_ms'],a['contact_ms'],a['linked_target_ms'],a['wait_ms'],a['progress'],
                       a['gain'],a['clean_gain'],a['held_points'],a['board_delta'],a['goal_other'],
                       *[ids(a[k]) for k in ('targets','front','touch','linked','moved','helped','target',
                                              'wrong','shared','held','new','lost','rival_contact')]]
    export(folder/'03-逐次推送.csv',['局次','组','布棋边长mm','颜色','参测车','策略','该车推次','路线',
           '计划ms','起推ms','结束ms','核验ms','退出原因','目标邻棋数','连通堆大小','目标Ymm','目标面值',
           '首次接触延时ms','直接接触ms','目标连通ms','推中让行ms','沿球门方向进度mm','新增关联分',
           '剔除共同接触后分','终场仍在门内分','窗口己方净增','窗口对手新增',
           '目标编号','推板编号','车身含推板','连锁含直接','连锁位移达标','己方新增关联','其中目标','异色进本门',
           '双方均接触的关联棋','终场仍在门内','窗口己方新增','窗口己方失去','双方接触交集'],attempts())
    contrasts=[]
    detail=[]
    for w,tab in stats['charts'].items():
        for v,s in tab['strategies'].items():
            d=s['delta']
            contrasts.append([w,NAMES[v],s['n'],s['mean'],s['med'],s['p10'],s['p90'],s['opp'],s['margin'],
                              s['wins']/s['n'],s['zero'],s['idle'],s['stopped'],s['first_med'],*d['score'],
                              *d['margin'],*d['victory'],d['changed'],s['v5calls'],s['v5'],s['v5used'],
                              s['first_success'],*d['first_success'],s['first_block'],*d['first_points']])
            for k,a in tab['detail'][v].items():
                detail.append([w,NAMES[v],SLICES[k],a['groups'],a['n'],a['success'],*a['ci'],a['multi'],
                               a['direct'],a['link'],a['target'],a['only_extra'],a['moved_total'],a['moved_rival'],
                               a['helpful'],a['saved'],a['wrong_total'],a['points'],a['clean_points'],
                               a['points_kept'],a['elapsed'],a['wait_exit'],a['stuck'],a['bar_success'],
                               a['face_value'],a['abs_y']])
    export(folder/'04-策略对照.csv',['边长mm','策略','参测车局','均分','中位数','P10','P90','对手均分','平均净胜分',
           '胜率','零分车局','无推送车局','保护停','首次入区中位秒_仅入过门','配对得分差','下限','上限',
           '配对净胜分差','下限','上限','配对胜率差','下限','上限','比分变化车局','V5请求','V5采用','采用V5车局',
           '首推成功车局占比','首推成功率差','下限','上限','首推占道退出车局占比','首推关联分差','下限','上限'],contrasts)
    export(folder/'05-密堆推效.csv',['边长mm','策略','筛选','含推送组数','推送数','成功数','关联进门率','下限','上限',
           '同推多入','推板直接碰目标','含连锁碰目标','目标入门','仅附带入门','带动棋次','其中异色棋次','关联入门棋次',
           '终场在门棋次','异色进本门棋次','关联分','排除共同接触后分','终场关联分_按推次','推送窗口秒不含尾段',
           '占道退出','停滞退出','含推板直触入门的推次','平均目标面值','平均绝对纵坐标mm'],detail)


def publish(folder,meta,rows):
    folder=Path(folder)
    s=summarize(meta,rows)
    (folder/'统计摘要.json').write_text(json.dumps(s,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    write_tables(folder,meta,rows,s)
    from .dashboard import render
    target=folder/'密集棋堆实验报告.html'
    examples=[dict(name=f.stem,file='回放/'+f.name) for f in sorted((folder/'回放').glob('*.html'))
              if all(c.isalnum() or c in '-_· ' for c in f.stem)]
    target.write_text(render(s,rows,examples),encoding='utf8')
    return target
