"""Portable local replays with an independent, coordinate-only score audit."""
import csv
from datetime import datetime
import json
from math import isfinite
from pathlib import Path

from .rules import PIECES

HERE = Path(__file__).resolve().parent
LABELS = ('红','白')


def judgement(i, p):
    t,n,v = PIECES[i]
    x,y = p
    u = x if t else -x
    gap = min(u-1133.5,1466.5-u,266.5-abs(y))
    if gap>0:
        note = '整体入己方球门'
    elif u < -1100 and abs(y)<300:
        note = '在对方球门一侧'
    elif u <= 1066.5 or abs(y)>=333.5:
        note = '未到己方球门'
    else:
        note = '压线或部分越界'
    return (i+1,LABELS[t],n,v,x,y,round(gap,5),int(gap>0)*v,note)


def audit(data):
    """Recompute both scores without calling the planner or using goal events."""
    end_rows = []
    for j,f in enumerate(data['frames']):
        if len(f['pieces'])!=32 or len(f['cars'])!=2 or len(f['angle'])!=32:
            raise ValueError(f'第 {j} 帧缺少物体')
        if not all(isfinite(a) for a in f['angle']):
            raise ValueError('棋子转角无效')
        ids = []
        raw = [0,0]
        for i,p in enumerate(f['pieces']):
            x,y = p
            if not (isfinite(x) and isfinite(y) and abs(x)<=1500 and abs(y)<=1000):
                raise ValueError(f'第 {j} 帧棋子坐标越界')
            paid = judgement(i,p)[7]
            if paid:
                ids.append(i)
                raw[i//16] += paid
        points = raw.copy()
        if f['end']:
            end_rows.append(f)
            if f['round']==0:
                points = [v-d for v,d in zip(raw,data['cfg']['deductions'])]
            row = data['rounds'][f['round']]
            if list(row['raw'])!=raw or list(row['score'])!=points or row['ms']!=f['t']:
                raise ValueError('终场记录不一致')
        if ids!=f['valid'] or list(f['score'])!=points:
            raise ValueError(f'第 {j} 帧的判分与坐标不符')
    if len(end_rows)!=len(data['rounds']) or not end_rows:
        raise ValueError('缺少终场判分')
    for rnd,row in enumerate(data['rounds']):
        a,b = row['score']
        if not row['reason']=='review':
            if not rnd:
                if row['ms']!=120000:
                    raise ValueError('常规赛净计时错误')
                expected = (int(a<b),'regular') if a!=b else (None,'extra')
            elif bool(a)!=bool(b):
                expected = (int(bool(b)),'gold')
            else:
                if not a and row['ms']!=60000:
                    raise ValueError('金球加赛提前结束')
                red,white = data['cfg']['masses']
                expected = (int(red>white),'mass') if red!=white else (None,'extra')
            if (row['winner'],row['reason'])!=expected:
                raise ValueError('胜负与计分不符')
    last = data['rounds'][-1]
    if data['winner']!=last['winner'] or data['reason']!=(
            'pending' if last['reason']=='extra' else last['reason']):
        raise ValueError('比赛与末轮判定不符')
    for e in data['events']:
        f = data['frames'][e['frame']]
        if f['round']!=e['round'] or not 0<=f['t']-e['t']<=10:
            raise ValueError('事件与回放时间错位')
    return end_rows


def html(payload):
    # All displayed labels come from this application. No uploaded HTML/JS.
    template = (HERE/'replay.html').read_text(encoding='utf8')
    if template.count('__ARENA_JSON__')!=1:
        raise ValueError('缺少回放模板')
    return template.replace('__ARENA_JSON__',payload.replace('<',r'\u003c'))


def save(data, base=None):
    rows = audit(data)
    base = Path(base) if base else HERE.parent/'V6-本地对局'
    stem = datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'-'+str(data['cfg']['seed'])
    folder = base.resolve()/stem
    folder.mkdir(parents=True, exist_ok=False)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',',':'))
    (folder/'全场数据.json').write_text(payload,encoding='utf8')
    slim = {k:v for k,v in data.items() if k not in ('frames','events')}
    (folder/'单局统计.json').write_text(json.dumps(slim,ensure_ascii=False,indent=2),encoding='utf8')
    with (folder/'事件.csv').open('x',newline='',encoding='utf-8-sig') as file:
        w = csv.writer(file)
        w.writerow(['轮次 0为常规赛','净时间ms','队伍','事件','棋子编号 1至32','回放帧 从0开始'])
        for e in data['events']:
            team = LABELS[e['team']] if e['team'] is not None else '裁判'
            w.writerow([e['round'],e['t'],team,e['note'],' '.join(str(i+1) for i in e['ids']),e['frame']])
    with (folder/'终场判分.csv').open('x',newline='',encoding='utf-8-sig') as file:
        w = csv.writer(file)
        w.writerow(['轮次 0为常规赛','棋子编号','阵营','棋种','面值','X mm','Y mm',
                    '入门净余量 mm','计入分值 未扣罚','判定'])
        for f in rows:
            for i,p in enumerate(f['pieces']):
                w.writerow([f['round'],*judgement(i,p)])
    target = folder/'比赛回放.html'
    target.write_text(html(payload),encoding='utf8')
    return target
