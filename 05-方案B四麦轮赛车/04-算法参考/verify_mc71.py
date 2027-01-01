"""Recompute the V7.1 score tables and independently audit archived replays."""
import argparse
import csv
from pathlib import Path
import json
from random import Random
from statistics import mean,quantiles

from present71 import FOLDERS,plans,check_plan
from sim6 import batch,series71 as series,stats71,results71 as results,dual71
from sim6.match71 import assess
from sim6.scenarios import blocks


def check(value,reason):
    if not value:
        raise ValueError(reason)


def audit_pairs(meta,rows,stats):
    """Independent check from scoreboards, without the summary's observation or CI code."""
    if not {'guard','rival','guard62','rival62'} <= set(meta['variants']):
        return
    games={(r['width'],r['seed'],r['side'],r['variant']):r for r in rows}
    def values(row,i):
        a,b=row['score'][i],row['score'][1-i]
        won=int(row['winner']==i)
        check((a==b and row['reason']!='regular') or
              (a!=b and row['reason']=='regular' and won==int(a>b)),'常规赛比分与胜方不符')
        return a-b,won,int(row['stats']['contacts']>0)
    for group in stats['widths']:
        clusters=[]
        for seed in sorted(blocks(meta['master'],meta['n'])):
            changes=[]
            for suffix in ('','62'):
                for i in (0,1):
                    new,old=(games[group['width'],seed,i,name+suffix] for name in ('rival','guard'))
                    check(new['geometry']==old['geometry'] and new['config']==old['config']
                          and new['pair'][1-i]==old['pair'][1-i],'共同对手、布局或扰动不同')
                    changes.append([x-y for x,y in zip(values(new,i),values(old,i))])
            clusters.append([sum(q)/4 for q in zip(*changes)])
        for metric,xs in zip(('net','win','contact'),zip(*clusters),strict=True):
            point,low,high=group['comparisons']['common'][metric]
            check(abs(point-mean(xs))<.000006,'同对手均值不一致 '+metric)
            n=len(xs)
            if n<10:
                check(low is None and high is None,'小样本不应报告区间')
                continue
            rnd=Random(6102701)
            limits=quantiles([sum(rnd.choices(xs,k=n))/n for _ in range(3000)],
                             n=40,method='inclusive')
            check(abs(limits[0]-low)<.000006 and abs(limits[-1]-high)<.000006,
                  '同对手区间不一致 '+metric)


def audit_timing(folder):
    """Check recorded timings only. Never expect another computer to match speeds."""
    from bench71 import summarize,SCENES
    with (folder/'samples.csv').open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.reader(stream)
        check(next(reader,None)==['step','index','ns'],'计时表头不符')
        samples=[(k,int(i),int(t)) for k,i,t in reader]
    n,extra=divmod(len(samples),len(SCENES))
    check(not extra and 20<=n<=100000,'计时条数错误')
    check(all(k==SCENES[j//n] and i==j%n and t>=0 for j,(k,i,t) in enumerate(samples)),
          '计时场景、编号或时长不符')
    check(summarize(samples)==json.loads((folder/'summary.json').read_bytes())['summary'],
          '计时分位数不一致')
    return len(samples)


def read_replay(path,row):
    text=path.read_text(encoding='utf8')
    start='<script type="application/json" id="payload">'
    check(text.count(start)==1 and 'draw71(f);' in text,'缺少自包含回放')
    payload=json.loads(text.split(start,1)[1].split('</script>',1)[0])
    batch.audit(payload)
    i=row['side']
    check(payload['cfg']==row['config'] and payload['case']['pair']==row['pair']
          and payload['study']['case']==row['case'] and payload['study']['side']==i,
          '回放场景或阵营错误')
    check(payload['winner']==row['winner'] and payload['reason']==row['reason']
          and payload['rounds'][0]['score']==row['score']
          and payload['rounds'][0]['stats']==row['stats']
          and payload['study']['pushes']==[a for a in row['actions'] if a['team']==i],
          '回放成绩或推送记录变化')
    if 'errors' in row:
        check(assess(payload['predictions'],payload,i)==row['errors'],'预测误差无法从回放复算')
    return len(payload['frames'])


def verify(root,replay=False,prefix='',expected=None):
    meta,rows=series.load(root)
    if expected is not None:
        check_plan(expected,meta)
    stats=stats71.summary(meta,rows)
    audit_pairs(meta,rows,stats)
    files=results.files(meta,rows,stats)
    selection=json.loads((root/results.REPLAYS).read_bytes())
    lookup={row['case']:row for row in rows}
    check(set(selection)<=set(lookup),'回放索引越界')
    if expected is not None:
        check(selection==results.representative(rows),'验收样例选择规则不符')
    item=results.payload(stats,rows,selection,prefix)
    dual=dual71.build(root,rows,selection)
    if dual:
        item['dual']=dual71.DUAL
        files[dual71.DUAL]=dual
    files.update({results.HOME:results.report([dict(item,prefix='')]),
                  results.REPLAYS:batch.encode(selection)})
    for name,body in files.items():
        check((root/name).read_bytes()==body,'重新汇总不一致 '+name)
    hashes=json.loads((root/results.FINGERPRINTS).read_bytes())
    approved={'manifest.json','games.jsonl.gz',*files,
              *('回放/'+k+'.html' for k in selection)}
    check(set(hashes)==approved,'校验清单范围不符')
    for name in approved:
        check(hashes[name]==results.digest((root/name).read_bytes()),'文件校验失败 '+name)
    counts=sum(read_replay(root/'回放'/(k+'.html'),lookup[k]) for k in selection)
    if replay:
        for k,body in results.reproduce(meta,rows,selection):
            check((root/'回放'/(k+'.html')).read_bytes()==body,'物理重跑与页面不一致 '+k)
    print(root.name, len(rows),'场',len(selection),'份回放',counts,'帧',
          '含完整物理重跑' if replay else '含坐标判分与轨迹复算',flush=True)
    return item


def project(root,replay=False):
    if (root/'manifest.json').is_file():
        return [verify(root,replay)]
    items=[]
    old=set()
    design=root/'验收设计.json'
    if design.exists():
        spec=json.loads(design.read_bytes())
        for master,n in spec['excluded']:
            old.update(blocks(master,n))
    old.update((2027,831158660))
    for name,m in plans().items():
        if design.exists():
            check_plan(m,spec['plans'][name])
        sample=set(blocks(m['master'],m['n']))
        check(not sample&old,'布局种子重复')
        old.update(sample)
        items.append(verify(root/name,replay,name+'/',m))
    check((root/results.HOME).read_bytes()==results.report(items),'总览页面不一致')
    check(sum(o['summary']['games'] for o in items)==6016,'验收场数不符')
    if (root/'桌面计时').exists():
        print('复核桌面计时',audit_timing(root/'桌面计时'),'条')
    print('全部验收表与组合页一致。')
    return items


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path,nargs='?',default=Path(__file__).resolve().parent/'V7.1-实验结果')
    parser.add_argument('--replay',action='store_true',help='在原运行环境重跑所有已选示例')
    args=parser.parse_args()
    project(args.path,args.replay)
