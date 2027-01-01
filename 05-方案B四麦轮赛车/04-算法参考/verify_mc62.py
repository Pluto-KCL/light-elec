"""Read-only re-audit of the distributed V6.2 experiment. --replay also reruns examples."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

from sim6 import batch, output
from sim6.measure import points
from sim6.retention62 import DETAIL, PAIRED, diagnostic, publish
from sim6.pairs62 import DUAL, scenes, render as render_pair
from sim6.home62 import home
from sim6.protocol62 import DEFAULT, VARIANTS, load
from sim6.results62 import REPORT, examples, render, replay_page, reproduce, study
from sim6.scenarios import blocks, params
from sim6.stages62 import phases
from sim6.stats62 import summary
from sim6.tables62 import tables

HERE=Path(__file__).resolve().parent
ROOT=HERE/'V6.2-实验结果'


def check(condition,message):
    if not condition:
        raise ValueError(message)


def check_game(r):
    """Cross-check accounting independently of the aggregate exports."""
    code=r['case']
    for a in r['actions']:
        i=a['team']
        for name in ('helped','held','moved','shared','wrong','targets','new','lost'):
            ids=a[name]
            check(len(ids)==len(set(ids)) and set(ids)<=set(range(32)),code+' 编号错误 '+name)
        own=set(range(16*i,16*i+16))
        gain=set(a['helped'])
        check(set(a['targets'])<=own and set(a['wrong']).isdisjoint(own),code+' 颜色归属不符')
        check(gain==set(a['new'])&set(a['moved'])&own,code+' 新进门编号不符')
        check(set(a['target'])==gain&set(a['targets']),code+' 目标归属不符')
        check(a['gain']==points(gain) and a['clean_gain']==points(gain-set(a['shared'])),
              code+' 分值归属不符')
        check(a['held_points']==points(a['held']),code+' 终场保留分不符')
        if 'forecast' in a:
            check(r['variant'] not in ('flat','auto') and r['side']==i,code+' 参测策略泄漏')
            f=a['forecast']
            check(all(len(set(f[k]))==len(f[k]) for k in ('own','driven','wrong')),
                  code+' 预测棋重计')
    if r['reason']=='regular':
        check(r['score'][r['winner']]>r['score'][1-r['winner']] and r['rounds']==1,code+' 比分异常')
    else:
        check(r['score'][0]==r['score'][1] and r['rounds']>1,code+' 加赛异常')


def tables_and_page(root, meta, rows):
    stats=summary(meta,rows)
    saved=json.loads((root/'统计摘要.json').read_bytes())
    check(batch.encode(saved)==batch.encode(stats), '统计摘要不同')
    samples=examples(root)
    check((root/REPORT).read_text(encoding='utf8')==render(stats,rows,samples),'交互图表与原始记录不匹配')
    with TemporaryDirectory(prefix='audit62-') as tmp:
        p=Path(tmp)
        tables(p,meta,rows,stats)
        phases(p,rows)
        check(len(list(p.glob('*.csv')))==8,'未生成全部八张表')
        for f in p.glob('*.csv'):
            check(f.read_bytes()==(root/f.name).read_bytes(),'逐行复算与文件不符 '+f.name)
            with f.open('r',encoding='utf-8-sig',newline='') as data:
                reader=csv.reader(data)
                m=len(next(reader))
                n=0
                for row in reader:
                    check(len(row)==m,'列数不符 '+f.name)
                    n+=1
                count=[len(rows),meta['n']*2*len(meta['widths'])*len(meta['variants']),
                       stats['actions'],len(meta['widths'])*len(meta['variants'])]
                if f.name[:2] in ('01','02','03','04'):
                    check(n==count[int(f.name[:2])-1],f.name+' 行数不符')
    print(root.name,'对局',len(rows),'推送',stats['actions'],'帧',stats['frames'],
          '复核',len(stats['reviewed']),'表格和报告一致',flush=True)
    return stats


def check_samples(root,meta,rows,rerun):
    lookup={r['case']:r for r in rows}
    files=list((root/'回放').glob('*.html'))
    check(len(files)>=3,'缺少回放')
    for path in files:
        html=path.read_text(encoding='utf8')
        data=json.loads(html.split('id="payload">')[1].split('</script>')[0])
        output.audit(data)
        r=lookup[data['study']['case']]
        side=data['study']['side']
        check((r['variant']=='auto' or side==r['side']) and data['study']==study(r,side) and data['winner']==r['winner'] and
              data['rounds'][0]['score']==r['score'] and len(data['frames'])==r['frames']
              and data['cfg']['seed']==r['seed'],path.name+' 回放与对局记录不同')
        check(html==replay_page(data),path.name+' 模板或脚本不同')
        if rerun:
            full=reproduce(meta,rows,r['case'],side)
            check(batch.encode(data)==batch.encode(full),path.name+' 轨迹复现失败')
    print(root.name,len(files),'份回放', '完整重跑通过' if rerun else '坐标判分通过',flush=True)


def verify_timing():
    """Check the stored medians and recompute quantiles. Do not compare host speeds."""
    from bench62 import overview
    from math import isfinite
    folder=ROOT/'桌面计时'
    def read(name):
        with (folder/name).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.reader(f))[1:]
    rows=read('选线计时明细.csv')
    expected=[(w,j,seed,side) for w in (440,510,600)
              for j,seed in enumerate(blocks(62301,50),1) for side in ('red','white')]
    parsed=[]
    for r,case in zip(rows,expected,strict=True):
        entry=[*map(int,r[:3]),r[3],*map(int,r[4:7]),*map(float,r[7:])]
        check(tuple(entry[:4])==case and entry[4:7]==[1,1,96] and len(entry)==9
              and all(isfinite(t) and t>0 for t in entry[7:]),'桌面计时输入或耗时采样不符')
        parsed.append(entry)
    check(read('选线计时汇总.csv')==[list(map(str,r)) for r in overview(parsed)],'计时分位不符')
    print('桌面计时 300 对输入的明细与分位数核验通过',flush=True)


def verify(full=False):
    verify_timing()
    locked=json.loads((ROOT/'实验设计.json').read_bytes())
    seeds=[set(blocks(m,n)) for m,n in ((61027,100),(61028,100),(62001,24),(62003,40),
                                       (62005,44),(62007,40),(62029,200))]
    check(all(not a&b for a,b in combinations(seeds,2)),'随机种子跨批次重叠')
    prior,archive=batch.load(HERE/'V6.1-实验结果'/'主试验')
    same={r['case']:r for r in archive if r['variant'] in ('auto','flat')}
    check(len(same)==900,'原始对照数目异常')
    del archive
    totals=[0,0,0]
    packed=[]
    diagnostics=[]
    for label,name in (('main','三档对照'),('confirmation','独立验证')):
        root=ROOT/name
        meta,rows=load(root)
        check(meta==locked[label],name+' 与预定实验不一致')
        check(meta['drive']=='c' and meta['profile']=='random' and
              meta['source']==prior['source'] and meta['pymunk']==prior['pymunk'],'底盘或仿真条件不同')
        if label=='main':
            check((meta['master'],meta['n'],meta['widths'],tuple(meta['variants']))==
                  (61027,100,[600,510,440],DEFAULT),'三档试验配置异常')
            check(same=={r['case']:r for r in rows if r['variant'] in ('auto','flat')},'基线未逐场匹配')
        else:
            check((meta['master'],meta['n'],meta['widths'],tuple(meta['variants']))==
                  (62029,200,[440],VARIANTS),'新种子验证配置异常')
        configs={r['seed']:batch.encode(params(r['seed'],meta['profile']).__dict__) for r in rows
                 if r['variant']=='auto'}
        layouts={}
        for r in rows:
            check(configs[r['seed']]==batch.encode(r['config']),r['case']+' 参数不匹配')
            key=(r['seed'],r['width'])
            check(layouts.setdefault(key,r['geometry'])==r['geometry'],r['case']+' 布棋不匹配')
            check_game(r)
        stats=tables_and_page(root,meta,rows)
        for i,k in enumerate(('games','actions','frames')):
            totals[i]+=stats[k]
        check_samples(root,meta,rows,full)
        packed.extend(scenes(root,rows,label=='main'))
        diagnostics.append(diagnostic(name,rows))
    with TemporaryDirectory(prefix='check62-') as tmp:
        publish(Path(tmp),diagnostics)
        for name in (DETAIL,PAIRED):
            check((Path(tmp)/name).read_bytes()==(ROOT/name).read_bytes(),name+' 与原记录不同')
    print('两批终场去重与密堆配对差核验通过',flush=True)
    check(totals[0]==5100,'总场次异常')
    check((ROOT/DUAL).read_text(encoding='utf8')==render_pair(packed),'双屏轨迹与已核对的回放不符')
    check((ROOT/'打开策略总览.html').read_text(encoding='utf8')==home(ROOT,packed),'总览数字不同')
    print('双屏复盘 5 组起始位置与双方得分、总览、样例链接生成内容一致')
    print('合计',totals,'其中复用 V6.1 对照 900 场，新跑 4200 场')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true',help='使用原控制内核重跑所有交付回放')
    verify(parser.parse_args().replay)
