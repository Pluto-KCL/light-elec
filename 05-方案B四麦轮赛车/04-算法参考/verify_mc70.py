"""Read-only validation of the V7.0 raw games, tables, paired reports and examples."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import csv
from dataclasses import asdict
import json
from math import isfinite
from sim6 import batch,output
from sim6.measure import points
from sim6.match70 import PROFILES
from sim6.scenarios import params,blocks,board,geometry
from sim6.rules import verdict
from sim6 import show70,results70
from sim6.stats70 import records,summary
from sim6.tables70 import FILES,tables

ROOT=Path(__file__).resolve().parent/'V7.0-实验结果'


def check(ok,message):
    if not ok:
        raise ValueError(message)


def verify_row(r):
    code=r['case']
    winner,why=verdict(r['score'],False,r['config']['masses'],True)
    if why=='regular':
        check((winner,why,1)==(r['winner'],r['reason'],r['rounds']),code+' 常规赛判定')
    else:
        check(r['rounds']>1 and r['reason'] in ('gold','mass'),code+' 加赛判定')
        if r['reason']=='mass':
            check(r['winner']==int(r['config']['masses'][0]>r['config']['masses'][1]),
                  code+' 检录质量判定')
    held=[set(),set()]
    for a in r['actions']:
        i=a['team']
        for field in ('helped','held','moved','shared','wrong','targets','new','lost'):
            all_ids=a[field]
            check(len(all_ids)==len(set(all_ids)) and all(0<=k<32 for k in all_ids),code+' 棋子编号')
        owned=set(range(i*16,i*16+16))
        gain=set(a['helped'])
        check(set(a['targets'])<=owned and owned.isdisjoint(a['wrong']),code+' 棋色')
        check(gain==set(a['new'])&set(a['moved'])&owned and
              set(a['target'])==gain&set(a['targets']),code+' 入门归属')
        check(a['gain']==points(gain) and a['clean_gain']==points(gain-set(a['shared']))
              and a['held_points']==points(a['held']),code+' 推送分值')
        held[i].update(a['held'])
        f=a.get('forecast')
        if not f:
            continue
        check(all(len(set(f[k]))==len(f[k]) for k in ('own','wrong','driven'))
              and set(f['own'])<=owned and owned.isdisjoint(f['wrong']),code+' 预计棋色')
        if 'expected' in f:
            check((r['pair'][i] in PROFILES or r['pair'][i]=='guard') and f['cap']>=f['selected']
                  and all(q['uid'] in owned for q in f['sequence']),code+' 预测归属')
            check(abs(f['net']-(f['expected']-f['cost']))<.0002
                  and f['sequence'][0]['expected']==f['expected']
                  and abs(f['p_finish']-f['sequence'][0]['arrival'])<.00001
                  and 0<=f['risk']<=1 and f['cost']>=0 and f['exposure']>=0,code+' 预算与折减')
            check(not f['changed'] or (f['depth']>=2 and f['search_rank']==1),code+' 首选变更')
    for i,c in enumerate(r['stats']['controllers']):
        check(points(held[i])==r['teams'][i]['held_unique'],code+' 终场棋重复归属')
        check(c.get('ev',0)==sum(c.get(f'depth{d}',0) for d in range(1,5)),code+' 搜索统计')
        check(c.get('rechecks',0) in (0,1),code+' 复选次数')
        if r['pair'][i]=='frozen':
            check(c.get('rechecks',0)==0,code+' 关闭复选')
        if r['pair'][i]=='plain':
            check(not c.get('exit_moves') and not c.get('pocket'),code+' 关闭补充准备点')


def check_inputs(meta,rows):
    expected={}
    configs={}
    for r in rows:
        seed,width=r['seed'],r['width']
        if seed not in configs:
            configs[seed]=batch.encode(asdict(params(seed,meta['profile'])))
        key=seed,width
        if key not in expected:
            expected[key]=batch.encode(geometry(board(seed,width),width))
        check(batch.encode(r['config'])==configs[seed] and
              batch.encode(r['geometry'])==expected[key],r['case']+' 布局或扰动不匹配')
        verify_row(r)
    check(len(expected)==meta['n']*len(meta['widths']),'实验批次不全')


def check_outputs(folder,meta,rows):
    groups=records(rows)
    stats=summary(meta,rows,groups)
    check(batch.encode(stats)==(folder/results70.STATS).read_bytes(),'统计重算不同')
    doc=results70.render(results70.payload(folder,stats,rows))
    check(doc==(folder/results70.REPORT).read_text('utf8'),'交互报告不同')
    counts=[len(rows),sum(len(t['actions']) for items in groups.values() for t in items),len(groups)]
    with TemporaryDirectory(prefix='check70-') as tmp:
        p=Path(tmp)
        tables(p,rows,groups,stats)
        for i,name in enumerate(FILES):
            check((p/name).read_bytes()==(folder/name).read_bytes(),name+' 不一致')
            with (p/name).open(encoding='utf-8-sig',newline='') as src:
                table=csv.reader(src)
                cols=len(next(table))
                n=0
                for row in table:
                    check(len(row)==cols,name+' 列数不对')
                    n+=1
                if i<len(counts):
                    check(n==counts[i],name+' 行数不对')
    print(folder.name,len(rows),'场',stats['actions'],'推',stats['frames'],
          '帧',len(stats['reviewed']),'次停表复核，统计和',len(FILES),'张表一致',flush=True)


def check_samples(folder,meta,rows,part,replay):
    titles,_=show70.pick(rows,part)
    actual={f.stem for f in (folder/'回放').glob('*.html')}
    check(actual==set(titles),'回放清单不同')
    lookup={r['case']:r for r in rows}
    for code in sorted(titles):
        text=(folder/'回放'/(code+'.html')).read_text('utf8')
        data=json.loads(text.split('id="payload">')[1].split('</script>')[0])
        output.audit(data)
        row=lookup[code]
        check(batch.encode(data['study'])==batch.encode(results70.study(row)) and
              data['winner']==row['winner'] and data['rounds'][0]['score']==row['score']
              and len(data['frames'])==row['frames'] and data['cfg']['seed']==row['seed'],
              code+' 回放与逐局记录不符')
        check(results70.replay_page(data)==text,code+' 回放模板不符')
        if replay:
            fresh=results70.run_case(meta,rows,code)
            check(batch.encode(fresh)==batch.encode(data),code+' 重跑轨迹不一致')
            print(code,'整场轨迹一致',flush=True)
    print(folder.name,len(actual),'份回放坐标、分值和推送记录一致',flush=True)


def check_timing():
    from bench70 import MODES,SCENES,DETAIL,SUMMARY,overview
    def read_csv(name):
        with (ROOT/'桌面计时'/name).open(encoding='utf-8-sig',newline='') as src:
            return list(csv.reader(src))[1:]
    rows=read_csv(DETAIL)
    keys=[(scene,j,seed,side,v) for scene in SCENES for j,seed in enumerate(blocks(70831,40),1)
          for side in ('red','white') for v in MODES]
    parsed=[]
    for row,key in zip(rows,keys,strict=True):
        head=(row[0],int(row[1]),int(row[2]),row[3],row[4])
        mid=list(map(int,row[5:9]))
        ms=float(row[-1])
        check(head==key and 0<ms and isfinite(ms) and 0<=mid[2]<=4 and 0<=mid[3]<=64,
              '选线计时明细异常')
        parsed.append([*head,*mid,ms])
    for a,b in zip(overview(parsed),read_csv(SUMMARY),strict=True):
        check(a[:2]==b[:2] and list(map(float,b[2:]))==a[2:],'选线计时分位数不一致')
    print(len(rows),'条计时明细重算一致',flush=True)


def check_seeds():
    design=json.loads((ROOT/show70.DESIGN).read_bytes())
    previous=[(61027,100),(61028,100),(62001,24),(62003,40),(62005,44),
              (62007,40),(62029,200),(70831,40),(70040,3),(70602,220),(70371,2),*design['development']]
    used={seed for m,n in previous for seed in blocks(m,n)}
    used.update((2027,831158660))
    design.update(json.loads((ROOT/show70.MORE).read_bytes()))
    for key in show70.LABELS:
        m=design[key]
        fresh=set(blocks(m['master'],m['n']))
        check(len(fresh)==m['n'] and not used.intersection(fresh),'跨批次种子重合')
        used.update(fresh)


def verify(part,replay=False):
    folder,meta,rows=show70.read(ROOT,part)
    check_inputs(meta,rows)
    check_outputs(folder,meta,rows)
    check_samples(folder,meta,rows,part,replay)


def main():
    p=argparse.ArgumentParser(description='从 V7.0 原始结果重新核对')
    p.add_argument('--part',choices=('all',*show70.LABELS),default='all')
    p.add_argument('--replay',action='store_true',help='重跑精选对局并逐帧比较')
    args=p.parse_args()
    check_seeds()
    for part in show70.LABELS:
        if args.part in ('all',part):
            verify(part,args.replay)
    if args.part=='all':
        from lab70 import validate as verify_demo
        verify_demo(full=args.replay)
        check_timing()
        for name,doc in show70.pages(ROOT).items():
            check(doc==(ROOT/name).read_text('utf8'),name+' 未能复现')
        print('总览、双屏复盘一致',flush=True)
    print('核验完成',flush=True)


if __name__=='__main__':
    main()
