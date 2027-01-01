"""Read-only audit of the three delivered Monte Carlo cohorts, no new simulation."""
import csv
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dense61 import reports
from sim6.batch import encode, load, manifest
from sim6.output import audit, html as render_replay
from sim6.dashboard import render
from sim6.statistics61 import group, summarize, write_tables

ROOT=Path(__file__).resolve().parent/'V6.1-实验结果'


def ensure(ok,message):
    if not ok:
        raise ValueError(message)


def cohort(name):
    path=ROOT/name
    meta,rows=load(path)
    rebuilt=manifest(**{k:meta[k] for k in ('master','n','widths','variants','profile','drive')})
    for key in ('source','staged_source','solo_source'):
        ensure(rebuilt.get(key)==meta.get(key),'核心文件版本已改变 '+key)
    stats=summarize(meta,rows)
    saved=json.loads((path/'统计摘要.json').read_bytes())
    ensure(encode(stats)==encode(saved),'汇总与逐局数据不一致')
    html=(path/'密集棋堆实验报告.html').read_text(encoding='utf8')
    payload=json.loads(html.split('id="experiment" type="application/json">')[1].split('</script>')[0])
    ensure(encode(saved)==encode(payload['stats']),'图表与数表不一致')
    samples=[dict(name=f.stem,file='回放/'+f.name) for f in sorted((path/'回放').glob('*.html'))]
    ensure(samples and html==render(stats,rows,samples),'交互报告中的逐场数据或样例不匹配')
    with TemporaryDirectory(prefix='mc61-verify-') as tmp:
        write_tables(Path(tmp),meta,rows,stats)
        for tab in Path(tmp).glob('*.csv'):
            ensure(tab.read_bytes()==(path/tab.name).read_bytes(),'逐行表格内容不一致 '+tab.name)
    count=[len(rows),2*meta['n']*len(meta['widths'])*len(meta['variants']),stats['actions'],
           len(meta['widths'])*len(meta['variants']),len(meta['widths'])*len(meta['variants'])*len(stats['slices'])]
    for i,expected in enumerate(count,1):
        with next(path.glob(f'{i:02}-*.csv')).open(encoding='utf-8-sig',newline='') as f:
            tab=csv.reader(f)
            header=next(tab)
            n=0
            for values in tab:
                ensure(len(values)==len(header),'CSV 列数异常')
                n+=1
            ensure(n==expected,'CSV 记录缺漏')
    for sample in payload['examples']:
        page=(path/sample['file']).read_text(encoding='utf8')
        raw=page.split('id="payload">')[1].split('</script>')[0]
        ensure(render_replay(raw)==page,'回放模板版本不一致')
        data=json.loads(raw)
        audit(data)
        hit=[r for r in rows if r['seed']==data['cfg']['seed'] and
             all(r[k]==data['case'][k] for k in ('side','width','variant'))]
        ensure(len(hit)==1 and hit[0]['score']==data['rounds'][0]['score']
               and hit[0]['winner']==data['winner'],'样例与批次不一致')
    print(name,len(rows),'场',stats['actions'],'推送',stats['frames'],'帧',flush=True)
    return rows


def verify():
    base=cohort('主试验')
    confirm=cohort('独立验证')
    solo=cohort('静止对手')
    ensure({r['seed'] for r in base}.isdisjoint(r['seed'] for r in confirm),'独立验证种子交叠')
    baseline={r['case']:r for r in base}
    refs=[r for r in solo if r['variant']=='auto']
    ensure(len(refs)==200 and all(r==baseline[r['case']] for r in refs),'共享对照不符')
    groups=group(confirm)
    for x,y in zip(groups[440,'staged'],groups[440,'auto'],strict=True):
        for a,b in zip(x['actions'][:1],y['actions'][:1],strict=True):
            ensure(all(a[k]==b[k] for k in a if k not in ('held','held_points')),'分阶段策略改变首推')
    unique=base+confirm+[r for r in solo if r['variant']=='solo']
    totals=(len(unique),sum(len(r['actions']) for r in unique),sum(r['frames'] for r in unique))
    ensure(totals==(3000,30789,3818825),'去重统计不一致')
    print('去重',totals,Counter(r['reason'] for r in unique))
    for name,content in reports(ROOT).items():
        ensure(content==(ROOT/name).read_bytes(),'分层对照不一致 '+name)
    print('全部 17 份表格、三批报告与样例复核通过')


if __name__=='__main__':
    verify()
