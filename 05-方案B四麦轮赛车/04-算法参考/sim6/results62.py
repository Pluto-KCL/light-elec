"""Portable offline V6.2 results and optional, bit-checked replay regeneration."""
import json
from pathlib import Path
from urllib.parse import quote

from . import batch, output
from .drive import controller
from .stats62 import LABEL, summary
from .tables62 import profiles,tables
from .stages62 import phases

HERE = Path(__file__).resolve().parent
REPORT = '多棋联合推送对照.html'


def study(row,side=None):
    side = row['side'] if side is None else side
    if side not in (0,1):
        raise ValueError('参测方异常')
    roles = profiles(row)
    return dict(side=side, roles=list(roles), labels=[LABEL[x] for x in roles],
                case=row['case'], pushes=[a for a in row['actions'] if a['team']==side])


def replay_page(data):
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    base=output.html(payload)
    js=(HERE/'review62.js').read_text(encoding='utf8')
    inject="$('close').onclick=()=>$('modal').close();events();"
    hook=' detail(f);'
    if base.count(inject)!=1 or base.count(hook)!=1:
        raise ValueError('基础回放模板有变化')
    return base.replace(hook,hook+'paint62(f);').replace(inject,js+'\n'+inject)


def reproduce(meta,rows,code,inspect=None):
    i=next((i for i,r in enumerate(rows) if r['case']==code),None)
    if i is None:
        raise ValueError('未找到该局，请核对逐场成绩表')
    with controller(meta['drive']) as dll:
        row,data=batch.game(batch.keys(meta)[i],meta['profile'],dll,keep=True)
    if batch.encode(row)!=batch.encode(rows[i]):
        raise ValueError('复现与原始记录不同，请核对引擎、处理器及参数')
    data['study']=study(row,inspect)
    return data


def attach(folder,meta,rows,code,title=None,inspect=None):
    data=reproduce(meta,rows,code,inspect)
    name=title or code
    if not name or not all(c.isalnum() or c in '-_· ' for c in name):
        raise ValueError('回放文件名异常')
    dest=folder/'回放'
    dest.mkdir(exist_ok=True)
    path=dest/(name+'.html')
    body=replay_page(data).encode('utf8')
    if path.exists() and path.read_bytes()!=body:
        raise FileExistsError('已有同名回放，内容不同 '+name)
    if not path.exists():
        batch.write_atomic(path,body)
    return path


def replay(folder,meta,rows,code):
    data=reproduce(meta,rows,code)
    target=output.save(data,folder/'单局复现')
    batch.write_atomic(target,replay_page(data).encode('utf8'))
    return target


def examples(folder):
    result=[]
    for p in sorted((folder/'回放').glob('*.html')):
        if not all(c.isalnum() or c in ' -_·' for c in p.stem):
            continue
        data=json.loads(p.read_text(encoding='utf8').split('id="payload">')[1].split('</script>')[0])
        result.append(dict(title=p.stem,case=data['study']['case'],href='回放/'+quote(p.name)))
    return result


def render(stats,rows,samples):
    brief=[]
    for r in rows:
        for side in ((0,1) if r['variant']=='auto' else [r['side']]):
            a=[q for q in r['actions'] if q['team']==side]
            brief.append([r['block'], r['width'], r['variant'], side, r['case'], r['seed'],
                          r['score'][side], r['score'][1-side], int(r['winner']==side),
                          r['stats']['contacts'], [[q['start_ms'],q['targets'],q['near'],
                          q['helped'],q['gain'],q['wrong'],q['exit'],
                          q.get('forecast',{}).get('own'),q.get('forecast',{}).get('projected')]
                          for q in a]])
    payload=dict(stats=stats, cases=brief, samples=samples)
    template=(HERE/'report62.html').read_text(encoding='utf8')
    if template.count('__STUDY__')!=1:
        raise ValueError('报告模板错误')
    return template.replace('__STUDY__',json.dumps(payload,ensure_ascii=False,allow_nan=False,
                            separators=(',',':')).replace('<',r'\u003c'))


def publish(folder,meta,rows):
    stats=summary(meta,rows)
    tables(folder,meta,rows,stats)
    phases(folder,rows)
    batch.write_atomic(folder/'统计摘要.json',json.dumps(stats,ensure_ascii=False,
                       allow_nan=False,indent=2).encode('utf8'))
    page=folder/REPORT
    batch.write_atomic(page,render(stats,rows,examples(folder)).encode('utf8'))
    return page
