"""Portable V7 reports and audited single-match replays. All links are relative."""
import json
from pathlib import Path
from urllib.parse import quote
from . import batch, output
from .drive import controller
from .guard70 import PAIRS,NAMES
from .trial70 import game,validate
from .stats70 import records,summary
from .tables70 import tables,FILES


HERE=Path(__file__).resolve().parent
REPORT='期望得分与动态深度.html'
OVERVIEW='打开V7.0总览.html'
STATS='统计摘要.json'


def study(row):
    i=row['side']
    roles=list(row['pair'])
    return dict(side=i,roles=roles,labels=[NAMES[v] for v in roles],case=row['case'],
                pushes=[a for a in row['actions'] if a['team']==i])


def safe_json(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')


def replay_page(data):
    base=output.html(safe_json(data))
    js=(HERE/'review70.js').read_text(encoding='utf8')
    inject="$('close').onclick=()=>$('modal').close();events();"
    hook=' detail(f);'
    if base.count(hook)!=1 or base.count(inject)!=1:
        raise ValueError('基础回放模板发生变化')
    return base.replace(hook,hook+'highlight70(f);').replace(inject,js+'\n'+inject)


def run_case(meta,rows,code):
    i=next((i for i,t in enumerate(rows) if t['case']==code),None)
    if i is None:
        raise ValueError('对局编号不存在')
    key=batch.keys(meta)[i]
    with controller(meta['drive']) as dll:
        row,data=game(key,meta['profile'],dll,True)
    validate(row,key)
    if batch.encode(row)!=batch.encode(rows[i]):
        raise ValueError('重新运行与原始记录不匹配，请检查版本和平台')
    data['study']=study(row)
    return data


def attach(folder,meta,rows,code):
    data=run_case(meta,rows,code)
    dest=folder/'回放'
    dest.mkdir(exist_ok=True)
    target=dest/(code+'.html')
    page=replay_page(data).encode('utf8')
    if target.exists() and target.read_bytes()!=page:
        raise FileExistsError('有不同内容的同名回放 '+code)
    if not target.exists():
        batch.write_atomic(target,page)
    return target


def save(data,dest):
    target=output.save(data,dest)
    batch.write_atomic(target,replay_page(data).encode('utf8'))
    return target


def reproduce(folder,meta,rows,code):
    return save(run_case(meta,rows,code),folder/'单局复现')


def compact(row):
    side=row['side']
    actions=[]
    for a in row['actions']:
        if a['team']!=side:
            continue
        f=a.get('forecast',{})
        seq=f.get('sequence',[])
        actions.append([a['start_ms'],a['targets'],a['gain'],a['exit'],a['near'],a['helped'],
           f.get('projected'),f.get('expected'),f.get('p_hit'),f.get('cap'),f.get('depth'),
           [t['uid'] for t in seq],f.get('expanded'),f.get('reason'),f.get('refresh'),
           f.get('pocket'),f.get('changed'),f.get('sequence_s'),f.get('sequence_score'),a['mode'],
           [[q['expected'],q['reach'],q['contribution']] for q in seq],
           f.get('cost'),f.get('exposure'),f.get('greedy_uid'),f.get('p_finish'),
           f.get('guard'),f.get('alternative'),f.get('alt_expected'),f.get('extra_nodes')])
    return [row['case'],row['block'],row['seed'],row['width'],row['variant'],side,
            row['score'][side],row['score'][1-side],int(row['winner']==side),
            row['reason'],row['stats']['contacts'],actions]


def payload(folder,stats,rows):
    cases={r['case'] for r in rows}
    samples={f.stem:'回放/'+quote(f.name) for f in sorted((folder/'回放').glob('*.html'))
             if f.stem in cases}
    try:
        cmd=folder.resolve().relative_to(HERE.parent).as_posix()
    except ValueError:
        cmd=folder.resolve().as_posix()
    return dict(stats=stats,games=[compact(r) for r in rows],samples=samples,
                script='recheck70.py' if 'guard' in stats['meta'] else 'mc70.py',
                names=NAMES,pairs=PAIRS,tables=list(FILES),command=cmd)


def render(data):
    source=(HERE/'report70.html').read_text(encoding='utf8')
    if source.count('__EXPERIMENT__')!=1:
        raise ValueError('缺少数据锚点')
    return source.replace('__EXPERIMENT__',safe_json(data))


def present(folder,meta,rows):
    groups=records(rows)
    s=summary(meta,rows,groups)
    tables(folder,rows,groups,s)
    batch.write_atomic(folder/STATS,batch.encode(s))
    dest=folder/REPORT
    batch.write_atomic(dest,render(payload(folder,s,rows)).encode('utf8'))
    return dest
