"""Separate post-validation experiment, always accompanied by fresh controls."""
from concurrent.futures import ProcessPoolExecutor
import gc
import gzip
import hashlib
import json
from pathlib import Path
import time
import zlib
from . import batch,series70
from .guard70 import GuardMatch,ALIASES,PAIRS,NAMES,DYNAMIC,ONE
from .scenarios import params
from .settle61 import CheckedStop,NOT_SETTLED

VARIANTS=('joint','greedy','deep','v7','guard','guard62','guard1')
VERSION='V7.0-guard'


def fingerprint():
    h=hashlib.sha256(series70.fingerprint().encode())
    for f in ('guard70.py','trial70.py'):
        h.update(f.encode())
        h.update(Path(__file__).with_name(f).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def spec(master,n,widths=(440,),variants=VARIANTS,drive='c',profile='random'):
    if not variants or len(set(variants))!=len(variants) or not set(variants)<=set(PAIRS):
        raise ValueError('对阵重复或未知')
    cfg=series70.spec(master,n,widths,('v7',),drive,profile)
    cfg.update(version=VERSION,variants=list(variants),guard=fingerprint())
    cfg['count']=len(batch.keys(cfg))
    return cfg


def ref(key):
    b,seed,w,v,i=key
    return b,seed,w,ALIASES[v],i


def validate(row,key):
    variant,side=key[3:]
    if variant not in ALIASES:
        return series70.validate(row,key)
    alias=ref(key)
    if row['variant']!=variant or row['case']!=batch.case_name(key) or (
            row['pair'][side],row['pair'][1-side])!=PAIRS[variant]:
        raise ValueError('复验对阵不符')
    pair=list(row['pair'])
    pair[side]='v7'
    # Reuse all structural checks on the same constituent policies without
    # modifying a locked registry or the recorded row.
    series70.validate(dict(row,pair=pair,case=batch.case_name(alias),variant=alias[3]),alias)
    for a in row['actions']:
        f=a.get('forecast',{})
        if a['team']!=side or 'expected' not in f:
            continue
        if (not 0<=f['extra_nodes']<=ONE.roots
                or not 1<=f['expanded']-f['extra_nodes']<=DYNAMIC.nodes
                or f['changed']!=(f['guard']=='allow') or
                f['guard'] not in ('allow','only_route','same','reach','moved','points',
                                   'time','risk','detour','reachable')):
            raise ValueError(row['case']+' 复选核对异常')
        if f['changed'] and (len(f['sequence'])<2 or f['sequence'][1]['uid'] in f['driven']):
            raise ValueError(row['case']+' 预览目标不稳')


def game(key,profile,dll,keep=False):
    if key[3] not in ALIASES:
        return series70.game(key,profile,dll,keep)
    b,seed,w,v,side=key
    args=params(seed,profile),dll,w,ALIASES[v],side
    match=GuardMatch(*args)
    try:
        data=match.run()
    except RuntimeError as exc:
        if str(exc)!=NOT_SETTLED:
            raise
        class Reviewed(CheckedStop,GuardMatch):
            pass
        match=Reviewed(*args)
        data=match.run()
    pair=list(match.pair)
    pair[side]='guard'
    data['case'].update(variant=v,pair=pair,description=NAMES['guard'])
    data['version']=VERSION
    batch.audit(data)
    row=match.summary(data)
    row.update(pair=pair,variant=v,case=batch.case_name(key),block=b+1,seed=seed)
    validate(row,key)
    match.frames=[]
    return (row,data) if keep else row


def load(folder):
    m,rows=batch.load(folder)
    if (m.get('version')!=VERSION or m.get('guard')!=fingerprint() or
            m.get('policy')!=series70.fingerprint() or m['source']!=batch.signature()):
        raise ValueError('复验版本不匹配')
    for row,key in zip(rows,batch.keys(m),strict=True):
        validate(row,key)
    return m,rows


def _evaluate(arg):
    key,profile=arg
    row=game(key,profile,batch.LIB)
    validate(row,key)
    gc.collect()
    return zlib.compress(batch.encode(row),level=3)


def run(folder,m,jobs,resume=False):
    """Atomic per-game checkpoints allow recovery without modifying old runs."""
    if not 1<=jobs<=32 or m.get('guard')!=fingerprint():
        raise ValueError('核对策略或并行数')
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/'manifest.json'
    if manifest.exists():
        if not resume or json.loads(manifest.read_bytes())!=m:
            raise ValueError('请指定空目录或核对 --resume 参数')
        if (folder/'games.jsonl.gz').is_file():
            load(folder)
            return
    elif any(folder.iterdir()):
        raise ValueError('请指定空目录')
    else:
        batch.write_atomic(manifest,batch.encode(m))
    cache=folder/'checkpoints'
    cache.mkdir(exist_ok=True)
    def path(key):
        return cache/(batch.case_name(key)+'.z')
    keys=batch.keys(m)
    todo=[k for k in keys if not path(k).exists()]
    done=len(keys)-len(todo)
    start=time.perf_counter()
    print(f'{done}/{len(keys)}',flush=True)
    if todo:
        with ProcessPoolExecutor(max_workers=min(len(todo),jobs),initializer=batch.init_worker,
                                 initargs=(m['drive'],)) as pool:
            calls=pool.map(_evaluate,((k,m['profile']) for k in todo))
            for k,body in zip(todo,calls,strict=True):
                batch.write_atomic(path(k),body)
                done+=1
                if done%16==0 or done==len(keys):
                    print(f'{done}/{len(keys)}  {time.perf_counter()-start:.1f}s',flush=True)
    if fingerprint()!=m['guard'] or batch.signature()!=m['source']:
        raise RuntimeError('策略或实验条件在运行中发生改变')
    tmp=folder/'games.jsonl.gz.tmp'
    with tmp.open('wb') as buf,gzip.GzipFile(filename='',mode='wb',fileobj=buf,mtime=0) as f:
        for k in keys:
            record=zlib.decompress(path(k).read_bytes())
            validate(json.loads(record),k)
            f.write(record+b'\n')
    tmp.replace(folder/'games.jsonl.gz')
