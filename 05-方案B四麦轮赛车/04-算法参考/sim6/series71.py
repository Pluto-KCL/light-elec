"""Paired, resumable V7.1 matches. Reuse frozen V7.0 controls unchanged."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import gc
import gzip
import hashlib
import json
import math
from pathlib import Path
import time
import zlib
from intent71 import HORIZONS, MODES
from . import batch,series70,trial70
from .match71 import ContestMatch,PAIRS as NEW_PAIRS,NEW
from .scenarios import params, matchup
from .settle61 import CheckedStop,NOT_SETTLED

CONTROLS = ('guard','guard62','guard1','guardFlat')
PAIRS = {**{k:trial70.PAIRS[k] for k in CONTROLS}, **NEW_PAIRS}
DEFAULT = ('guard','rival','guard62','rival62','head')
VERSION='V7.1'


def fingerprint():
    h=hashlib.sha256(trial70.fingerprint().encode())
    for f in ('../intent71.py','contest71.py','clear71.py','match71.py','series71.py'):
        h.update(f.encode())
        h.update(Path(__file__).parent.joinpath(f).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def spec(master,n,widths=(440,),variants=DEFAULT,drive='c',profile='random'):
    if not variants or len(set(variants))!=len(variants) or not set(variants)<=set(PAIRS):
        raise ValueError('对阵重复或未知')
    cfg=trial70.spec(master,n,widths,('guard',),drive,profile)
    cfg.update(version=VERSION,variants=list(variants),contest=fingerprint())
    cfg['count']=len(batch.keys(cfg))
    return cfg


def validate(row,key):
    b,seed,w,v,i=key
    if v in CONTROLS:
        trial70.validate(row,key)
        return
    if (v not in NEW_PAIRS or i not in (0,1) or row['variant']!=v or
            row['case']!=batch.case_name(key) or (row['pair'][i],row['pair'][1-i])!=PAIRS[v]):
        raise ValueError('策略或颜色不匹配')
    # Reuse the frozen V7.0 plan/score checks for each side that uses a
    # guarded search. Use a separate view and never relabel the stored record.
    for side,name in enumerate(row['pair']):
        if name not in NEW|{'guard'}:
            continue
        control=(b,seed,w,'guard',side)
        view=dict(row,case=batch.case_name(control),variant='guard',side=side,
                  pair=['guard','auto'][::1 if side==0 else -1],
                  actions=[a for a in row['actions'] if a['team']==side])
        trial70.validate(view,control)
    batch.check(row)
    c=row['stats']['controllers'][i]
    if (not 0<=c['predicted']<=c['observed']<=600 or not 0<=c['saved_push']<=c['holds']
         or not 0<=c['reserve_ms']<=row['duration'] or not 0<=c['retain_ms']<=row['duration']):
        raise ValueError('观测或动作时长错误')
    for mode,groups in row['errors'].items():
        prev=c['predicted']
        if mode not in MODES or len(groups)!=len(HORIZONS):
            raise ValueError('预测时域或行为标签错误')
        for n,a,b in groups:
            if type(n) is not int or not 0<=n<=prev or not all(
                    math.isfinite(z) and 0<=z<=n*4100 for z in (a,b)):
                raise ValueError('轨迹误差异常')
            prev=n
    if sum(groups[0][0] for groups in row['errors'].values())>c['predicted']:
        raise ValueError('预测帧数异常')


def game(key,profile,dll,keep=False):
    b,seed,w,v,side=key
    if v in CONTROLS:
        return trial70.game(key,profile,dll,keep)
    args=params(seed,profile),dll,w,v,side
    match=ContestMatch(*args)
    try:
        data=match.run()
    except RuntimeError as exc:
        if str(exc)!=NOT_SETTLED:
            raise
        class Reviewed(CheckedStop,ContestMatch):
            pass
        match=Reviewed(*args)
        data=match.run()
    batch.audit(data)
    row=match.summary(data)
    row.update(case=batch.case_name(key),block=b+1,seed=seed)
    validate(row,key)
    match.frames=[]
    return (row,data) if keep else row


def load(folder):
    m,rows=batch.load(folder)
    expected=spec(m['master'],m['n'],m['widths'],m['variants'],m['drive'],m['profile'])
    if any(m.get(k)!=v for k,v in expected.items() if k not in ('arch','python','pymunk')):
        raise ValueError('对照或当前策略指纹不一致')
    for row,key in zip(rows,batch.keys(m),strict=True):
        check_record(row,key,m)
    return m,rows


def check_record(row,key,m):
    validate(row,key)
    cfg=matchup(params(key[1],m['profile']),'auto',key[4])
    if (row['drive']!=('motion.c' if m['drive']=='c' else 'python')
            or batch.encode(row['config'])!=batch.encode(asdict(cfg))):
        raise ValueError('底盘或场景随机参数不匹配')


def _evaluate(arg):
    key,profile=arg
    row=game(key,profile,batch.LIB)
    gc.collect()
    return zlib.compress(batch.encode(row),level=3)


def run(folder,m,jobs,resume=False):
    if not 1<=jobs<=32 or m!=spec(m['master'],m['n'],m['widths'],m['variants'],m['drive'],m['profile']):
        raise ValueError('核对指纹、参数或并行数')
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/'manifest.json'
    if manifest.exists():
        if not resume or json.loads(manifest.read_bytes())!=m:
            raise ValueError('请使用空目录或核对 --resume 参数')
        if (folder/'games.jsonl.gz').is_file():
            load(folder)
            return
    elif any(folder.iterdir()):
        raise ValueError('请指定空目录')
    else:
        batch.write_atomic(manifest,batch.encode(m))
    cache=folder/'checkpoints'
    cache.mkdir(exist_ok=True)
    def path(k):
        return cache/(batch.case_name(k)+'.z')
    keys=batch.keys(m)
    todo=[]
    for k in keys:
        try:
            check_record(json.loads(zlib.decompress(path(k).read_bytes())),k,m)
        except (FileNotFoundError,ValueError,zlib.error,KeyError,IndexError,TypeError,AttributeError):
            todo.append(k)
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
    if fingerprint()!=m['contest'] or batch.signature()!=m['source']:
        raise RuntimeError('试验过程中策略或环境改变')
    tmp=folder/'games.jsonl.gz.tmp'
    with tmp.open('wb') as buf,gzip.GzipFile(filename='',mode='wb',fileobj=buf,mtime=0) as f:
        for k in keys:
            record=zlib.decompress(path(k).read_bytes())
            check_record(json.loads(record),k,m)
            f.write(record+b'\n')
    tmp.replace(folder/'games.jsonl.gz')
