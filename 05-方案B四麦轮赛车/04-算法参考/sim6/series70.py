"""Paired V7.0 batch runner. Uses V6.1 scenarios, controller, row format and audits."""
import gc
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sqlite3
import time
import zlib
from . import batch
from .match70 import ExpectedMatch, PAIRS, PROFILES
from .protocol62 import fingerprint as prior
from .scenarios import params, WIDTHS
from .settle61 import CheckedStop, NOT_SETTLED


DEFAULT=('joint','v7','duel7')
FULL=(*DEFAULT,'greedy','deep','duel','flat7','frozen','nominal','plain')
FILES=('decision70.py','match70.py','series70.py','escape70.py')
VERSION='V7.0'


def fingerprint():
    h=hashlib.sha256(prior().encode())
    for n in FILES:
        h.update(n.encode())
        h.update(Path(__file__).with_name(n).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def spec(master,n,widths=(440,),variants=DEFAULT,drive='c',profile='random'):
    if (not variants or len(set(variants))!=len(variants) or not set(variants)<=set(PAIRS)
            or not set(widths)<=set(WIDTHS)):
        raise ValueError('对阵或布棋范围错误')
    m=batch.manifest(master,n,profile,drive,widths,('auto',))
    m.update(version=VERSION,variants=list(variants),v62=prior(),policy=fingerprint())
    m['count']=len(batch.keys(m))
    return m


def game(key,profile,dll,keep=False):
    block,seed,width,variant,side=key
    # V6.2 baseline goes through its exact original factory.
    if variant in ('joint','duel'):
        return batch.game(key,profile,dll,keep)
    args=params(seed,profile),dll,width,variant,side
    match=ExpectedMatch(*args)
    try:
        data=match.run()
    except RuntimeError as e:
        if str(e)!=NOT_SETTLED:
            raise
        class Reviewed(CheckedStop,ExpectedMatch):
            pass
        match=Reviewed(*args)
        data=match.run()
    batch.audit(data)
    row=match.summary(data)
    row.update(case=batch.case_name(key),block=block+1,seed=seed)
    batch.check(row)
    match.frames=[]
    return (row,data) if keep else row


def validate(row,key):
    pair=PAIRS[key[3]]
    if (row['block']-1,row['seed'],row['width'],row['variant'],row['side'])!=key:
        raise ValueError('场次参数不匹配')
    if (row['case']!=batch.case_name(key)
            or list(pair if key[4]==0 else pair[::-1])!=list(row['pair'])):
        raise ValueError('红白策略不匹配')
    batch.check(row)
    for a in row['actions']:
        f=a.get('forecast',{})
        if 'expected' not in f:
            continue
        profile=row['pair'][a['team']]
        if (profile not in PROFILES or a['mode']!='sweep'
                or [f['anchor']]!=a['targets'] or f['unit']!='points'
                or not 0<=f['p_hit']<=f['p_finish']<=1 or not 0<=f['expected']<=45
                or not 1<=f['selected']<=f['depth']<=f['cap']<=4
                or f['selected']!=len(f['sequence']) or f['anchor']!=f['sequence'][0]['uid']
                or not 0<f['expanded']<=64 or not f['expected']<=f['sequence_score']<=45
                or len({s['uid'] for s in f['sequence']})!=f['selected']
                or any(s['preview']!=(i!=0) for i,s in enumerate(f['sequence']))
                or (profile=='greedy' and f['cap']!=1)):
            raise ValueError('期望分、序列或预算异常 '+row['case'])
        reach=1.
        for j,q in enumerate(f['sequence']):
            if (not 0<q['eta'] or not 0<=q['arrival']<=1 or not 0<=q['reach']<=1 or
                abs(q['reach']-reach)>3e-5 or abs(q['contribution']-q['expected']*q['reach'])>.00015):
                raise ValueError('序列的条件贡献不一致 '+row['case'])
            reach*=q['arrival']
        if (abs(sum(q['contribution'] for q in f['sequence'])-f['sequence_score'])>.0003 or
                abs(f['sequence_s']-sum(q['eta'] for q in f['sequence'])-1.8*(f['selected']-1))>.003
                or (f['selected']>1 and f['sequence_s']>(120000-a['plan_ms'])/1000+.002)):
            raise ValueError('序列分值或时间不一致 '+row['case'])


def load(folder):
    m,rows=batch.load(folder)
    if (m.get('version')!=VERSION or m['source']!=batch.signature()
        or m['v62']!=prior() or m['policy']!=fingerprint()):
        raise ValueError('实验版本、环境或策略源码不一致')
    for row,key in zip(rows,batch.keys(m),strict=True):
        validate(row,key)
    return m,rows


def _work(key,profile):
    row=game(key,profile,batch.LIB)
    validate(row,key)
    gc.collect()
    return zlib.compress(batch.encode(row),level=3)


def run(folder,meta,jobs=4,resume=False):
    root=Path(folder)
    if not 1<=jobs<=32:
        raise ValueError('并行数应为 1 到 32')
    if meta['policy']!=fingerprint() or meta['source']!=batch.signature():
        raise ValueError('源码版本已变化')
    root.mkdir(parents=True,exist_ok=True)
    specfile=root/'manifest.json'
    final=root/'games.jsonl.gz'
    if specfile.exists():
        if not resume or meta!=json.loads(specfile.read_bytes()):
            raise ValueError('结果已存在或批次、源码不同。请使用新目录或核对 --resume 参数')
        if final.exists():
            load(root)
            return
    else:
        if any(root.iterdir()):
            raise ValueError('需指定空目录')
        batch.write_atomic(specfile,batch.encode(meta))
    todo={batch.case_name(k):k for k in batch.keys(meta)}
    total=len(todo)
    if meta['count']!=total:
        raise ValueError('重复对局')
    started=time.perf_counter()
    db=sqlite3.connect(root/'progress.sqlite')
    try:
        db.execute('CREATE TABLE IF NOT EXISTS games (id TEXT PRIMARY KEY, data BLOB)')
        done=set()
        for name,buf in db.execute('SELECT id,data FROM games'):
            validate(json.loads(zlib.decompress(buf)),todo[name])
            done.add(name)
        def progress(name):
            elapsed=time.perf_counter()-started
            row=dict(done=len(done),total=total,seconds=round(elapsed,1),last=name)
            batch.write_atomic(root/'progress.json',batch.encode(row))
            print(f'{len(done)}/{total}  {elapsed:.1f}s  {name}',flush=True)
        progress('start')
        pending=iter(key for name,key in todo.items() if name not in done)
        if len(done)<total:
            with ProcessPoolExecutor(max_workers=min(jobs,total-len(done)),
                    initializer=batch.init_worker,initargs=(meta['drive'],)) as pool:
                jobs_open={}
                def submit():
                    key=next(pending,None)
                    if key:
                        jobs_open[pool.submit(_work,key,meta['profile'])]=batch.case_name(key)
                for _ in range(jobs*2):
                    submit()
                while jobs_open:
                    result=next(as_completed(jobs_open))
                    name=jobs_open.pop(result)
                    try:
                        body=result.result()
                    except Exception:
                        print('失败局次',name,flush=True)
                        for f in jobs_open:
                            f.cancel()
                        raise
                    with db:
                        db.execute('INSERT INTO games VALUES (?,?)',(name,body))
                    done.add(name)
                    if len(done)%max(1,min(12,total//16))==0 or len(done)==total:
                        progress(name)
                    submit()
        if len(done)!=total or fingerprint()!=meta['policy'] or meta['source']!=batch.signature():
            raise RuntimeError('批次不完整或执行中源码更改')
        tmp=final.with_suffix('.gz.tmp')
        with tmp.open('wb') as dest,gzip.GzipFile(filename='',mode='wb',fileobj=dest,mtime=0) as out:
            for name in todo:
                buf=db.execute('SELECT data FROM games WHERE id=?',(name,)).fetchone()[0]
                out.write(zlib.decompress(buf)+b'\n')
        tmp.replace(final)
    finally:
        db.close()
