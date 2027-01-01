"""Paired whole-match experiment. Parent commits one verified game at a time."""
import atexit
import gc
import gzip
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import platform
import shutil
import sqlite3
import time
import zlib

from .drive import controller
from .ablation import FirstLaneMatch
from .opposition import StationaryMatch, NAMES
from .measure import MeasuredMatch
from .output import audit
from .scenarios import WIDTHS, VARIANTS, matrix, params
from .world import pm
from .settle61 import CheckedStop, NOT_SETTLED

HERE = Path(__file__).resolve().parent
SCHEMA = 1


def encode(o):
    return json.dumps(o,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True).encode('utf8')


def case_name(key):
    block,seed,width,variant,side = key
    letter = 'B' if variant=='auto' else ('R','W')[side]
    return f'{block+1:03}-{width}-{variant}-{letter}'


def signature():
    digest = hashlib.sha256()
    files = ['agent.py','engine.py','drive.py','world.py','measure.py','rules.py',
             'scenarios.py','sim_drive.c','output.py','../motion.c','../motion.h',
             '../planner.py','../navigation.py','../match_config.py','../travel_time.py',
             '../protocol.py','../opponents.py','../strategy.py','../safe_intervals.py',
             '../push_model.py']
    for name in files:
        digest.update(name.encode())
        digest.update((HERE/name).read_bytes().replace(b'\r\n',b'\n'))
    return digest.hexdigest()


def manifest(master, n, profile='random', drive='c', widths=WIDTHS, variants=VARIANTS):
    if drive not in ('c','python') or profile not in ('random','nominal'):
        raise ValueError('profile/drive')
    if (not widths or len(set(widths))!=len(widths) or not set(widths)<=set(WIDTHS)
            or not variants or len(set(variants))!=len(variants) or
            not set(variants)<=set(NAMES) or 'auto' not in variants):
        raise ValueError('必须有 auto 对照，密度与策略不可重复')
    spec = dict(master=master,n=n,widths=list(widths),variants=list(variants))
    extra = (dict(staged_source=hashlib.sha256((HERE/'ablation.py').read_bytes().replace(
        b'\r\n',b'\n')).hexdigest()) if 'staged' in variants else {})
    if 'solo' in variants:
        extra['solo_source']=hashlib.sha256((HERE/'opposition.py').read_bytes().replace(
            b'\r\n',b'\n')).hexdigest()
    return dict(spec,**extra,profile=profile,drive=drive,schema=SCHEMA,source=signature(),
                pymunk=pm.version,python=platform.python_version(),arch=platform.machine(),
                count=sum(1 for _ in matrix(**spec)))


def keys(meta):
    return list(matrix(meta['master'],meta['n'],meta['widths'],meta['variants']))


def check(row):
    if not row['frames'] or len(row['teams'])!=2 or len(row['score'])!=2:
        raise ValueError('incomplete game')
    if row['duration']!=120000 or row['reason'] not in ('mass','gold','regular'):
        raise ValueError('未决或不足 120 秒，整批不生成完整统计')
    if row['winner'] not in (0,1) or not all(0<=v<=45 for v in row['score']):
        raise ValueError('bad score')
    for side in (0,1):
        t = row['teams'][side]
        if sum(t['time'].values())!=row['duration'] or t['held_unique']>row['score'][side]:
            raise ValueError('time or final attribution')
        prev = 0
        attempts = [a for a in row['actions'] if a['team']==side]
        if len(attempts)>t['plans']:
            raise ValueError('missing plan')
        for a in attempts:
            if not (prev<=a['start_ms']<=a['stop_ms']<=a['check_ms']<=row['duration']):
                raise ValueError('overlapping or invalid push intervals')
            if not (set(a['held'])<=set(a['helped'])<=set(a['moved'])<=set(a['linked'])
                    and set(a['front'])<=set(a['touch'])<=set(a['linked'])
                    and set(a['target'])<=set(a['helped'])<=set(a['new'])
                    and 0<=a['clean_gain']<=a['gain']<=45):
                raise ValueError('inconsistent contact chain')
            prev = a['check_ms']


def game(key,profile,dll,keep=False):
    block,seed,width,variant,side = key
    cls = {'staged':FirstLaneMatch,'solo':StationaryMatch}.get(variant,MeasuredMatch)
    if variant not in NAMES:
        from .match62 import JointMatch, PAIRS
        if variant not in PAIRS:
            raise ValueError('未知比赛策略')
        cls=JointMatch
    args = params(seed,profile),dll,width,variant,side
    match = cls(*args)
    try:
        data = match.run()
    except RuntimeError as e:
        if str(e)!=NOT_SETTLED:
            raise
        class Reviewed(CheckedStop,cls):
            pass
        match=Reviewed(*args)
        data=match.run()
    audit(data)
    row = match.summary(data)
    row.update(case=case_name(key),block=block+1,seed=seed)
    check(row)
    # Drop cycles between bound callbacks, the match and its physics space.
    match.frames = []
    del match
    if keep:
        return row,data
    return row


def init_worker(drive):
    global LIB
    ctx = controller(drive)
    LIB = ctx.__enter__()
    atexit.register(ctx.__exit__,None,None,None)


def work(key,profile):
    result = game(key,profile,LIB)
    gc.collect()
    return zlib.compress(encode(result),level=4)


def write_atomic(path,body):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_bytes(body)
    tmp.replace(path)


def run(folder,meta,jobs=4,resume=False,reference=None,*,reuse_flat=False):
    """Keep the SQLite checkpoint for interruption. A gzip is the portable result."""
    if not 1<=jobs<=32:
        raise ValueError('并行数应为 1 … 32')
    if meta['drive']=='c' and not shutil.which('gcc'):
        raise RuntimeError('未找到 GCC。可指定 --drive python 单独跑简化底盘。')
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    joblist = keys(meta)
    lookup = {case_name(k):k for k in joblist}
    meta_path = folder/'manifest.json'
    base = folder/'progress.sqlite'
    if meta_path.exists():
        if not resume:
            raise FileExistsError('已有批次，请更换目录或指定 --resume')
        if meta != json.loads(meta_path.read_bytes()):
            raise ValueError('场景、版本或代码不同，不能混合断点')
        if (folder/'games.jsonl.gz').exists():
            load(folder)
            print('此批次已完整核验，无需重新计算',flush=True)
            return
    else:
        if any(folder.iterdir()):
            raise FileExistsError('请指定空目录')
        write_atomic(meta_path,encode(meta))
    start=time.perf_counter()
    db=sqlite3.connect(base)
    try:
        db.execute('create table if not exists results(id text primary key, payload blob not null)')
        done=set()
        if reference:
            prev,baseline=load(reference)
            fields=("master","n","profile","drive","schema","source","pymunk","python","arch")
            if any(meta[k]!=prev[k] for k in fields) or not set(meta["widths"])<=set(prev["widths"]):
                raise ValueError("参照批次条件不同")
            with db:
                for ref in baseline:
                    if ref["case"] in lookup and (ref["variant"]=="auto" or
                                                  (reuse_flat and ref["variant"]=="flat")):
                        db.execute("insert or ignore into results values (?,?)",
                                   (ref["case"],zlib.compress(encode(ref))))
            del baseline
        for uid,raw in db.execute('select id,payload from results'):
            rec=json.loads(zlib.decompress(raw))
            if uid not in lookup or rec['case']!=uid or rec['seed']!=lookup[uid][1]:
                raise ValueError('断点编号不匹配')
            check(rec)
            done.add(uid)
        total=len(joblist)
        pending=[k for k in joblist if case_name(k) not in done]
        n0=total-len(pending)
        def progress(n,uid):
            elapsed=time.perf_counter()-start
            row=dict(finished=n,total=total,previous=n0,seconds=round(elapsed,2),last=uid)
            write_atomic(folder/'progress.json',encode(row))
            print(f'{n}/{total}    {elapsed:.1f} s    {uid}',flush=True)
        progress(n0,'start')
        if pending:
            with ProcessPoolExecutor(max_workers=min(jobs,len(pending)),
                                     initializer=init_worker,initargs=(meta['drive'],)) as pool:
                it=iter(pending)
                active={}
                def submit():
                    key=next(it,None)
                    if key is not None:
                        active[pool.submit(work,key,meta['profile'])]=case_name(key)
                for _ in range(jobs*2):
                    submit()
                while active:
                    result=next(as_completed(active))
                    uid=active.pop(result)
                    try:
                        raw=result.result()
                    except Exception:
                        print('失败局次',uid,flush=True)
                        for f in active:
                            f.cancel()
                        raise
                    with db:
                        db.execute('insert into results values (?,?)',(uid,raw))
                    done.add(uid)
                    if len(done)%max(1,min(10,total//20))==0 or len(done)==total:
                        progress(len(done),uid)
                    submit()
        if len(done)!=total:
            raise RuntimeError('缺少局次')
        tmp=folder/'games.jsonl.gz.tmp'
        with tmp.open('wb') as dest,gzip.GzipFile(filename='',mode='wb',fileobj=dest,mtime=0) as zipped:
            for key in joblist:
                raw=db.execute('select payload from results where id=?',(case_name(key),)).fetchone()[0]
                zipped.write(zlib.decompress(raw)+b'\n')
        tmp.replace(folder/'games.jsonl.gz')
    finally:
        db.close()


def load(folder):
    root=Path(folder)
    meta=json.loads((root/'manifest.json').read_bytes())
    if meta['schema']!=SCHEMA:
        raise ValueError('unknown batch schema')
    joblist=keys(meta)
    rows=[]
    with gzip.open(root/'games.jsonl.gz','rb') as src:
        for key,line in zip(joblist,src,strict=True):
            r=json.loads(line)
            if (r['case']!=case_name(key) or (r['block']-1,r['seed'],r['width'],r['variant'],r['side'])!=key
                    or r['drive']!=('motion.c' if meta['drive']=='c' else 'python')):
                raise ValueError('对局不匹配')
            check(r)
            rows.append(r)
    if not rows or len(rows)!=meta['count']:
        raise ValueError('缺少局次')
    return meta,rows
