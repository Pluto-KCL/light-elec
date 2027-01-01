"""Microbenchmark the extra observer, optional reweighting and clearance checks.

Standard-library-only. No vehicle, serial, model or physical simulator access.
Each group uses a fixed synthetic stress case, not a real-time guarantee.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
from time import perf_counter_ns

from intent71 import Behavior, HORIZONS, Intent
from sim6.clear71 import clearance
from sim6.contest71 import availability, reserve, retain, stake
from sim6.rules import PIECES,TEAMS
from sim6.scenarios import board

SCENES=('observe','predict4','meter','clearance32','stake32','availability32')


def prepare():
    points=board(711,440)
    tokens=[dict(uid=i,team=TEAMS[t],xy=p,points=value,probability=.98,seen=960)
            for i,(p,(t,_,value)) in enumerate(zip(points,PIECES,strict=True))]
    observer=Behavior('red')
    def update(k):
        stamp=k*40
        report=dict(uid=1,seen_ms=stamp,confirmed=True,coasting=False,
                    xy=(320.+(k%36)*5.8,35.),velocity=(145.,0.))
        if k%36==0:
            observer.reset()
        return observer.update(stamp+40,stamp,[report],tokens)
    backing=Intent(1000,960,1,1,(920.,5.),(-155.,0.),'return',.93,685.)
    push=Intent(1000,960,1,1,(-345.,12.),(158.,-5.),'push',.95)
    pose=(491.,5.,0.)
    other=(*backing.xy,188.,*backing.velocity)
    assert clearance(pose,backing,tokens,'travel') is not None
    assert availability('red',(1050,100),tokens,push,1000)[1]
    def budget():
        value=stake('red',(344.,0,math.pi),math.pi,tokens,1000)
        return retain((344.,0),backing,value,50.)
    return [update,lambda i:tuple(push.point(t/1000) for t in HORIZONS),
            lambda i:reserve(pose,(255,0,0),other,backing,'travel'),
            lambda i:clearance(pose,backing,tokens,'travel'),
            lambda i:budget(),
            lambda i:availability('red',(1050,100),tokens,push,1000)]


def summarize(samples):
    summary={}
    for k in SCENES:
        numbers=sorted(t for name,i,t in samples if name==k)
        if not numbers or min(numbers)<0:
            raise ValueError('invalid timing sample')
        def percentile(p):
            return numbers[max(0,math.ceil(p*len(numbers))-1)]/1000.
        summary[k]=dict(n=len(numbers),p50_us=percentile(.5),p95_us=percentile(.95),
                        p99_us=percentile(.99),max_us=percentile(1.))
    return summary


def benchmark(n):
    if type(n) is not int or not 20<=n<=100000:
        raise ValueError('n 必须为 20 至 100000')
    ops=prepare()
    samples=[]
    for name,fn in zip(SCENES,ops,strict=True):
        for i in range(72):
            fn(i)
        for i in range(n):
            t=perf_counter_ns()
            fn(i)
            samples.append((name,i,perf_counter_ns()-t))
    return samples


def main():
    p=argparse.ArgumentParser(description='V7.1 增量步骤独立桌面计时，单位微秒')
    p.add_argument('--n',type=int,default=1500)
    p.add_argument('--out',type=Path,help='新的输出目录')
    a=p.parse_args()
    samples=benchmark(a.n)
    result=dict(python=platform.python_version(),machine=platform.machine(),os=platform.system(),
                summary=summarize(samples))
    text=json.dumps(result,indent=2,ensure_ascii=False)
    print(text)
    if a.out:
        a.out.mkdir(parents=True,exist_ok=False)
        with (a.out/'samples.csv').open('x',encoding='utf8',newline='') as f:
            w=csv.writer(f)
            w.writerow(['step','index','ns'])
            w.writerows(samples)
        (a.out/'summary.json').write_text(text,encoding='utf8')


if __name__=='__main__':
    main()
