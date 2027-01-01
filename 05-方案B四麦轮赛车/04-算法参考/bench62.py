"""Paired CPU timing for the sweep fallback only. Never used to choose actions."""
import argparse
from math import pi
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

from sim6.agent import Pilot
from sim6.match62 import JointPilot
from sim6.rules import PIECES, TEAMS, Settings
from sim6.scenarios import blocks,board
from sim6.statistics61 import export, quantile

# Synthetic snapshots at the end of the start approach; both solvers see identical inputs.
def sample(seed,width,side):
    sign=1 if side else -1
    pos=(sign*1070.,sign*672.)
    yaw=pi if side else 0.
    opponent=[(-pos[0],-pos[1],188.,0.,0.)]
    rng=Random(f'bench62-{seed}-{side}')
    tracks=[]
    for uid,xy in enumerate(board(seed,width)):
        t,_,points=PIECES[uid]
        tracks.append(dict(uid=uid,team=TEAMS[t],points=points,probability=.98,
                           xy=tuple(v+rng.gauss(0,3.) for v in xy),seen=960))
    return pos,tracks,opponent,yaw,1000


def measure(n,repeat):
    raw=[]
    for width in (440,510,600):
        for j,seed in enumerate(blocks(62301,n)):
            for side in (0,1):
                args=sample(seed,width,side)
                cfg=Settings(seed=seed)
                flat=Pilot(cfg,side,False,None)
                flat.lane_prior=False
                joint=JointPilot(cfg,side,False,None)
                joint.left=119.
                pilots=(flat,joint)
                times=[[],[]]
                plans=[None,None]
                # Untimed warm-up, alternate execution order per sample and repetition.
                for trial in range(-1,repeat):
                    for which in ((0,1) if (j+side+trial)%2 else (1,0)):
                        p=pilots[which]
                        start=perf_counter_ns()
                        result=p._sweep(*args)
                        elapsed=(perf_counter_ns()-start)/1.e6
                        if trial<0:
                            plans[which]=result
                        else:
                            if result!=plans[which]:
                                raise ValueError('相同观测的重复选线不一致')
                            times[which].append(elapsed)
                raw.append([width,j+1,seed,TEAMS[side],int(plans[0] is not None),int(plans[1] is not None),
                            joint.forecast['choices'] if joint.forecast else 0,
                            round(median(times[0]),5),round(median(times[1]),5)])
    return raw


def overview(raw):
    rows=[]
    for w in (440,510,600):
        for k,policy in ((-2,'flat'),(-1,'joint')):
            v=[r[k] for r in raw if r[0]==w]
            rows.append([w,policy,len(v),*[round(quantile(v,q),4) for q in (.50,.95,.99,1.)],
                         sum(x>20 for x in v)])
    return rows


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--n',type=int,default=50)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if not 1<=args.n<=1000 or not 1<=args.repeat<=30:
        p.error('请检查组数与重复次数')
    raw=measure(args.n,args.repeat)
    rows=overview(raw)
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
        export(args.out/'选线计时明细.csv',['布棋边长mm','组','种子','参测色','flat可行','joint可行','候选数',
               'flat中位耗时ms','joint中位耗时ms'],raw)
        export(args.out/'选线计时汇总.csv',['布棋边长mm','策略','样本数','P50ms','P95ms','P99ms',
               '最大ms','超过20ms样本数'],rows)
    for r in rows:
        print(*r)


if __name__=='__main__':
    main()
