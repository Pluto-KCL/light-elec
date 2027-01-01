"""Host-only paired latency tests. Perf counters never enter the simulator."""
import argparse
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns
from bench62 import sample
from sim6 import decision70,push62,guard70
from sim6.scenarios import blocks
from sim6.rules import TEAMS
from sim6.statistics61 import quantile,export

MODES=('joint','greedy','v7','deep','guard')
SCENES=('开局','中盘','收官')
DETAIL='选线计时明细.csv'
SUMMARY='选线计时汇总.csv'


def snapshot(seed,side,scene):
    pos,tracks,other,yaw,now=sample(seed,440,side)
    if scene!='开局':
        # A separate deterministic synthetic spread, with eight pucks already in goal.
        rng=Random(f'v7-mid-{seed}')
        grid=[(x+rng.uniform(-45.,45.),y+rng.uniform(-38.,38.))
              for x in (-650.,-385.,-115.,115.,385.,650.) for y in (-408.,-124.,124.,408.)]
        rng.shuffle(grid)
        for k,t in enumerate(tracks):
            j=k%16
            t['xy']=grid.pop() if j<12 else ((-1 if k<16 else 1)*1260.,(j-13.5)*93.)
    left={'开局':118.,'中盘':76.,'收官':14.}[scene]
    return TEAMS[side],pos,tracks,other[0],yaw,now,{},left


def measure(n,repeat):
    configs=dict(v7=decision70.Search(),greedy=decision70.Search(depth=1),deep=decision70.Search(depth=4))
    records=[]
    for scene in SCENES:
        for j,seed in enumerate(blocks(70831,n),1):
            for side in (0,1):
                args=snapshot(seed,side,scene)
                timing={k:[] for k in MODES}
                samples={}
                for rep in range(-1,repeat):
                    a=(j+side+rep)%len(MODES)
                    for k in MODES[a:]+MODES[:a]:
                        if k=='guard':
                            solver,kwargs=guard70.choose,{}
                        elif k=='joint':
                            solver,kwargs=push62.choose,{}
                        else:
                            solver,kwargs=decision70.choose,dict(settings=configs[k])
                        start=perf_counter_ns()
                        plan=solver(*args,**kwargs)
                        dt=(perf_counter_ns()-start)/1e6
                        if rep<0:
                            samples[k]=plan
                        else:
                            if samples[k]!=plan:
                                raise ValueError('相同输入下出现不同结果')
                            timing[k].append(dt)
                for k in MODES:
                    plan=samples[k]
                    f=plan['forecast'] if plan else {}
                    records.append([scene,j,seed,TEAMS[side],k,int(bool(plan)),
                            f.get('choices',0),f.get('depth',0),f.get('expanded',0),
                            round(median(timing[k]),5)])
    return records


def overview(rows):
    for scene in SCENES:
        for k in MODES:
            group=[r for r in rows if (r[0],r[4])==(scene,k)]
            times=[r[-1] for r in group]
            yield [scene,k,len(group),sum(r[5] for r in group),
                   *[round(quantile(times,q),4) for q in (.5,.95,.99,1.)],
                   sum(t>20 for t in times),round(sum(r[8] for r in group)/len(group),2)]


def main():
    p=argparse.ArgumentParser(description='桌面选线计时')
    p.add_argument('--n',type=int,default=40)
    p.add_argument('--repeat',type=int,default=3)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    if not 1<=a.n<=500 or not 1<=a.repeat<=30:
        p.error('检查样本数与重复次数')
    data=measure(a.n,a.repeat)
    rows=list(overview(data))
    for row in rows:
        print(*row)
    if a.out:
        a.out.mkdir(parents=True,exist_ok=True)
        export(a.out/DETAIL,['场景','组','种子','颜色','策略','找到路线','候选数','展开深度','展开节点','中位ms'],data)
        export(a.out/SUMMARY,['场景','策略','输入数','找到路线数','P50ms','P95ms','P99ms','最大ms',
                               '超过20ms样本数','平均展开节点'],rows)


if __name__=='__main__':
    main()
