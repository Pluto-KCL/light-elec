"""Reproduce or render the two frozen V7.1 studies in a separate directory."""
import argparse
import json
from pathlib import Path
from sim6 import batch,series71 as series,results71
from sim6.scenarios import blocks

HERE=Path(__file__).resolve().parent
FOLDERS=('密集验收','跨密度验证')


def plans():
    main=series.spec(71641,192,(440,),(*series.DEFAULT,'fixed','fixed62','fixedHead',
                                     'pace','pace62','paceHead'))
    widths=series.spec(71837,64,(510,600),(*series.DEFAULT,'guard1','rival1'))
    return dict(zip(FOLDERS,(main,widths),strict=True))


def check_plan(expected,actual):
    # Runtime details are stored with the results and may differ across machines.
    keys=('n','master','widths','variants','profile','drive','version','count','source','contest')
    if any(actual[k]!=expected[k] for k in keys):
        raise ValueError('实验与声明的方案不一致')


def publish(root):
    expected=plans()
    items=[]
    used=set()
    for name,design in expected.items():
        p=root/name
        cfg=json.loads((p/'manifest.json').read_bytes())
        check_plan(design,cfg)
        seeds=set(blocks(cfg['master'],cfg['n']))
        if used & seeds:
            raise ValueError('独立验证布局重复')
        used.update(seeds)
        items.append(results71.publish(p,prefix=name+'/'))
    target=root/results71.HOME
    batch.write_atomic(target,results71.report(items))
    return target


def main():
    p=argparse.ArgumentParser(description='V7.1 完整验收。默认只展示设计，不自动启动 6016 场。')
    p.add_argument('--out',type=Path)
    g=p.add_mutually_exclusive_group()
    g.add_argument('--run',action='store_true',help='新跑或继续两个实验')
    g.add_argument('--render',action='store_true',help='从现有的两份原始实验重新生成报告和回放')
    p.add_argument('--jobs',type=int,default=4)
    a=p.parse_args()
    configs=plans()
    if not a.run and not a.render:
        print(json.dumps(configs,ensure_ascii=False,indent=2))
        return
    if not a.out:
        p.error('需要单独的 --out 目录')
    root=a.out.resolve()
    if a.run:
        if root==(HERE/'V7.1-实验结果').resolve():
            p.error('请把新的复现实验放在独立目录')
        for name,m in configs.items():
            series.run(root/name,m,a.jobs,resume=True)
    print(publish(root))


if __name__=='__main__':
    main()
