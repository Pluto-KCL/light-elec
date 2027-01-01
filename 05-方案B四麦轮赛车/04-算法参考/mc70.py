"""Run new paired simulations, inspect a batch or reproduce one V7.0 case."""
import argparse
from datetime import datetime
from pathlib import Path
import webbrowser
from sim6 import series70 as series


def main():
    p=argparse.ArgumentParser(description='V7.0 期望得分与动态深度实验')
    p.add_argument('--master',type=int,default=70040)
    p.add_argument('--n',type=int,default=3)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--drive',choices=('c','python'),default='c')
    p.add_argument('--profile',choices=('random','nominal'),default='random')
    p.add_argument('--widths',nargs='+',type=int,choices=series.WIDTHS,default=(440,))
    p.add_argument('--variants',nargs='+',choices=tuple(series.PAIRS),default=series.DEFAULT)
    p.add_argument('--out',type=Path)
    p.add_argument('--raw-only',action='store_true')
    p.add_argument('--example',help='为报告附加一场可播放回放，如 001-440-duel7-R')
    p.add_argument('--open',action='store_true')
    m=p.add_mutually_exclusive_group()
    m.add_argument('--resume',action='store_true')
    m.add_argument('--report',action='store_true')
    m.add_argument('--case')
    a=p.parse_args()
    if (a.resume or a.report or a.case) and not a.out:
        p.error('复用已有批次请附 --out')
    if (a.example and (a.case or a.raw_only)) or (a.raw_only and (a.open or a.report or a.case)):
        p.error('请分别使用批量生成、报告和单局复现选项')
    root=(a.out or Path(__file__).resolve().parent/'V7.0-本地实验'/datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    if not (a.report or a.case):
        cfg=series.spec(a.master,a.n,a.widths,a.variants,a.drive,a.profile)
        print(root,cfg['count'],'场',flush=True)
        series.run(root,cfg,a.jobs,a.resume)
        if a.raw_only:
            return
    from sim6.results70 import present, reproduce, attach
    cfg,rows=series.load(root)
    if a.example:
        attach(root,cfg,rows,a.example)
    page=reproduce(root,cfg,rows,a.case) if a.case else present(root,cfg,rows)
    print(page)
    if a.open:
        webbrowser.open(page.as_uri())


if __name__=='__main__':
    main()
