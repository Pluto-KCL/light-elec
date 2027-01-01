"""Supplementary V7.0 guarded policy. The original mc70 protocol is frozen."""
import argparse
from datetime import datetime
from pathlib import Path
import webbrowser
from sim6 import trial70 as trial


def main():
    p=argparse.ArgumentParser(description='V7.0 限制改选复验')
    p.add_argument('--master',type=int,default=70371)
    p.add_argument('--n',type=int,default=2)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--drive',choices=('c','python'),default='c')
    p.add_argument('--widths',nargs='+',type=int,choices=(600,510,440),default=(440,))
    p.add_argument('--variants',nargs='+',choices=tuple(trial.PAIRS),default=trial.VARIANTS)
    p.add_argument('--out',type=Path)
    p.add_argument('--raw-only',action='store_true')
    p.add_argument('--open',action='store_true')
    p.add_argument('--example')
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--resume',action='store_true')
    mode.add_argument('--report',action='store_true')
    mode.add_argument('--case')
    a=p.parse_args()
    if (a.resume or a.report or a.case) and not a.out:
        p.error('恢复、复算或单局复现需指定 --out')
    if (a.raw_only and (a.report or a.case or a.open or a.example)) or (a.case and a.example):
        p.error('请分别使用批量运行、报告和单局复现选项')
    root=(a.out or Path(__file__).resolve().parent/'V7.0-本地实验'/datetime.now().strftime('%Y%m%d-%H%M%S-复验')).resolve()
    if not a.report and not a.case:
        m=trial.spec(a.master,a.n,a.widths,a.variants,a.drive)
        trial.run(root,m,a.jobs,a.resume)
        if a.raw_only:
            return
    from sim6 import results70
    m,rows=trial.load(root)
    if a.example:
        results70.attach(root,m,rows,a.example)
    page=results70.reproduce(root,m,rows,a.case) if a.case else results70.present(root,m,rows)
    print(page)
    if a.open:
        webbrowser.open(page.as_uri())


if __name__=='__main__':
    main()
