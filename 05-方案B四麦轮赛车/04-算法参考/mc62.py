"""Paired V6.2 matches with unchanged V6.1 rules. See --help."""
import argparse
from datetime import datetime
from pathlib import Path
import webbrowser

from sim6 import batch
from sim6.protocol62 import DEFAULT, VARIANTS, WIDTHS, load, spec


def main():
    parser=argparse.ArgumentParser(description='V6.2 多棋推送同场对照')
    parser.add_argument('--n',type=int,default=3)
    parser.add_argument('--master',type=int,default=62040)
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--drive',choices=('c','python'),default='c')
    parser.add_argument('--profile',choices=('random','nominal'),default='random')
    parser.add_argument('--widths',nargs='+',choices=WIDTHS,type=int,default=(440,))
    parser.add_argument('--variants',nargs='+',choices=VARIANTS,default=DEFAULT)
    parser.add_argument('--reuse',type=Path,help='复用相同条件的 V6.1 原策略和 flat 基准')
    parser.add_argument('--out',type=Path)
    parser.add_argument('--open',action='store_true')
    parser.add_argument('--example',action='append',default=[],metavar='CASE',
                        help='在报告附上一局可复现的回放，可多次指定')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--report',action='store_true')
    mode.add_argument('--case')
    mode.add_argument('--resume',action='store_true')
    parser.add_argument('--raw-only',action='store_true')
    a=parser.parse_args()
    if (a.report or a.case or a.resume) and not a.out:
        parser.error('已有实验需配合 --out')
    if a.example and (a.case or a.raw_only):
        parser.error('--example 只能和生成报告一起使用')
    folder=(a.out or Path(__file__).resolve().parent/'V6.2-本地实验'/datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    if not (a.report or a.case):
        meta=spec(a.master,a.n,a.widths,a.variants,a.drive,a.profile)
        print(folder, meta['count'], '场', flush=True)
        batch.run(folder,meta,a.jobs,a.resume,a.reuse,reuse_flat=True)
        if a.raw_only:
            return
    meta, rows=load(folder)
    from sim6.results62 import publish, replay
    if a.case:
        target=replay(folder,meta,rows,a.case)
    else:
        if a.example:
            from sim6.results62 import attach
            for code in dict.fromkeys(a.example):
                attach(folder,meta,rows,code)
        target=publish(folder,meta,rows)
    print(target)
    if a.open:
        webbrowser.open(target.as_uri())


if __name__=='__main__':
    main()
