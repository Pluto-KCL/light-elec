"""V7.1 paired matches, immutable controls and portable offline reports."""
import argparse
from datetime import datetime
from pathlib import Path
import webbrowser

from sim6 import series71 as series,results71
from sim6.scenarios import WIDTHS

HERE=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description='V7.1 双方换色的蒙特卡洛实验')
    p.add_argument('--master',type=int,default=71001,help='生成布局组的总种子')
    p.add_argument('--n',type=int,default=2,help='每档独立布局组数')
    p.add_argument('--widths',nargs='+',type=int,choices=WIDTHS,default=[440])
    p.add_argument('--variants',nargs='+',choices=series.PAIRS,default=list(series.DEFAULT))
    p.add_argument('--profile',choices=('nominal','random'),default='random')
    p.add_argument('--drive',choices=('python','c'),default='c')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--open',action='store_true')
    opt=p.add_mutually_exclusive_group()
    opt.add_argument('--example',nargs='+',help='只为指定编号生成回放')
    opt.add_argument('--skip-replays',action='store_true')
    a=p.parse_args()
    if a.resume and not a.out:
        p.error('断点续跑必须提供 --out 及原参数')
    root=a.out or HERE/'V7.1-本地实验'/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    m=series.spec(a.master,a.n,a.widths,a.variants,a.drive,a.profile)
    cases={} if a.skip_replays else None
    if a.example:
        from sim6.batch import keys,case_name
        codes={case_name(k) for k in keys(m)}
        if not set(a.example)<=codes:
            p.error('示例不在实验矩阵内，可选编号如 '+case_name(keys(m)[0]))
        cases={v:'指定样例' for v in a.example}
    series.run(root,m,a.jobs,a.resume)
    batch=results71.publish(root,cases)
    for g in batch['summary']['widths']:
        print(g['width'],'mm',g['comparisons'].get('common',g['comparisons'].get('head',{})))
    target=root.resolve()/results71.HOME
    print(target)
    if a.open:
        webbrowser.open(target.as_uri())


if __name__=='__main__':
    main()
