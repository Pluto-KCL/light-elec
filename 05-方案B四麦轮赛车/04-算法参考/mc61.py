"""V6.1 paired Monte Carlo runs. python -B mc61.py --help"""
from pathlib import Path
import argparse
from datetime import datetime
import webbrowser
from sim6.scenarios import WIDTHS,VARIANTS


def main():
    from sim6 import batch
    p=argparse.ArgumentParser(description='V6.1 密集棋堆对照实验')
    p.add_argument('--n',type=int,default=3,help='独立随机组数，每组默认 21 场')
    p.add_argument('--master',type=int,default=61027)
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--out',type=Path)
    p.add_argument('--reuse-auto',type=Path,help='从条件一致的批次复用原策略对照组')
    p.add_argument('--drive',choices=('c','python'),default='c')
    p.add_argument('--profile',choices=('random','nominal'),default='random')
    p.add_argument('--widths',nargs='+',choices=WIDTHS,type=int,default=WIDTHS)
    p.add_argument('--variants',nargs='+',choices=tuple(batch.NAMES),default=VARIANTS)
    p.add_argument('--open',action='store_true')
    group=p.add_mutually_exclusive_group()
    group.add_argument('--resume',action='store_true')
    group.add_argument('--report',action='store_true')
    group.add_argument('--case',help='从已有批次复现一局，例如 001-440-auto-B')
    p.add_argument('--raw-only',action='store_true')
    a=p.parse_args()
    if (a.resume or a.report or a.case) and not a.out:
        p.error('请用 --out 指定已有批次目录')
    folder=(a.out or Path(__file__).resolve().parent/'V6.1-本地实验'/datetime.now().strftime('%Y%m%d-%H%M%S')).resolve()
    if not (a.case or a.report):
        meta=batch.manifest(a.master,a.n,a.profile,a.drive,a.widths,a.variants)
        print(folder,meta['count'],'场',flush=True)
        batch.run(folder,meta,a.jobs,a.resume,a.reuse_auto)
        if a.raw_only:
            return
    meta,rows=batch.load(folder)
    if a.case:
        from sim6.output import save
        from sim6.drive import controller
        i=next((i for i,r in enumerate(rows) if r['case']==a.case),None)
        if i is None:
            p.error('没有此局次，请查看对局表')
        with controller(meta['drive']) as dll:
            result,data=batch.game(batch.keys(meta)[i],meta['profile'],dll,keep=True)
        if batch.encode(result)!=batch.encode(rows[i]):
            raise RuntimeError('本机复现结果与批次记录不同，请核对运行环境')
        result_path=save(data,folder/'单局复现')
    else:
        from sim6.statistics61 import publish
        result_path=publish(folder,meta,rows)
    print(result_path)
    if a.open:
        webbrowser.open(result_path.as_uri())


if __name__=='__main__':
    main()
