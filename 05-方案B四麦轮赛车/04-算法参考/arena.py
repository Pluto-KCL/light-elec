"""V6.0 optical chess simulator. Example: python -B arena.py --seed 2027 --open"""
import argparse
from dataclasses import fields
from pathlib import Path
import webbrowser

from sim6.rules import Settings


def main():
    p = argparse.ArgumentParser(description='方案 B · V6.0 物理仿真。仅桌面离线运行。')
    p.add_argument('--studio',action='store_true',help='打开参数设置窗口')
    p.add_argument('--out',type=Path,help='输出根目录，每场创建独立子目录')
    p.add_argument('--open',action='store_true',help='自动打开本地回放')
    p.add_argument('--drive',choices=('auto','c','python'),default='auto')
    p.add_argument('--scene',choices=('match','drill'),default='match')
    for side in ('red','white'):
        p.add_argument('--'+side,choices=('auto','sweep','v5','idle'),default='auto')
    p.add_argument('--masses',type=int,nargs=2,default=(1840,1920),metavar=('RED_G','WHITE_G'))
    p.add_argument('--deductions',type=int,nargs=2,default=(0,0),metavar=('RED','WHITE'))
    for f in fields(Settings):
        if f.type in (int,float):
            p.add_argument('--'+f.name.replace('_','-'),type=f.type,default=f.default,
                           help='默认 %(default)s')
    a = p.parse_args()
    try:
        cfg = Settings(**{f.name:getattr(a,f.name) for f in fields(Settings)})
    except ValueError as e:
        p.error(str(e))
    if a.studio:
        from sim6.studio import show
        return show(cfg,a.drive,a.out)
    from sim6.engine import simulate
    from sim6.output import save
    data = simulate(cfg,a.drive)
    path = save(data,a.out)
    for row in data['rounds']:
        print('常规赛' if not row['round'] else '加赛 '+str(row['round']),
              row['ms']/1000,'s',*row['score'],row['reason'])
    print('胜方', {0:'红',1:'白',None:'待裁定'}[data['winner']], '·',data['drive'])
    print('已逐帧复核',len(data['frames']),'帧')
    print(path)
    if a.open:
        webbrowser.open(path.as_uri())


if __name__=='__main__':
    main()
