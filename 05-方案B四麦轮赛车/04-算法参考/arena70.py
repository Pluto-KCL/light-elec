"""Standalone V7 game, V6.1 referee, same cameras and motion controller."""
import argparse
import webbrowser
from pathlib import Path
from sim6 import batch
from sim6.drive import controller
from sim6.guard70 import NAMES,PAIRS
from sim6.results70 import save,study
from sim6.series70 import WIDTHS
from sim6.trial70 import game,validate


def single(seed=2027,width=440,matchup='duel7',side='red',profile='random',drive='auto'):
    if (not 0<=seed<2**31 or side not in ('red','white')
            or matchup not in PAIRS or width not in WIDTHS):
        raise ValueError('请检查种子、参测方、对手和密度')
    key=(0,seed,width,matchup,int(side=='white'))
    with controller(drive) as dll:
        row,data=game(key,profile,dll,True)
    validate(row,key)
    data['study']=study(row)
    return row,data


def main():
    p=argparse.ArgumentParser(description='V7.0 单场物理对抗')
    p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--width',type=int,choices=WIDTHS,default=440)
    p.add_argument('--matchup',choices=tuple(PAIRS),default='duel7')
    p.add_argument('--side',choices=('red','white'),default='red')
    p.add_argument('--profile',choices=('nominal','random'),default='random')
    p.add_argument('--drive',choices=('c','python','auto'),default='auto')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'V7.0-本地对局')
    p.add_argument('--open',action='store_true')
    args=p.parse_args()
    row,data=single(args.seed,args.width,args.matchup,args.side,args.profile,args.drive)
    target=save(data,args.out)
    batch.write_atomic(target.with_name('推送记录.json'),batch.encode(row))
    print('红',NAMES[row['pair'][0]],'白',NAMES[row['pair'][1]],'常规赛',row['score'],
          '胜方',('红','白')[row['winner']],'内核',row['drive'])
    print(target)
    if args.open:
        webbrowser.open(target.as_uri())


if __name__=='__main__':
    main()
