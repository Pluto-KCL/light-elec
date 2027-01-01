"""One local V6.2 physics game without running an entire batch."""
import argparse
from pathlib import Path
import webbrowser

from sim6 import batch, output
from sim6.drive import controller
from sim6.protocol62 import VARIANTS, WIDTHS
from sim6.results62 import replay_page, study
from sim6.stats62 import ARMS


def single(seed=2027,width=440,matchup='duel',side='red',profile='random',drive='auto'):
    if not 0<=seed<2**31 or side not in ('red','white') or matchup not in VARIANTS or width not in WIDTHS:
        raise ValueError('请检查种子、布棋边长、颜色和对阵')
    # auto vs auto is one physical match regardless of which car is inspected.
    index=int(side=='white')
    key=(0,seed,width,matchup,index if matchup!='auto' else 0)
    with controller(drive) as dll:
        row,data=batch.game(key,profile,dll,keep=True)
    data['study']=study(row,index)
    return row,data


def main():
    p=argparse.ArgumentParser(description='V6.2 联合推送单场物理仿真')
    p.add_argument('--seed',type=int,default=2027,help='直接指定单局随机种子，和批次总种子不同')
    p.add_argument('--width',type=int,choices=WIDTHS,default=440)
    p.add_argument('--matchup',choices=VARIANTS,default='duel',help='joint 挑战原策略，duel 挑战 flat')
    p.add_argument('--side',choices=('red','white'),default='red')
    p.add_argument('--profile',choices=('random','nominal'),default='random')
    p.add_argument('--drive',choices=('auto','c','python'),default='auto')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'V6.2-本地对局')
    p.add_argument('--open',action='store_true')
    a=p.parse_args()
    row,data=single(a.seed,a.width,a.matchup,a.side,a.profile,a.drive)
    target=output.save(data,a.out)
    batch.write_atomic(target,replay_page(data).encode('utf8'))
    batch.write_atomic(target.with_name('逐推实况.json'),batch.encode(row))
    print(ARMS[a.matchup], '参测色', a.side, '控制内核', row['drive'])
    print('常规赛红白得分',row['score'],'胜方',('红','白')[row['winner']])
    print(target)
    if a.open:
        webbrowser.open(target.as_uri())


if __name__=='__main__':
    main()
