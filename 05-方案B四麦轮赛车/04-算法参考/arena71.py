"""V7.1. Offline single game with dual forecasts and independent scoring."""
import argparse
from pathlib import Path
import webbrowser

from intent71 import HORIZONS, LABELS
from sim6 import batch,output,results70,series71
from sim6.drive import controller
from sim6.match71 import NAMES
from sim6.scenarios import WIDTHS

HERE=Path(__file__).resolve().parent


def replay_page(row,data):
    output.audit(data)
    i=row['side']
    data=dict(data,study=dict(side=i,roles=row['pair'],labels=[NAMES[k] for k in row['pair']],
            case=row['case'],pushes=[a for a in row['actions'] if a['team']==i],
            horizons=HORIZONS,modes=LABELS))
    page=results70.replay_page(data)
    code=(HERE/'sim6'/'review71.js').read_text(encoding='utf8')
    for before,after in [('highlight70(f);','highlight70(f);draw71(f);'),
           ("$('close').onclick=()=>$('modal').close();events();",
            code+"\n$('close').onclick=()=>$('modal').close();events();"),
           ("stop:['wait','recover'", "stop:['watch','wait','recover'")]:
        if page.count(before)!=1:
            raise ValueError('回放模板与 V7.1 不匹配')
        page=page.replace(before,after)
    return page


def single(seed=2027,width=440,matchup='head',side='red',profile='random',drive='auto'):
    if (type(seed) is not int or not 0<=seed<2**31 or width not in WIDTHS or
        matchup not in series71.PAIRS or side not in ('red','white')):
        raise ValueError('请核对种子、阵营和对阵')
    key=(0,seed,width,matchup,int(side=='white'))
    with controller(drive) as dll:
        row,data=series71.game(key,profile,dll,True)
    return row,data


def save(row,data,dest):
    page=replay_page(row,data)
    target=output.save(data,dest)
    batch.write_atomic(target,page.encode('utf8'))
    batch.write_atomic(target.with_name('策略与误差.json'),batch.encode(row))
    return target


def main():
    p=argparse.ArgumentParser(description='V7.1 对手行为预测与推棋竞争 · 桌面单局')
    p.add_argument('--seed',type=int,default=2027)
    p.add_argument('--width',type=int,choices=WIDTHS,default=440)
    p.add_argument('--matchup',choices=series71.PAIRS,default='head')
    p.add_argument('--side',choices=('red','white'),default='red')
    p.add_argument('--profile',choices=('random','nominal'),default='random')
    p.add_argument('--drive',choices=('auto','c','python'),default='auto')
    p.add_argument('--out',type=Path,default=HERE/'V7.1-本地对局')
    p.add_argument('--open',action='store_true')
    a=p.parse_args()
    row,data=single(a.seed,a.width,a.matchup,a.side,a.profile,a.drive)
    target=save(row,data,a.out)
    print(row['case'],*row['pair'],'常规赛',*row['score'],'胜者',('红','白')[row['winner']])
    print(target)
    if a.open:
        webbrowser.open(target.as_uri())


if __name__=='__main__':
    main()
