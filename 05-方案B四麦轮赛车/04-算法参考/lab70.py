"""What-if lab using the actual V7 scoring functions on fixed observations."""
from pathlib import Path
import argparse
import json
from bench70 import snapshot
from sim6 import decision70,guard70,batch
from sim6.results70 import safe_json
from sim6.rules import PIECES

HERE=Path(__file__).resolve().parent
OUT=HERE/'V7.0-实验结果'/'固定观测试算.html'
SCENES=(('中盘 · 允许换棋',412995323,1,'中盘'),
        ('中盘 · 保留眼前分',193657264,0,'中盘'),
        ('中盘 · 绕行代价',562907234,1,'中盘'),
        ('密堆 · 开局争道',412995323,0,'开局'))
LEVELS={'high':('清晰 · 98%',.98,40),'mid':('一般 · 70%',.70,40),
        'low':('模糊 · 55%',.55,40),'old':('过期 · 190 ms',.98,190)}
MODES={'guard':'受限改选','v7':'首版动态','greedy':'只看一推','deep':'固定四层'}
TIMES=tuple(range(5,121,5))


def frame(index,quality):
    _,seed,side,kind=SCENES[index]
    args=list(snapshot(seed,side,kind))
    _,confidence,age=LEVELS[quality]
    args[2]=[dict(q,probability=confidence,seen=args[5]-age) for q in args[2]]
    return args


def calculate(args,seconds,mode):
    x=(*args[:7],seconds)
    if mode=='guard':
        return guard70.choose(*x)
    return decision70.choose(*x,settings=decision70.Search(depth={'v7':0,'greedy':1,'deep':4}[mode]))


def brief(plan):
    if not plan:
        return None
    f=plan['forecast']
    fields=('anchor','expected','projected','p_hit','p_finish','cap','depth','expanded',
            'reason','duration_s','sequence_score','sequence_s','guard','alternative',
            'alt_expected','changed','greedy_uid','own','wrong')
    return dict(path=plan['path'],finish=plan['finish'],**{k:f.get(k) for k in fields},
                steps=[[q['uid'],q['reach'],q['expected'],q['contribution']] for q in f['sequence']])


def model():
    scenes=[]
    for index,(title,seed,side,kind) in enumerate(SCENES):
        s={}
        for level in LEVELS:
            a=frame(index,level)
            s[level]=[{v:brief(calculate(a,t,v)) for v in MODES} for t in TIMES]
        scenes.append(dict(title=title,seed=seed,side=side,kind=kind,position=a[1],yaw=a[4],other=a[3],
                      chips=[[*q['xy'],q['team'],q['points'],PIECES[q['uid']][1]] for q in a[2]],
                      values=s))
        if [t['uid'] for t in a[2]]!=list(range(32)):
            raise ValueError('棋子顺序发生变化')
    return dict(scenes=scenes,seconds=TIMES,levels=LEVELS,modes=MODES)


def html(data):
    source=(HERE/'sim6'/'lab70.html').read_text(encoding='utf8')
    if source.count('__LAB_DATA__')!=1:
        raise ValueError('缺少数据位置')
    return source.replace('__LAB_DATA__',safe_json(data))


def validate(file=OUT,full=False):
    source=file.read_text('utf8')
    data=json.loads(source.split('id="lab-data">')[1].split('</script>')[0])
    if source!=html(data) or (full and batch.encode(data)!=batch.encode(model())):
        raise ValueError('试算表或模板与代码不匹配')
    for i,scene in enumerate(data['scenes']):
        for level in data['levels']:
            args=frame(i,level)
            for j,t in enumerate(TIMES):
                row=scene['values'][level][j]
                if level=='old' and any(row.values()):
                    raise ValueError('过期观测未停止')
                if not full and t in (15,35,75):
                    for mode in MODES:
                        if batch.encode(row[mode])!=batch.encode(brief(calculate(args,t,mode))):
                            raise ValueError('抽查试算不一致')
    print('固定观测',len(TIMES)*len(SCENES)*len(MODES)*len(LEVELS),
          '项，'+('逐项' if full else '抽样')+'复算通过',flush=True)


def main():
    p=argparse.ArgumentParser(description='固定观测下改变剩余时间、识别质量和搜索策略')
    p.add_argument('--scene',type=int,choices=range(1,len(SCENES)+1),default=1)
    p.add_argument('--seconds',type=float,default=75.)
    p.add_argument('--level',choices=LEVELS,default='high')
    p.add_argument('--mode',choices=MODES,default='guard')
    m=p.add_mutually_exclusive_group()
    m.add_argument('--build',action='store_true')
    m.add_argument('--verify',action='store_true')
    a=p.parse_args()
    if a.build:
        batch.write_atomic(OUT,html(model()).encode('utf8'))
        print(OUT)
    elif a.verify:
        validate(full=True)
    else:
        if not 0<a.seconds<=120:
            p.error('常规赛剩余时间应在 0 到 120 秒之间')
        info=frame(a.scene-1,a.level)
        result=calculate(info,a.seconds,a.mode)
        print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
