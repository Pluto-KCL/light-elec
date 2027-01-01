"""Convert the supplied V2 workbook into an unverified vehicle.json copy.
Read original measured cells, never formula caches. No serial writes or firmware generation."""
from pathlib import Path
import json,math,argparse
from protocol import config_text
here=Path(__file__).resolve().parent
def draft(book,base):
    s=book['实测参数']
    w=book['四轮标定']
    p=dict(base)
    def read(sheet,cell,lo=.000001,hi=1e8,sign=False):
        val=sheet[cell].value
        if sign and val in ('1','-1','+1'):val=int(val)
        if type(val) not in (int,float) or not math.isfinite(val) or not lo<=val<=hi or (sign and val not in (-1,1)):
            raise ValueError(f'{sheet.title} {cell} 请检查实测数字或方向符号')
        return val
    for i,name in enumerate(('负载轮直径','前后轴距','左右轮距'),5):
        if s['A%d'%i].value!=name:raise ValueError('实测参数布局已变化，请核对行号')
    if [w['A%d'%i].value for i in range(5,9)]!=['FL 左前','FR 右前','RL 左后','RR 右后']:
        raise ValueError('轮序不一致，需按 FL FR RL RR 排列')
    for key,i in [('wheel_diameter_mm',5),('wheelbase_mm',6),('track_mm',7)]:
        p[key]=read(s,'B%d'%i)
    for key,col in [('motor_sign','C'),('encoder_sign','D')]:
        p[key]=[int(read(w,col+str(i),-1,1,True)) for i in range(5,9)]
    counts=[read(w,'B%d'%i,10,999990) for i in range(5,9)]
    if any(int(k)!=k for k in counts):raise ValueError('十圈计数必须是整数')
    p['cpr']=[n/10 for n in counts]
    p['free_rpm']=[read(w,'E%d'%i) for i in range(5,9)]
    loaded=[read(w,'F%d'%i) for i in range(5,9)]
    if any(a>b for a,b in zip(loaded,p['free_rpm'])):raise ValueError('带载转速大于同轮空载转速，请核对')
    p['loaded_rpm_min']=min(loaded)
    ratios=[read(w,'C%d'%i)/read(w,'B%d'%i) for i in (12,13)]
    p['side_scale']=sum(ratios)/2
    if abs(ratios[0]-ratios[1])>.08:
        print('提示：左右比例差异大于 0.08，先查轮型、重心和打滑。')
    p['actual_verified']=False
    # Evaluate numerical plausibility in memory only. Always export an unarmed configuration.
    config_text(dict(p,actual_verified=True))
    return p
if __name__=='__main__':
    import openpyxl
    a=argparse.ArgumentParser()
    a.add_argument('sheet',type=Path)
    a.add_argument('--base',type=Path,default=here/'vehicle.json')
    a.add_argument('--out',type=Path,required=True)
    x=a.parse_args()
    b=openpyxl.load_workbook(x.sheet,read_only=True,data_only=False)
    try:
        try:p=draft(b,json.loads(x.base.read_text(encoding='utf-8-sig')))
        except (KeyError,ValueError) as e:a.error(str(e))
    finally:b.close()
    with x.out.open('x',encoding='utf8') as f:json.dump(p,f,indent=2,allow_nan=False)
    print(x.out,'未确认。请核对编码器符号、电流、急停、尺寸及实车试验。')
