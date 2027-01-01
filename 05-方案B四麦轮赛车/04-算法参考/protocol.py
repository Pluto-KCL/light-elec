"""V2 wire codec, no live actuation. Little endian. mm, mm/s, mrad, mrad/s."""
from pathlib import Path
import binascii,math,struct,json

# The F407 applies this fraction once. Only rebase host history after an exact ACK.
POSE_GAIN = 0.30

def crc(data):
    return struct.pack('<H',binascii.crc_hqx(data,65535))
def command(seq,mode,xyz=(0,0,0),age_ms=0,correction=None):
    if mode not in (0,1,2) or not 0<=age_ms<=150:raise ValueError('mode or age')
    x,y,w=map(round,xyz)
    if mode==1 and (math.hypot(x,y)>600 or abs(w)>2099):raise ValueError('speed')
    if mode==2 and (abs(x)>1500 or abs(y)>1000 or abs(w)>3142):raise ValueError('pose')
    delta=(0,0,0) if correction is None else tuple(map(round,correction))
    if math.hypot(*delta[:2])>120 or abs(delta[2])>149:raise ValueError('relocalize')
    b=struct.pack('<BBHB6hH',165,178,seq&65535,mode|(128 if correction is not None else 0),x,y,w,*delta,round(age_ms))
    return b+crc(b)
def packet(seq,x,y,w,enable=True,age_ms=0):
    return command(seq,int(enable),(x,y,w),age_ms)
def telemetry(frame):
    if len(frame)!=17 or frame[:2]!=b'\x5a\xb2' or frame[-2:]!=crc(frame[:-2]):raise ValueError('bad report')
    _,_,seq,ms,x,y,w,status=struct.unpack('<BBHIhhhB',frame[:-2])
    return dict(seq=seq,ms=ms,pose=(x,y,w/1000),armed=bool(status&128),mode=status&127)
def config_values(p):
    """Validate once and share exactly the same limits with the planner and C header."""
    if p['actual_verified'] is not True:raise ValueError('先核对全部实测项，默认禁止生成上车配置')
    def valid(x,lo,hi):return type(x) in (int,float) and lo<=x<=hi
    def arr(key,lo,hi,k=1):
        a=p[key]
        if len(a)!=4 or not all(valid(x,lo,hi) for x in a):raise ValueError(key)
        if 'sign' in key and not all(x in (-1,1) for x in a):raise ValueError(key)
        return '{'+','.join(str(x*k) for x in a)+'}'
    if not valid(p['loaded_rpm_min'],1,1000) or not valid(p['side_scale'],.31,1.99):raise ValueError('rpm/scale')
    if not all(valid(p[key],12,290) for key in ('track_mm','wheelbase_mm','wheel_diameter_mm')):raise ValueError('geometry')
    limit=min(16,p['loaded_rpm_min']*math.pi/30*.8)
    r=p['wheel_diameter_mm']/2000
    k=(p['track_mm']+p['wheelbase_mm'])/2000
    if not (.005<r<.12 and .03<k<.3):raise ValueError('r/k')
    return (r,k,p['side_scale'],limit,
            arr('cpr',1,99999),arr('free_rpm',p['loaded_rpm_min'],2500,math.pi/30),
            arr('motor_sign',-1,1),arr('encoder_sign',-1,1))

def config_text(p):
    return ('#include "motion.h"\nstatic const Config car_config={.r=%s,.k=%s,.ky=%s,.limit=%s,'
        '.cpr=%s,.free_rad=%s,.polarity=%s,.enc=%s,.verified=true};\n')%config_values(p)
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',type=Path)
    args=ap.parse_args()
    if args.config:
        header=config_text(json.loads(args.config.read_text(encoding='utf-8-sig')))
        with Path('car_config.h').open('x',encoding='ascii') as f:f.write(header)
    else:print(command(1,2,(300,-200,400),40).hex(' '))
