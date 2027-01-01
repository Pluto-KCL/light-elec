"""Offline, no serial writes. Coordinates x forward, y left, mm, origin at wheel rectangle center."""
import argparse, binascii, json, math, struct
from pathlib import Path
import cv2 as cv
import numpy as np

W,H=1200,1100
def packet(seq,x,y,w,enable=True):
    # mm/s, mm/s, mrad/s. Match motion.c
    if not (abs(x)<=600 and abs(y)<=600 and abs(w)<=2100):
        raise ValueError("velocity out of range")
    b=struct.pack("<2BHhhhB",165,90,seq&65535,round(x),round(y),round(w),int(enable))
    return b+struct.pack("<H",binascii.crc_hqx(b,65535))

def homography(points):
    # each row is u,v in undistorted image and measured x,y in body frame
    a=np.asarray(points,dtype=np.float64)
    if a.ndim!=2 or a.shape[1]!=4 or len(a)<6 or not np.isfinite(a).all():
        raise ValueError("need >=6 rows [u,v,x_mm,y_mm]")
    dst=np.column_stack((W/2-a[:,3],H-a[:,2]))
    mat,inlier=cv.findHomography(a[:,:2].copy(),dst,cv.RANSAC,4.0)
    if mat is None or int(inlier.sum())<max(6,len(a)*.75):
        raise ValueError("check point ordering, camera pose and outliers")
    return mat

def team(crop):
    hsv=cv.cvtColor(crop,cv.COLOR_BGR2HSV)
    h,s,v=cv.split(hsv)
    yy,xx=np.ogrid[-36:37,-36:37]
    roi=(xx**2+yy**2)<=29**2
    red=np.mean((((h<=12)|(h>=168))&(s>=90)&(v>=70))[roi])
    white=np.mean(((s<=65)&(v>=145))[roi])
    if max(red,white)<.045 or max(red,white)<1.7*min(red,white):
        return 'unknown'
    return 'red' if red>white else 'white'

def detect(bev):
    # Intended for isolated tokens. Reject clipped / badly merged components.
    gray=cv.cvtColor(bev,cv.COLOR_BGR2GRAY)
    dark=cv.inRange(gray,0,86)
    contours=cv.findContours(dark,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[-2]
    result=[]
    for c in contours:
        (cx,cy),r=cv.minEnclosingCircle(c)
        if not 27<=r<=40 or cv.contourArea(c)<.69*math.pi*r*r: continue
        u,v=round(cx),round(cy)
        if not (36<=u<W-36 and 36<=v<H-36):continue
        crop=bev[v-36:v+37,u-36:u+37]
        result.append(dict(x_mm=H-v,y_mm=W//2-u,team=team(crop),diameter_mm=round(r*2,1)))
    return sorted(result,key=lambda z:z['x_mm'])

def run(frame,cfg):
    if list(frame.shape[1::-1])!=cfg['size_wh']:raise ValueError("different resolution")
    im=cv.undistort(frame,np.array(cfg['K'],float),np.array(cfg['D'],float))
    mat=homography(cfg['points17'])
    # Border fill is light to avoid merging the whole outside into one component.
    bird=cv.warpPerspective(im,mat,(W,H),borderValue=(210,210,210))
    return bird,detect(bird)

def test():
    assert packet(1,200,-100,0).hex()=='a55a0100c8009cff00000124f4'
    a=np.full((H,W,3),218,np.uint8)
    for x,y,color in [(225,100,(0,0,220)),(360,-120,(230,230,230)),(550,0,(80,80,80))]:
        p=(W//2-y,H-x)
        cv.circle(a,p,33,(14,14,14),-1)
        cv.circle(a,p,23,color,4)
    points=[[u,v,H-v,W//2-u] for u in [100,600,1100] for v in [120,950]]
    _,det=run(a,dict(size_wh=[W,H],K=[[700,0,600],[0,700,550],[0,0,1]],D=[0]*5,points17=points))
    assert [(z['x_mm'],z['y_mm'],z['team']) for z in det]==[(225,100,'red'),(360,-120,'white'),(550,0,'unknown')],det
    print('Synthetic red/white/unknown, geometry and wire packet passed',det)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--image');p.add_argument('--calib');p.add_argument('--save')
    args=p.parse_args()
    if not args.image and not args.calib: test()
    else:
        if not args.image or not args.calib:p.error('supply both --image and --calib')
        img=cv.imdecode(np.fromfile(args.image,np.uint8),cv.IMREAD_COLOR)
        if img is None:raise ValueError("image not readable")
        bird,det=run(img,json.loads(Path(args.calib).read_text(encoding='utf-8-sig')))
        print(json.dumps(det,indent=2))
        if args.save:
            with Path(args.save).open('xb') as f:f.write(cv.imencode('.png',bird)[1].tobytes())
