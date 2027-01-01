"""Offline, no serial writes. Coordinates x forward, y left, mm, origin at wheel rectangle center."""
import argparse, json, math
from pathlib import Path
import cv2 as cv
import numpy as np

W,H=1200,1100
from protocol import command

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

def detect(bev,origin=None):
    """1 px/mm top plane. Separate touching disks by local inscribed-circle peaks.
    Ambiguous or clipped disks are rejected. Input must exclude the robot itself."""
    if origin is None and bev.shape!=(H,W,3):raise ValueError("bad BEV size")
    u0,v0=origin or (0,0)
    rows,cols=bev.shape[:2]
    if u0<0 or v0<0 or u0+cols>W or v0+rows>H:raise ValueError('bad BEV crop')
    gray=cv.cvtColor(bev,cv.COLOR_BGR2GRAY)
    dark=cv.inRange(gray,0,86)
    contours=cv.findContours(dark,cv.RETR_EXTERNAL,cv.CHAIN_APPROX_SIMPLE)[-2]
    result=[]
    yy,xx=np.ogrid[-36:37,-36:37]
    rho=np.hypot(xx,yy)
    for c in contours:
        x,y,w,h=cv.boundingRect(c)
        if w<54 or h<54 or cv.contourArea(c)<1800:continue
        mask=np.zeros((h+4,w+4),np.uint8)
        cv.drawContours(mask,[c],-1,255,-1,offset=(2-x,2-y))
        dt=cv.distanceTransform(mask,cv.DIST_L2,5)
        mx=cv.dilate(dt,np.ones((29,29),np.uint8))
        ys,xs=np.where((dt>=27)&(dt<=39)&(dt==mx))
        peaks=sorted(zip(dt[ys,xs],xs,ys),reverse=True)
        for r,px,py in peaks[:128]:
            u,v=int(px+x-2),int(py+y-2)
            if not (36<=u<cols-36 and 36<=v<rows-36):continue
            xm,ym=H-v-v0,W//2-u-u0
            if any(math.hypot(xm-z['x_mm'],ym-z['y_mm'])<56 for z in result):continue
            # Black rim and at least some light background. Reject long bars.
            shade=dark[v-36:v+37,u-36:u+37]>0
            # White glyphs have a bright decorative ring inside the actual black rim.
            if shade[(rho>=.90*r)&(rho<=1.00*r)].mean()<.60:continue
            if shade[(rho>=r+2)&(rho<=r+5)].mean()>.60:continue
            crop=bev[v-36:v+37,u-36:u+37]
            result.append(dict(x_mm=xm,y_mm=ym,team=team(crop),diameter_mm=round(float(r*2),1)))
    return sorted(result,key=lambda z:z['x_mm'])
class Projector:
    """Cache lens+plane remaps at one fixed gimbal pose; rebuild if optics or angle changes."""
    def __init__(self,cfg,planes=('points17','points0')):
        self.size=tuple(cfg['size_wh'])
        k=np.asarray(cfg['K'],float);d=np.asarray(cfg['D'],float)
        mx,my=cv.initUndistortRectifyMap(k,d,None,k,self.size,cv.CV_32FC1)
        self.maps={}
        self.k,self.d=k,d
        self.homographies={}
        self.valid={}
        for name in planes:
            matrix=homography(cfg[name])
            self.homographies[name]=matrix
            u,v=[cv.warpPerspective(m,matrix,(W,H),borderValue=-10000) for m in (mx,my)]
            mask=(u<0)|(v<0)|(u>=self.size[0]-1)|(v>=self.size[1]-1)
            u[mask]=v[mask]=-100
            self.valid[name]=(~mask).astype(np.uint8)
            self.maps[name]=cv.convertMaps(u,v,cv.CV_16SC2)
    def raw_to_body(self,points,plane='points17'):
        """Raw (distorted) sensor pixels -> body millimetres. Never feed letterbox pixels."""
        a=np.asarray(points,dtype=np.float64).reshape(-1,1,2)
        if not len(a) or not np.isfinite(a).all():raise ValueError('bad raw pixels')
        rays=cv.undistortPoints(a,self.k,self.d,P=self.k)
        uv=cv.perspectiveTransform(rays,self.homographies[plane])[:,0,:]
        return np.column_stack((H-uv[:,1],W/2-uv[:,0]))
    def warp(self,frame,plane='points17'):
        if frame.shape[1::-1]!=self.size:raise ValueError("calibration resolution mismatch")
        return cv.remap(frame,*self.maps[plane],cv.INTER_LINEAR,borderValue=(210,210,210))
def run(frame,cfg):
    bird=Projector(cfg,('points17',)).warp(frame)
    return bird,detect(bird)

def test():
    assert command(1,2,(300,-200,400),40).hex()=='a5b20100022c0138ff90010000000000002800aabb'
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
