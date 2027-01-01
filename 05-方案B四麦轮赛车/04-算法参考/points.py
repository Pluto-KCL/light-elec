"""Select calibration points in undistorted frames. No external data transfer."""
import json, argparse
from pathlib import Path
import numpy as np
import cv2 as cv
from vision import homography,W,H

def check(rows):
    m=homography(rows)
    a=np.asarray(rows,dtype=float)
    uv=cv.perspectiveTransform(a[:,:2].copy().reshape(-1,1,2),m)[:,0,:]
    pred=np.column_stack((H-uv[:,1],W/2-uv[:,0]))
    errors=np.linalg.norm(a[:,2:]-pred,axis=1)
    return errors

def pick(cfg,source,positions,name):
    im=cv.imdecode(np.fromfile(source,np.uint8),cv.IMREAD_COLOR)
    if im is None or list(im.shape[1::-1])!=cfg['size_wh']:
        raise ValueError("check image and calibration resolution")
    im=cv.undistort(im,np.array(cfg['K'],float),np.array(cfg['D'],float))
    pts=[]
    def mouse(event,x,y,flags,param):
        if event==cv.EVENT_LBUTTONDOWN and len(pts)<len(positions):
            pts.append([x,y]+positions[len(pts)])
        if event==cv.EVENT_RBUTTONDOWN and pts:pts.pop()
    cv.namedWindow(name,cv.WINDOW_AUTOSIZE)
    cv.setMouseCallback(name,mouse)
    while True:
        show=im.copy()
        for i,(x,y,*_) in enumerate(pts):
            cv.circle(show,(x,y),4,(0,0,255),2)
            cv.putText(show,str(i+1),(x+4,y),0,.5,(255,0,0),2)
        msg='Click %d: %s mm'%(len(pts)+1,positions[len(pts)]) if len(pts)<len(positions) else 'ENTER accept | right click undo'
        cv.putText(show,msg,(8,28),0,.65,(0,0,0),4)
        cv.putText(show,msg,(8,28),0,.65,(0,255,255),1)
        cv.imshow(name,show)
        key=cv.waitKey(30)&255
        if key==27 or cv.getWindowProperty(name,cv.WND_PROP_VISIBLE)<1:raise SystemExit('cancelled')
        if key in (10,13) and len(pts)==len(positions):
            try:err=check(pts)
            except ValueError as exc:print(exc);continue
            print(name,'fit residuals mm',err.round(2))
            if np.max(err)>10:print('Residual >10 mm, undo and check');continue
            break
    cv.destroyWindow(name)
    return pts
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('intrinsics',type=Path);p.add_argument('floor');p.add_argument('raised')
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--xy',type=Path,help='optional JSON list of measured [x,y] in mm')
    a=p.parse_args()
    cfg=json.loads(a.intrinsics.read_text(encoding='utf-8-sig'))
    xy=json.loads(a.xy.read_text(encoding='utf-8-sig')) if a.xy else [[x,y] for x in (200,350,550,800) for y in (180,0,-180)]
    if len(xy)<6 or np.asarray(xy).shape!=(len(xy),2):raise ValueError('need >=6 [x,y] pairs')
    cfg['points0']=pick(cfg,a.floor,xy,'Floor z=0')
    cfg['points17']=pick(cfg,a.raised,xy,'Token z=17')
    with a.out.open('x',encoding='utf8') as f:json.dump(cfg,f,indent=2)
