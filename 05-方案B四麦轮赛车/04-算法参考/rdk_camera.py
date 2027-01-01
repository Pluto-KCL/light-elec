"""Read-only capture / offline processing. No serial, network or motor writes."""
from pathlib import Path
import argparse,json,time
import cv2 as cv
import numpy as np
from vision import W,H,Projector,detect
from recognize import classify,path

def nv12(raw,w,h):
    if not isinstance(raw,(bytes,bytearray,memoryview,np.ndarray)):
        raise ValueError('camera returned no buffer; verify BSP and sensor mode')
    a=np.frombuffer(raw,dtype=np.uint8)
    if a.size!=w*h*3//2:raise ValueError('expected tight NV12; check planes/stride')
    return cv.cvtColor(a.reshape((h*3//2,w)),cv.COLOR_YUV2BGR_NV12)

def frames(w,h,pipe=0,host=-1):
    from hobot_vio import libsrcampy as driver
    cam=driver.Camera()
    if cam.open_cam(pipe,host,30,w,h,h,w)!=0:raise RuntimeError('check camera sensor, cable and selected mode')
    try:
        time.sleep(1)
        while True:
            frame=cam.get_img(2,w,h)
            stamp=time.monotonic_ns()
            yield stamp,nv12(frame,w,h)
    finally:cam.close_cam()

class Pipeline:
    def __init__(self,calib,team=None,max_labels=5):
        if team not in (None,'red','white') or max_labels<1:raise ValueError('team or max_labels')
        self.team=team;self.limit=max_labels;self.frame=0
        self.project=Projector(calib)
        self.bank={}
        with np.load(path,allow_pickle=False) as data:
            for color in ('red','white'):
                sel=data['team']==color
                self.bank[color]={k:data[k][sel] for k in data.files}
    def infer(self,img):
        bird=self.project.warp(img);det=detect(bird)
        for token in det:
            token.update(label='?',points=None)
        near=[t for t in det if t['team'] in self.bank and 130<=t['x_mm']<=650]
        if self.team:near=[t for t in near if t['team']==self.team]
        # Three observations per group match the 3-of-5 confirmation window.
        # Rotate groups so the nearest five cannot starve the rest on a static scene.
        groups=max(1,(len(near)+self.limit-1)//self.limit)
        offset=(self.frame//3%groups)*self.limit
        self.frame+=1
        for t in near[offset:offset+self.limit]:
            u,v=W//2-t['y_mm'],H-t['x_mm']
            r=min(36,round(t['diameter_mm']/2))
            t.update(classify(bird[v-r:v+r+1,u-r:u+r+1],t['team'],self.bank[t['team']]))
        return det
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--calib',type=Path);p.add_argument('--image');p.add_argument('--save-dir',type=Path)
    p.add_argument('--count',type=int,default=1);p.add_argument('--host',type=int,default=-1)
    p.add_argument('--wh',nargs=2,type=int,default=[1632,1232])
    p.add_argument('--team',choices=['red','white'],help='classify glyphs of only this team, retain all obstacle detections')
    p.add_argument('--max-labels',type=int,default=5,help='maximum glyph comparisons per frame')
    a=p.parse_args()
    if a.count<1 or (not a.calib and not a.save_dir):p.error('specify --calib or --save-dir and positive --count')
    if a.save_dir:a.save_dir.mkdir(exist_ok=True)
    pipe=Pipeline(json.loads(a.calib.read_text(encoding='utf-8-sig')),a.team,a.max_labels) if a.calib else None
    if a.image:
        src=iter([(time.monotonic_ns(),cv.imdecode(np.fromfile(a.image,np.uint8),cv.IMREAD_COLOR))])
    else:src=frames(*a.wh,host=a.host)
    try:
        for j,(stamp,img) in enumerate(src,1):
            if img is None:raise ValueError("not a valid image")
            if a.save_dir:
                with (a.save_dir/f'{stamp}.png').open('xb') as f:f.write(cv.imencode('.png',img)[1].tobytes())
            det=pipe.infer(img) if pipe else []
            print(json.dumps(dict(read_ns=stamp,processing_ms=round((time.monotonic_ns()-stamp)/1e6,2),tokens=det),ensure_ascii=False))
            if j>=a.count:break
    finally:
        if hasattr(src,'close'):src.close()
