"""Read-only capture / offline processing. No serial, network or motor writes."""
from pathlib import Path
import argparse,json,time
import cv2 as cv
import numpy as np
from vision import W,H,Projector
from perception import Perception
from yolo_detector import PIECE_POINTS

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
    def __init__(self,calib,team=None,max_labels=5,**options):
        if team not in (None,'red','white') or max_labels<1:raise ValueError('team or max_labels')
        self.team=team;self.limit=max_labels;self.frame=0
        self.project=Projector(calib)
        self.vision=Perception(self.project,**options)
        self.bank={}
        if path.is_file():
            with np.load(path,allow_pickle=False) as f:
                data=dict(f)
            self.bank_source='local'
        elif calib.get('synthetic') is True:
            # Never use the four in-frame test templates for camera input.
            from demo_fixture import sample_bank
            data=sample_bank()
            self.bank_source='synthetic-fixture-only'
        else:
            raise FileNotFoundError('Missing glyphs.npz. Build the local bank with recognize.py --build before camera use.')
        for color in ('red','white'):
            sel=data['team']==color
            self.bank[color]={k:data[k][sel] for k in data}
    def infer(self,img):
        bird=self.project.warp(img);det=self.vision.process(img,bird)
        for token in det:
            token.update(label='?',points=None,label_source=None)
            name=token.get('glyph_class')
            if name and token['team'] in self.bank and self.team in (None,token['team']):
                token.update(label=name.split('_')[1],points=PIECE_POINTS[name],label_source='yolo')
        near=[t for t in det if t['refined'] and t['points'] is None
              and t['team'] in self.bank and 130<=t['x_mm']<=650]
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
            if t['points'] is not None:t['label_source']='template'
        return det

def detector_arguments(p):
    source=p.add_mutually_exclusive_group()
    source.add_argument('--model',type=Path,help='trained chess .onnx or X5 .bin')
    source.add_argument('--cv-only',action='store_true',help='force OpenCV for comparison')
    p.add_argument('--classes',nargs='+',help='model order, e.g. red_piece white_piece opponent')
    p.add_argument('--size',type=int,default=640,help='square side, for X5 or dynamic ONNX')
    p.add_argument('--confidence',type=float,default=.55)
    p.add_argument('--scan-every',type=int,default=3,help='full OpenCV rescan interval')

def options(args):
    return dict(model=args.model,classes=args.classes,size=args.size,confidence=args.confidence,
                scan_every=args.scan_every,cv_only=args.cv_only)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    detector_arguments(p)
    p.add_argument('--pose',nargs=3,type=float,metavar=('X_MM','Y_MM','YAW_RAD'),
                   help='offline check only: preview fixed-wall residual at exposure')
    p.add_argument('--demo',action='store_true',help='offline synthetic fixture only, never selects the camera')
    p.add_argument('--calib',type=Path);p.add_argument('--image');p.add_argument('--save-dir',type=Path)
    p.add_argument('--count',type=int,default=1);p.add_argument('--host',type=int,default=-1)
    p.add_argument('--wh',nargs=2,type=int,default=[1632,1232])
    p.add_argument('--team',choices=['red','white'],help='classify glyphs of only this team, retain all obstacle detections')
    p.add_argument('--max-labels',type=int,default=5,help='maximum glyph comparisons per frame')
    a=p.parse_args()
    opts=options(a)
    if a.demo:
        from demo_fixture import FIXTURES,StubDetector
        if a.calib or a.image or a.save_dir:p.error('--demo supplies its own fixture and calibration')
        a.calib=FIXTURES/'sample_calib.json'
        a.image=str(FIXTURES/'sample_frame.png')
        if not a.model and not a.cv_only:opts['detector']=StubDetector()
    if a.count<1 or (not a.calib and not a.save_dir):p.error('specify --calib or --save-dir and positive --count')
    if a.save_dir:a.save_dir.mkdir(exist_ok=True)
    cfg=json.loads(a.calib.read_text(encoding='utf-8-sig')) if a.calib else {}
    if a.pose and (not a.image or not cfg or not np.isfinite(a.pose).all()):
        p.error('--pose requires a calibrated still image or --demo, plus a finite exposure pose')
    if not a.image and cfg.get('synthetic'):p.error('synthetic calibration is offline-only')
    pipe=Pipeline(cfg,a.team,a.max_labels,**opts) if a.calib else None
    if a.image:
        src=iter([(time.monotonic_ns(),cv.imdecode(np.fromfile(a.image,np.uint8),cv.IMREAD_COLOR))])
    else:src=frames(*a.wh,host=a.host)
    try:
        for j,(stamp,img) in enumerate(src,1):
            if img is None:raise ValueError("not a valid image")
            if a.save_dir:
                with (a.save_dir/f'{stamp}.png').open('xb') as f:f.write(cv.imencode('.png',img)[1].tobytes())
            det=pipe.infer(img) if pipe else []
            preview=None
            if a.pose:
                from feedback import observe_floor
                from localize import residual
                obs=observe_floor(pipe,img,a.pose,cfg.get('wall_profile'))
                d=residual(a.pose,obs)
                preview=dict(walls=sorted({o[0] for o in obs}),applied=False,
                             residual_mm_mm_mrad=None if d is None else [round(d[0],2),round(d[1],2),round(1000*d[2],2)])
            print(json.dumps(dict(read_ns=stamp,processing_ms=round((time.monotonic_ns()-stamp)/1e6,2),tokens=det,
                                  vision=pipe.vision.status if pipe else None,
                                  glyph_bank=pipe.bank_source if pipe else None,
                                  opponents_body=pipe.vision.robots if pipe else [],
                                  scene_checked=False,synthetic=bool(cfg.get("synthetic")),pose_preview=preview),ensure_ascii=False))
            if j>=a.count:break
    finally:
        if hasattr(src,'close'):src.close()
