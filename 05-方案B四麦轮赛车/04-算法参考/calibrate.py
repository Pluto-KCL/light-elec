"""Fit lens intrinsics from a folder of checkerboard frames. No camera, no writes unless --out is new."""
import argparse,json
from pathlib import Path
import numpy as np
import cv2 as cv

def solve(files,nx,ny,mm):
    pts=np.zeros((nx*ny,3),np.float32)
    pts[:,:2]=np.mgrid[0:nx,0:ny].T.reshape(-1,2)*mm
    obj=[];images=[];names=[];size=None
    for path in files:
        im=cv.imdecode(np.fromfile(path,np.uint8),cv.IMREAD_GRAYSCALE)
        if im is None:continue
        if size is None:size=im.shape[::-1]
        if size!=im.shape[::-1]:raise ValueError('mixed resolutions')
        ok,c=cv.findChessboardCornersSB(im,(nx,ny))
        if ok:obj.append(pts.copy());images.append(c);names.append(path.name)
    if len(obj)<10:raise ValueError('Need >=10 good frames, found '+str(len(obj)))
    rms,k,d,r,t=cv.calibrateCamera(obj,images,size,None,None)
    errors=[]
    for i,xyz in enumerate(obj):
        proj=cv.projectPoints(xyz,r[i],t[i],k,d)[0]
        errors.append(float(np.sqrt(np.mean(np.sum((proj-images[i])**2,axis=-1)))))
    return dict(size_wh=size,K=k.tolist(),D=d.ravel().tolist(),rms_px=rms,
                per_frame_px=dict(zip(names,errors)),points17=[],points0=[])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--cols',default=9,type=int)
    p.add_argument('--rows',default=6,type=int);p.add_argument('--mm',default=20,type=float)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    cfg=solve(sorted(f for f in a.folder.iterdir() if f.suffix.lower() in ['.png','.jpg','.jpeg','.bmp']),a.cols,a.rows,a.mm)
    with a.out.open('x',encoding='utf8') as f:json.dump(cfg,f,indent=2)
    print('RMS px',cfg['rms_px'],'Fill points17 and points0 on undistorted frames before use.')
