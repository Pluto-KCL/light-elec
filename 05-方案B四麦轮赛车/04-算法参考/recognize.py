"""Build a starter reference bank from the five-page rules, or score detected disks."""
from pathlib import Path
import argparse,json
import cv2 as cv
import numpy as np
from vision import run
path=Path(__file__).with_name('glyphs.npz')
def samples(pdf):
    import pymupdf as f
    doc=f.open(pdf)
    page=doc[4]
    imgs=sorted(page.get_image_info(),key=lambda i:(round(i['bbox'][1]/38),i['bbox'][0]))
    # Known attachment has four rows. Sort rows by y then columns by x.
    imgs=sorted(imgs,key=lambda i:i['bbox'][1])
    assert len(imgs)==16 and abs(page.rect.width-595.3)<1,'Use the provided extract 02.'
    for j in range(4):
        row=sorted(imgs[4*j:4*j+4],key=lambda i:i['bbox'][0])
        for i,item in enumerate(row):
            if j%2 and i==3:continue
            p=page.get_pixmap(matrix=f.Matrix(2,2),clip=f.Rect(item['bbox']),colorspace=f.csRGB)
            arr=np.frombuffer(p.samples,np.uint8).reshape(p.height,p.width,3)
            yield 'red' if j<2 else 'white',['帅车马炮','相仕兵','将车马炮','象士卒'][j][i],([10,5,3,3] if j%2==0 else [2,2,1])[i],cv.resize(arr[:,:,::-1],(67,67))

def feature(img):
    # Normalise contrast inside the disk. Ignore the outer ring.
    z=cv.resize(img,(67,67)).max(axis=2).astype(np.float32)
    z=cv.GaussianBlur(z,(5,5),1.1)
    y,x=np.ogrid[-33:34,-33:34]
    mask=x*x+y*y<=24**2
    z=z[mask];z-=z.mean()
    return z/max(float(np.linalg.norm(z)),1.e-6)
def rotate(a,deg):
    return cv.warpAffine(a,cv.getRotationMatrix2D((33,33),deg,1),(67,67))
def build(items):
    t,l,s,im=zip(*items)
    bank=np.stack([[feature(rotate(a,i)) for i in range(0,360,5)] for a in im])
    return dict(team=np.array(t),label=np.array(l),score=np.array(s),bank=bank)
def classify(img,team,data):
    sel=np.flatnonzero(data['team']==team)
    if len(sel)<2:return dict(label='?',points=None)
    sims=(data['bank'][sel]@feature(img)).max(axis=1)
    i,j=np.argsort(sims)[-2:]
    good=sims[j]>=.53 and sims[j]-sims[i]>=.045
    k=sel[j]
    return dict(label=str(data['label'][k]) if good else '?',points=int(data['score'][k]) if good else None,
                similarity=round(float(sims[j]),3),margin=round(float(sims[j]-sims[i]),3))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--build',type=Path);p.add_argument('--image');p.add_argument('--calib',type=Path)
    args=p.parse_args()
    if args.build:
        items=list(samples(args.build));d=build(items)
        ok=unknown=total=0
        for t,l,s,a in items:
            for angle in range(2,360,15):
                pred=classify(rotate(a,angle),t,d)
                total+=1;ok+=pred['label']==l;unknown+=pred['points'] is None
        print('same-source rotation check only:',total,ok,unknown)
        with path.open('xb') as f:np.savez_compressed(f,**d)
    elif args.image and args.calib:
        im=cv.imdecode(np.fromfile(args.image,np.uint8),cv.IMREAD_COLOR)
        bird,det=run(im,json.loads(args.calib.read_text(encoding='utf-8-sig')))
        with np.load(path,allow_pickle=False) as z:d=dict(z)
        from vision import W,H
        for token in det:
            u,v=W//2-token['y_mm'],H-token['x_mm']
            r=min(36,round(token['diameter_mm']/2))
            token.update(classify(bird[v-r:v+r+1,u-r:u+r+1],token['team'],d))
        print(json.dumps(det,ensure_ascii=False,indent=2))
    else:p.print_help()
