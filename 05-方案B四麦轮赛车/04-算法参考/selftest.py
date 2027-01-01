"""Offline tests. Run python -B selftest.py [--rules ../../02-...pdf]. Do not run with -O."""
from pathlib import Path
import argparse,math,json
import numpy as np
import cv2 as cv
import vision as v, planner as p, recognize as g, protocol as wire, localize as loc
from replay import replay,Tracks
from rdk_camera import Pipeline,nv12
from points import check
here=Path(__file__).resolve().parent
def bad(fn,*a):
    try:fn(*a)
    except ValueError:return
    raise AssertionError(fn.__name__)
def camera():
    v.test()
    good=np.full((v.H,v.W,3),210,np.uint8)
    raw=bytes([125]*8+[128]*4)
    assert nv12(raw,4,2).shape==(2,4,3)
    bad(nv12,raw[:-1],4,2)
    for y,col in [(33,(0,0,210)),(-33,(210,210,210))]:
        center=(v.W//2-y,v.H-300)
        cv.circle(good,center,33,(18,18,18),-1)
        cv.circle(good,center,16,col,6)
    cv.rectangle(good,(100,150),(170,600),(10,10,10),-1)
    pts=[[u,i,v.H-i,v.W//2-u] for u in [100,600,1100] for i in [100,550,950]]
    assert max(check(pts))<1e-5
    bad(v.homography,pts[:5])
    cfg=dict(size_wh=[v.W,v.H],K=[[700,0,600],[0,700,550],[0,0,1]],D=[0]*5,points17=pts,points0=pts)
    pipe=Pipeline(cfg,cv_only=True)
    assert {z['team'] for z in pipe.infer(good)}=={'red','white'}
    bad(pipe.infer,good[:100])
    # Independently simulated perspective mapping with withheld targets.
    a=np.array([[1.2,0.1,10.0],[0.1,.9,27.],[.0003,.0001,1.]])
    train=np.array(pts,float)
    train[:,:2]=cv.perspectiveTransform(train[:,:2].copy().reshape(-1,1,2),a)[:,0,:]
    h=v.homography(train)
    sample=np.array([[[150.,134.]],[[220.,462.]],[[900.,500.]]])
    assert np.max(abs(cv.perspectiveTransform(cv.perspectiveTransform(sample,a),h)-sample))<.01
    print('Touching disks, bar rejection, NV12, lens/dual planes and held-out synthetic projection OK')
def protocol():
    f=bytes.fromhex('5ab22d017017000023013eff7801824c64')
    r=wire.telemetry(f);assert r==dict(seq=301,ms=6000,pose=(291,-194,.376),armed=True,mode=2)
    bad(wire.telemetry,f[:-1]+bytes([22]))
    bad(wire.command,1,2,(0,0,0),151);bad(wire.command,1,1,(600,1,0))
    bad(wire.command,1,2,(500,0,0),20,(0,121,0))
    p=json.loads((here/'vehicle.json').read_text(encoding='utf-8-sig'))
    p['actual_verified']=False
    bad(wire.config_text,p)
    p.update(cpr=[1800]*4,free_rpm=[246]*4,loaded_rpm_min=158,motor_sign=[1]*4,encoder_sign=[1]*4,actual_verified=True)
    assert 'verified=true' in wire.config_text(p)
    p['motor_sign'][0]=0;bad(wire.config_text,p)
    print('C feedback, CRC, units, age and parameter guards OK')
def pose():
    obs=[('E',(500,-400),(500,500)),('N',(200,500),(500,500))]
    pose=(1020,485,.03)
    assert np.allclose(loc.residual(pose,obs[:1]),(-20,0,-.03))
    assert np.allclose(loc.residual(pose,obs),(-20,15,-.03))
    assert loc.residual((0,0,0),obs) is None
    assert len(loc.candidates_near_walls(pose,[o[1:] for o in obs]))==2
    row=[(500,i) for i in range(-400,401,25)]+[(580,300)]
    line=loc.laser_line(row);assert np.allclose([pt[0] for pt in line],[500,500])
    assert np.allclose(loc.lidar_xy([(0,400),(0,3)],(-80,0,0)),[(320,0)])
    z=loc.at_time([(1,(0,0,3.1)),(41,(60,80,-3.1))],21)
    assert np.allclose(z,(30,40,math.pi))
    assert loc.at_time([(1,(0,0,3.1)),(71,(60,80,-3.1))],21) is None
    print('Single/double wall, yaw wrap, age, scan fit and outlier checks OK')
def plans():
    assert not p.in_goal('red',(-1133.5,0)) and p.in_goal('red',(-1134,0))
    assert p.in_goal('white',(1280,0),25) and not p.in_goal('white',(1280,267))
    assert not p.in_goal('white',(1466.5,0))
    assert p.align(250,0,0)==(100,0,0) and p.align(250,20,0)[0]==0
    assert p.align(169,0,1)[0]==0 and p.align(220,90,0)==(0,0,0)
    t=dict(team='red',points=10,probability=.8,xy=(0,0))
    single=p.choose('red',(550,0),[t],50)
    assert single and np.allclose(single['contact'],(168.5,0))
    assert p.choose('red',(550,0),[t],5) is None
    assert p.choose('white',(550,0),[t],50) is None
    assert p.choose('red',(550,0),[t],50,[(-600,0,200)]) is None
    path=p.astar((-700,0),(700,0),[(0,0,60)])
    assert path and len(path)>2 and all(p.distance_to_segment((0,0),a,b)>265 for a,b in zip(path,path[1:]))
    assert p.astar((1350,850),(0,0),[]) is None
    demo=(here/'demo.jsonl').read_text(encoding='utf-8-sig').splitlines()
    out=list(replay(demo,'red',pair=True))
    assert not out[1]['suggestion'] and out[2]['suggestion']['uid']==[0,1]
    assert list(replay(demo,'red',pair=True,golden=True))[-1]['suggestion'] is None
    assert not list(replay(demo,'red'))[-1]['suggestion']
    tr=Tracks()
    for ms in (1,41,81):tr.update(ms,(570,0,3.14),json.loads(demo[0])['tokens'])
    assert tr.update(109,(0,0,0),[])[0]['team']=='unknown'
    assert not tr.update(799,(0,0,0),[])
    print('Strict scoring geometry, A*, single, pair, golden, blocked, aged and low-time cases OK')
def glyphs(pdf):
    with np.load(g.path,allow_pickle=False) as z:data=dict(z)
    assert data['bank'].shape[:2]==(14,72)
    if not pdf:return
    count=0
    for team,label,score,img in g.samples(pdf):
        for angle in range(2,360,15):
            pred=g.classify(g.rotate(img,angle),team,data)
            assert (pred['label'],pred['points'])==(label,score)
            count+=1
    assert count==336
    print('Stored library, same-source rotation only:',count)
    # Test the entire pipeline on both colors together. A classifier-only test
    # cannot detect geometry/threshold regressions that discard all white tokens.
    items=list(g.samples(pdf))
    pts=[[u,i,v.H-i,v.W//2-u] for u in [100,600,1100] for i in [100,550,950]]
    cfg=dict(size_wh=[v.W,v.H],K=[[700,0,600],[0,700,550],[0,0,1]],D=[0]*5,points17=pts,points0=pts)
    frame=np.full((v.H,v.W,3),210,np.uint8)
    pipeline=Pipeline(cfg,cv_only=True,max_labels=14)
    passed=0
    for angle in range(2,360,15):
        for j,(_,_,_,img) in enumerate(items):
            x=350+(j//7)*140
            y=112+(j%7)*145
            chip=cv.warpAffine(img,cv.getRotationMatrix2D((33,33),angle,1),(67,67),borderValue=(210,210,210))
            frame[v.H-x-33:v.H-x+34,y-33:y+34]=chip
        det=pipeline.infer(frame)
        assert len(det)==14,(angle,len(det))
        seen=set()
        for token in det:
            u=v.W//2-token['y_mm']
            col=round((u-112)/145)
            row=round((token['x_mm']-350)/140)
            i=col+7*row
            assert math.hypot(token['x_mm']-350-140*row,u-112-145*col)<3
            assert 0<=i<14 and i not in seen
            assert (token['team'],token['label'],token['points'])==items[i][:3],(angle,token,i)
            seen.add(i);passed+=1
    team_pipe=Pipeline(cfg,cv_only=True,team='white')
    visited=set()
    for _ in range(6):
        det=team_pipe.infer(frame)
        scored=[t for t in det if t['label']!='?']
        assert len(det)==14 and len(scored)<=5 and all(t['team']=='white' for t in scored)
        visited.update(t['label'] for t in scored)
    assert len(visited)==7
    print('Mixed red/white synthetic detections, colors, glyphs and points:',passed,'of 336. Team rotation OK.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    ap=argparse.ArgumentParser();ap.add_argument('--rules',type=Path)
    camera();protocol();pose();plans();glyphs(ap.parse_args().rules)
    print('All requested offline tests passed, no real sensor/actuator data.')
