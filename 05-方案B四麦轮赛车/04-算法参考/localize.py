"""Field corrections in mm, rad. Inputs are ASSOCIATED floor/wall segments or stationary lidar points.
The caller must reject unknown features, moving objects and discontinuous relocalization."""
import math
from statistics import median
import cv2 as cv
import numpy as np
from vision import W,H
from planner import world
WALLS={'E':(0,1500),'W':(0,-1500),'N':(1,1000),'S':(1,-1000)}
def segments(floor):
    gray=cv.cvtColor(floor,cv.COLOR_BGR2GRAY)
    lines=cv.HoughLinesP(cv.Canny(gray,55,140),1,math.pi/360,65,minLineLength=230,maxLineGap=26)
    if lines is None:return []
    return [((H-int(v1),W//2-int(u1)),(H-int(v2),W//2-int(u2))) for u1,v1,u2,v2 in lines[:,0]]
def residual(pose,observations):
    """Each item: ('E'|'W'|'N'|'S', (x1,y1),(x2,y2)), body axes at observation time.
    With one wall, only its normal coordinate and yaw can be corrected."""
    x,y,yaw=pose;valid=[];angles=[]
    if not all(map(math.isfinite,pose)):return None
    for wall,a,b in observations:
        axis,ref=WALLS[wall]
        if not all(map(math.isfinite,(*a,*b))) or math.dist(a,b)<220:continue
        phi=math.atan2(b[1]-a[1],b[0]-a[0])+yaw
        diff=math.remainder((math.pi/2 if axis==0 else 0)-phi,math.pi)
        if abs(diff)>.14:continue
        if max(abs(world(pose,z)[axis]-ref) for z in [a,b])>150:continue
        angles.append(diff);valid.append((axis,ref,a,b))
    if not angles:return None
    err=median(angles)
    if max(abs(a-err) for a in angles)>.045:return None
    offsets=[[],[]]
    for ax,ref,a,b in valid:
        for z in [a,b]:offsets[ax].append(ref-world((x,y,yaw+err),z)[ax])
    vec=[median(r) if r else 0 for r in offsets]
    if any(r and max(r)-min(r)>45 for r in offsets) or math.hypot(*vec)>120:return None
    return (*vec,err)
def candidates_near_walls(pose,lines):
    """Geometry-only hypotheses. Require floor validity mask, semantic and temporal checks before fusion."""
    result=[]
    for a,b in lines:
        ids=[k for k,(i,r) in WALLS.items() if max(abs(world(pose,z)[i]-r) for z in (a,b))<100]
        if len(ids)==1 and residual(pose,[(ids[0],a,b)]) is not None:result.append((ids[0],a,b))
    return result
def at_time(log,t):
    """Ordered host timestamps (ms) with synchronized MCU pose, interpolate yaw across +/-pi."""
    for (ta,a),(tb,b) in zip(log,log[1:]):
        if ta<=t<=tb and 0<tb-ta<=60:
            k=(t-ta)/(tb-ta)
            return (a[0]+k*(b[0]-a[0]),a[1]+k*(b[1]-a[1]),a[2]+k*math.remainder(b[2]-a[2],2*math.pi))
    return None
def lidar_xy(ranges,offset):
    """Optional calibrated scan: radians CCW and mm, (dx,dy,yaw) sensor mount. No device driver."""
    return [world(offset,(r*math.cos(a),r*math.sin(a))) for a,r in ranges
            if math.isfinite(a) and 60<=r<=3800]
def laser_line(points):
    """Use only a pre-segmented, stationary, wall-only cluster. Robust TLS fit with two outlier passes."""
    pts=np.asarray(points,dtype=float)
    for _ in range(3):
        if len(pts)<12 or not np.isfinite(pts).all():return None
        origin=pts.mean(0)
        _,_,vt=np.linalg.svd(pts-origin,full_matrices=False)
        keep=np.abs((pts-origin)@vt[1])<=25
        if keep.all():break
        pts=pts[keep]
    if len(pts)<12:return None
    u=(pts-origin)@vt[0];a=origin+min(u)*vt[0];b=origin+max(u)*vt[0]
    return (tuple(a),tuple(b)) if math.dist(a,b)>=220 else None
