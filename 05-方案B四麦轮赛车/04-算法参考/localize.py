"""Field corrections in mm, rad. Inputs are ASSOCIATED floor/wall segments or stationary lidar points.
The caller must reject unknown features, moving objects and discontinuous relocalization."""
import math
from statistics import median
import cv2 as cv
import numpy as np
from vision import W,H
from planner import world
WALLS={'E':(0,1500),'W':(0,-1500),'N':(1,1000),'S':(1,-1000)}
def segments(floor, valid=None):
    gray=cv.cvtColor(floor,cv.COLOR_BGR2GRAY)
    edges=cv.Canny(gray,55,140)
    if valid is not None:
        edges[cv.erode(valid,np.ones((5,5),np.uint8))==0]=0
    lines=cv.HoughLinesP(edges,1,math.pi/360,65,minLineLength=230,maxLineGap=26)
    if lines is None:return []
    return [((H-int(v1),W//2-int(u1)),(H-int(v2),W//2-int(u2))) for u1,v1,u2,v2 in np.asarray(lines).reshape(-1,4)]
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

def wall_observations(floor, valid, pose, profile, lines=None):
    """Conservative wall/ground association, using measured BGR patches on both sides.

    Each configured wall requires its own measured outside (vertical face) colour.
    Samples at two depths reject thin printed lines. Disabled if references are absent.
    """
    if not profile or not profile.get('walls'):
        return []
    if floor.shape != (H, W, 3) or valid.shape != (H, W):
        raise ValueError('wall observation needs points0 image and mask')
    floor_color = np.asarray(profile['floor_bgr'], dtype=float)
    tol = float(profile['tolerance'])
    if not 0 < tol <= 80 or floor_color.shape != (3,) or not np.isfinite(floor_color).all():
        raise ValueError('check floor colour/tolerance')
    refs = {}
    for name, value in profile['walls'].items():
        col = np.asarray(value, dtype=float)
        if name not in WALLS or col.shape != (3,) or not np.isfinite(col).all():
            raise ValueError('check wall reference')
        if np.max(np.abs(col-floor_color)) > 2*tol:
            refs[name] = col
    if not refs:
        return []
    yaw = pose[2]
    verified = []
    if lines is None:
        lines = segments(floor, valid)
    for name, a, b in candidates_near_walls(pose, lines):
        if name not in refs:
            continue
        axis, ref = WALLS[name]
        tangent_limit = (1000, 1500)[axis]
        if any(abs(world(pose, point)[1-axis]) > tangent_limit+80 for point in (a, b)):
            continue
        phi = axis*math.pi/2 - yaw
        normal = np.array([math.cos(phi), math.sin(phi)]) * math.copysign(1, ref)
        # Sample 16 cross-sections, both near and far enough to reject a narrow stripe.
        offsets = np.array([-36, -16, 16, 36], dtype=float)
        p = np.linspace(a, b, 20)[2:-2, None, :] + normal*offsets[None, :, None]
        u = np.rint(W/2-p[:, :, 1]).astype(int)
        v = np.rint(H-p[:, :, 0]).astype(int)
        inside = ((u >= 0) & (u < W) & (v >= 0) & (v < H)).all(axis=1)
        u, v = u[inside], v[inside]
        available = valid[v, u].astype(bool).all(axis=1)
        if available.sum() < 13:
            continue
        reference = np.stack([floor_color, floor_color, refs[name], refs[name]])
        colors = floor[v[available], u[available]]
        if (np.abs(colors-reference).max(axis=(1, 2)) <= tol).sum() >= 13:
            verified.append((name, a, b))
    return verified
