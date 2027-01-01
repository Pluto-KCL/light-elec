"""Placement only, all units mm. Run after editing vehicle.json. Default: separate preview folder."""
from pathlib import Path
import math,struct,numpy as np,collections,json,argparse
here=Path(__file__).resolve().parent
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,default=here/'生成预览')
ap.add_argument('--config',type=Path,default=here.parent/'04-算法参考'/'vehicle.json')
args=ap.parse_args()
p=json.loads(args.config.read_text(encoding='utf-8-sig'))
out=args.out;out.mkdir(exist_ok=True)
D,w,A,B,L,d=[float(p[k]) for k in ['wheel_diameter_mm','wheel_width_mm','wheelbase_mm','track_mm','motor_body_mm','motor_diameter_mm']]
assert min(D,w,A,B,L,d)>0 and B+w<=300 and A>D and A+D<270
if B-w<=168: print('WARNING: check wheel and lower deck interference')
if L>=84: print('WARNING: opposite motors may overlap')
if A+D>240: print('WARNING: rear end outside initial -120 estimate')
cx,cy,cz=p['camera_xyz_mm']
print('wheel envelope',A+D,B+w,'front vs end',157-(A+D)/2)
parts=[]
def rect(layer,x,y,l,w):
 parts.append((layer,[(x+l*i/2,y+w*j/2) for i,j in [(-1,-1),(1,-1),(1,1),(-1,1)]]))
rect('TARGET',18.5,0,277,250)
# Open sight corridor: front-facing slots in both blanks. Round inner corners in production.
def deck(tag,rear,front,half,cut,slot):
 parts.append((tag,[(rear,-half),(front,-half),(front,-slot),(cut,-slot),(cut,slot),
                    (front,slot),(front,half),(rear,half)]))
deck('LOWER',-110,110,84,90,47)
deck('UPPER',-110,80,77,37,60)
if cx>=135 or cz<=17:raise ValueError("camera must sit behind push face and above pieces")
low=[]
for part,x,z in [('X5',32,131),('upper',37,106),('power',76,78),('lower',90,56),('face',135,17)]:
 clear=cz-(cz-17)*(x-cx)/(135-cx)-z
 print('sight clearance to near rim',part,round(clear,1),'mm')
 if clear<0:low.append(part)
if low:print('WARNING: check line of sight:',low)
if not cx<32:print('WARNING: near-to-front ray invalid for this camera mount')
for x in (A/2,-A/2):
 for s in (1,-1):
  rect('WHEELS',x,s*B/2,D,w)
  rect('MOTORS',x,s*(84-L/2),d,L)
rect('BATTERY',0,0,35,73)
for s in (1,-1):
 rect('ARM',110,s*60,38,12)
 rect('TB6612',s*54,39,34,26)
rect('MOTOR_DCDC',47,-33,58,40)
rect('X5_POWER',-53,-31,60,44)
rect('RDK_X5',-17,36,98,63)
rect('F407VE',-17,-36,98,63)
rect('IMU',-87,1,26,22)
rect('CAM_TOWER',cx,cy,40,50)
for s in (1,-1):rect('TOWER_FEET',cx,s*73,15,7)
rect('STOP',-87,53,26,26)
rect('LOGIC_5V',-88,-51,40,25)
# Y contour stations. Short wings, no roof / floor. Tabs (x=119..131) behind push surface.
profile=[(119,-69),(131,-69),(131,-90),(155,-90),(157,-89),(157,-87),(155,-86),(135,-86),
         (135,86),(155,86),(157,87),(157,89),(155,90),(131,90),(131,69),(119,69),
         (119,51),(131,51),(131,-51),(119,-51)]
parts.append(('B03_U',profile))
parts.append(('RADAR_OPTION',[(-80+35*math.cos(i*math.pi/36),35*math.sin(i*math.pi/36)) for i in range(72)]))
def pair(code,v):return f'{code}\n{v}\n'
d=pair(0,'SECTION')+pair(2,'HEADER')+pair(9,'$ACADVER')+pair(1,'AC1015')+pair(9,'$INSUNITS')+pair(70,4)+pair(0,'ENDSEC')+pair(0,'SECTION')+pair(2,'TABLES')+pair(0,'TABLE')+pair(2,'LAYER')
layers=list(dict.fromkeys(k for k,_ in parts))
d+=pair(70,len(layers))
for i,k in enumerate(layers):
 d+=pair(0,'LAYER')+pair(100,'AcDbSymbolTableRecord')+pair(100,'AcDbLayerTableRecord')+pair(2,k)+pair(70,0)+pair(62,1+i%6)+pair(6,'CONTINUOUS')
d+=pair(0,'ENDTAB')+pair(0,'ENDSEC')+pair(0,'SECTION')+pair(2,'ENTITIES')
for k,xy in parts:
 d+=pair(0,'LWPOLYLINE')+pair(100,'AcDbEntity')+pair(8,k)+pair(100,'AcDbPolyline')+pair(90,len(xy))+pair(70,1)
 for x,y in xy:d+=pair(10,round(x,6))+pair(20,y)
(out/'B01-俯视分层布局-mm.dxf').write_text(d+pair(0,'ENDSEC')+pair(0,'EOF'),encoding='ascii')
tris=[]
def quad(a,b,c,d):tris.extend([(a,b,c),(c,d,a)])

# Ear clipping CCW
def turn(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
def pt(a,z):return (a[0]-119,a[1]+90,z)
poly=profile[:]
while len(poly)>2:
 for i in range(len(poly)):
  a,b,c=poly[i-1],poly[i],poly[(i+1)%len(poly)]
  if turn(a,b,c)<=0:continue
  if any(min(turn(a,b,v),turn(b,c,v),turn(c,a,v))>=0 for v in poly if v not in (a,b,c)):continue
  tris.extend([(pt(a,15),pt(b,15),pt(c,15)),(pt(c,0),pt(b,0),pt(a,0))])
  del poly[i];break
 else: raise ValueError("bad polygon")
for a,b in zip(profile,profile[1:]+profile[:1]):quad(pt(a,0),pt(b,0),pt(b,15),pt(a,15))
ed=collections.Counter((a,b) for t in tris for a,b in zip(t,t[1:]+t[:1]))
assert all(v==ed[b,a]==1 for (a,b),v in ed.items())
vol=0
with (out/'B03-直梁短翼推板毛坯-180mm.stl').open('wb') as f:
 f.write(struct.pack('<80sI',b'B03 PETG mm. Top drill centres (6,30) (6,150) after fit check.',len(tris)))
 for tri in tris:
  a,b,c=np.array(tri);n=np.cross(b-a,c-a);vol+=np.dot(a,np.cross(b,c))/6
  assert np.linalg.norm(n)>0
  f.write(struct.pack('<12fH',*(n/np.linalg.norm(n)),*a,*b,*c,0))
print(len(parts),len(tris),vol, np.ptp(np.array(tris).reshape(-1,3),axis=0))
assert vol>0

assert abs(vol-15*sum(a[0]*b[1]-a[1]*b[0] for a,b in zip(profile,profile[1:]+profile[:1]))/2)<.01
