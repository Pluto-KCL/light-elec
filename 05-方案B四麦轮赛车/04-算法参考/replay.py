"""Offline perception and decision replay. No I/O to actuators, no background networking.
Input JSONL lines: t_ms, pose [X_mm, Y_mm, yaw_rad] AT EXPOSURE, detections in tokens, remaining_s.
Position and heading need corresponding poses, valid obstacles and synchronized clocks on real hardware."""
import argparse,collections,json,math
from pathlib import Path
from planner import world,choose
class Tracks:
    def __init__(self):
        self.last=-1;self.items=[];self.uid=0
    def update(self,t,pose,tokens):
        if not math.isfinite(t) or t<=self.last or not all(map(math.isfinite,pose)):raise ValueError('invalid time or pose')
        self.last=t
        self.items=[a for a in self.items if t-a['time']<=500]
        coords=[world(pose,(s['x_mm'],s['y_mm'])) for s in tokens]
        if any(not math.isfinite(x+y) for x,y in coords):raise ValueError('bad detection')
        choices=sorted((math.dist(a['xy'],v),i,j) for i,a in enumerate(self.items) for j,v in enumerate(coords))
        matched=set();taken=set()
        def add(a,j):
            s=tokens[j];a.update(time=t,xy=coords[j])
            a['hist'].append((t,s['team'],s.get('points')))
        for d,i,j in choices:
            if d>36:break
            if i not in matched and j not in taken:
                matched.add(i);taken.add(j);add(self.items[i],j)
        for i,a in enumerate(self.items):
            if i not in matched:a['hist'].append((t,None,None))
        for j,v in enumerate(coords):
            if j not in taken:
                a=dict(uid=self.uid,hist=collections.deque(maxlen=5));self.uid+=1;add(a,j);self.items.append(a)
        out=[]
        for a in self.items:
            hist=[h for h in a['hist'] if t-h[0]<=250]
            colors=collections.Counter(h[1] for h in hist if h[1] in ('red','white'))
            team,count=colors.most_common(1)[0] if colors else ('unknown',0)
            # Unconfirmed and recently unseen pieces still constrain collision checks.
            if t!=a['time'] or count<3 or hist[-1][1]!=team:team='unknown'
            scores=collections.Counter(h[2] for h in hist if h[1]==team and h[2] in (1,2,3,5,10))
            score,n=scores.most_common(1)[0] if scores else (None,0)
            out.append(dict(uid=a['uid'],xy=a['xy'],team=team,points=score if n>=3 else None,
                            probability=count/5 if team!='unknown' else 0,last_seen_ms=a['time']))
        return out
def replay(lines,team,golden=False,pair=False):
    tracker=Tracks()
    for ln in lines:
        r=json.loads(ln);pose=r['pose'];ts=r['t_ms']
        items=tracker.update(ts,pose,r['tokens'])
        if not 0<=r['remaining_s']<=(60 if golden else 120):raise ValueError('bad clock')
        plan=choose(team,tuple(pose[:2]),items,r['remaining_s']-1,
                    r.get('opponents',[]),golden,pair,pose[2]) if r.get('scene_checked') is True else None
        if plan:plan['uid']=[items[i]['uid'] for i in plan['indices']]
        yield dict(t_ms=ts,tracks=items,suggestion=plan)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('jsonl',type=Path);p.add_argument('--team',choices=['red','white'],required=True)
    p.add_argument('--golden',action='store_true');p.add_argument('--pair',action='store_true')
    a=p.parse_args()
    with a.jsonl.open(encoding='utf-8-sig') as f:
        for r in replay(f,a.team,a.golden,a.pair):print(json.dumps(r,ensure_ascii=False))
