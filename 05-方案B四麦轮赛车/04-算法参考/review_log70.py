"""Read-only V7 sweep proposals for the project's existing JSONL scene logs.

No referee or simulator state is sampled. No command, port, camera or GPIO API.
Trajectory execution, V5 fallbacks and physical match outcomes are out of scope.
"""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from opponents import OpponentTracker,MAX_GAP
from replay import Tracks
from sim6 import decision70

MODES=('guard','v7','greedy','deep')


def numeric(x):
    return type(x) in (float,int) and isfinite(x)


def proposals(lines,team,mode='guard',golden=False):
    if team not in ('red','white') or mode not in MODES:
        raise ValueError('指定红白方及可用策略')
    if mode=='guard':
        from sim6.guard70 import choose
        kwargs={}
    else:
        choose=decision70.choose
        kwargs=dict(settings=decision70.Search(depth={'v7':0,'greedy':1,'deep':4}[mode]))
    robots=OpponentTracker()
    tracker=Tracks()
    last=epoch=source=last_now=None
    for index,line in enumerate(lines,1):
        obj=json.loads(line)
        snapshot=obj.get('schema')=='push-trace-v1'
        if obj.get('schema') and not snapshot:
            raise ValueError(f'第 {index} 行未知格式')
        if source is not None and source!=snapshot:
            raise ValueError('请分开回放原始检测与场景快照')
        source=snapshot
        scene=obj['scene'] if snapshot else obj
        t=scene['t_ms']
        now=scene.get('now_ms',t)
        if (not numeric(t) or t<0 or (last is not None and t<=last)
                or not numeric(now) or (last_now is not None and now<last_now)):
            raise ValueError(f'第 {index} 行时间顺序错误')
        if scene.get('team',team)!=team:
            raise ValueError(f'第 {index} 行参测方不一致')
        restarted=last is not None and (epoch!=scene.get('epoch',0) or t-last>MAX_GAP)
        last,epoch,last_now=t,scene.get('epoch',0),now
        left=scene['remaining_s']
        if not numeric(left) or not 0<=left<=(60 if golden else 120):
            raise ValueError(f'第 {index} 行比赛时钟无效')
        def hold(reason):
            return dict(t_ms=t,mode=mode,status=reason,proposal=None)
        expires=scene.get('expires_ms',t+MAX_GAP)
        pose=scene.get('pose_now',scene['pose'])
        pose_ms=scene.get('pose_ms',now if 'pose_now' in scene else t)
        invalid=None
        if scene.get('scene_checked') is not True:
            invalid='unchecked'
        elif not numeric(expires) or not t<=now<=min(t+MAX_GAP,expires):
            invalid='stale'
        elif restarted:
            invalid='discontinuity'
        elif (not numeric(pose_ms) or not t<=pose_ms<=now or
              ('pose_now' in scene and now-pose_ms>55) or
              any(len(p)!=3 or not all(map(numeric,p)) for p in (pose,scene['pose']))):
            invalid='pose'
        if invalid:
            tracker=Tracks()
            robots.reset()
            yield hold(invalid)
            continue
        tracks=scene['tracks'] if snapshot else tracker.update(t,scene['pose'],scene['tokens'])
        try:
            other=robots.update(scene)
        except (ValueError,TypeError):
            robots.reset()
            yield hold('opponent_invalid')
            continue
        if len(other)!=1 or robots.report[0]['coasting']:
            yield hold('opponent_unconfirmed')
            continue
        if (not tracks or len(tracks)>32 or any(
                not numeric(q.get('last_seen_ms')) or q['last_seen_ms']!=t or
                q.get('team') not in ('red','white') or q.get('conflict') or q.get('occluded') or
                type(q.get('points')) is not int or q['points'] not in (1,2,3,5,10) or
                not numeric(q.get('probability')) or not 0<q['probability']<=1 for q in tracks)):
            yield hold('unconfirmed_tracks')
            continue
        observed=[dict(q,seen=q['last_seen_ms']) for q in tracks]
        seconds=left-(now-t)/1000.
        plan=choose(team,tuple(pose[:2]),observed,other[0],pose[2],now,{},seconds,
                    golden=golden,**kwargs)
        yield dict(t_ms=t,mode=mode,status='suggestion' if plan else 'no_sweep',
                   proposal=plan)


def main():
    p=argparse.ArgumentParser(description='只读 V7.0 联合推线试算，支持原始检测及 push-trace-v1')
    p.add_argument('log',type=Path)
    p.add_argument('--team',choices=('red','white'),required=True)
    p.add_argument('--mode',choices=MODES,default='guard')
    p.add_argument('--golden',action='store_true')
    p.add_argument('--summary',action='store_true')
    a=p.parse_args()
    counts,depths=Counter(),Counter()
    example=None
    with a.log.open(encoding='utf-8-sig') as source:
        for row in proposals(source,a.team,a.mode,a.golden):
            counts.update([row['status']])
            if row['proposal']:
                f=row['proposal']['forecast']
                depths.update([f['depth']])
                if example is None:
                    example=dict(t_ms=row['t_ms'],uid=f['anchor'],expected=f['expected'],
                                 unit=f['unit'],depth=f['depth'],sequence=f['sequence'])
            if not a.summary:
                print(json.dumps(row,ensure_ascii=False,allow_nan=False))
    if a.summary:
        print(json.dumps(dict(frames=sum(counts.values()),status=counts,depths=depths,
                              first=example),ensure_ascii=False,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
