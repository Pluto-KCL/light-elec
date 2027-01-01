"""Inspect V7.1 hypotheses in a recorded scene stream. No motion command path."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

from intent71 import Behavior,HORIZONS,LABELS
from opponents import OpponentTracker
from replay import Tracks
from review_log70 import proposals
from sim6.contest71 import availability
from sim6.guard70 import choose


def review(lines,team):
    # Have the original V7 validation and shadow planner consume identical
    # observations, one line at a time. Keep its rejected frames rejected.
    a,b=itertools.tee(lines)
    robot=OpponentTracker()
    behavior=Behavior(team)
    tracker=Tracks()
    for source,baseline in zip(a,proposals(b,team),strict=True):
        obj=json.loads(source)
        snap=obj.get('schema')=='push-trace-v1'
        scene=obj['scene'] if snap else obj
        t=scene['t_ms']
        now=scene.get('now_ms',t)
        row=dict(t_ms=t,now_ms=now,status=baseline['status'],intent=None,
                 trace_mm=None,exposure=[],anchor=None,old_anchor=None)
        if baseline['status'] in ('unchecked','stale','discontinuity','pose'):
            tracker=Tracks()
            behavior.reset()
            robot.reset()
            yield row
            continue
        tracks=scene['tracks'] if snap else tracker.update(t,scene['pose'],scene['tokens'])
        if baseline['status']=='opponent_invalid':
            behavior.reset()
            robot.reset()
            yield row
            continue
        other=robot.update(scene)
        if baseline['status'] not in ('suggestion','no_sweep'):
            behavior.reset()
            yield row
            continue
        seen=[dict(q,seen=q['last_seen_ms']) for q in tracks]
        p=behavior.update(now,t,robot.report,seen)
        old=baseline['proposal']
        if old:
            row.update(old_anchor=old['forecast']['anchor'],anchor=old['forecast']['anchor'])
        if p is not None:
            pose=scene.get('pose_now',scene['pose'])
            candidates,cuts=availability(team,pose[:2],seen,p,now)
            row.update(intent=p.mode,description=LABELS[p.mode],confidence=round(p.confidence,3),
                       trace_mm={str(h):[round(x,2) for x in p.point(h/1000.)] for h in HORIZONS},
                       exposure=sorted(cuts.items()))
            if cuts:
                plan=choose(team,tuple(pose[:2]),candidates,other[0],pose[2],now,{},
                            scene['remaining_s']-(now-t)/1000.)
                row.update(anchor=plan['forecast']['anchor'] if plan else None,
                           status='suggestion' if plan else 'no_sweep')
        yield row


def main():
    cli=argparse.ArgumentParser(description='V7.1 只读观测复盘，支持原始检测和 push-trace-v1')
    cli.add_argument('log',type=Path)
    cli.add_argument('--team',choices=('red','white'),required=True)
    cli.add_argument('--summary',action='store_true')
    args=cli.parse_args()
    counts,modes=Counter(),Counter()
    changed=risks=0
    with args.log.open(encoding='utf-8-sig') as source:
        for row in review(source,args.team):
            counts[row['status']]+=1
            modes[row['intent'] or 'unavailable']+=1
            changed+=int(row['anchor']!=row['old_anchor'])
            risks+=int(bool(row['exposure']))
            if not args.summary:
                print(json.dumps(row,ensure_ascii=False,allow_nan=False))
    if args.summary:
        print(json.dumps(dict(frames=sum(counts.values()),status=counts,modes=modes,
                              at_risk=risks,changed=changed),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
