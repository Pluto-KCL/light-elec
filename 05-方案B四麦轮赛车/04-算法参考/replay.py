"""Offline perception and decision replay. No I/O to actuators, no background networking.
Input JSONL lines: t_ms, pose [X_mm, Y_mm, yaw_rad] AT EXPOSURE, detections in tokens, remaining_s.
Position and heading need corresponding poses, valid obstacles and synchronized clocks on real hardware."""
import argparse,collections,json,math
from pathlib import Path
from planner import world, choose
from match_config import DEFAULT_OPTIONS, PlanningOptions
from opponents import OpponentTracker
from predictive import PushPlanner, obstacles_at
from push_model import Slip
from travel_time import DEFAULT_TIMING, MecanumTiming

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
            s=tokens[j]
            a.update(time=t, xy=coords[j], refined=s.get('refined') is True
                     and not s.get('occluded') and not s.get('conflict'))
            color = 'unknown' if s.get('occluded') or s.get('conflict') else s['team']
            a['hist'].append((t, color, s.get('points')))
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
                            refined=t == a['time'] and a['refined'], probability=count/5 if team!='unknown' else 0,last_seen_ms=a['time']))
        return out


def replay(lines, team, golden=False, pair=False, *, predict=False, baseline=False,
           slip=Slip(), simplify=True, timing=DEFAULT_TIMING, options=DEFAULT_OPTIONS,
           residual_model=None):
    """Replay raw observations or exact VehicleLink snapshots. Never replay motor commands."""
    if residual_model is not None and (not predict or options is None or timing is None):
        raise ValueError('residual model requires V5 prediction')
    if predict and baseline:
        raise ValueError('choose prediction or V3.1 baseline')
    if baseline or timing is None:
        options = None
    tracker = Tracks()
    robots = OpponentTracker() if options and options.tracking and not predict else None
    session = (PushPlanner(team, golden=golden, pair=pair, slip=slip, simplify=simplify,
                           timing=timing, options=options,residual_model=residual_model) if predict else None)
    previous = epoch = source = None
    for ln in lines:
        r = json.loads(ln)
        captured = r.get('schema') == 'push-trace-v1'
        if source is not None and source != captured:
            raise ValueError('do not mix raw observations and snapshots')
        source = captured
        if captured:
            r = r['scene']
            if r['team'] != team:
                raise ValueError('wrong team for capture')
        ts, pose = r['t_ms'], r['pose']
        if not math.isfinite(ts) or ts < 0 or (previous is not None and ts <= previous):
            raise ValueError('bad exposure order')
        previous = ts
        if not 0 <= r['remaining_s'] <= (60 if golden else 120):
            raise ValueError('bad clock')
        if captured:
            items = r['tracks']
        else:
            if epoch != r.get('epoch', 0):
                epoch = r.get('epoch', 0)
                tracker.items.clear()
            items = tracker.update(ts, pose, r['tokens'])
        scene = dict(r, tracks=items)
        if session:
            decision = session.decide(scene)
            yield dict(t_ms=ts, tracks=items, **decision)
        else:
            plan = None
            report = {}
            now = r.get('now_ms', ts)
            if r.get('scene_checked') is True and ts <= now <= min(ts+110, r.get('expires_ms', ts+110)):
                current = r.get('pose_now', pose)
                discs = robots.update(scene) if robots else obstacles_at(scene)
                if robots and robots.report:
                    report['opponent_tracks'] = robots.report
                plan = choose(team, tuple(current[:2]), items, r['remaining_s']-1-(now-ts)/1000,
                              discs if options else [b[:3] for b in discs], golden, pair, current[2],
                              baseline=baseline, simplify=simplify, timing=timing, slip=slip,
                              options=options)
            elif robots:
                robots.reset()
            if plan:
                plan['uid'] = [items[i]['uid'] for i in plan['indices']]
            yield dict(t_ms=ts, tracks=items, suggestion=plan, **report)


def summary(rows):
    """Compact overview. A verify_goal event is not a measured score."""
    phases, reasons = collections.Counter(), collections.Counter()
    frames = 0
    first = None
    highlights = {}
    for row in rows:
        frames += 1
        phase = row.get('phase', 'planned' if row['suggestion'] else 'hold')
        phases[phase] += 1
        if 'reason' in row:
            reasons[row['reason']] += 1
        if first is None and row.get('samples'):
            first = dict(t_ms=row['t_ms'], command=row['command'], forecast=row['samples'])
        plan = row.get('suggestion') or {}
        if 'sequence' in plan and 'first_plan' not in highlights:
            highlights['first_plan'] = dict(t_ms=row['t_ms'], planner=plan['planner'],
                order=[s['uid'] for s in plan['sequence']], eta_s=plan['sequence_eta_s'],
                stage_mm=plan['stage_mm'], static_gap_mm=plan['gap_mm'],
                projected_merit=plan['sequence_merit'])
        if plan.get('wait_s',0.)>1e-6 and 'first_wait' not in highlights:
            highlights['first_wait'] = dict(t_ms=row['t_ms'],wait_s=plan['wait_s'],
                                             schedule=plan['schedule'])
    return dict(frames=frames,phases=phases,reasons=reasons,first_preview=first,**highlights)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('jsonl', type=Path)
    p.add_argument('--team', choices=['red', 'white'], required=True)
    p.add_argument('--golden', action='store_true')
    p.add_argument('--pair', action='store_true')
    p.add_argument('--summary', action='store_true', help='summarize without printing every frame')
    versions = p.add_mutually_exclusive_group()
    versions.add_argument('--predict', action='store_true', help='preview local actions on fresh observations')
    versions.add_argument('--baseline', action='store_true', help='compare against V3.1 ranking and top 5')
    p.add_argument('--no-simplify', action='store_true', help='keep raw A* travel waypoints')
    p.add_argument('--distance-only', action='store_true', help='use V4.1 distance cost and ETA')
    p.add_argument('--residual-model', type=Path, help='optional validated 500 ms JSON residual')
    p.add_argument('--v42', action='store_true', help='replay V4.2 single-step timing')
    p.add_argument('--depth', type=int, choices=(1,2,3), default=3)
    p.add_argument('--width', type=int, default=5)
    p.add_argument('--radius-mm', type=float, default=205.)
    p.add_argument('--clearance-mm', type=float, default=50.)
    p.add_argument('--risk-weight', type=float, default=1.25)
    p.add_argument('--fixed-stage', action='store_true')
    p.add_argument('--no-tracking', action='store_true', help='do not infer velocity from centres')
    p.add_argument('--no-sipp', action='store_true', help='replace moving discs by swept envelopes')
    p.add_argument('--vehicle', type=Path, help='verified measured.json for mecanum timing')
    p.add_argument('--slip', nargs=2, type=float, metavar=('FORWARD', 'LATERAL'))
    a = p.parse_args()
    timing = None if a.baseline or a.distance_only else DEFAULT_TIMING
    if a.v42 and timing is None:
        p.error('--v42 conflicts with earlier versions')
    if a.vehicle and timing is None:
        p.error('--vehicle requires mecanum timing')
    if a.slip and not a.predict and timing is None:
        p.error('--slip requires mecanum timing or --predict')
    try:
        options = PlanningOptions(depth=a.depth,width=a.width,radius=a.radius_mm,
                                  clearance=a.clearance_mm,risk_weight=a.risk_weight,
                                  adaptive=not a.fixed_stage,tracking=not a.no_tracking,
                                  sipp=not a.no_sipp)
        if a.v42 or timing is None:
            if options != DEFAULT_OPTIONS:
                p.error('V5 navigation switches conflict with an older version')
            options = None
        if a.vehicle:
            timing = MecanumTiming.from_vehicle(json.loads(a.vehicle.read_text(encoding='utf-8-sig')))
        residual = Slip(*a.slip) if a.slip else Slip()
        model = None
        if a.residual_model:
            if not a.predict or options is None:
                p.error('--residual-model requires V5 --predict')
            from world_model import ResidualModel
            model = ResidualModel.load(a.residual_model)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    with a.jsonl.open(encoding='utf-8-sig') as f:
        rows = replay(f, a.team, a.golden, a.pair, predict=a.predict, baseline=a.baseline,
                      simplify=not a.no_simplify, slip=residual, timing=timing, options=options,
                      residual_model=model)
        for r in ([summary(rows)] if a.summary else rows):
            print(json.dumps(r, ensure_ascii=False, allow_nan=False))
