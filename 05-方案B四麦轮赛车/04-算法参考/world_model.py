"""Optional 500 ms action-conditioned residual model. No training during replay.

Only explicitly confirmed actuator histories paired with later independent
observations qualify. Never use a proposed action or a forecast as ground truth.
"""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
import json
from math import dist, hypot, isfinite
from pathlib import Path

from push_model import Slip, body, centre, rollout

SCHEMA = 'push-residual-500-v1'
FEATURES = ('bias','contact_dx','contact_y','span','vx','vy','yaw_rate',
            'cmd_x','cmd_y','cmd_yaw','slip_forward','slip_lateral')
MAX_CORRECTION = 40.  # mm, abstain outside the modeled local residual range


def _vector(v,n):
    return (isinstance(v,(tuple,list)) and len(v)==n
            and all(type(q) in (int,float) and isfinite(q) for q in v))


def features(pose,pieces,twist,command,slip):
    x,y = body(pose,centre(pieces))
    span = dist(*pieces) if len(pieces)==2 else 0.
    return (1., (x-168.5)/180, y/90, span/92, twist[0]/600, twist[1]/600,
            twist[2]/2100, command[0]/160,command[1]/80,command[2]/500,
            slip.forward-1.,slip.lateral-1.)


def check_applied(scene, applied):
    """A confirmed command segment, not the last outgoing serial packet."""
    if (not isinstance(applied,dict) or applied.get('source')!='controller_confirmed'
            or not isinstance(applied.get('run_id'),str) or not applied['run_id'].strip()
            or applied.get('t_ms')!=scene['t_ms']
            or type(applied.get('since_ms')) not in (int,float)
            or not 0 <= applied['since_ms'] <= scene['t_ms']
            or not _vector(applied.get('command'),3)
            or not _vector(applied.get('slip'),2)):
        raise ValueError('incomplete or unconfirmed applied action')
    ids = applied.get('uid')
    if (not isinstance(ids,(list,tuple)) or len(ids) not in (1,2)
            or any(type(k) is not int for k in ids) or len(set(ids))!=len(ids)):
        raise ValueError('invalid applied target IDs')
    Slip(*applied['slip'])


def _frame(row):
    scene = row.get('scene',{})
    act = row.get('applied')
    if (row.get('schema')!='push-trace-v1' or not isinstance(scene,dict)
            or scene.get('scene_checked') is not True or 'simulation' in scene
            or 'bench_only_command' in scene or (row.get('outcome') or {}).get('simulated')):
        return None
    try:
        check_applied(scene,act)
        t = scene['t_ms']
        if (not _vector(scene['pose'],3) or not _vector(scene['twist'],3)
                or abs(scene.get('pose_ms',t)-t)>10 or not isfinite(t)):
            return None
        by_id = {q['uid']:q for q in scene['tracks']}
        items = [by_id[k] for k in act['uid']]
        if (len(by_id)!=len(scene['tracks']) or scene['team'] not in ('white','red')
                or any(q['last_seen_ms']!=t or q['team']!=scene['team']
                       or q.get('refined') is not True or not _vector(q['xy'],2) for q in items)):
            return None
        key = (act['run_id'],scene['team'],scene.get('epoch',0),tuple(act['uid']),
               tuple(act['command']),act['since_ms'],tuple(act['slip']))
        return key,t,scene,act,[q['xy'] for q in items]
    except (KeyError,TypeError,ValueError):
        return None


def examples(records, stats=None):
    """Stream one non-overlapping 500 ms transition at a time."""
    counts = stats if stats is not None else Counter()
    history = deque()
    for row in records:
        counts['rows'] += 1
        frame = _frame(row)
        if frame is None:
            history.clear()
            counts['unconfirmed_or_simulated'] += 1
            continue
        key,t,_,act,_ = frame
        if history and (history[-1][0]!=key or not 0 < t-history[-1][1] <= 110):
            history.clear()
            counts['breaks'] += 1
        history.append(frame)
        while t-history[0][1] > 510:
            history.popleft()
        _,start,scene,_,pieces = history[0]
        if t-start < 490:
            continue
        truth = row.get('outcome') or {}
        points = truth.get('observed_xy')
        if (truth.get('source')!='independent' or truth.get('lost') is not False
                or truth.get('t_ms')!=t or truth.get('uid')!=act['uid']
                or not isinstance(points,list) or len(points)!=len(pieces)
                or not all(_vector(q,2) for q in points)):
            counts['missing_truth'] += 1
            continue
        pose,twist,cmd = scene['pose'],scene['twist'],act['command']
        slip = Slip(*act['slip'])
        forecast = rollout(pose,pieces,twist,cmd,slip=slip)
        history.clear()
        if forecast is None:
            counts['invalid_rollout'] += 1
            continue
        expected = centre(forecast['samples'][-1]['pieces'])
        residual = body((*expected,pose[2]),centre(points))
        if hypot(*residual)>MAX_CORRECTION:
            # Count large errors. Never drop them from the validation baseline.
            counts['outside_model'] += 1
        counts['eligible'] += 1
        yield dict(run=key[0],t_ms=start,dt_ms=t-start,
                   features=features(pose,pieces,twist,cmd,slip),label_mm=residual)


@dataclass(frozen=True)
class ResidualModel:
    weights: tuple
    low: tuple
    high: tuple

    @classmethod
    def load(cls,path):
        data = json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if not isinstance(data,dict) or data.get('schema')!=SCHEMA or data.get('features')!=list(FEATURES):
            raise ValueError('incompatible residual model')
        low,high,w = data.get('min'),data.get('max'),data.get('weights')
        if (not isinstance(w,list) or len(w)!=2
                or not all(_vector(v,len(FEATURES)) for v in (low,high,*w))
                or any(a>b for a,b in zip(low,high)) or low[0]!=1 or high[0]!=1):
            raise ValueError('bad model ranges or weights')
        scores = data.get('validation_rmse_mm')
        if (not _vector(scores,2) or not 0 <= scores[1] < scores[0]
                or data.get('separate_runs') is not True):
            raise ValueError('missing independent validation improvement')
        return cls(tuple(map(tuple,w)),tuple(low),tuple(high))

    def predict(self,pose,pieces,twist,command,slip):
        x = features(pose,pieces,twist,command,slip)
        if any(not a <= v <= b for a,v,b in zip(self.low,x,self.high)):
            return None
        result = tuple(sum(a*b for a,b in zip(row,x)) for row in self.weights)
        if not _vector(result,2) or hypot(*result)>MAX_CORRECTION:
            return None
        return result

def _records(path):
    with Path(path).open(encoding='utf-8-sig') as file:
        for line in file:
            row = json.loads(line)
            if not isinstance(row,dict):
                raise ValueError('expected one trace record per line')
            yield row


def fit(train,validation,destination):
    """Explicit, offline ridge fit only. No implicit action on import, audit or replay."""
    if not train or not validation:
        raise ValueError('both confirmed training and validation runs are required')
    if {q['run'] for q in train} & {q['run'] for q in validation}:
        raise ValueError('never split windows from the same run between train and validation')
    if len(train)<len(FEATURES):
        raise ValueError('too few distinct windows for this model')
    import numpy as np
    x = np.asarray([q['features'] for q in train],dtype=float)
    y = np.asarray([q['label_mm'] for q in train],dtype=float)
    low, high = x.min(axis=0), x.max(axis=0)
    weights = np.linalg.solve(x.T@x+.1*np.eye(x.shape[1]),x.T@y).T
    vx = np.asarray([q['features'] for q in validation])
    vy = np.asarray([q['label_mm'] for q in validation])
    estimate = vx@weights.T
    active = (np.all((vx>=low)&(vx<=high),axis=1)
              & (np.linalg.norm(estimate,axis=1)<=MAX_CORRECTION))
    estimate[~active] = 0.
    def rmse(a):
        return float(np.sqrt(np.mean(np.sum(a*a,axis=1))))
    scores = [rmse(vy),rmse(vy-estimate)]
    if not scores[1]<scores[0]:
        raise ValueError('validation did not improve on the deterministic model')
    payload = dict(schema=SCHEMA,features=list(FEATURES),weights=weights.tolist(),
                   min=low.tolist(),max=high.tolist(),validation_rmse_mm=scores,
                   train_samples=len(train),validation_samples=len(validation),
                   in_range_samples=int(active.sum()),separate_runs=True)
    encoded = json.dumps(payload,ensure_ascii=False,allow_nan=False,indent=2)
    with Path(destination).open('x',encoding='utf-8') as file:
        file.write(encoded+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--export',type=Path,help='write eligible windows only, never fit')
    mode.add_argument('--fit',type=Path,help='explicit offline fit, new model filename')
    parser.add_argument('--validation',type=Path)
    args = parser.parse_args()
    if bool(args.fit)!=bool(args.validation):
        parser.error('--fit requires a separate --validation trace')
    stats = Counter(eligible=0)
    train = list(examples(_records(args.trace),stats))
    print(json.dumps(stats,ensure_ascii=False))
    if args.export:
        with args.export.open('x',encoding='utf-8') as out:
            for q in train:
                out.write(json.dumps(q,allow_nan=False)+'\n')
    if args.fit:
        fit(train,list(examples(_records(args.validation))),args.fit)
