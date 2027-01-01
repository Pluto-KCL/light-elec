"""Seed-paired strategy outcomes, with a separate post-match prediction audit."""
from collections import defaultdict
from statistics import mean
from intent71 import HORIZONS, MODES
from .statistics61 import contrast, num, B

COMMON=(('rival','guard'),('rival62','guard62'),('rival1','guard1'),('rivalFlat','guardFlat'))
ABLATIONS=(('rival','fixed'),('rival62','fixed62'),('head','fixedHead'),
           ('rival','pace'),('rival62','pace62'),('head','paceHead'),
           ('rival','safe'),('rival','hold'))
PRIMARY=('net','win','contact')
SECONDARY=('own','other','first','first_block','wait','holds','reserve','recovered',
           'attempts','resets','stops','held','observed','predicted','contested','exposed','evade')


def observation(row):
    """One challenger per game. Do not count its opponent a second time."""
    i=row['side']
    me=row['teams'][i]
    c=row['stats']['controllers'][i]
    actions=[a for a in row['actions'] if a['team']==i]
    first=actions[0] if actions else {}
    own,other=row['score'][i],row['score'][1-i]
    return dict(net=own-other,own=own,other=other,win=int(row['winner']==i),
                contact=int(row['stats']['contacts']>0),first=first.get('held_points',0),
                first_block=int(first.get('exit')=='对手占道'),
                wait=me['time'].get('wait',0)/1000,holds=c.get('holds',0),
                reserve=c.get('reserve_ms',0)/1000,recovered=c.get('saved_push',0),
                attempts=len(actions),resets=row['stats']['resets'],
                stops=int(any(t['halt'] for t in row['teams'])),
                held=c.get('retain_ms',0)/1000,observed=c.get('observed',0),
                predicted=c.get('predicted',0),contested=c.get('contest_plans',0),
                exposed=c.get('exposed_anchor',0),evade=c.get('evade',0))


def average(rows):
    if not rows:
        raise ValueError('empty group')
    return {k:num(mean(r[k] for r in rows)) for k in PRIMARY+SECONDARY}


def paired(pairs):
    """Each element represents exactly one width, colour and opponent pairing."""
    if not pairs:
        raise ValueError('empty comparison')
    ref=set(pairs[0][0])
    if any(set(a)!=ref or set(b)!=ref for a,b in pairs):
        raise ValueError('seeds, colours or widths missing from a comparison')
    deltas=defaultdict(list)
    for seed,side in sorted(ref):
        for a,b in pairs:
            left,right=a[seed,side],b[seed,side]
            deltas[seed].append([left[k]-right[k] for k in PRIMARY])
    return {k:contrast([sum(x[j] for x in values)/len(values) for values in deltas.values()])
            for j,k in enumerate(PRIMARY)}


def predictions(rows):
    """Euclidean distance error in mm. Never bootstrap video frames as games."""
    totals=defaultdict(lambda: [[0,0.,0.] for _ in HORIZONS])
    deltas=[defaultdict(list) for _ in HORIZONS]
    coverage=observed=0
    for row in rows:
        c=row['stats']['controllers'][row['side']]
        coverage+=c['predicted']
        observed+=c['observed']
        game=[[0,0.,0.] for _ in HORIZONS]
        for mode,values in row['errors'].items():
            for j,group in enumerate(values):
                for q,x in enumerate(group):
                    totals[mode][j][q]+=x
                    totals['all'][j][q]+=x
                    game[j][q]+=x
        for j,(n,f,b) in enumerate(game):
            if n:
                deltas[j][row['seed']].append((f-b)/n)
    values=[]
    for mode in ('all',*MODES):
        if mode not in totals:
            continue
        for j,(n,f,b) in enumerate(totals[mode]):
            if not n:
                continue
            values.append(dict(mode=mode,horizon=HORIZONS[j],n=n,intent=num(f/n),cv=num(b/n),
                          gap=num((f-b)/n),by_seed=(contrast([mean(x) for x in deltas[j].values()])
                          if mode=='all' else None)))
    return dict(observed=observed,predicted=coverage,coverage=num(coverage/observed) if observed else None,
                values=values)


def summary(meta,rows):
    if len(rows)!=meta['count']:
        raise ValueError('missing game')
    out=[]
    for w in meta['widths']:
        groups={key:{} for key in meta['variants']}
        focus=[]
        for row in rows:
            if row['width']!=w:
                continue
            v=row['variant']
            key=(row['seed'],row['side'])
            if key in groups[v]:
                raise ValueError('duplicate seed/colour')
            groups[v][key]=observation(row)
            if row['pair'][row['side']]=='rival':
                focus.append(row)
        table={}
        for name,group in groups.items():
            if len(group)!=meta['n']*2 or any((seed,1-side) not in group for seed,side in group):
                raise ValueError('incomplete mirrored cells')
            games=list(group.values())
            table[name]=dict(games=len(games),wins=sum(q['win'] for q in games),
                             contacts=sum(q['contact'] for q in games),
                             count_stops=sum(q['stops'] for q in games),
                             count_resets=sum(q['resets'] for q in games),
                             red=average([q for k,q in group.items() if k[1]==0]),
                             white=average([q for k,q in group.items() if k[1]==1]),
                             **average(games))
        comparisons={}
        for a,b in COMMON+ABLATIONS:
            if a in groups and b in groups:
                comparisons[a+'-'+b]=paired([(groups[a],groups[b])])
        # Primary decision compares the mean against both common opponents.
        # Separate head-to-head rates are never folded into that estimate.
        if all(a in groups and b in groups for a,b in COMMON[:2]):
            comparisons['common']=paired([(groups[a],groups[b]) for a,b in COMMON[:2]])
        if 'head' in groups:
            neutral={k:dict(net=0,win=.50,contact=0) for k in groups['head']}
            comparisons['head']=paired([(groups['head'],neutral)])
        out.append(dict(width=w,table=table,comparisons=comparisons,
                        error=predictions(focus) if focus else None))
    return dict(version=meta['version'],master=meta['master'],n=meta['n'],games=len(rows),
                samples=B,profile=meta['profile'],drive=meta['drive'],contest=meta['contest'],widths=out)
