"""Build the local offline interactive report, with compact per-case digests."""
from pathlib import Path
import json

from .statistics61 import as_team


def render(stats, rows, examples=()):
    cases={}
    for r in rows:
        for side in ((0,1) if r['variant']=='auto' else (r['side'],)):
            t=as_team(r,side)
            title=f"{t['block']}-{t['width']}-{t['variant']}-{side}"
            cases[title]=[t['case'],r['seed'],t['sc'],t['opp'],t['win'],t['plans'],t['first'],
                          t['time'].get('wait',0),t['calls'],t['v5'],t['error'],
                          [[a['start_ms'],a['mode'],a['near'],a['cluster'],a['targets'],
                            len(a['moved']),len(a['helped']),len(a['wrong']),a['gain'],
                            a['held_points'],a['exit']] for a in t['actions']]]
    data=dict(stats=stats,cases=cases,examples=examples)
    payload=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    text=Path(__file__).with_name('report.html').read_text(encoding='utf8')
    if text.count('__STATS__')!=1:
        raise ValueError('V6.1 报告模板损坏')
    return text.replace('__STATS__',payload)
