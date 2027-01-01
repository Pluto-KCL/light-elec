"""Use the V6.1 paired block layout, simulator, checkpoints and score verification."""
import hashlib
from pathlib import Path

from . import batch
from .match62 import PAIRS
from .scenarios import WIDTHS

VARIANTS = ('auto','flat',*PAIRS)
DEFAULT = ('auto','flat','joint','duel')


def fingerprint():
    h=hashlib.sha256()
    for filename in ('push62.py','match62.py','settle61.py','protocol62.py','batch.py',
                     'ablation.py','opposition.py','../opponents.py'):
        h.update(filename.encode())
        h.update(Path(__file__).parent.joinpath(filename).read_bytes().replace(b'\r\n',b'\n'))
    return h.hexdigest()


def spec(master, n, widths=WIDTHS, variants=DEFAULT, drive='c', profile='random'):
    if not variants or not set(variants)<=set(VARIANTS) or len(variants)!=len(set(variants)):
        raise ValueError('策略不可重复或缺失')
    data=batch.manifest(master,n,profile,drive,widths,('auto',))
    data.update(variants=list(variants), joint_source=fingerprint(), version='V6.2')
    data['count']=len(batch.keys(data))
    return data


def load(root, require_current=True):
    meta, rows = batch.load(root)
    if meta.get('version')!='V6.2':
        raise ValueError('需要 V6.2 批次')
    if require_current and (meta['joint_source']!=fingerprint() or meta['source']!=batch.signature()):
        raise ValueError('决策或仿真源码已改变，请新建批次')
    if not set(meta['variants'])<=set(VARIANTS) or len(meta['variants'])!=len(set(meta['variants'])):
        raise ValueError('对阵类型不匹配')
    for row in rows:
        if row['variant'] in PAIRS:
            pair=PAIRS[row['variant']]
            if list(pair if not row['side'] else pair[::-1]) != row['pair']:
                raise ValueError('策略换边异常')
            for a in row['actions']:
                if 'forecast' not in a:
                    continue
                f=a['forecast']
                uid=f['anchor']
                moved, own, wrong=map(set,(f['driven'],f['own'],f['wrong']))
                if (a['targets']!=[uid] or a['mode']!='sweep' or uid not in own
                        or not own|wrong <= moved <= set(range(32))
                        or any(k//16!=a['team'] for k in own)
                        or any(k//16==a['team'] for k in wrong)
                        or not 0<=f['projected']<=45 or not 0<=f['risk']<=1):
                    raise ValueError('联合推送预测记录不一致')
    return meta,rows
