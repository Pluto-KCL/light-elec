"""Generate offline audit tables, compact per-game records and selected replays."""
import csv
import hashlib
import io
import json
from pathlib import Path
from . import batch,series71 as series,stats71,dual71,diagnosis71
from .drive import controller
from .match71 import NAMES
from .results70 import safe_json
from intent71 import LABELS

HERE=Path(__file__).resolve().parent
HOME='打开V7.1总览.html'
SUMMARY='统计摘要.json'
GAMES='对局明细.csv'
PAIR='配对差异.csv'
ERRORS='预测误差.csv'
ARMS='分组统计.csv'
SPLITS='阵营与观测延时.csv'
REPLAYS='回放索引.json'
FINGERPRINTS='结果校验.json'
FILES=(SUMMARY,GAMES,PAIR,ERRORS,ARMS,HOME,REPLAYS,SPLITS)
LABEL={'guard':'7.0 / 混合','rival':'7.1 / 混合','guard62':'7.0 / 联合',
       'rival62':'7.1 / 联合','head':'7.1 / 7.0','guard1':'7.0 / 单推',
       'rival1':'7.1 / 单推','guardFlat':'7.0 / 无侧翼','rivalFlat':'7.1 / 无侧翼',
       'fixed':'固定 / 混合','fixed62':'固定 / 联合','fixedHead':'固定 / 7.0',
       'pace':'无折减 / 混合','pace62':'无折减 / 联合','paceHead':'无折减 / 7.0',
       'safe':'只避让 / 混合','hold':'只保线 / 混合','mirror':'7.1 / 7.1'}
METRIC={'net':'场均净分','win':'胜率','contact':'接触率','own':'己方分',
        'other':'对手分','first':'首推关联保留分','first_block':'首推因占道中断率',
        'wait':'等待秒','holds':'保留推线次数','reserve':'额外减速秒',
        'recovered':'恢复推送次数','attempts':'推送次数','resets':'复位次数',
        'stops':'任一保护停车','held':'额外观察秒','observed':'预测采样时刻数',
        'predicted':'有效预测数','contested':'折减后定线次数','exposed':'选中受影响目标次数',
        'evade':'提前退出通道次数'}


def csv_bytes(rows):
    f=io.StringIO(newline='')
    csv.writer(f,lineterminator='\r\n').writerows(rows)
    return f.getvalue().encode('utf-8-sig')


def compact(row):
    i=row['side']
    item=stats71.observation(row)
    return [row['case'],row['seed'],row['variant'],i,item['own'],item['other'],
        item['win'],item['contact'],item['first'],item['holds'],item['evade'],
        item['wait'],item['reserve'],item['contested'],row['reason']]


def game_rows(rows):
    yield ['编号','布局种子','布棋边长mm','对阵代码','本方','对方','颜色','结束原因',
           '总轮数','实际两车接触次数','车架驱动','相机延时ms','噪声mm','丢检率',
           '棋子质量g','摩擦系数','前进比例','横移比例','陀螺偏差']+list(METRIC.values())
    for row in rows:
        i=row['side']
        obs=stats71.observation(row)
        cfg=row['config']
        yield [row['case'],row['seed'],row['width'],row['variant'],NAMES[row['pair'][i]],
               NAMES[row['pair'][1-i]],('红','白')[i],row['reason'],row['rounds'],
               row['stats']['contacts'],row['drive'],cfg['latency_ms'],cfg['noise_mm'],
               cfg['dropout'],cfg['piece_g'],cfg['friction'],cfg['forward'],
               cfg['lateral'],cfg['gyro_bias']]+[obs[k] for k in METRIC]


def files(meta,rows,summary):
    groups=summary['widths']
    pairs=[['布棋边长mm','比较','指标','估计值','95%下界','95%上界','独立种子数','说明']]
    errors=[['布棋边长mm','模式','说明','预测时域ms','使用观测数','平均误差mm','同帧匀速误差mm',
             '按帧平均差mm','按种子平均差mm','95%下界','95%上界']]
    arms=[['布棋边长mm','对阵代码','参测策略','对手策略','场数','胜场','接触场次','红方净分','白方净分']
          +list(METRIC.values())]
    for g in groups:
        w=g['width']
        for v,a in g['table'].items():
            arms.append([w,v,*series.PAIRS[v],a['games'],a['wins'],a['contacts'],a['red']['net'],
                         a['white']['net']]+[a[k] for k in METRIC])
        for k,est in g['comparisons'].items():
            for metric,ci in est.items():
                note=('净分对 0，胜率对 0.5，接触率为绝对值' if k=='head' else
                      '两类共同对手等权差' if k=='common' else '前者减后者')
                pairs.append([w,k,METRIC[metric],*ci,meta['n'],note])
        if g['error']:
            for e in g['error']['values']:
                errors.append([w,e['mode'],LABELS.get(e['mode'],'全部'),e['horizon'],e['n'],
                               e['intent'],e['cv'],e['gap'],*(e['by_seed'] or [None]*3)])
    return {SUMMARY:batch.encode(summary),GAMES:csv_bytes(game_rows(rows)),
            PAIR:csv_bytes(pairs),ERRORS:csv_bytes(errors),ARMS:csv_bytes(arms),
            SPLITS:csv_bytes(diagnosis71.csv_rows(diagnosis71.breakdown(rows)))}


def representative(rows):
    """Deterministic *illustrations* including a loss. Never infer rates from them."""
    out=dual71.select(rows)
    first=min(r['width'] for r in rows)
    rs=[r for r in rows if r['width']==first]
    def add(r,reason):
        if r is not None:
            out.setdefault(r['case'],reason)
    def get(v):
        return [q for q in rs if q['variant']==v]
    def net(r):
        i=r['side']
        return r['score'][i]-r['score'][1-i]
    def count(r,k):
        return r['stats']['controllers'][r['side']].get(k,0)
    direct=get('head')
    for won,name in [(True,'直接对决 · 胜局'),(False,'直接对决 · 失利')]:
        candidates=[q for q in direct if (q['winner']==q['side'])==won]
        add(max(candidates,key=lambda r:(count(r,'holds'),-abs(net(r))),default=None),name)
    if first==440:
        a=get('rival')
        add(max(a,key=lambda q:count(q,'evade'),default=None),'提前退出通道')
        add(next((q for q in a if q['stats']['contacts']),None),'仍有接触')
        add(max(get('rival62'),key=lambda q:count(q,'saved_push'),default=None),'对联合策略 · 恢复推送')
    for w in sorted({q['width'] for q in rows}-{first}):
        add(next((q for q in rows if q['width']==w and q['variant']=='head'),None),f'{w} mm 直接对决')
    if not out:
        add(rows[0],'批次首局')
    return out


def reproduce(meta,rows,cases):
    """Full physics rerun; require an exact match with the archived game row."""
    from arena71 import replay_page
    lookup={r['case']:(r,k) for r,k in zip(rows,batch.keys(meta),strict=True)}
    if not set(cases)<=set(lookup):
        raise ValueError('示例不存在')
    with controller(meta['drive']) as dll:
        for name in cases:
            expected,key=lookup[name]
            actual,data=series.game(key,meta['profile'],dll,True)
            if batch.encode(actual)!=batch.encode(expected):
                raise ValueError('对局复现与存档不符 '+name)
            yield name,replay_page(actual,data).encode('utf8')


def report(items):
    payload={'arms':LABEL,'policies':NAMES,'pairs':series.PAIRS,
             'modes':dict(LABELS,all='全部'),'runs':items}
    page=(HERE/'report71.html').read_text(encoding='utf8')
    if page.count('__PAYLOAD71__')!=1:
        raise ValueError('报告模板不匹配')
    return page.replace('__PAYLOAD71__',safe_json(payload)).encode('utf8')


def payload(summary,rows,cases,prefix=''):
    return dict(summary=summary,rows=[compact(r) for r in rows],
                examples=cases,prefix=prefix,diagnosis=diagnosis71.breakdown(rows))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def publish(folder,examples=None,*,prefix=''):
    folder=Path(folder)
    meta,rows=series.load(folder)
    stats=stats71.summary(meta,rows)
    content=files(meta,rows,stats)
    # The index uses canonical JSON. Keep example and dual-scene order fixed
    # when a report is rebuilt in another process from that sorted index.
    selected=dict(sorted((representative(rows) if examples is None else examples).items()))
    item=payload(stats,rows,selected,prefix)
    content.update({REPLAYS:batch.encode(selected), HOME:report([dict(item,prefix='')])})
    if selected:
        sub=folder/'回放'
        sub.mkdir(exist_ok=True)
        for code,page in reproduce(meta,rows,selected):
            target=sub/(code+'.html')
            if target.exists() and target.read_bytes()!=page:
                raise ValueError('保留已有不同回放，请换目录 '+code)
            batch.write_atomic(target,page)
    dual=dual71.build(folder,rows,selected)
    if dual:
        item['dual']=dual71.DUAL
        content[dual71.DUAL]=dual
        content[HOME]=report([dict(item,prefix='')])
    hashes={n:digest((folder/n).read_bytes()) for n in ('manifest.json','games.jsonl.gz')}
    for name,body in content.items():
        batch.write_atomic(folder/name,body)
        hashes[name]=digest(body)
    for code in selected:
        name='回放/'+code+'.html'
        hashes[name]=digest((folder/name).read_bytes())
    batch.write_atomic(folder/FINGERPRINTS,batch.encode(hashes))
    return item
