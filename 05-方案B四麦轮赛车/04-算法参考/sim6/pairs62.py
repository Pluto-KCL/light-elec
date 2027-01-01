"""Deterministic replay selection. Keep test outcomes representative, including losses."""
import json
from pathlib import Path
from urllib.parse import quote

from .batch import write_atomic
from .results62 import attach
from .statistics61 import group
from .stats62 import LABEL

MATCH_LABEL={'auto':'V6.1 原策略','flat':'V6.1 取消侧翼偏好','joint':'V6.2 多棋联合'}
DUAL='同局双屏复盘.html'


def picks(rows, primary):
    arms=group(rows)
    def select(w):
        return [dict(group=a['block'], seed=a['seed'], width=w, side=a['team'],
                     delta=a['diff']-f['diff'],cases={'auto':b['case'],'flat':f['case'],'joint':a['case']},
                     duel=q['case']) for a,f,b,q in zip(arms[w,'joint'],arms[w,'flat'],
                     arms[w,'auto'],arms[w,'duel'],strict=True)]
    if primary:
        # Red, group 4 was already used to illustrate V6.1 before developing joint.
        return [dict(select(w)[6],tag='第4组'+str(w)+'毫米') for w in (440,600)]
    pool=sorted(select(440),key=lambda item:(item['delta'],item['group'],item['side']))
    return [dict(pool[int((len(pool)-1)*p/100)],tag=f'净胜分变化P{p}') for p in (10,50,90)]


def descriptors(rows,primary):
    units=picks(rows,primary)
    for j,r in enumerate(units):
        cards={}
        for i,(key,code) in enumerate(r['cases'].items()):
            cards[key]=dict(stem=f'{j*3+i+1:02} '+r['tag']+' '+LABEL[key],code=code)
        r['cards']=cards
    return units


def create(folder,meta,rows,primary):
    units=descriptors(rows,primary)
    for r in units:
        for card in r['cards'].values():
            print(card['stem'],card['code'],flush=True)
            attach(folder,meta,rows,card['code'],card['stem'],r['side'])
    duel=units[0 if primary else 1]
    attach(folder,meta,rows,duel['duel'],'10 直接挑战flat',duel['side'])


def compact(path,r):
    page=path.read_text(encoding='utf8')
    d=json.loads(page.split('id="payload">')[1].split('</script>')[0])
    assert d['cfg']['seed']==r['seed'] and d['study']['side']==r['side']
    side=r['side']
    ref=d['rounds'][0]
    hits=[e['t'] for e in d['events'] if e['kind']=='contact' and not e['round']]
    timeline=[]
    for f in d['frames']:
        if f['round']:
            break
        # Compact drawing coordinates only. Always display the original referee score.
        chips=[int(round(v)) for p in f['pieces'] for v in p]
        cars=[[int(round(b['p'][0])),int(round(b['p'][1])),int(round(1000*b['p'][2])),
               b['phase'],b['ids']] for b in f['cars']]
        timeline.append([f['t'],f['score'][side],f['score'][1-side],cars,chips,f['valid']])
    assert timeline[0][0]==0 and timeline[-1][0]==120000 and len(timeline[-1][4])==64
    actions=[]
    for a in d['study']['pushes']:
        pred=a.get('forecast')
        actions.append(dict(t=a['start_ms'],end=a['check_ms'],target=a['targets'],reason=a['exit'],
                            predicted=pred['own'] if pred else None,
                            estimate=pred['projected'] if pred else None,
                            wrong=a['wrong'],actual=a['helped'],gain=a['gain']))
    return dict(frames=timeline,actions=actions,won=d['winner']==side,hits=hits,
                overtime=len(d['rounds'])>1,order=d['roster'],name=d['study']['case'],
                score=[ref['score'][side],ref['score'][1-side]],file=quote(path.name))


def scenes(folder,rows,primary):
    output=[]
    for r in descriptors(rows,primary):
        games={}
        for key,card in r['cards'].items():
            item=compact(folder/'回放'/(card['stem']+'.html'),r)
            if item['name']!=card['code']:
                raise ValueError('样例对应关系异常')
            item['file']=quote(folder.name)+'/回放/'+item['file']
            games[key]=item
        first=games['joint']['frames'][0]
        if not all(x['frames'][0]==first for x in games.values()):
            raise ValueError('起始画面不一致')
        output.append(dict(title=r['tag'],side=r['side'],width=r['width'],block=r['group'],
                           seed=r['seed'],delta=r['delta'],games=games))
    return output


def render(scenes):
    template=Path(__file__).with_name('paired62.html').read_text(encoding='utf8')
    if template.count('__MATCHES__')!=1:
        raise ValueError('缺少棋局占位符')
    body=json.dumps(scenes,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return template.replace('__MATCHES__',body.replace('<',r'\u003c'))


def publish_pairs(root,scenes):
    target=root/DUAL
    write_atomic(target,render(scenes).encode('utf8'))
    return target
