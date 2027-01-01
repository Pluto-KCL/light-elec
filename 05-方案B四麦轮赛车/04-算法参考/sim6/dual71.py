"""Same-board replay. Deliberately include both better and worse outcomes."""
from pathlib import Path
import json
from .pairs62 import compact
from .results70 import safe_json
from intent71 import LABELS, HORIZONS

DUAL='同局双屏复盘.html'
HERE=Path(__file__).resolve().parent


def twin(r,lookup):
    if r['variant'] not in ('rival','rival62','rival1'):
        return None
    return lookup.get(r['case'].replace('-rival','-guard'))


def select(rows):
    lookup={r['case']:r for r in rows}
    examples={}
    for w in sorted({r['width'] for r in rows}):
        pairs=[(twin(r,lookup),r) for r in rows if r['width']==w and twin(r,lookup)]
        def add(a,b,title):
            examples.setdefault(a['case'],title+' · 7.0')
            examples.setdefault(b['case'],title+' · 7.1')
        if w==440:
            def net(r):
                i=r['side']
                return r['score'][i]-r['score'][1-i]
            for profile,win,title in [('rival',True,'混合对手 · 负转胜'),
                                      ('rival62',False,'联合对手 · 胜转负')]:
                options=[(a,b) for a,b in pairs if b['variant']==profile and
                    (a['winner']==a['side'])!=win and (b['winner']==b['side'])==win]
                if options:
                    a,b=min(options,key=lambda item:abs(net(item[1])-net(item[0])))
                    add(a,b,title)
            clean=[(a,b) for a,b in pairs if a['stats']['contacts'] and not b['stats']['contacts']
                   and b['stats']['controllers'][b['side']].get('evade')]
            if clean:
                add(*clean[0],'接触对照')
        elif pairs:
            add(*pairs[0],f'{w} mm 首组')
    return examples


def build(root,rows,cases):
    lookup={r['case']:r for r in rows if r['case'] in cases}
    scenes=[]
    for name in cases:
        b=lookup[name]
        a=twin(b,lookup)
        if not a:
            continue
        if (a['config']!=b['config'] or a['side']!=b['side'] or a['width']!=b['width']
              or a['seed']!=b['seed'] or a['pair'][1-a['side']]!=b['pair'][1-b['side']]):
            raise ValueError('双屏复盘条件不对等')
        games={}
        i=b['side']
        for label,row in [('guard',a),('rival',b)]:
            path=root/'回放'/(row['case']+'.html')
            item=compact(path,row)
            if item['name']!=row['case'] or item['score']!=list(row['score'][::1 if i==0 else -1]):
                raise ValueError('回放索引或计分异常')
            item['file']='回放/'+item['file']
            actions=[z for z in row['actions'] if z['team']==i]
            for event,action in zip(item['actions'],actions,strict=True):
                p=action.get('forecast',{})
                if 'expected' in p:
                    event['fc']=dict(ev=p['expected'],d=p['depth'],cap=p['cap'],guard=p.get('guard'),
                             seq=[s['uid'] for s in p['sequence']],changed=p['changed'])
            games[label]=item
        if (games['guard']['frames'][0]!=games['rival']['frames'][0] or
            games['guard']['order']!=games['rival']['order']):
            raise ValueError('初始画面或棋子信息不同')
        payload=json.loads(path.read_text(encoding='utf8').split('id="payload">',1)[1].split('</script>',1)[0])
        j=HORIZONS.index(1000)
        projected={str(p['t']):[LABELS[p['mode']],*map(round,p['forecasts'][j])]
                   for p in payload['predictions']}
        events=[e for e in payload['events'] if e['team']==i and not e['round']]
        focus=next((e for e in events if e['kind']=='watch' or '预测交会' in e['note']),
                   next((e for e in events if e['kind']=='push'),None))
        title=cases[name].removesuffix(' · 7.1')
        scenes.append(dict(title=title,block=b['block'],seed=b['seed'],side=i,width=b['width'],
             focus=focus['t'] if focus else 0,note=focus['note'] if focus else '',
             opponent=payload['study']['labels'][1-i],current='rival',base='guard',games=games,
             projection=projected))
    if not scenes:
        return None
    base=(HERE/'paired70.html').read_text(encoding='utf8')
    footer=next(line for line in base.splitlines() if line.startswith('<footer>'))
    variants=next(line for line in base.splitlines() if line.startswith('const variants='))
    for a,b in [
        (footer,'<footer><a href="打开V7.1总览.html">返回实验总览 ↗</a>　同色、同布局、同扰动和同一对手策略。双方会对各自场上动作作出反应。时间轴只展示常规赛，完整回放含加赛。紫色虚线指向右侧最近一次采样的 1 秒预测位置。示例刻意包含改善与退步，不能用来推断整体胜率。</footer>'),
        (variants,"const variants={guard:'V7.0 · 受限改选',rival:'V7.1 · 行为预测与竞争决策'};"),
        ('方案 B V7.0','方案 B V7.1'),('class="tag">V7.0','class="tag">V7.1'),
        ('class="hint">V7.0','class="hint">V7.1'),
        ('<label>参照 <select id="old">','<label hidden>参照 <select id="old">'),
        ('<label><input id="path"','<label><input id="motion" type="checkbox" checked>对手预测</label><label><input id="path"'),
        ("(s.current?'受限改选复验':'独立验证')","'同局策略对照'"),
        ("'，对手都是 V6.1 原策略。绿色虚线环标记参测车。'","'，对手均为'+s.opponent+'。绿色虚线环标记参测车。'"),
        ("$('change').textContent=s.title;","$('change').textContent='跳到决策';"),
        ("['predict','path','values']","['predict','path','values','motion']"),
        ("$('score'+i).textContent=f[1];", """const pr=s.projection[t-t%200];
 if(i===1&&pr&&$('motion').checked&&t<119000){
  const v=f[3][1-side];
  ring(g,pr[1],-pr[2],38,'#7036b2',10,[20,10]);
  g.save();g.strokeStyle='#7036b2';g.lineWidth=9;g.setLineDash([18,14]);g.beginPath();
  g.moveTo(v[0],-v[1]);g.lineTo(pr[1],-pr[2]);g.stroke();g.restore();
 }
 $('score'+i).textContent=f[1];"""),
        ("const name=ids=>","if(i===1&&pr&&$('motion').checked&&t<119000)$('contact'+i).textContent+=' · 对手'+pr[0];\n const name=ids=>"),
        ("$('change').hidden=!s.focus;","$('change').title=s.note;$('change').hidden=!s.focus;"),
        ('__MATCHES__',safe_json(scenes))]:
        if base.count(a)!=1:
            raise ValueError('双屏基础模板不一致 '+a[:38])
        base=base.replace(a,b)
    return base.encode('utf8')
