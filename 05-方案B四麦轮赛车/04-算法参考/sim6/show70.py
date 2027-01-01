"""Select replay examples by a reproducible rule independent of win/loss labels."""
import json
from pathlib import Path
from . import results70 as out
from .batch import write_atomic
from .pairs62 import compact, DUAL
from . import series70,trial70

LABELS={'main':'三档对照','validation':'独立验证','supplement':'受限改选复验'}
KEYS={'joint':'V6.2','greedy':'固定单推','deep':'固定四层','v7':'动态深度'}
DESIGN='实验设计.json'
MORE='复验设计.json'
GUARD_KEYS={'v7':'首版动态','greedy':'固定单推','joint':'V6.2','guard':'受限改选'}


def net(r):
    i=r['side']
    return r['score'][i]-r['score'][1-i]


def own(row):
    return [a for a in row['actions'] if a['team']==row['side']]


def quantile(values,p):
    return values[(len(values)-1)*p//100]


def examples(rows,main):
    """Regular-time margin for the same seed, colour and baseline. Avoid cherry-picking."""
    titles={}
    widths=sorted({r['width'] for r in rows})
    for w in widths:
        ordered=sorted((r for r in rows if r['width']==w and r['variant']=='duel7'),
                      key=lambda r:(net(r),r['block'],r['side']))
        titles[quantile(ordered,50)['case']]='直接交手 · 净胜分 P50'
    if main:
        return titles,[]
    by_key={(r['block'],r['side'],r['variant']):r for r in rows if r['width']==440}
    pool=[]
    for (b,i,v),r in by_key.items():
        if v!='v7':
            continue
        assert all(by_key[b,i,k]['seed']==r['seed'] and
                   by_key[b,i,k]['pair'][1-i]=='auto' for k in KEYS)
        pool.append(dict(block=b,side=i,seed=r['seed'],width=440,
               delta=net(r)-net(by_key[b,i,'joint']),
               codes={k:by_key[b,i,k]['case'] for k in KEYS}))
    pool.sort(key=lambda x:(x['delta'],x['block'],x['side']))
    units=[dict(quantile(pool,p),title=f'净胜分差 P{p}',focus=0) for p in (10,50,90)]
    # Prefer the earliest explicit change of target with an identical previous
    # push history and exactly the same planning time. No sorting by gain.
    candidates=[]
    for x in pool:
        b,i=x['block'],x['side']
        if any(y['codes']==x['codes'] for y in units):
            continue
        a,c=own(by_key[b,i,'v7']),own(by_key[b,i,'greedy'])
        prior=True
        for j,t in enumerate(a):
            u=c[j] if j<len(c) else None
            f=t.get('forecast',{})
            same=u and (t['plan_ms'],t['targets'])==(u['plan_ms'],u['targets'])
            if f.get('changed'):
                aligned=bool(prior and u and u['plan_ms']==t['plan_ms']
                             and u['targets']==[f['greedy_uid']])
                key=(not aligned,f['greedy_uid']==f['anchor'],len(f['sequence'])<2,
                     t['start_ms'],b,i)
                candidates.append((key,dict(x,title='前瞻改选',focus=t['start_ms'])))
            prior=bool(prior and same and t['start_ms']==u['start_ms'] and
                       t['check_ms']==u['check_ms'] and t['gain']==u['gain'])
    if not candidates:
        raise ValueError('当前批次没有独立的改选案例')
    units.append(min(candidates,key=lambda p:p[0])[1])
    for unit in units:
        for k,code in unit['codes'].items():
            titles[code]=unit['title']+' · '+KEYS[k]
    return titles,units


def guarded_examples(rows):
    """Show decisions the guard accepted and rejected, independent of the result."""
    titles={}
    for k,tag in [('guard62','直接对 V6.2'),('guard1','直接对单推')]:
        pool=sorted((r for r in rows if r['variant']==k),
                    key=lambda r:(net(r),r['block'],r['side']))
        titles[quantile(pool,50)['case']]=tag+' · 净胜分 P50'
    by_key={(r['block'],r['side'],r['variant']):r for r in rows}
    units=[]
    for allow,name in ((False,'保留单推'),(True,'接受前瞻')):
        opts=[]
        for (b,i,k),r in by_key.items():
            if k!='guard' or any(b==u['block'] and i==u['side'] for u in units):
                continue
            other=by_key[b,i,'greedy' if allow else 'v7']
            compare=own(other)
            for j,a in enumerate(own(r)):
                f=a.get('forecast',{})
                if 'alternative' not in f or (f['guard']=='allow')!=allow:
                    continue
                alt=compare[j] if len(compare)>j else None
                aligned=bool(alt and alt['plan_ms']==a['plan_ms']
                             and alt['targets']==[f['alternative']])
                changed=f['alternative']!=f['anchor']
                opts.append(((not aligned,not changed,a['start_ms'],b,i),dict(
                    block=b,side=i,seed=r['seed'],width=r['width'],title=name,focus=a['start_ms'],
                    delta=net(r)-net(other),current='guard',base=other['variant'],
                    codes={v:by_key[b,i,v]['case'] for v in GUARD_KEYS})))
        if not opts:
            raise ValueError('复验中未找到样例 '+name)
        unit=min(opts,key=lambda x:x[0])[1]
        units.append(unit)
        for k,code in unit['codes'].items():
            titles[code]=name+' · '+GUARD_KEYS[k]
    return titles,units


def pick(rows,part):
    return guarded_examples(rows) if part=='supplement' else examples(rows,part=='main')


def compare(folder,rows,units):
    by_code={r['case']:r for r in rows}
    scenes=[]
    for u in units:
        games={}
        for key,code in u['codes'].items():
            path=folder/'回放'/(code+'.html')
            item=compact(path,u)
            if item['name']!=code:
                raise ValueError('样例对应关系异常')
            item['file']=folder.name+'/回放/'+item['file']
            for event,a in zip(item['actions'],own(by_code[code]),strict=True):
                f=a.get('forecast',{})
                if 'expected' in f:
                    event['fc']=dict(ev=f['expected'],d=f['depth'],cap=f['cap'],guard=f.get('guard'),
                               seq=[s['uid'] for s in f['sequence']],changed=f['changed'])
            games[key]=item
        ref=games['v7']
        if not all(g['frames'][0]==ref['frames'][0] and g['order']==ref['order']
                   for g in games.values()):
            raise ValueError('初始画面或棋子信息不同')
        scenes.append(dict(u,games=games))
    return scenes


def render_pair(scenes):
    source=Path(__file__).with_name('paired70.html').read_text(encoding='utf8')
    if source.count('__MATCHES__')!=1:
        raise ValueError('缺少棋局占位符')
    return source.replace('__MATCHES__',out.safe_json(scenes))


def read(root,part):
    folder=root/LABELS[part]
    more=part=='supplement'
    design=json.loads((root/(MORE if more else DESIGN)).read_bytes())
    meta,rows=(trial70 if more else series70).load(folder)
    if meta!=design[part]:
        raise ValueError('核对源代码、驱动与实验设计后再发布')
    return folder,meta,rows


def generate(root,part):
    folder,m,rows=read(root,part)
    titles,_=pick(rows,part)
    lookup={r['case']:r for r in rows}
    for code,desc in titles.items():
        path=folder/'回放'/(code+'.html')
        if not path.is_file():
            print(code,desc,flush=True)
            out.attach(folder,m,rows,code)
        else:
            text=path.read_text('utf8')
            data=json.loads(text.split('id="payload">')[1].split('</script>')[0])
            out.output.audit(data)
            if data['study']!=out.study(lookup[code]):
                raise ValueError('回放与原始推送不同 '+code)
            page=out.replay_page(data)
            if page!=text:
                write_atomic(path,page.encode('utf8'))
    return out.present(folder,m,rows)


def pages(root):
    tabs=[]
    dual=[]
    for part in ('validation','supplement','main'):
        folder,_,rows=read(root,part)
        titles,units=pick(rows,part)
        s=json.loads((folder/out.STATS).read_bytes())
        data=out.payload(folder,s,rows)
        if set(data['samples'])!=set(titles):
            raise ValueError('精选回放不全或有多余文件')
        data.update(title=folder.name,prefix=folder.name+'/',titles=titles)
        if units:
            data['scenes']=units
            selected=units[0] if part=='supplement' else units[-1]
            data['example']=selected['codes'][selected.get('current','v7')]
            data['offset']=len(dual)
            dual.extend(compare(folder,rows,units))
        tabs.append(data)
    return {DUAL:render_pair(dual),out.OVERVIEW:out.render(dict(batches=tabs,dual=DUAL))}


def publish(root):
    for name,html in pages(root).items():
        write_atomic(root/name,html.encode('utf8'))
    return root/out.OVERVIEW
