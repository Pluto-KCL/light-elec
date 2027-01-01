"""Short offline entry page for the locked V6.2 study; numbers come from the two batches."""
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from .retention62 import DETAIL, PAIRED


def pct(x):
    return score(Decimal(str(x))*100).rstrip('0').rstrip('.')+'%'


def score(x):
    return str(Decimal(str(x)).quantize(Decimal('0.01'), rounding=ROUND_HALF_UP))


def diff(x):
    return ('+' if x>=0 else '')+score(x)


def interval(a):
    return diff(a[1])+' ～ '+diff(a[2])


def decomposition(root):
    """Give the clustered uncertainty and raw values beside each effect."""
    with (root/PAIRED).open(encoding='utf-8-sig',newline='') as f:
        data={r['指标']:[float(r[k]) for k in ('参照值','参测值','配对差','95%下界','95%上界')]
              for r in csv.DictReader(f) if r['批次']=='独立验证' and r['参照策略']=='flat'
              and r['布棋边长mm']=='440'}
    keys=['仅目标分','仅附带分','两类都有分','未关联分','终场分']
    labels=['只作为推送目标','只作为附带棋','两种身份都有','记录未关联','常规赛终场合计']
    span=max(abs(v) for key in keys for v in data[key][3:])*1.05
    rows=[]
    for name,key in zip(labels,keys,strict=True):
        base,actual,delta,low,high=data[key]
        tone='class="joint"' if key=='终场分' else ''
        color='#04755d' if low>0 or high<0 else '#718589'
        band=(f'<div class="ci" aria-hidden="true" style="color:{color}">'
              f'<i style="left:{50+50*low/span:.3f}%;width:{50*(high-low)/span:.3f}%"></i>'
              f'<b style="left:{50+50*delta/span:.3f}%"></b></div>')
        rows.append(f'<tr {tone}><td>{name}</td><td>{score(base)}</td><td>{score(actual)}</td>'
                    f'<td>{diff(delta)}</td><td>{band}</td><td>{interval([delta,low,high])}</td></tr>')
    clean=data['仅附带且无共同接触分'][2:]
    return f"""<section><div class="tag">06　独立验证 · 逐棋去重</div><h2>终场多出的分，来自哪些棋子？</h2>
<p>对手固定为原策略。每枚终场得分棋只计一次，按它在本车关联入门记录中的身份分类。圆点表示 V6.2 减 flat 的场均分差，横线是配对重抽的 95% 区间，竖线表示零。</p>
<div class="scroll"><table><thead><tr><th>终场得分来源</th><th>flat</th><th>V6.2</th><th>分差</th>
<th style="text-align:center">← flat 更高　　 V6.2 更高 →</th><th>95% 区间</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<div class="note">仅作为附带棋的得分变化为 {diff(data['仅附带分'][2])} 分。如果再排除在关联窗口内两车都接触过的棋子，差值为 {diff(clean[0])} 分，95% 区间为 {interval(clean)}。接触包括连续传力，无法据此单独归功于某一辆车。</div>
<p><a href="{DETAIL}">核对每局棋子编号 ↓</a>　<a href="{PAIRED}">查看密堆与终场配对差 ↓</a></p></section>"""


def home(root,packed):
    main,valid=[json.loads((root/folder/'统计摘要.json').read_bytes())
                for folder in ('三档对照','独立验证')]
    trial=valid['widths']['440']
    variants=trial['arms']
    j,flat,old,duel=(variants[k] for k in ('joint','flat','auto','duel'))
    changes=trial['diffs']
    fd=changes['joint-flat']
    title=f'联合推送对原策略，{j["n"]} 场赢下 {j["wins"]} 场'
    gains=fd['diff']
    caution=('这个区间包含零，目前不能确认谁的平均净胜分更高。'
             if gains[1]<=0<=gains[2] else '这个区间未跨零，方向适用于本批对手和参数。')
    rows=[]
    for key,name in [('auto','V6.1 原策略'),('flat','V6.1 取消侧翼偏好'),('joint','V6.2 多棋联合')]:
        g=variants[key]
        d=g['dense_later']
        rows.append(f'<tr class="{key}"><td>{name}</td><td>{score(g["mean"])}</td><td>{score(g["opp"])}</td>'
                    f'<td>{pct(g["first_success"])}</td><td>{pct(g["hit"][0])}</td>'
                    f'<td>{d["per"]:.2f}</td><td>{pct(d["multi"]/d["n"])}</td></tr>')
    ablation=[]
    effects=[('single','多棋收益和误带估值'),('static','短时争道预测'),('straight','额外推线'),
             ('coast','临近减速')]
    for key,name in effects:
        v=changes['joint-'+key]
        ablation.append(f'<tr><td>{name}</td><td>{diff(v["diff"][0])}</td>'
                        f'<td>{interval(v["diff"])}</td><td>{diff(100*v["hit"][0])}</td></tr>')
    density=[]
    for w in ('600','510','440'):
        a=main['widths'][w]['arms']
        q=a['joint']
        density.append(f'<tr><td>{w} mm</td><td>{score(a["auto"]["mean"])}</td>'
                       f'<td>{score(a["flat"]["mean"])}</td><td>{score(q["mean"])}</td>'
                       f'<td>{pct(q["win"][0])}</td></tr>')
    cards=[]
    for k,s in enumerate(packed):
        flat_score=s['games']['flat']['score']
        joint_score=s['games']['joint']['score']
        title_case=s['title'].replace('第4组','第 4 组 · ').replace('毫米',' mm').replace('净胜分变化P','变化分位 · P')
        label='红' if not s['side'] else '白'
        cards.append(f'<a href="同局双屏复盘.html#case={k+1}"><b>{title_case} ↗</b><small>执{label} · {s["width"]} mm</small>'
                     f'<span>{flat_score[0]} ∶ {flat_score[1]}　→　{joint_score[0]} ∶ {joint_score[1]}</span></a>')
    forecasts=j['forecast']['dense']
    reviews=len(main['reviewed'])+len(valid['reviewed'])
    return """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>V6.2 · 联合推送实验总览</title>
<style>
:root{--ink:#15343b;--slate:#506b70;--teal:#026956;--line:#d6e3dd}
*{box-sizing:border-box}body{background:#eff4f1;margin:0;color:var(--ink);font:14px/1.7 'Microsoft YaHei UI','PingFang SC',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1210px;padding:20px 24px;margin:auto}header,.row,nav,.numbers,footer{display:flex;align-items:center;justify-content:space-between;gap:13px;flex-wrap:wrap}
header{margin:0 0 13px}h1,h2,h3,p{margin:0}h1{font-size:clamp(23px,3vw,35px);line-height:1.38;margin:8px 0}
h2{font-size:19px;line-height:1.45;margin:3px 0 8px}p{color:var(--slate);margin:5px 0 10px}
a{text-decoration:none;font-weight:bold;color:var(--teal)}a:hover{text-decoration:underline}small,.tag,footer{font-size:12px;color:var(--slate)}
.tag{font-size:12px;font-weight:bold;letter-spacing:.08em;color:var(--teal)}
header strong{letter-spacing:.05em}
.hero{padding:24px 27px;background:#113c41;color:white;border-radius:16px;margin-bottom:15px}
.hero p,.hero small{color:#cce0dc}.hero .tag{color:#92e3c8}.hero p{max-width:990px}
.numbers{margin:15px 0 18px;display:grid;grid-template-columns:repeat(4,1fr)}
.numbers div{padding:1px 0 1px 15px;border-left:1px solid #437276}
.numbers b{display:block;font:700 30px/1.35 Consolas,monospace;color:#a0f2d4}
nav{justify-content:flex-start;gap:9px}nav a{color:white;padding:7px 12px;border-radius:7px;border:1px solid #6e9d98}nav a:first-child{background:#e4f6ed;color:#075b4b}nav a:hover{text-decoration:none;box-shadow:0 0 0 2px #9ad6bd}
section{min-width:0;background:white;border:1px solid var(--line);border-radius:15px;padding:19px 22px;margin-bottom:15px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:15px}
.scroll{overflow-x:auto}table{width:100%;white-space:nowrap;font-size:13px;border-collapse:collapse;text-align:right}
th,td{padding:9px 7px;border-bottom:1px solid #e3ece8}th{font-size:12px;font-weight:500;color:var(--slate);background:#f5f9f6}
th:first-child,td:first-child{text-align:left}.joint{background:#e3f5ec;color:#065949;font-weight:bold}
.note{padding:10px 13px;border-radius:8px;background:#eef6f2;color:#245654;margin:13px 0 0;font-size:13px}
.cases{display:grid;grid-template-columns:repeat(5,1fr);gap:10px}
.cases a{border:1px solid var(--line);border-radius:9px;padding:11px 13px;display:grid;gap:5px}
.cases span{font-weight:500;color:var(--ink);white-space:nowrap;font-size:13px}.cases a:hover{background:#edf8f3;text-decoration:none}
.cases small{font-weight:400}footer{justify-content:flex-start}
.ci{position:relative;min-width:210px;height:16px;background:linear-gradient(to right,transparent calc(50% - .5px),#91a5a7 calc(50% - .5px),#91a5a7 calc(50% + .5px),transparent calc(50% + .5px))}
.ci i,.ci b{position:absolute;display:block;background:currentColor;border-radius:5px;top:7px;height:2px}
.ci b{width:10px;height:10px;top:3px;transform:translateX(-50%);box-shadow:0 0 0 1px white}
@media(max-width:980px){.grid{grid-template-columns:1fr;gap:0}.cases{grid-template-columns:repeat(2,1fr)}}
@media(max-width:700px){main{padding:12px}.hero,section{padding:16px}.numbers{grid-template-columns:1fr 1fr}.numbers b{font-size:24px}.numbers div{padding:0 8px}nav{gap:7px}nav a{padding:6px 9px;font-size:13px}}
@media(max-width:430px){.cases{grid-template-columns:1fr}.cases a{grid-template-columns:1fr 1fr}.cases small{display:none}}
</style></head>""" + f"""
<body><main><header><strong>光电象棋　/　方案 B　 ·　V6.2</strong>
<small>{main["games"]+valid["games"]:,} 场正式对照　 ·　 {main["actions"]+valid["actions"]:,} 次常规赛推送</small></header>
<div class="hero">
<div class="tag">独立验证　/　440 mm 密集布棋　/　{valid["meta"]["n"]} 组新开局</div>
<h1>{title}</h1>
<p>相同开局分别执红和执白，物理扰动保持一致。flat 沿用 V6.1 的决策流程，去掉对侧翼的两项偏好。下方分开看直接交手，以及面对同一对手时的得分变化。</p>
<div class="numbers">
<div>对原策略胜率<b>{pct(j["win"][0])}</b><small>{j["wins"]} / {j["n"]} 场</small></div>
<div>直接对 flat 胜率<b>{pct(duel["win"][0])}</b><small>{duel["wins"]} / {duel["n"]} 场</small></div>
<div>直接对 flat 净胜分<b>{diff(duel["margin"])}</b><small>95% 区间 {interval(duel["diff"])}</small></div>
<div>面对原策略的车均分<b>{score(j["mean"])}</b><small>原策略自对抗 {score(old["mean"])}</small></div>
</div>
<nav><a href="同局双屏复盘.html">▶ 同局双屏复盘</a><a href="独立验证/多棋联合推送对照.html">独立验证 · {valid["games"]:,} 场 ↗</a><a href="三档对照/多棋联合推送对照.html">三档对照 · {main["games"]:,} 场 ↗</a></nav>
</div>
<section>
<div class="tag">01　固定对手</div>
<h2>同样对阵原策略，联合推送带来什么变化？</h2>
<div class="scroll"><table><thead><tr><th>参测策略</th><th>己方均分</th><th>对方均分</th><th>首推成功</th><th>有两车接触</th><th>后续密堆每推关联分</th><th>后续密堆多棋入门率</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div>
<div class="note">相对 flat，V6.2 平均得分变化 {diff(fd["sc"][0])} 分，净胜分变化 {diff(gains[0])} 分，净胜分差的 95% 区间为 {interval(gains)}。{caution}两车有接触的场次占比变化 {100*fd["hit"][0]:+.1f} 个百分点。</div>
<p class="sub">“后续密堆”只取首推后、目标周围 100 mm 内另有至少 3 枚棋子的进攻推送。各策略遇到的局面不同。一次推送使多枚关联己棋入门计为多棋入门。</p>
</section>
<div class="grid">
<section><div class="tag">02　逐项关闭功能</div><h2>哪些功能值得保留？</h2>
<p>同一批 440 mm 新开局，均对原策略。每行是完整方案减去关闭这一项后的结果。接触差以百分点计。</p>
<div class="scroll"><table><thead><tr><th>功能</th><th>净胜分差</th><th>95% 区间</th><th>接触差</th></tr></thead><tbody>{''.join(ablation)}</tbody></table></div>
<div class="note">净胜分差为正代表完整方案得分优势更大。接触差为负代表发生两车接触的局次更少。区间跨零时，差异方向仍不确定。</div></section>
<section><div class="tag">03　复用 V6.1 开局</div><h2>棋子分散后，效果能保持吗？</h2>
<p>下表使用另一批 100 组开局，列出面对原策略时的车均得分和 V6.2 胜率。只改变中央布棋范围，赛场与球门保持不变。</p>
<div class="scroll"><table><thead><tr><th>布棋边长</th><th>原策略</th><th>flat</th><th>V6.2</th><th>V6.2 胜率</th></tr></thead><tbody>{''.join(density)}</tbody></table></div>
<div class="note">三档共复用 900 场 V6.1 基线和 1,200 场新对局。独立验证全部重跑。两批正式对照合计新跑 4,200 场，开发筛选局不计入。</div></section>
</div>
<section><div class="tag">04　同步回放</div><h2>同一开局，哪次选择改变了结果？</h2>
<p>下方比分按本车在前排列，从 flat 切换到 V6.2。第 4 组沿用上版示例，另三组按新种子下同色净胜分变化的第 10、50、90 百分位选取。</p>
<div class="cases">{''.join(cards)}</div></section>
<section><div class="tag">05　预测误差</div><h2>看清哪些棋子真的进了门</h2>
<p>独立验证中，V6.2 对原策略有 {forecasts["n"]:,} 次局部密堆联合扫推。按编号核对，预计带动棋子的精确率为 {pct(forecasts["moved"]["precision"])}。预计入门的己棋中，{pct(forecasts["owned"]["precision"])} 实际发生关联入门。平均预测 {forecasts["estimated"]:.2f} 分，实际关联 {forecasts["achieved"]:.2f} 分，平均绝对误差 {forecasts["mae"]:.2f} 分。</p>
<div class="note">得分按常规赛终场位置判定，胜负含加赛。关联分含连锁推动，同一棋子可能受两车影响。两批共 {reviews} 场触发额外停表复核。二维仿真沿用 F407 控制内核和带噪全场观测，尚未完成相机与实车标定。</div>
</section>
{decomposition(root)}
<footer><a href="独立验证/04-策略汇总.csv">独立验证汇总 ↓</a><a href="独立验证/05-同对手配对差.csv">配对差与区间 ↓</a><a href="独立验证/07-推送分阶段.csv">分阶段推送 ↓</a><a href="独立验证/08-分阶段预测误差.csv">预测误差 ↓</a><span>每个种子整组重抽，共 3,000 次。探索性比较未做多重校正。</span></footer>
</main></body></html>"""
