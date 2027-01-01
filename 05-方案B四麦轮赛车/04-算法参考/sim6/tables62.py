"""Human-readable exports of both teams, predicted and actual outcomes."""
from .stats62 import ARMS, LABEL, MATCHUPS, annotate
from .statistics61 import COLOUR, MODE, PHASES, VERDICT, export, ids


def profiles(r):
    a,b=MATCHUPS[r['variant']]
    return (a,b) if r['side']==0 else (b,a)


def tables(folder,meta,rows,stats):
    groups=annotate(rows)

    def games():
        for r in rows:
            c=r['config']
            a,b=profiles(r)
            yield [r['case'],r['block'],r['seed'],r['width'],r['variant'],a,b,
                   *r['score'],COLOUR[r['winner']],VERDICT[r['reason']],r['rounds'],
                   r['frames'],r['stats']['contacts'],r['stats']['resets'],r['geometry']['neighbours'],
                   *[c[k] for k in ('friction','piece_g','forward','lateral','latency_ms',
                                    'noise_mm','gyro_bias','dropout')],r.get('settle_review_mm')]

    export(folder/'01-逐场成绩.csv',['局次','组','种子','布棋边长mm','对阵','红策略','白策略','红分','白分',
           '胜方','判定','轮次','核验帧','两车接触次数','复位次数','平均邻棋数','棋子摩擦系数','棋重g',
           '纵向比例','横向比例','延迟ms','噪声mm','陀螺偏置','漏测率','额外停表复核幅度mm'],games())

    def teams():
        for (w,v),ts in groups.items():
            for i,t in enumerate(ts):
                def delta(ref):
                    if (w,ref) not in groups or MATCHUPS[v][1]!=MATCHUPS[ref][1]:
                        return [None,None]
                    base=groups[w,ref][i]
                    return [t[k]-base[k] for k in ('sc','diff')]
                yield [t['case'],t['block'],w,v,*MATCHUPS[v],COLOUR[t['team']],
                       t['sc'],t['opp'],t['diff'],t['win'],*delta('auto'),*delta('flat'),
                       t['first'],t['first_success'],t['first_block'],t['plans'],t['attempts'],
                       t['joint'],t['fallback'],t['diverted'],t['slow_s'],t['replans'],t['v5'],t['recover'],
                       t['stops'],t['contacts'],t['walls'],t['travel'],t['error'],
                       *[t['time'].get(p,0)/1000 for p in PHASES]]

    export(folder/'02-车局对照.csv',['局次','组','布棋边长mm','对阵','参测策略','对手策略','参测色','得分','对手分',
           '净胜分','最终胜','相对原策略得分差','相对原策略净胜分差','相对flat得分差','相对flat净胜分差',
           '首次入区ms','首推成功','首推占道退出','计划数','推送数','联合计划','调用回退次数','提前换线',
           '降速指令秒','重规划','V5计划','调整数','保护停','两车接触次数','碰墙次数','里程mm','最大估计误差mm',
           *[v+'秒' for v in PHASES.values()]],teams())

    def pushes():
        for r in rows:
            seq=[0,0]
            for a in r['actions']:
                i=a['team']
                seq[i]+=1
                f=a.get('forecast')
                forecast=([ids(f[k]) for k in ('driven','own','wrong')] +
                          [f[k] for k in ('lead','extra','projected','risk','lane_mm',
                                          'duration_s','choices','rank')]) if f else [None]*11
                yield [r['case'],r['block'],r['width'],r['variant'],COLOUR[i],profiles(r)[i],
                       int(i==r['side'] or r['variant']=='auto'),seq[i],MODE[a['mode']],a['plan_ms'],
                       a['start_ms'],a['stop_ms'],a['check_ms'],a['exit'],a['near'],a['cluster'],
                       a['target_points'],ids(a['targets']),int(bool(f)),*forecast,
                       *[ids(a[k]) for k in ('moved','helped','wrong','target','front','held','shared')],
                       a['gain'],a['clean_gain'],a['board_delta'],a['held_points'],a['contact_ms'],
                       a['progress'],a['wait_ms']]

    export(folder/'03-推送预测与实况.csv',['局次','组','布棋边长mm','对阵','颜色','本车策略','参测车','该车推次',
           '类型','计划ms','起推ms','结束ms','核验ms','退出原因','邻棋数','连通数','目标分值','目标编号',
           '有联合预测','预计带动编号','预计己棋入门编号','预计误带编号','主目标估值','附带己棋估值',
           '预计关联分','争道风险权重','现有车至推线距离mm含修正','预估时长s','候选数','排序值','带动编号',
           '关联己棋入门编号','误带编号','指定入门编号','推板触及编号','终场保留编号','双方连通入门编号','关联分',
           '剔除共同接触后分','局面变化分','终场保留关联分','触棋ms','目标纵向进度mm','等待ms'],pushes())
    panels=[]
    paired=[]
    quality=[]
    for width,tab in stats['widths'].items():
        for v,s in tab['arms'].items():
            panels.append([width,v,ARMS[v],s['n'],s['wins'],*s['win'],s['mean'],s['opp'],*s['diff'],
                           s['red'],s['white'],s['p10'],s['p90'],s['first_success'],s['first_block'],
                           s['attempts'],s['dense']['n'],s['dense']['rate'],s['dense']['per'],
                           s['dense_later']['per'],s['mean_contacts'],*s['hit'],s['diverted'],s['slow_s'],s['stopped']])
            for tag, q in s['forecast'].items():
                quality.append([width,v,tag,q['n'],q['estimated'],q['achieved'],q['bias'],q['mae'],
                                q['with_others'],q['realized_multi'],
                                *[q[key][k] for key in ('moved','owned','wrong')
                                  for k in ('predicted','actual','common','precision','recall')]])
        for k,delta in tab['diffs'].items():
            for metric in ('sc','opp','diff','win','hit','first_success','first_block','attempts','wait'):
                paired.append([width,k,metric,*delta[metric],delta['up'],delta['equal'],delta['down']])
    export(folder/'04-策略汇总.csv',['布棋边长mm','对阵','说明','车局','胜场','胜率','胜率下限','胜率上限','均分','对手均分',
           '净胜分','净胜分下限','净胜分上限','执红均分','执白均分','P10','P90','首推成功率','首推占道退出率','车均推数','密堆进攻推数',
           '密堆关联入门率','密堆每推关联分','首推后密堆每推关联分','平均接触次数','有两车接触场次占比','接触占比下限',
           '接触占比上限','提前换线次数','车均降速指令秒','保护停车局'],panels)
    export(folder/'05-同对手配对差.csv',['布棋边长mm','对照','指标','均值差','95%下限','95%上限',
           '净胜分改善车局','净胜分相同车局','净胜分下降车局'],paired)
    export(folder/'06-预测核验.csv',['布棋边长mm','对阵','分组','推数','预计关联分均值','实际关联分均值','均值偏差',
           '平均绝对误差','预计多枚数_推次','实际多枚数_推次',
           *[a+b for a in ('带动','己棋入门','误带入门') for b in ('预计棋次','实际棋次','命中棋次','精确率','召回率')]],quality)
