"""Offline UTF-8 CSV exports. Probabilities and rates are stored as fractions."""
from .guard70 import PAIRS
from .rules import TEAMS
from .statistics61 import export, ids
from .stats70 import METRICS

FILES=('01-对局结果.csv','02-参测车推送.csv','03-策略汇总.csv','04-配对差.csv',
       '05-同推预测误差.csv','06-搜索深度.csv','07-概率核对.csv','08-后续目标核对.csv',
       '09-同对手下首次差异.csv')
SECTIONS={'all':'全部','first':'首推','later':'后续','dense':'后续密堆'}


def matches(groups,rows):
    lookup={r['case']:r for r in rows}
    for (w,v),ts in groups.items():
        for t in ts:
            r=lookup[t['case']]
            cfg=r['config']
            yield [t['case'],t['block'],t['seed'],w,v,*PAIRS[v],TEAMS[t['team']],
                   t['sc'],t['opp'],t['diff'],t['win'],t['reason'],t['contacts'],t['walls'],
                   t['resets'],t['first_start'],t['first_success'],t['first_points'],
                   t['first_block'],t['first_stuck'],t['took_lead'],t['leader'],t['attempts'],
                   t['covered'],t['plans'],t['active'],t['changed'],
                   t['nodes'],t['rescans'],t['n_dense'],t['dense_multi'],r['frames'],
                   t['scan_recover'],t['recover'],t['extra'],t['escape'],
                   *[cfg[k] for k in ('friction','piece_g','forward','lateral','latency_ms',
                                     'noise_mm','gyro_bias','dropout')]]


def pushes(groups):
    for (w,v),ts in groups.items():
        for t in ts:
            for j,a in enumerate(t['actions'],1):
                f=a.get('forecast',{})
                seq=f.get('sequence',[])
                yield [t['case'],t['block'],w,v,TEAMS[t['team']],j,a['mode'],a['plan_ms'],
                       a['start_ms'],a['check_ms'],a['near'],ids(a['targets']),ids(a['helped']),
                       ids(a['wrong']),a['gain'],a['clean_gain'],a['held_points'],a['exit'],
                       f.get('projected'),*[f.get(k) for k in ('expected','p_hit','p_finish',
                       'net','cost','exposure','duration_s','risk','choices','cap','depth','selected',
                       'expanded','reason','changed','refresh','search_rank','sequence_score','sequence_s')],
                       ' > '.join(str(s['uid']+1) for s in seq),f.get('pocket'),
                       f.get('guard'),f['alternative']+1 if 'alternative' in f else None,
                       f.get('alt_expected'),f.get('extra_nodes')]


def arms(s):
    for w,stats in s['widths'].items():
        for v,a in stats['arms'].items():
            d=a['dense']
            yield [w,v,*PAIRS[v],a['n'],a['wins'],*a['win'],a['mean'],a['opponent'],*a['diff'],
                   *a['hit'],*a['first_success'],a['first_points'],a['first_block'],a['first_stuck'],
                   a['leader'],a['took_lead'],a['attempts'],a['covered'],a['coverage'],a['nodes'],
                   a['red'],a['white'],d['n'],d['points'],d['rate'],d['multi'],d['wrong'],
                   a['stops'],a['walls'],a['resets'],a['scan_recover'],a['recover'],a['pocket'],a['escape']]


def pairs(s):
    for w,stats in s['widths'].items():
        for k,a in stats['diffs'].items():
            v,base=k.split('-')
            for key,entry in a.items():
                if isinstance(entry,list):
                    yield [w,v,base,PAIRS[v][1],key,*entry,a['up'],a['equal'],a['down']]


def quality(s):
    for w,stats in s['widths'].items():
        for v,a in stats['arms'].items():
            for k,d in a['quality'].items():
                if d:
                    yield [w,v,SECTIONS[k],d['n'],*[d[key] for key in METRICS],*d['mae_change']]


def depths(s):
    for w,stats in s['widths'].items():
        for v,a in stats['arms'].items():
            if a['active']:
                c=a['count']
                yield [w,v,a['plans'],a['active'],a['changes'],a['rechecks'],a['covered'],
                      *c['cap'],*c['depth'],*c['selected'],a['mean_depth'],a['mean_selected'],
                      a['change_rate'],a['reroutes'],a['mean_nodes'],a['nodes']]


def calibration(groups):
    for (w,v),ts in groups.items():
        for i in range(5):
            actions=[a for t in ts for a in t['ev'] if min(int(a['forecast']['p_hit']*5),4)==i]
            if actions:
                n=len(actions)
                yield [w,v,i/5,(i+1)/5,n,round(sum(a['forecast']['p_hit'] for a in actions)/n,5),
                       round(sum(a['gain']>0 for a in actions)/n,5)]


def continuations(s):
    for width,g in s['widths'].items():
        for v,a in g['arms'].items():
            for x in a['followup']:
                yield [width,v,*[x[k] for k in ('label','n','depth','changed','preview',
                       'checked','same','share','entered')]]


def divergences(groups):
    """First observable difference between two executed push logs, not a causal estimator."""
    def stamp(x):
        keys=('mode','plan_ms','start_ms','stop_ms','check_ms','targets','helped','exit','gain')
        return tuple(x[k] for k in keys)
    def parts(a):
        if not a:
            return [None]*7
        f=a.get('forecast',{})
        return [a['plan_ms'],a['start_ms'],ids(a['targets']),a['gain'],
                f.get('expected'),f.get('changed'),f.get('guard')]
    for (width,v),arm in groups.items():
        ref='greedy' if (width,'greedy') in groups else 'joint'
        if v not in ('v7','guard','deep') or (width,ref) not in groups:
            continue
        for t,g in zip(arm,groups[width,ref],strict=True):
            if (t['team'],t['seed'])!=(g['team'],g['seed']):
                raise ValueError('未按种子与颜色配对')
            x,y=t['actions'],g['actions']
            j=0
            while j<min(len(x),len(y)) and stamp(x[j])==stamp(y[j]):
                j+=1
            first=x[j] if j<len(x) else None
            second=y[j] if j<len(y) else None
            status=('记录一致' if not first and not second else
                    '推数不同' if not first or not second else
                    '规划时刻不同' if first['plan_ms']!=second['plan_ms'] else
                    '目标不同' if first['targets']!=second['targets'] else '同目标其他差异')
            yield [t['case'],g['case'],width,v,t['block'],TEAMS[t['team']],t['seed'],j,status,
                   *parts(first),*parts(second),t['diff'],g['diff'],t['diff']-g['diff']]


def tables(root,rows,groups,s):
    export(root/FILES[0],['场次','组','种子','布棋边长mm','对阵','本车','对手','参测色','本车分',
          '对手分','净胜分','胜','判定','接触次数','本车碰墙','复位次数','首推时刻ms','首推成功',
          '首推关联分','首推占道','首推停滞','首推瞄准10分棋','关联保留10分棋','推数','有期望预测推数',
          '计划数','V7计划数','前瞻改选计划数','搜索节点合计','开局复选次数','后续密堆推数',
          '后续密堆多棋推数','审计帧','扫描和脱困秒','脱困次数','补充准备点计划数','脱困新选次数',
          '摩擦','棋重g','纵向比例','横向比例','延迟ms',
          '噪声mm','陀螺偏置','漏测率'],matches(groups,rows))
    export(root/FILES[1],['场次','组','布棋边长mm','对阵','参测色','次序','方式','计划ms',
          '起推ms','核验ms','邻棋数','主目标','关联入门','异色入本门','关联分','排除共同接触分',
          '终场保留分','结束原因','几何估值','期望关联分','有入门概率','执行完成概率','期望扣成本',
          '门区与误带代价','推迟高分或重复尝试代价','估时s','交会风险','候选数','层数上限','展开层数',
          '选中序列层数','展开节点','深度原因','前瞻改选','开局复选','首条可达路线排名',
          '序列期望分','序列估时s','预览目标编号','补充准备点','改选核对',
          '另一方案主棋编号','另一方案期望分','单推复核节点'],pushes(groups))
    export(root/FILES[2],['布棋边长mm','对阵','本车','对手','场次','胜场','胜率','胜下界','胜上界',
          '本车均分','对手均分','净胜分','净下界','净上界','接触场次占比','接触下界','接触上界',
          '首推成功','首推下界','首推上界','首推关联分','首推占道','首推停滞','10分棋关联保留率',
          '首推主选10分棋率','推数','有期望预测推数','预测覆盖率','场均搜索节点','执红均分','执白均分',
          '后续密堆推数','后续密堆每推关联分','后续密堆关联入门率','后续密堆多棋率','后续密堆误带率',
          '保护停车车局','本车碰墙','复位次数','场均扫描和脱困秒','场均脱困次数',
          '补充准备点计划数','脱困新选次数'],arms(s))
    export(root/FILES[3],['布棋边长mm','参测','参照','对手','指标','配对差','95%下界','95%上界',
          '净胜分提高车局','净胜分持平车局','净胜分降低车局'],pairs(s))
    export(root/FILES[4],['布棋边长mm','对阵','阶段','推数','期望分','原几何估值','实际关联分',
          '均值偏差','期望MAE','几何MAE','预计有入门概率','实际有关联入门率','Brier',
          '预计完成率','到达终点率','MAE之差','95%下界','95%上界'],quality(s))
    export(root/FILES[5],['布棋边长mm','对阵','计划数','V7计划数','前瞻改选计划数','开局复选次数',
          '有期望预测推数',*[key+str(i) for key in ('层数上限','展开层数','序列层数') for i in (1,2,3,4)],
          '平均展开层数','平均序列层数','前瞻改选推数占比','改走可达线路推数','每推平均节点',
          '场均搜索节点'],depths(s))
    export(root/FILES[6],['布棋边长mm','对阵','区间左端含','区间右端仅1含','推数','平均预测入门概率',
          '实际关联入门率'],calibration(groups))
    export(root/FILES[7],['布棋边长mm','对阵','规划剩余时间','期望推数','平均展开层数',
          '改选数','有第二步预览','有下一次实际起推','预览棋成为下次目标','次推目标一致率',
          '第二步预览棋本推已入门'],continuations(s))
    fields=('计划ms','起推ms','目标编号','实际关联分','本推期望分','改选','改选核对')
    export(root/FILES[8],['参测场次','参照场次','布棋边长mm','对阵','组','颜色','种子',
          '前面记录相同推数','首次差异',*[k+f for k in ('参测','参照') for f in fields],
          '参测净胜分','参照净胜分','净胜分差'],divergences(groups))
