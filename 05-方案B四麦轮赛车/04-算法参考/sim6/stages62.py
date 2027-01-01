"""Additional phase and forecast checks separated from match-level win statistics."""
from .statistics61 import export, push_stats, ratio, num
from .stats62 import annotate, forecast_quality
from .scenarios import DENSE
from .measure import points


def split(teams):
    indexed=[(j,a) for t in teams for j,a in enumerate(t['actions'])]
    attacks=[(j,a) for j,a in indexed if a['mode']!='spread']
    yield '全部动作',[a for j,a in indexed]
    yield '首推',[a for j,a in indexed if not j]
    yield '全部进攻',[a for j,a in attacks]
    yield '后续进攻',[a for j,a in attacks if j]
    yield '密堆进攻',[a for j,a in attacks if a['near']>=DENSE]
    yield '密堆后续进攻',[a for j,a in attacks if j and a['near']>=DENSE]
    yield '稀疏后续进攻',[a for j,a in attacks if j and a['near']<DENSE]
    yield '分堆',[a for j,a in indexed if a['mode']=='spread']


def phase_rows(groups):
    for (w,v),teams in groups.items():
        for name,actions in split(teams):
            p=push_stats(actions)
            n=p['n']
            target=sum(points(x['target']) for x in actions)
            extra=p['points']-target
            div=lambda value: num(ratio(value,n))
            yield [w,v,name,len(teams),n,p['success'],p['rate'],p['per'],p['face_value'],
                   div(target),div(extra),div(p['clean_points']),div(p['points_kept']),
                   div(p['target']),div(p['multi']),div(p['wrong']),div(p['bar_success']),
                   p['multi'],p['wrong'],p['wait_exit'],p['stuck'],p['exits'].get('终场',0),
                   div(p['moved_own']),div(p['moved_rival']),div(p['helpful']),div(p['wrong_total']),
                   p['co_contact'],p['only_extra'],p['points'],p['clean_points']]


def forecast_rows(groups):
    for (w,v),teams in groups.items():
        for name,actions in split(teams):
            q=forecast_quality(actions).get('all')
            if not q:
                continue
            yield [w,v,name,q['n'],q['estimated'],q['achieved'],q['bias'],q['mae'],
                   q['with_others'],q['realized_multi'],
                   *[q[key][k] for key in ('moved','owned','wrong') for k in
                     ('predicted','actual','common','precision','recall')]]


def phases(folder,rows):
    groups=annotate(rows)
    export(folder/'07-推送分阶段.csv',['布棋边长mm','对阵','范围','车局','推数','成功推数','关联入门率',
           '每推关联分','目标面值','每推目标关联分','每推附带己棋关联分','每推去除共同接触后分','每推终场保留分',
           '目标入门率','多枚入门率','异色入本门率','推板直触入门率','多枚入门推数','含异色入门推数',
           '占道退出推数','位置停滞推数','终场截断推数','平均带动己棋数','平均带动异色棋数','平均己棋入门数',
           '平均误带入门数','含双方接触入门推数','仅附带入门推数','关联分合计','去除共同接触后分合计'],
           phase_rows(groups))
    export(folder/'08-分阶段预测误差.csv',['布棋边长mm','对阵','范围','推数','预计关联分均值','实际关联分均值',
           '均值偏差','平均绝对误差','预计多枚数_推次','实际多枚数_推次',
           *[a+b for a in ('带动','己棋入门','误带入门') for b in ('预计棋次','实际棋次','命中棋次','精确率','召回率')]],
           forecast_rows(groups))
