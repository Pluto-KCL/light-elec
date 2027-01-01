"""Exploratory, within-policy comparison of equal-value, same-period pushes."""
import argparse
import csv
import io
from collections import Counter, defaultdict
from pathlib import Path

from sim6.batch import load, write_atomic
from sim6.measure import points
from sim6.scenarios import DENSE
from sim6.statistics61 import B, group, num, quantile, resamples

ROOT = Path(__file__).resolve().parent / 'V6.1-实验结果'
METRICS = ('关联分', '指定棋关联分', '附带己棋关联分', '终场保留关联分',
           '有关联入门比例', '指定棋入门比例', '多枚己棋入门比例',
           '含异色棋入本门比例', '占道退出比例', '有推板直触入门比例',
           '推板直触关联分', '不含双方连通棋的关联分')
POLICIES = {'auto': '原策略', 'flat': '取消侧翼偏好'}


def features(a):
    """Return an additive vector. Only call on single-target sweep events."""
    if len(a['targets']) != 1 or not set(a['target']) <= set(a['targets']):
        raise ValueError('指定目标异常')
    front = set(a['front']).intersection(a['helped'])
    target = points(a['target'])
    if points(a['helped']) != a['gain'] or points(a['targets']) != a['target_points']:
        raise ValueError('棋子分值与推送记录不符')
    return (1, a['gain'], target, a['gain']-target, a['held_points'],
            bool(a['gain']), bool(a['target']), len(a['helped']) >= 2,
            bool(a['wrong']), a['exit'] == '对手占道', bool(front),
            points(front), a['clean_gain'])


def buckets(teams, period, first=False):
    """Group both car colours under one seed, with empty seeds retained."""
    if not period or 120 % period:
        raise ValueError('时段应整分 120 秒')
    samples = {}
    for team in teams:
        cells = samples.setdefault(team['seed'], defaultdict(lambda: [0]*(1+len(METRICS))))
        for i, a in enumerate(team['actions']):
            if first != (i == 0) or a['mode'] != 'sweep':
                continue
            slot = a['start_ms'] // (period*1000)
            idx = (slot, a['target_points'], a['near'] >= DENSE)
            row = cells[idx]
            for j, v in enumerate(features(a)):
                row[j] += v
    return list(samples.values())


def reduce_cells(blocks, sample=None):
    """Count repeats of selected seeds. Never resample individual attempts."""
    pooled = defaultdict(lambda: [0]*(1+len(METRICS)))
    take = enumerate([1]*len(blocks)) if sample is None else Counter(sample).items()
    for i, n in take:
        for k, row in blocks[i].items():
            dest = pooled[k]
            for j, value in enumerate(row):
                dest[j] += value*n
    return pooled


def means(cells, adjust=True):
    """Standardize both arms to the same overlap distribution of time and value."""
    total = [0., 0.]
    sums = [[0.]*len(METRICS) for _ in range(2)]
    for (slot, value, dense), row in cells.items():
        other = cells.get((slot, value, not dense))
        if adjust and not other:
            continue
        # Each cell has mass n_dense*n_loose/(n_dense+n_loose) in both arms.
        factor = other[0]/(row[0]+other[0]) if adjust else 1.
        total[dense] += factor*row[0]
        for j, v in enumerate(row[1:]):
            sums[dense][j] += factor*v
    if not all(total):
        return None
    return [(a/total[1], b/total[0]) for a, b in zip(sums[1], sums[0], strict=True)]


def compare(blocks, adjust=True, bootstrap=True):
    cells = reduce_cells(blocks)
    estimate = means(cells, adjust)
    if estimate is None:
        raise ValueError('密堆和非密堆缺少可比记录')
    draws = [[] for _ in METRICS]
    if bootstrap and len(blocks) >= 10:
        for sample in resamples(len(blocks)):
            pair = means(reduce_cells(blocks, sample), adjust)
            if pair is not None:
                for col, (a, b) in zip(draws, pair, strict=True):
                    col.append(a-b)
        if len(draws[0]) < .95*B:
            raise ValueError('可重采样的共同分层不足')
    counts = [sum(v[0] for k, v in cells.items() if k[2] == d) for d in (True, False)]
    matched = [sum(v[0] for (t, k, d), v in cells.items()
                   if d == side and (not adjust or (t, k, not side) in cells))
               for side in (True, False)]
    rows = []
    for metric, (dense, loose), dist in zip(METRICS, estimate, draws, strict=True):
        rows.append([metric, num(dense), num(loose), num(dense-loose),
                     num(quantile(dist, .025)), num(quantile(dist, .975)), len(dist)])
    return counts + matched, rows, cells


def table(rows):
    out = io.StringIO(newline='')
    csv.writer(out, lineterminator='\r\n').writerows(rows)
    return out.getvalue().encode('utf-8-sig')


def reports(root):
    overview = [['批次', '策略', '阶段', '口径', '密堆样本', '其他样本', '可比密堆', '可比其他',
                 '指标', '密堆', '其他', '密堆减其他', '差值95%下限', '差值95%上限', '有效重抽次数']]
    detail = [['批次', '策略', '时段起始秒', '时段截止秒不含', '目标分值', '局部密堆',
               '次数', '该层权重未归一化'] + [name.replace('比例', '次数')+'合计' for name in METRICS]]
    seen = set()
    for name in ('主试验', '独立验证'):
        meta, rows = load(root / name)
        seeds = {r['seed'] for r in rows}
        if seen & seeds or len(seeds) != meta['n']:
            raise ValueError('两批种子不独立')
        seen.update(seeds)
        groups = group(rows)
        for policy, label in POLICIES.items():
            teams = groups[440, policy]
            if len(teams) != 2*meta['n']:
                raise ValueError('缺失参测车局')
            for first, period, adjust in ((True, 40, False), (False, 40, False),
                                           (False, 40, True), (False, 20, True)):
                blocks = buckets(teams, period, first)
                counts, stats, cells = compare(blocks, adjust, bootstrap=adjust and period == 40)
                phase = '首推' if first else '后续'
                method = f'同分同{period}秒段' if adjust else '未调整'
                for row in stats:
                    overview.append([name, label, phase, method] + counts + row)
                if period == 40 and adjust:
                    for (t, v, d), row in sorted(cells.items()):
                        other = cells.get((t, v, not d), (0,))[0]
                        weight = row[0]*other/(row[0]+other)
                        detail.append([name, label, t*period, (t+1)*period, v, int(d),
                                       row[0], num(weight), *row[1:]])
                    print(name, label, '后续推送', counts[:2], '关联分', stats[0][1:6], flush=True)
    return {'06-密堆分阶段对照.csv': table(overview), '07-同时段同分值分层.csv': table(detail)}


def main():
    parser = argparse.ArgumentParser(description='只读核验 V6.1 密堆分层统计，指定 --write 可重新生成')
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    for name, data in reports(args.root).items():
        path = args.root / name
        if args.write:
            write_atomic(path, data)
        elif data != path.read_bytes():
            raise ValueError(f'分层数据与原始对局不一致 {name}')
    print('分层表已生成' if args.write else '分层表复核通过')


if __name__ == '__main__':
    main()
