"""Build V6.2 comparison reports from completed, paired V6.1 simulations."""
from pathlib import Path
import argparse
import json
from sim6 import batch, results62
from sim6.pairs62 import create, scenes, publish_pairs
from sim6.protocol62 import load


def build_batch(root,primary,regenerate=False):
    name='三档对照' if primary else '独立验证'
    folder=root/name
    m,rows=load(folder)
    design=json.loads((root/'实验设计.json').read_bytes())
    if m!=design['main' if primary else 'confirmation']:
        raise ValueError('当前批次不符合锁定配置 '+name)
    if regenerate or not (folder/'回放').exists():
        create(folder,m,rows,primary)
    page=results62.publish(folder,m,rows)
    print(page,flush=True)
    return scenes(folder,rows,primary)


def compare(root):
    from sim6.home62 import home
    from sim6.retention62 import diagnostic, publish
    packed=[]
    diagnostics=[]
    for label,primary in [('三档对照', True),('独立验证',False)]:
        _,rows=load(root/label)
        packed.extend(scenes(root/label,rows,primary))
        diagnostics.append(diagnostic(label,rows))
    publish(root,diagnostics)
    print(publish_pairs(root,packed),flush=True)
    target=root/'打开策略总览.html'
    batch.write_atomic(target,home(root,packed).encode('utf8'))
    print(target)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description='根据两批锁定实验重建报告与双屏')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'V6.2-实验结果')
    parser.add_argument('--part',choices=('main','confirmation','compare','all'),default='all')
    parser.add_argument('--regenerate',action='store_true',help='重跑指定样例并和已有内容比对')
    args=parser.parse_args()
    if args.part in ('main','all'):
        build_batch(args.root,True,args.regenerate)
    if args.part in ('confirmation','all'):
        build_batch(args.root,False,args.regenerate)
    if args.part in ('compare','all'):
        compare(args.root)
