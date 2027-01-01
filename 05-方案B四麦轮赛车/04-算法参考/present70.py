"""Regenerate the V7.0 archive pages, using only verified V7.0 result files."""
from pathlib import Path
import argparse
from sim6.show70 import LABELS,generate,publish


def main():
    p=argparse.ArgumentParser(description='从两个固定试验批次重建报告与配对样例')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent/'V7.0-实验结果')
    p.add_argument('--part',choices=('all','compare',*LABELS),default='all')
    a=p.parse_args()
    for part in LABELS:
        if a.part in ('all',part):
            print(generate(a.root,part))
    if a.part in ('all','compare'):
        from lab70 import OUT,model,html
        from sim6.batch import write_atomic
        demo=a.root/OUT.name
        if not demo.exists():
            write_atomic(demo,html(model()).encode('utf8'))
        print(publish(a.root))


if __name__=='__main__':
    main()
