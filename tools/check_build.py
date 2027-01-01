"""Run desktop verification in isolation. No camera, serial or network access."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
ALGO = ROOT / '05-方案B四麦轮赛车' / '04-算法参考'


def run(where, *args):
    print('>', *map(str, args), flush=True)
    subprocess.run(args, cwd=where, check=True, env={**os.environ, 'PYTHONUTF8': '1',
                                                     'PYTHONDONTWRITEBYTECODE': '1'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--quick', action='store_true', help='protocol, C bridge and decision smoke tests')
    p.add_argument('--python-only', action='store_true', help='skip explicit C bridge tests')
    args = p.parse_args()
    py = (sys.executable, '-B')
    if not args.python_only:
        with tempfile.TemporaryDirectory(prefix='light-elec-check-') as temp:
            binary = Path(temp) / ('motion.exe' if os.name == 'nt' else 'motion')
            run(ALGO, 'gcc', '-std=c99', '-Wall', '-Wextra', '-Werror', '-DBENCH',
                'test_motion.c', '-o', binary, '-lm')
            run(ALGO, binary)
            run(ALGO, *py, 'test_bridge.py', binary)
    if args.quick:
        run(ALGO, *py, 'review_log70.py', 'fixtures/v70_mid_white.jsonl',
            '--team', 'white', '--summary')
        run(ALGO, *py, 'review_log71.py', 'fixtures/crossing_red.jsonl',
            '--team', 'red', '--summary')
        run(ALGO, *py, '-m', 'unittest', '-q', 'test_feedback',
            'test_intent71', 'test_v71.Online')
    else:
        run(ALGO, *py, '-m', 'unittest', 'discover', '-p', 'test_*.py', '-q')
    print('Desktop checks passed.')


if __name__ == '__main__':
    main()
