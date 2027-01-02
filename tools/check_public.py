"""Read-only audit of staged files (default) or every local branch and tag."""
from pathlib import Path
import argparse
import json
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEME = '05-方案B四麦轮赛车/'
ALGO = SCHEME+'04-算法参考/'
ROOT_FILES = {'.gitattributes', '.gitignore', 'README.md', 'CHANGELOG.md',
              'CONTRIBUTING.md', 'bench_planner.py', 'requirements-dev.txt',
              'tools/check_public.py', 'tools/check_build.py'}
TECH = {SCHEME+x for x in ('03-机械布局/layout.py', '03-机械布局/装配与打样说明.md',
        '05-F407接线与上电.md', '06-验证记录.md', '07-PCB电源与驱动载板/02-F407引脚与网络.csv',
        '07-PCB电源与驱动载板/03-模块插座与电机线束.csv', '07-PCB电源与驱动载板/04-开板核对与参考.md')}
SAMPLES = {'beam_red.jsonl', 'crossing_red.jsonl', 'detour_red.jsonl', 'push_white.jsonl',
           'sample_calib.json', 'sample_frame.png', 'time_detour_red.jsonl',
           'v70_mid_white.jsonl', 'wall_red.jsonl'}
SENSITIVE = re.compile(rb'(?i)-----BEGIN [ A-Z0-9]*PRIVATE KEY-----|\b(?:github_pat_|gh[pousr]_)[a-z0-9_]{15,}'
                       rb'|\b(?:sk-|AKIA)[a-z0-9_-]{16,}|https?://[^\s/@:]+:[^\s/@]+@'
                       rb'|(?:api_key|access_token|client_secret|password)\s*[:=]\s*["' + b"']" + rb'[a-z0-9+/._-]{10,}'
                       rb'|[a-z]:[\\/]users[\\/][^\\/\s]+[\\/]|[\w.-]+@(?:qq|163|gmail|outlook)\.com\b')
MAX_SIZE = 512*1024

def allowed(name):
    if name in ROOT_FILES or name in TECH:
        return True
    if not name.startswith(ALGO) or any(c in name for c in ('采购', '预算', '询价', '..', '\\')):
        return False
    n = name[len(ALGO):]
    return (n in {'vehicle.json', 'demo.jsonl', 'models/README.md', '运行与接入.md', 'sim6/requirements.txt'}
            or (n.startswith('fixtures/') and n[9:] in SAMPLES)
            or bool(re.fullmatch(r'(?:[A-Za-z0-9_]+\.(?:py|c|h)|V[\w.\-]+\.(?:md|cmd)|sim6/[A-Za-z0-9_]+\.(?:py|c|html|js))', n)))

def git(*args, data=None):
    return subprocess.check_output(['git', *args], cwd=ROOT, input=data)

def files(ref):
    raw = git('ls-tree', '-rz', ref) if ref else git('ls-files', '--stage', '-z')
    for line in raw.split(b'\0'):
        if not line:
            continue
        info, name = line.split(b'\t', 1)
        mode, col, last = info.split()
        if not ref and last != b'0':
            raise ValueError('unmerged index')
        yield name.decode('utf8'), mode, last if ref else col

# Old technical test logs contain aggregate cost examples. Keep that history
# readable and reject new price text in the staged tree, including restored files.
PRICE = re.compile(r'(?:[¥￥]\s*\d|\d[\d,.]*\s*(?:元(?:[/个套件]|\b)|人民币)|采购单价|采购小计|购买链接)')

def check_blob(n, b, *, staged=True):
    if n == ALGO+'fixtures/sample_frame.png':
        if not b.startswith(b'\x89PNG\r\n\x1a\n'):
            return 'unexpected fixture'
    else:
        try:
            s = b.decode('utf-8-sig')
        except UnicodeError:
            return 'non-UTF-8'
        if '\0' in s or SENSITIVE.search(b):
            return 'binary or possible secret, review locally'
        if staged and n.endswith(('.md','.csv','.html')) and PRICE.search(s):
            return 'possible procurement amount or shopping link in staged document'
        if n == ALGO+'vehicle.json' and json.loads(s).get('actual_verified'):
            return 'real vehicle configuration'
    return ''

def audit(refs):
    bad = set()
    blobs = {}
    for ref in refs:
        for n, mode, oid in files(ref):
            if mode != b'100644' or not allowed(n):
                bad.add((n, 'not in public scope or unsafe mode'))
            else:
                blobs.setdefault(oid, set()).add(n)
    if not blobs:
        raise ValueError('empty index or invalid repository')
    ids = b''.join(h+b'\n' for h in blobs)
    sizes = git('cat-file', '--batch-check=%(objectname) %(objectsize)', data=ids).splitlines()
    safe = []
    for line in sizes:
        oid, size = line.split()
        if int(size) > MAX_SIZE:
            bad.update((n, 'over 512 KiB') for n in blobs[oid])
        else:
            safe.append(oid)
    for i in range(0, len(safe), 32):
        block = safe[i:i+32]
        records = git('cat-file', '--batch', data=b''.join(h+b'\n' for h in block))
        for expected in block:
            head, sep, records = records.partition(b'\n')
            oid, kind, count = head.split()
            size = int(count)
            if not sep or oid != expected or kind != b'blob' or records[size:size+1] != b'\n':
                raise ValueError('invalid git cat-file output')
            b, records = records[:size], records[size+1:]
            for n in blobs[oid]:
                reason = check_blob(n, b, staged=(refs == ['']))
                if reason:
                    bad.add((n, reason))
    for n, reason in sorted(bad):
        print('CHECK', n, reason, file=sys.stderr)
    print(f'{len(refs)} tree(s), {len(blobs)} unique file object(s), {len(bad)} warning(s)')
    return int(bool(bad))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--history', action='store_true')
    refs = git('rev-list', '--all').decode().splitlines() if p.parse_args().history else ['']
    raise SystemExit(audit(refs))
