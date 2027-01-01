"""Audit reproducibility and avoid publishing provisional predictions as observations."""
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from bench71 import benchmark,summarize,SCENES
from present71 import plans
from sim6 import batch,series71,stats71,results71
from sim6.scenarios import blocks
from verify_mc71 import project,audit_pairs,audit_timing


class Audit(unittest.TestCase):
    def test_freeze_coverage(self):
        main,wide=plans().values()
        self.assertEqual(main['count']+wide['count'],6016)
        self.assertFalse(set(blocks(main['master'],main['n'])) &
                         set(blocks(wide['master'],wide['n'])))
        self.assertEqual(set(main['variants'])|set(wide['variants']),
          {'rival','rival62','guard','guard62','head','pace','pace62','paceHead',
           'fixed','fixed62','fixedHead','guard1','rival1'})
        self.assertEqual(set(series71.PAIRS),set(results71.LABEL))

    def test_small_n_never_invents_ci(self):
        group={(k,i):dict(net=1,win=1,contact=0) for k in range(9) for i in range(2)}
        self.assertEqual(stats71.paired([(group,group)])['net'],[0,None,None])

    def test_pairing_is_by_layout_not_frame(self):
        g={(k,i):dict(net=k,win=i,contact=i) for k in range(25) for i in range(2)}
        inverted={(k,i):dict(net=-k,win=1-i,contact=1-i) for k in range(25) for i in range(2)}
        effect=stats71.paired([(g,inverted),(inverted,g)])
        self.assertTrue(all(x==[0.,0.,0.] for x in effect.values()))
        self.assertEqual(stats71.paired([(g,inverted)])['net'][0],24.)

    def test_per_game_and_pooled_forecasts_are_distinct(self):
        rows=[]
        for n,x,seed in [(1,100,1),(9,0,2)]:
            c=dict(predicted=n,observed=10)
            rows.append(dict(seed=seed,stats=dict(controllers=[c,{}]),side=0,
                        errors={'travel':[[n,x,0]]*4}))
        p=stats71.predictions(rows)
        self.assertEqual(p['values'][0]['intent'],10.)
        self.assertEqual(p['values'][0]['by_seed'],[50.,None,None])
        self.assertEqual(p['coverage'],.5)

    def test_benchmark_has_all_groups(self):
        samples=benchmark(20)
        self.assertEqual(tuple(summarize(samples)),SCENES)
        for s in summarize(samples).values():
            self.assertLessEqual(s['p50_us'],s['p95_us'])
            self.assertLessEqual(s['p95_us'],s['p99_us'])
        with self.assertRaises(ValueError):
            benchmark(True)

    def test_independent_score_audit(self):
        meta=dict(master=70,n=10,variants=['rival','guard','rival62','guard62'])
        rows=[]
        for seed in blocks(meta['master'],meta['n']):
            for i in (0,1):
                for v in meta['variants']:
                    score=[3,3]
                    score[i]+=1+int(v.startswith('rival'))
                    rows.append(dict(seed=seed,width=440,side=i,variant=v,config={},geometry={},
                                pair=[v,'other'][::1-2*i],score=score,winner=i,
                                reason='regular',stats={'contacts':0}))
        common=dict(net=[1,1,1],win=[0,0,0],contact=[0,0,0])
        data={'widths':[dict(width=440,comparisons={'common':common})]}
        audit_pairs(meta,rows,data)
        common['net'][1]=0
        with self.assertRaisesRegex(ValueError,'区间'):
            audit_pairs(meta,rows,data)
        common['net'][1]=1
        rows[0]['winner']=1
        with self.assertRaisesRegex(ValueError,'胜方'):
            audit_pairs(meta,rows,data)

    def test_timing_order_and_values(self):
        samples=[(name,i,i+1) for name in SCENES for i in range(20)]
        with tempfile.TemporaryDirectory() as path:
            d=Path(path)
            (d/'summary.json').write_text(json.dumps(dict(summary=summarize(samples))),encoding='utf8')
            def write():
                with (d/'samples.csv').open('w',newline='',encoding='utf8') as f:
                    csv.writer(f).writerows([['step','index','ns'],*samples])
            write()
            self.assertEqual(audit_timing(d),len(samples))
            samples[-1]=(SCENES[-1],19,999)
            write()
            with self.assertRaisesRegex(ValueError,'分位数'):
                audit_timing(d)
            samples[-1]=samples[-2]
            write()
            with self.assertRaisesRegex(ValueError,'编号'):
                audit_timing(d)

    def test_portable_batch_and_tamper_detection(self):
        from sim6.drive import controller
        import gzip
        spec=series71.spec(71310,1,variants=('rival',),drive='python')
        with tempfile.TemporaryDirectory() as work,controller('python') as dll:
            dest=Path(work)
            rows=[series71.game(k,'random',dll) for k in batch.keys(spec)]
            (dest/'manifest.json').write_bytes(batch.encode(spec))
            with gzip.open(dest/'games.jsonl.gz','wb') as f:
                for r in rows:
                    f.write(batch.encode(r)+b'\n')
            item=results71.publish(dest,{})
            self.assertEqual(len(item['rows']),2)
            self.assertEqual(project(dest)[0],item)
            page=(dest/results71.HOME).read_text('utf8')
            self.assertIn('V7.1',page)
            self.assertNotIn('__PAYLOAD71__',page)
            self.assertNotIn('src="https://',page)
            file=dest/results71.GAMES
            lines=list(csv.reader(io.StringIO(file.read_text('utf-8-sig'))))
            self.assertEqual(len(lines),3)
            self.assertEqual(len(lines[0]),len(lines[-1]))
            file.write_bytes(b'changed')
            with self.assertRaises(ValueError):
                project(dest)

    def test_bad_measured_conditions_rejected(self):
        key=(0,123,440,'rival',0)
        row={'config':{'seed':1},'drive':'motion.c'}
        with patch.object(series71,'validate'):
            with self.assertRaises(ValueError):
                series71.check_record(row,key,dict(drive='c',profile='random'))


if __name__=='__main__':
    unittest.main()
