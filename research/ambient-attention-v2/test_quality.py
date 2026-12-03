import unittest,tempfile,json,hashlib
from pathlib import Path
from quality import aggregate,ARMS,SEEDS

def save(p,v):p.write_text(json.dumps(v),encoding='utf8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Quality(unittest.TestCase):
    def fixture(self,root):
        (root/'data').mkdir();(root/'runs').mkdir();p=root/'data/test.npz';p.write_bytes(b'fake synthetic binding fixture')
        manifest={'split':'test','count':1024,'groupCount':256,'completeSplit':True,'sha256':sha(p)};save(root/'data/test.json',manifest)
        frozen={'models':{f'{a}-{s}':f'{a}-{s}' for a in ARMS for s in SEEDS}};save(root/'frozen-models-before-test.json',frozen)
        for seed in SEEDS:
            for arm in ARMS:
                key=f'{arm}-{seed}';run=root/'runs'/('score-'+key);run.mkdir();(run/'traces.npz').write_bytes(key.encode())
                save(run/'result.json',{'status':'COMPLETE','arm':arm,'seed':seed,'modelSha256':key,'dataSha256':manifest['sha256'],'manifestSha256':sha(root/'data/test.json'),
                    'traceSha256':sha(run/'traces.npz'),'classwise':{'quality':'FAIL' if arm=='D' and seed==101 else 'PASS','groups':256,'scenes':1024,'classes':{}}})
    def mutate(self,path,**kwargs):
        d=json.loads(path.read_text());d.update(kwargs);save(path,d)
    def test_negative_preserved(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);self.fixture(r);self.assertEqual(aggregate(r)['quality'],'FAIL')
    def test_dev_not_test(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);self.fixture(r);self.mutate(r/'data/test.json',split='dev')
            with self.assertRaises(ValueError):aggregate(r)
    def test_partial_not_complete(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);self.fixture(r);self.mutate(r/'runs/score-A-73/result.json',status='STARTED')
            with self.assertRaises(ValueError):aggregate(r)
    def test_source_data_and_trace_binding(self):
        for field in ('dataSha256','manifestSha256','modelSha256','traceSha256'):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as d:
                r=Path(d);self.fixture(r);self.mutate(r/'runs/score-A-73/result.json',**{field:'changed'})
                with self.assertRaises(ValueError):aggregate(r)
    def test_original_test_bytes_bound(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d);self.fixture(r);(r/'data/test.npz').write_bytes(b'changed')
            with self.assertRaises(ValueError):aggregate(r)
if __name__=='__main__':unittest.main(verbosity=2)
