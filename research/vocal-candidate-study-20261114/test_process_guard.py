import os,sys,subprocess,unittest,json
from process_guard import run_finite_child,birth
@unittest.skipUnless(sys.platform.startswith('linux'),'Linux PID-birth guard')
class GuardTests(unittest.TestCase):
    def run_case(self,observe,record,seconds=2):
        result=run_finite_child([sys.executable,'-c','import time;time.sleep(60)'],cwd=None,env=os.environ,stdout=subprocess.DEVNULL,seconds=seconds,observe=observe,record=record,interval=.02,cleanup_seconds=1)
        self.assertEqual(result['settlement'],'EXITED_AND_REAPED');self.assertIsNotNone(result['exit_code']);self.assertIsNone(birth(result['pid']));print(json.dumps(result),flush=True);return result
    def test_observer_failure_still_settles_child(self):
        def bad():raise RuntimeError('synthetic observer fault')
        self.assertIn('observer fault',self.run_case(bad,lambda x:None)['observer_or_record_failure'])
    def test_record_write_failure_still_settles_child(self):
        def bad(x):raise OSError('synthetic evidence write fault')
        self.assertIn('write fault',self.run_case(lambda:{},bad)['observer_or_record_failure'])
    def test_deadline_includes_loading_child(self):
        r=self.run_case(lambda:{},lambda x:None,.15);self.assertTrue(r['timed_out']);self.assertLess(r['ended']-r['started'],3)
if __name__=='__main__':unittest.main()
