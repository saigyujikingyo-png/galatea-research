import unittest,tempfile,json
from pathlib import Path
from unittest.mock import patch,MagicMock
import run_batch

class Admission(unittest.TestCase):
    def info(self):return {'at':123.0,'host':'synthetic-edge','uid':1000,'gpu':'NVIDIA RTX PRO 4000, synthetic-uuid, 24576, 20000, 0','computeProcesses':'','memAvailableKiB':22*1024*1024}
    def test_exact_gate(self):run_batch.check_admission(self.info())
    def test_rejected_reading_persisted(self):
        for field,value in (('memAvailableKiB',22*1024*1024-1),('computeProcesses','synthetic-existing-pid')):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as d:
                r=Path(d);(r/'INDEX.md').write_text('Synthetic runner test');(r/'tmp').mkdir();info=self.info();info[field]=value
                with patch.object(run_batch,'admission',return_value=info),patch.object(run_batch,'birth',return_value='synthetic-birth'),patch.object(run_batch.subprocess,'Popen') as launch:
                    with self.assertRaises(RuntimeError):run_batch.main(r)
                    launch.assert_not_called()
                self.assertEqual(json.loads((r/'logs/admission-batch.json').read_text()),info)
                self.assertEqual(json.loads((r/'batch-result.json').read_text())['status'],'FAILED_OR_BLOCKED')
    def test_low_gpu_rejected(self):
        info=self.info();info['gpu']=info['gpu'].replace('20000','19999')
        with self.assertRaises(RuntimeError):run_batch.check_admission(info)

def row(pid=100,birth='1000',rss=100,*,sid=100,pgid=100,state='S'):
    return {'pid':pid,'birth':birth,'ppid':run_batch.os.getpid(),'pgid':pgid,'sid':sid,'state':state,'rssBytes':rss}

class SessionIdentity(unittest.TestCase):
    def test_stat_parser_handles_comm_parentheses(self):
        fields=['S','12','100','100']+['0']*15+['123456','0','7']
        with patch.object(run_batch.Path,'read_text',return_value='100 (worker (1)) '+' '.join(fields)),patch.object(run_batch.os,'sysconf',return_value=4096,create=True):
            r=run_batch.process_record(100)
        self.assertEqual((r['birth'],r['pgid'],r['sid'],r['rssBytes']),('123456',100,100,7*4096))
    def test_only_bound_session_members(self):
        paths=[MagicMock(),MagicMock()]
        for i,p in enumerate(paths):p.name=str(100+i);p.stat.return_value.st_uid=7
        with patch.object(run_batch.Path,'iterdir',return_value=paths),patch.object(run_batch.os,'getuid',return_value=7,create=True),patch.object(run_batch,'process_record',side_effect=[row(),row(101,sid=999,pgid=999)]):
            self.assertEqual([r['pid'] for r in run_batch.session_records(100)],[100])
    def test_session_can_follow_previously_seen_child(self):
        s=run_batch.OwnedSession(row());desc=row(101,'2000',sid=100,pgid=101)
        with patch.object(run_batch,'session_records',side_effect=[[row(),desc],[desc]]):
            s.members();self.assertEqual(s.members(),[desc])
    def test_reused_sid_without_original_anchor_refused(self):
        s=run_batch.OwnedSession(row())
        with patch.object(run_batch,'session_records',return_value=[row(birth='new')]),patch.object(run_batch.os,'pidfd_open',create=True) as opened:
            with self.assertRaisesRegex(RuntimeError,'SESSION_IDENTITY_UNKNOWN'):s.signal(15)
            opened.assert_not_called()
    def test_pidfd_rechecks_birth_and_pgid(self):
        for changed in (row(birth='new'),row(pgid=999)):
            with self.subTest(changed=changed):
                s=run_batch.OwnedSession(row())
                with patch.object(run_batch,'session_records',return_value=[row()]),patch.object(run_batch,'process_record',return_value=changed),patch.object(run_batch.os,'pidfd_open',return_value=8,create=True),patch.object(run_batch.signal,'pidfd_send_signal',create=True) as send,patch.object(run_batch.os,'close') as close:
                    with self.assertRaisesRegex(RuntimeError,'SIGNAL_IDENTITY_CHANGED'):s.signal(15)
                    send.assert_not_called();close.assert_called_once_with(8)
    def test_signal_exact_identity_and_close_fd(self):
        s=run_batch.OwnedSession(row())
        with patch.object(run_batch,'session_records',return_value=[row()]),patch.object(run_batch,'process_record',return_value=row()),patch.object(run_batch.os,'pidfd_open',return_value=8,create=True),patch.object(run_batch.signal,'pidfd_send_signal',create=True) as send,patch.object(run_batch.os,'close') as close:
            sent=s.signal(15);send.assert_called_once_with(8,15);close.assert_called_once_with(8);self.assertEqual(sent,[{'pid':100,'birth':'1000','pgid':100,'sid':100}])

class ResourceSampling(unittest.TestCase):
    def test_rss_sum_and_exact_boundaries(self):
        for excess,free,trip in ((0,run_batch.SYSTEM_RESERVE_KIB,None),(1,run_batch.SYSTEM_RESERVE_KIB,'OWNED_RSS_LIMIT'),(0,run_batch.SYSTEM_RESERVE_KIB-1,'SYSTEM_MEMORY_RESERVE')):
            with self.subTest(excess=excess,free=free),tempfile.TemporaryDirectory() as d:
                runner=row(1,'runner',100,sid=1,pgid=1);s=run_batch.OwnedSession(row(rss=run_batch.OWN_RSS_LIMIT-100+excess));entry={}
                watch=run_batch.ResourceWatch(Path(d)/'samples.jsonl',runner)
                try:
                    with patch.object(run_batch,'process_record',return_value=runner),patch.object(run_batch,'session_records',return_value=[s.original]),patch.object(run_batch,'available_kib',return_value=free):
                        if trip:
                            with self.assertRaisesRegex(RuntimeError,trip):watch.attach(s,entry)
                        else:watch.attach(s,entry)
                    self.assertEqual(watch.summary['maxOwnedRssBytes'],run_batch.OWN_RSS_LIMIT+excess)
                    self.assertEqual(watch.summary['minMemAvailableKiB'],free);self.assertEqual(watch.trip,trip)
                    self.assertEqual(entry['resourceWatch']['samples'],1)
                finally:watch.stop()
    def test_runner_alone_is_counted(self):
        with tempfile.TemporaryDirectory() as d:
            runner=row(1,'runner',run_batch.OWN_RSS_LIMIT+1,sid=1,pgid=1);w=run_batch.ResourceWatch(Path(d)/'s.jsonl',runner)
            try:
                with patch.object(run_batch,'process_record',return_value=runner),patch.object(run_batch,'available_kib',return_value=22*1024**2):w.sample()
                self.assertEqual(w.trip,'OWNED_RSS_LIMIT')
            finally:w.stop()
    def test_nominal_half_second_schedule(self):
        with tempfile.TemporaryDirectory() as d:
            w=run_batch.ResourceWatch(Path(d)/'s.jsonl',row(1,sid=1,pgid=1));stop=MagicMock();stop.wait.side_effect=[False,False,True];w.stop_event=stop
            try:
                with patch.object(run_batch.time,'monotonic',side_effect=[0,0,.5,.5,1,1]),patch.object(w,'sample') as take:w._loop()
                self.assertEqual(take.call_count,2);self.assertEqual([x.args[0] for x in stop.wait.call_args_list],[.5,.5,.5])
            finally:w.stream.close()
    def test_observer_failure_is_not_healthy_zero(self):
        with tempfile.TemporaryDirectory() as d:
            w=run_batch.ResourceWatch(Path(d)/'s.jsonl',row(1,sid=1,pgid=1));w.stop_event=MagicMock();w.stop_event.wait.return_value=False
            try:
                with patch.object(w,'sample',side_effect=OSError('synthetic proc failure')):w._loop()
                with self.assertRaisesRegex(RuntimeError,'RESOURCE_OBSERVATION_UNKNOWN'):w.check()
                self.assertIn('synthetic proc failure',w.summary['observationError'])
            finally:w.stream.close()

class Settlement(unittest.TestCase):
    def test_term_then_kill_only_original_session(self):
        now=[0.];dead=[False];s=MagicMock();child=MagicMock();child.returncode=None
        def send(sig):
            if sig==9:dead[0]=True
            return [{'pid':100,'birth':'original','pgid':100,'sid':100}]
        def poll():
            if dead[0]:child.returncode=-9
            return child.returncode
        s.signal.side_effect=send;s.members.side_effect=lambda:[] if dead[0] else [row()];child.poll.side_effect=poll
        with patch.object(run_batch.signal,'SIGKILL',9,create=True),patch.object(run_batch.time,'monotonic',side_effect=lambda:now[0]),patch.object(run_batch.time,'sleep',side_effect=lambda dt:now.__setitem__(0,now[0]+dt)):
            r=run_batch.settle(child,s,100)
        self.assertEqual([x.args[0] for x in s.signal.call_args_list],[15,9]);self.assertEqual(r['status'],'SETTLED_NO_LIVE_OWNED_PROCESSES');self.assertEqual(r['exit'],-9)
    def test_identity_observation_failure_retains_unknown(self):
        s=MagicMock();s.signal.side_effect=RuntimeError('SESSION_IDENTITY_UNKNOWN');child=MagicMock()
        with patch.object(run_batch.signal,'SIGKILL',9,create=True):r=run_batch.settle(child,s,100)
        self.assertEqual(r['status'],'UNKNOWN');self.assertIn('SESSION_IDENTITY_UNKNOWN',r['error'])
    def test_identity_capture_failure_still_consumes_child(self):
        for missing in (None,OSError('synthetic stat failure')):
            with self.subTest(missing=missing),tempfile.TemporaryDirectory() as d:
                root=Path(d);(root/'INDEX.md').write_text('synthetic');(root/'tmp').mkdir()
                child=MagicMock();child.pid=100;child.returncode=None;child.poll.return_value=None
                watch=MagicMock();watch.summary={'samples':1};watch.trip=None
                runner=row(run_batch.os.getpid(),'runner',100,sid=1,pgid=1)
                def observe(pid):
                    if pid!=100:return runner
                    if isinstance(missing,Exception):raise missing
                    return missing
                with patch.object(run_batch,'admission',return_value=Admission().info()),patch.object(run_batch,'birth',return_value='runner'),patch.object(run_batch,'process_record',side_effect=observe),patch.object(run_batch,'ResourceWatch',return_value=watch),patch.object(run_batch.subprocess,'Popen',return_value=child) as launch,patch.object(run_batch,'settle') as settle,patch.object(run_batch.os,'pidfd_open',create=True),patch.object(run_batch.signal,'pidfd_send_signal',create=True):
                    with self.assertRaises((RuntimeError,OSError)):run_batch.main(root)
                report=json.loads((root/'batch-result.json').read_text());self.assertEqual(launch.call_count,1);self.assertEqual(len(report['runs']),1)
                self.assertTrue(report['runs'][0]['consumed']);self.assertEqual(report['runs'][0]['settlement']['status'],'UNKNOWN');settle.assert_not_called()
                self.assertEqual(report['status'],'FAILED_OR_BLOCKED')
    def test_started_child_consumed_and_no_retry(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'INDEX.md').write_text('synthetic');(root/'tmp').mkdir()
            child=MagicMock();child.pid=100;child.returncode=-15
            watch=MagicMock();watch.summary={'samples':1};watch.trip='OWNED_RSS_LIMIT';watch.attach.side_effect=RuntimeError('OWNED_RSS_LIMIT')
            runner=row(run_batch.os.getpid(),'runner',100,sid=1,pgid=1)
            with patch.object(run_batch,'admission',return_value=Admission().info()),patch.object(run_batch,'birth',return_value='runner'),patch.object(run_batch,'process_record',side_effect=lambda pid:row() if pid==100 else runner),patch.object(run_batch,'ResourceWatch',return_value=watch),patch.object(run_batch.subprocess,'Popen',return_value=child) as launch,patch.object(run_batch,'settle',return_value={'status':'SETTLED_NO_LIVE_OWNED_PROCESSES','exit':-15}),patch.object(run_batch.os,'pidfd_open',create=True),patch.object(run_batch.signal,'pidfd_send_signal',create=True):
                with self.assertRaisesRegex(RuntimeError,'OWNED_RSS_LIMIT'):run_batch.main(root)
            report=json.loads((root/'batch-result.json').read_text());self.assertEqual(launch.call_count,1);self.assertEqual(len(report['runs']),1);self.assertTrue(report['runs'][0]['consumed']);self.assertEqual(report['status'],'FAILED_OR_BLOCKED');self.assertEqual(report['runs'][0]['settlement']['exit'],-15)

if __name__=='__main__':unittest.main(verbosity=2)
