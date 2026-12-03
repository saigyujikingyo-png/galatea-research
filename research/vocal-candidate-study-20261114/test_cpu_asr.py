import unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from evaluate_audio import cpu_asr_file

class CpuAsrTests(unittest.TestCase):
    def test_complete_files_use_cpu_and_independent_streaming_cache(self):
        calls=[]
        class Model:
            def inference(self,**kwargs):
                self_assert=not torch.is_grad_enabled()
                if not self_assert:raise AssertionError('gradients enabled')
                if kwargs['cache']:raise AssertionError('cross-file streaming state')
                calls.append(kwargs)
                kwargs['cache']['previous']='consumed'
                return [{'text':kwargs['key'][0]}],{}
        old_cache={'previous':'unrelated'}
        asr=SimpleNamespace(model=Model(),kwargs={'device':'cuda','cache':old_cache,'frontend':'unchanged'})
        self.assertEqual(cpu_asr_file(asr,Path('first.wav')),[{'text':'first'}])
        self.assertEqual(cpu_asr_file(asr,Path('second.wav')),[{'text':'second'}])
        self.assertTrue(all(c['device']=='cpu' and c['is_final'] and c['frontend']=='unchanged' for c in calls))
        self.assertEqual(calls[0]['data_in'],['first.wav'])
        self.assertIsNot(calls[0]['cache'],calls[1]['cache'])
        self.assertEqual(old_cache,{'previous':'unrelated'})
        self.assertEqual(asr.kwargs['device'],'cuda')

if __name__=='__main__':unittest.main()
