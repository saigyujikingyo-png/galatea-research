import unittest,json
from pathlib import Path
from protocol import validate_evaluation_binding,trim_terminal,character_error,unique_jobs,timing_summary,render_text
class ProtocolTests(unittest.TestCase):
    def test_cap_does_not_drop_last_audio_token(self):
        self.assertEqual(trim_terminal([65536,65537],3),([65536,65537],'cap_or_non_eos'))
        self.assertEqual(trim_terminal([65536,3],[3,4]),([65536],'eos'))
    def test_identical_unsupported_control_reuses_exact_call(self):
        p=json.loads(Path(__file__).with_name('plan.json').read_text(encoding='utf8'))
        jobs=unique_jobs(p,'qwen');self.assertEqual(len(jobs),12)
        self.assertEqual(sum('alias_of' not in j for j in jobs),9)
        self.assertTrue(all(j['seed']==next(x['seed'] for x in jobs if x['id']==j['alias_of']) for j in jobs if 'alias_of' in j))
        self.assertEqual(sum('alias_of' not in j for j in unique_jobs(p,'step')),12)
    def test_controls_do_not_enter_spoken_baseline(self):
        c={'mode':'sing','text':'星光'}
        self.assertEqual(render_text('qwen',c),'星光')
        self.assertEqual(render_text('step',c),'(哼唱)星光')
    def test_punctuation_and_missing_syllable(self):
        self.assertEqual(character_error('星光，慢慢。','星光慢慢')['cer'],0)
        self.assertEqual(character_error('星光慢慢','星光慢')['cer'],0.25)
    def test_latency_never_claims_streaming(self):
        r=timing_summary(4,48000,24000);self.assertEqual(r['rtf'],2);self.assertIsNone(r['streaming_first_pcm_seconds'])
        with self.assertRaises(ValueError):timing_summary(1,0,24000)
class EvaluationBindingTests(unittest.TestCase):
    def test_other_valid_reference_and_changed_plan_fail_before_scoring(self):
        import hashlib,tempfile,wave,struct
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);ref=p/'ref.wav'
            def write_ref(sample):
                with wave.open(str(ref),'wb') as w:
                    w.setnchannels(1);w.setsampwidth(2);w.setframerate(24000);w.writeframes(struct.pack('<h',sample)*240)
            write_ref(1);h=hashlib.sha256(ref.read_bytes()).hexdigest()
            plan=p/'plan.json';plan.write_text(json.dumps({'reference_sha256':h,'models':{'test':{}}}))
            receipt={'model':'test','reference_sha256':h,'plan_sha256':hashlib.sha256(plan.read_bytes()).hexdigest()}
            self.assertEqual(validate_evaluation_binding(plan,ref,receipt)['reference_sha256'],h)
            write_ref(2)
            with self.assertRaisesRegex(ValueError,'reference'):validate_evaluation_binding(plan,ref,receipt)
            write_ref(1);plan.write_text(plan.read_text()+' ')
            with self.assertRaisesRegex(ValueError,'plan'):validate_evaluation_binding(plan,ref,receipt)
if __name__=='__main__':unittest.main()
