"""Synthetic CPU artifact semantics; Root schedules Torch checks, no optimizer/data."""
from pathlib import Path
import copy,hashlib,importlib.util,json,os,shutil,subprocess,sys,tempfile,unittest
import torch
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_fatigue_value_model',HERE/'model.py')
V=importlib.util.module_from_spec(spec);sys.modules[spec.name]=V;spec.loader.exec_module(V)

def config():
    return {'hidden':16,'projection':64,'layers':1,'gainMode':'learned','e64Binding':None,
      'measurementProfile':'source-sample-v1','taskFeedbackProfile':'observed-task-v1',
      'physiologyProfile':'P16-v1','physiologyMaxAgeMs':30000,'inputUnits':'physical-units-v1',
      'transitionProfile':'rms-bounded-v1','sourceVersions':{'native19':'core-native19/1',
      'B12':'synthetic-disabled-B12/1','D6':'synthetic-disabled-D6/1','E64':'synthetic-disabled-E64/1',
      'T15':'core-task-feedback/1','P16':'core-physiology/1'}}

BACKBONE={'format':'affect-live-n2','physiologyProfile':'P16-v1','manifestSha256':'a'*64,'weightsSha256':'b'*64}
OPTIONS=['SPEAK','ACT','REST','SILENT']
CONTEXT={'goal':None,'candidates':[{'option':'SPEAK','act':None},{'option':'ACT','act':'ENTER_SLEEP'},{'option':'REST','act':None}]}
HIDDEN={'atMs':1000,'weightsSha256':'b'*64,'topHidden':[.25,-.5]}

def head(kind=V.PHYSIOLOGY_TARGET['kind']):
    torch.manual_seed(417)
    return V.DualValueHead(2,2,V.AVAILABLE_ACT_PROFILE,V.CONTINUATION_PROFILE,physiology_target_kind=kind)

class FatigueArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def test_default_export_bytes_and_parameter_layout_are_unchanged(self):
        torch.manual_seed(419);old=V.PhysiologyActionValueNetwork(config(),continuation_profile=V.CONTINUATION_PROFILE)
        torch.manual_seed(419);fresh=V.PhysiologyActionValueNetwork(config(),continuation_profile=V.CONTINUATION_PROFILE,physiology_target_kind=V.FATIGUE_TARGET['kind'])
        self.assertEqual(sum(p.numel() for p in old.parameters()),23692)
        self.assertEqual(sum(p.numel() for p in fresh.parameters()),23692)
        self.assertEqual(V.native_bytes(old.value),V.native_bytes(fresh.value))
        self.assertEqual(list(old.state_dict()),list(fresh.state_dict()))
        for name,value in old.state_dict().items():self.assertTrue(torch.equal(value,fresh.state_dict()[name]))
        directory=Path(tempfile.mkdtemp(prefix='fatigue-legacy-export-'));h=head()
        exported=V.export_value(directory/'legacy',h,BACKBONE,OPTIONS,OPTIONS,OPTIONS)
        data=V.native_bytes(h)
        expected={'format':V.FORMAT,'hidden':2,'bottleneck':2,'goalSchema':V.A.GOAL_SCHEMA,
          'candidateProfile':V.AVAILABLE_ACT_PROFILE,'taskTarget':dict(V.TASK_TARGET),
          'physiologyTarget':dict(V.PHYSIOLOGY_TARGET),'supportedTaskOptions':OPTIONS,
          'supportedPhysiologyOptions':OPTIONS,'backbone':BACKBONE,'weightsSha256':hashlib.sha256(data).hexdigest(),
          'continuationTaskProfile':V.CONTINUATION_PROFILE,'supportedContinuationOptions':OPTIONS}
        self.assertEqual((directory/'legacy/manifest.json').read_bytes(),(json.dumps(expected,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode())
        self.assertEqual((directory/'legacy/weights.f32').read_bytes(),data)
        self.assertEqual(exported['weightsSha256'],expected['weightsSha256'])
        print('RETAINED_FATIGUE_LEGACY_EXPORT',directory)

    def test_new_head_export_and_reload_keep_target_semantics_not_a_new_tensor(self):
        old=head();new=head(V.FATIGUE_TARGET['kind']);self.assertEqual(V.native_bytes(old),V.native_bytes(new))
        directory=Path(tempfile.mkdtemp(prefix='fatigue-target-export-'))
        exported=V.export_value(directory/'value',new,BACKBONE,OPTIONS,OPTIONS,OPTIONS)
        manifest=json.loads((directory/'value/manifest.json').read_text());data=(directory/'value/weights.f32').read_bytes()
        self.assertEqual(manifest['physiologyTarget'],V.FATIGUE_TARGET)
        loaded=V.load_value(manifest,data,exported['weightsSha256']);self.assertEqual(V.native_bytes(loaded),data)
        self.assertEqual(loaded.physiology_target_kind,V.FATIGUE_TARGET['kind'])
        read=V.read_values(loaded,manifest,HIDDEN,CONTEXT);self.assertIsNone(read['task']);self.assertIn('continuation',read)
        disguised=copy.deepcopy(manifest);disguised['physiologyTarget']=dict(V.PHYSIOLOGY_TARGET)
        with self.assertRaisesRegex(ValueError,'VALUE_MODEL'):V.read_values(loaded,disguised,HIDDEN,CONTEXT)
        for change in ({'kind':'unknown'},{'targetScale':3},{'fatigueWeight':1}):
            bad=copy.deepcopy(manifest);bad['physiologyTarget'].update(change)
            with self.assertRaisesRegex(ValueError,'VALUE_TARGET'):V.validate_manifest(bad)
        with self.assertRaisesRegex(ValueError,'PHYSIOLOGY_TARGET_KIND'):head('unknown')
        print('RETAINED_FATIGUE_TARGET_EXPORT',directory)

    def test_new_python_artifact_uses_actual_typescript_loader_and_identical_read(self):
        node=os.environ.get('NODE_EXECUTABLE') or shutil.which('node')
        if node is None:self.skipTest('Node24.16 required for original TS loader')
        directory=Path(tempfile.mkdtemp(prefix='fatigue-native-artifact-'));h=head(V.FATIGUE_TARGET['kind'])
        e=V.export_value(directory/'value',h,BACKBONE,OPTIONS,OPTIONS,OPTIONS)
        manifest=json.loads((directory/'value/manifest.json').read_text());data=(directory/'value/weights.f32').read_bytes()
        loaded=V.load_value(manifest,data,e['weightsSha256']);expected=V.read_values(loaded,manifest,HIDDEN,CONTEXT)
        request={'manifest':manifest,'bytes':list(data),'sha':e['weightsSha256'],'hidden':HIDDEN,'context':CONTEXT}
        (directory/'request.json').write_text(json.dumps(request))
        script="""
import {readFileSync} from 'node:fs';
import {loadActionValueV2,readActionValuesV2} from MODULE;
const r=JSON.parse(readFileSync(process.argv[1],'utf8'));const w=loadActionValueV2(r.manifest,Uint8Array.from(r.bytes),r.sha);
process.stdout.write(JSON.stringify({manifest:w.manifest,result:readActionValuesV2(w,r.hidden,r.context)}));
""".replace('MODULE',json.dumps((HERE.parent.parent/'src/cognitive-action-value-v2.ts').as_uri()))
        with (directory/'node.stdout.json').open('x') as stdout,(directory/'node.stderr.log').open('x') as stderr:
            child=subprocess.run([node,'--max-old-space-size=128','--input-type=module','-e',script,str(directory/'request.json')],stdout=stdout,stderr=stderr,text=True,timeout=30)
        self.assertEqual(child.returncode,0,(directory/'node.stderr.log').read_text());actual=json.loads((directory/'node.stdout.json').read_text())
        self.assertEqual(actual['manifest'],manifest);self.assertEqual(actual['result']['task'],None)
        for component in ('physiology','continuation','combined'):
            for option in V.A.OPTIONS:self.assertAlmostEqual(actual['result'][component][option],expected[component][option],places=12)
        print('RETAINED_FATIGUE_NATIVE_ARTIFACT',directory)

if __name__=='__main__':unittest.main()
