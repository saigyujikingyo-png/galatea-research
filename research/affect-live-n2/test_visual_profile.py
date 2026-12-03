"""Untrained synthetic V12 mechanics; no optimizer, camera, corpus or learned-quality assertion.

Run with the original CPU Torch and NODE_EXECUTABLE. The cross-runtime case uses the
canonical parity runner and fresh temporary files, not a substitute GRU implementation.
"""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module; spec.loader.exec_module(module)
    return module

M = load('_v12_test_model', HERE/'model.py')
T = load('_v12_test_train', HERE/'train.py')
P = load('_v12_test_parity', HERE/'parity.py')
Q = load('_v12_original_value', HERE.parent/'physiology-action-value-v2/model.py')

def config(visual=True, split=False):
    c = {'hidden':4,'projection':3,'layers':1,'gainMode':'learned',
         'sourceVersions':{'native19':'synthetic-native','B12':'synthetic-b','D6':'synthetic-d','E64':'disabled'},'e64Binding':None}
    if visual:
        c.update(visualProfile=M.VISUAL_PROFILE,measurementProfile=M.MEASUREMENT_PROFILE)
        c['sourceVersions']['V12'] = M.VISUAL_SOURCE
    if split:
        c.update(taskFeedbackProfile=M.TASK_FEEDBACK_PROFILE,physiologyProfile=M.PHYSIOLOGY_PROFILE,
                 physiologyMaxAgeMs=30000,writeProfile=M.WRITE_PROFILE)
        c['sourceVersions'].update(T15=M.TASK_SOURCE_VERSION,P16=M.PHYSIOLOGY_SOURCE)
    return c

def event(at, seq, value=.8, age=0):
    return {'recordRef':'frame-'+str(at)+'-'+str(seq),'arrivalMs':at,'externalStimulus':False,'groups':{'V12':{
        'sourceVersion':M.VISUAL_SOURCE,'values':[value,0.,.2,0.,.5,.3,.1,-.5,.5,-.25,.25,.125],
        'mask':[True,False,True,False,True,True,True,True,True,True,True,True], 'ageMs':age,
        'measurement':{'sourceEpoch':'synthetic-capture','sampleSeq':seq}}}}

def raw(e):
    return {k:v for k,v in e.items() if k != 'recordRef'}

def scene(sid='train-scene', fid='train-family'):
    events=[event(1000,1,.2),event(2000,1,.2,1000),event(3000,2,.8,None)]
    labels={h:{'y':None,'status':'unknown','targetRef':None} for h in M.HEADS}
    return {'sceneId':sid,'familyId':fid,'startMs':0,'endMs':4000,'events':events,
            'points':[{'asOfMs':at,'phase':'original','labels':copy.deepcopy(labels)} for at in (1000,2000,3000,4000)]}

class VisualProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_profile_validation_and_legacy_export_shape(self):
        c=config(); M.validate_config(c)
        self.assertEqual(M.group_dimensions(visual_profile=M.VISUAL_PROFILE)['V12'],12)
        for key,value in [('visualProfile',None),('measurementProfile',None)]:
            bad=copy.deepcopy(c);bad[key]=value
            with self.assertRaises(ValueError):M.validate_config(bad)
        bad=copy.deepcopy(c);bad['sourceVersions']['V12']='wrong'
        with self.assertRaisesRegex(ValueError,'VISUAL_SOURCE'):M.validate_config(bad)
        legacy=config(False);legacy.update(hidden=2,projection=3)
        model=M.LiveN2(legacy);model._native_tau=True
        with torch.no_grad():
            tensors=model.native_tensors()
            for row in M.tensor_layout(legacy):
                values=[60000. if row['name'].endswith('.tauMs') else math.sin(row['offset']+i+1)*.1 for i in range(row['length'])]
                tensors[row['name']].copy_(torch.tensor(values).reshape(row['shape']))
        # Frozen before V12 on the original TS layout/serializer; no model training.
        data=M.native_bytes(model)
        self.assertEqual(len(data),3028)
        self.assertEqual(hashlib.sha256(data).hexdigest(),'77b9646914e811fffe743e25b3318bb5ae9a32ddba09ab3f685a16a2c1a959fe')
        with tempfile.TemporaryDirectory() as d:
            M.export_native(Path(d)/'legacy',model)
            manifest=json.loads((Path(d)/'legacy/manifest.json').read_text())
            self.assertNotIn('visualProfile',manifest);self.assertNotIn('V12',manifest['sourceVersions'])

    def test_compile_deduplicates_original_capture_and_retains_unknown_labels(self):
        c=config(split=True);sc=scene()
        compiled=T.compile_scene(sc,measurement_profile=M.MEASUREMENT_PROFILE,task_feedback_profile=M.TASK_FEEDBACK_PROFILE,
            physiology_profile=M.PHYSIOLOGY_PROFILE,visual_profile=M.VISUAL_PROFILE,write_profile=M.WRITE_PROFILE)
        self.assertEqual([r['status'] for r in compiled['measurementReports']],['new','duplicate','new'])
        self.assertEqual([len(p['events']) for p in compiled['steps']],[1,0,1,0])
        self.assertEqual(compiled['steps'][2]['events'][0]['sourceDt'],2000/6)
        self.assertEqual(compiled['counts'],[0]*7)
        batch=T.pack_batch([compiled],'cpu',torch.float64)
        self.assertEqual(tuple(batch['groups']['V12'].shape[-1:]),(26,))
        model=M.LiveN2(c).double();list(model.chunks(batch,256))
        broken=scene();broken['events'][1]['groups']['V12']['values'][9]=.75
        with self.assertRaisesRegex(ValueError,'MEASUREMENT_CONFLICT'):
            T.compile_scene(broken,measurement_profile=M.MEASUREMENT_PROFILE,visual_profile=M.VISUAL_PROFILE)

    def test_actual_value_gradient_reaches_visual_projection_and_slow_state(self):
        torch.manual_seed(27)
        with torch.enable_grad():
            network=Q.PhysiologyActionValueNetwork(config(split=True),bottleneck=3).double()
            before={name:value.detach().clone() for name,value in network.named_parameters()}
            state,_,_=network.backbone.read(network.backbone.start(0),4000,
                [raw(event(1000,1,.2)),raw(event(3000,2,.8,None))])
            context=torch.tensor([[1.,1.,0.,0.,1.,0.,0.,1.,0.,0.,0.,0.,0.,1.,0.]],dtype=torch.float64)
            values=network.value(state.hidden[-1],context)
            ((values[0,0]-.7)**2+(values[0,1]+.2)**2).backward()
            g=network.backbone.groups['V12']
            for gradient in (g.weight.grad,g.gainProjection.grad,network.backbone.taus[0].grad):
                self.assertIsNotNone(gradient);self.assertTrue(bool(torch.isfinite(gradient).all()))
                self.assertGreater(float(gradient.abs().sum()),0.)
            self.assertGreater(float(network.backbone.taus[0].grad[:2].abs().sum()),0.)
            self.assertTrue(all(torch.equal(before[name],value.detach()) for name,value in network.named_parameters()))
            # Backward only: no optimizer or parameter update is performed.

    def test_checkpoint_reopen_preserves_visual_profile_and_native_bytes(self):
        c=config();arm={'id':'untrained-v12','kind':'n2','tauInitMs':30000.,**{k:c[k] for k in
            ('hidden','projection','layers','gainMode','measurementProfile','visualProfile')}}
        manifest={k:c[k] for k in ('sourceVersions','e64Binding','measurementProfile','visualProfile')}
        torch.manual_seed(19);model=T.make_model(arm,manifest)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'state.pt';T.save_checkpoint(path,model,arm,manifest)
            reopened=T.load_checkpoint(path,T.sha256(path))
            self.assertEqual(T.parameter_pin(model),T.parameter_pin(reopened))
            self.assertEqual(reopened.config['visualProfile'],M.VISUAL_PROFILE)
            self.assertEqual(M.native_bytes(model),M.native_bytes(reopened))
            M.export_native(Path(d)/'native',reopened)
            native=json.loads((Path(d)/'native/manifest.json').read_text())
            self.assertEqual(native['visualProfile'],M.VISUAL_PROFILE)
            self.assertEqual(native['sourceVersions']['V12'],M.VISUAL_SOURCE)

    def test_numeric_loader_uses_new_source_binding_without_opening_test(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);entries=[]
            for split in ('train','dev'):
                sc=scene(split+'-scene',split+'-family');path=root/(split+'.json');T.write_json(path,sc)
                entries.append({'sceneId':sc['sceneId'],'familyId':sc['familyId'],'split':split,'path':path.name,'sha256':T.sha256(path)})
            entries.append({'sceneId':'not-opened','familyId':'not-opened','split':'test','path':'absent.json','sha256':'f'*64})
            c=config();manifest={'schemaVersion':T.SCHEMA,'purpose':'synthetic-closed-loop','clock':'core-monotonic-ms',
                'contractSha256':'a'*64,'labelRuleSha256':'b'*64,**{k:c[k] for k in
                ('sourceVersions','e64Binding','measurementProfile','visualProfile')},'scenes':entries}
            path=root/'manifest.json';T.write_json(path,manifest)
            _,splits,pins=T.load_numeric(path,T.sha256(path))
            self.assertEqual(set(splits),{'train','dev'});self.assertEqual(len(pins),2)
            broken=copy.deepcopy(manifest);broken.pop('visualProfile');T.write_json(root/'wrong.json',broken)
            with self.assertRaises(ValueError):T.load_numeric(root/'wrong.json',T.sha256(root/'wrong.json'))

    def test_canonical_ts_torch_parity_reads_actual_visual_exports(self):
        node=os.environ.get('NODE_EXECUTABLE') or shutil.which('node')
        self.assertIsNotNone(node,'actual Node is required, never skip this bridge')
        node=str(Path(node).resolve());node_version=subprocess.check_output([node,'--version'],text=True,timeout=10).strip()
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            root=Path(d);artifacts=[]
            for i,(name,c) in enumerate([('legacy',config(False)),('visual',config()),('visual-slow',config(split=True))]):
                torch.manual_seed(70+i);model=M.LiveN2(c);directory=root/name;info=M.export_native(directory,model)
                artifacts.append({'id':name,'manifestPath':str(directory/'manifest.json'),
                    'manifestSha256':info['manifestSha256'],'weightsPath':str(directory/'weights.f32'),'weightsSha256':info['weightsSha256']})
            inputs={'format':'affect-live-n2-parity-inputs-v1','sourceSha256':P.source_pins(ROOT),
                'runtime':{'python':platform.python_version(),'torch':torch.__version__,'node':node_version},'artifacts':artifacts}
            path=root/'inputs.json';T.write_json(path,inputs)
            with patch.dict(os.environ,{key:str(root) for key in ('TEMP','TMP','TMPDIR')}):
                result=P.run(SimpleNamespace(source_root=str(ROOT),output=str(root/'parity'),node=node,
                    self_test=False,inputs=str(path),inputs_sha256=T.sha256(path)))
            self.assertEqual(result['status'],'PASS',result['errors'])
            self.assertEqual(len(result['artifacts']),3);self.assertTrue(result['childReaped'])
            self.assertEqual(result['sourceBefore'],result['sourceAfter'])
            for name in ('visual','visual-slow'):
                self.assertTrue(any('V12' in call['events'][0]['groups'] for trace in P.traces_for(
                    json.loads((root/name/'manifest.json').read_text())) for call in trace['calls'] if call['events']))

if __name__ == '__main__':
    unittest.main(verbosity=2)
