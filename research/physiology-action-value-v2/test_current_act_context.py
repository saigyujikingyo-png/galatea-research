"""CPU-only current-candidate context checks; no optimizer or study data."""
from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock
import torch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('_current_act_value',HERE/'model.py')
V=importlib.util.module_from_spec(spec);sys.modules[spec.name]=V;spec.loader.exec_module(V)
M=V.M
PROFILE=V.AVAILABLE_ACT_PROFILE
GOAL={'id':'current-visible-goal','revision':1,'values':[1,.5,.4,.3]}
BASELINE_SHA='e7b2d3fcde389dc229e6d675d1beb9d6a3d709a733118430da4875a86841505d'

def context(kind='ENTER_SLEEP',goal=GOAL):
    return {'goal':goal,'candidates':[{'option':'SPEAK','act':None},
        *([] if kind is None else [{'option':'ACT','act':kind}]),{'option':'REST','act':None}]}

def config():
    return {'hidden':16,'projection':64,'layers':1,'gainMode':'learned','e64Binding':None,
        'measurementProfile':'source-sample-v1','taskFeedbackProfile':'observed-task-v1',
        'physiologyProfile':'P16-v1','physiologyMaxAgeMs':30000,'inputUnits':'physical-units-v1',
        'transitionProfile':'rms-bounded-v1',
        'sourceVersions':{'native19':'core-native19/1','B12':'synthetic-disabled-B12/1',
            'D6':'synthetic-disabled-D6/1','E64':'synthetic-disabled-E64/1',
            'T15':'core-task-feedback/1','P16':'core-physiology/1'}}

def event():
    return {'arrivalMs':1000,'externalStimulus':False,'groups':{'P16':{
        'sourceVersion':'core-physiology/1','values':[.6,.4,0,1,.2,.5,7200,0,0,0,100,3600,1,0,0,0],
        'mask':[True]*16,'ageMs':0,'measurement':{'sourceEpoch':'synthetic-context-owner','sampleSeq':1}}}}

def fixed_head(profile=PROFILE,continuation=True):
    head=V.DualValueHead(2,1,profile,V.CONTINUATION_PROFILE if continuation else None).double()
    with torch.no_grad():
        for parameter in head.parameters():parameter.zero_()
        head.hidden.weight[0,9]=.25
        head.hidden.weight[0,14]=-1;head.hidden.weight[0,15]=.5;head.hidden.weight[0,16]=1
        head.out.weight[0,0]=.5;head.out.weight[1,0]=-.25
        if continuation:head.out.weight[2,0]=.75
    return head

class CurrentActContextTests(unittest.TestCase):
    def test_current_act_is_shared_and_option_identity_is_retained(self):
        c=context();speak=c['candidates'][0]
        x=V.context_features(GOAL,speak,PROFILE,candidates=c['candidates'])
        self.assertEqual(x[-3:],[0,0,1]);self.assertEqual(x[5:12],[float(o=='SPEAK') for o in V.A.OPTIONS])
        mail=context('READ_MAIL');self.assertEqual(V.context_features(None,mail['candidates'][0],PROFILE,candidates=mail['candidates'])[-3:],[1,0,0])
        for old in ('act-kind-v1','act-kind-collapsed-v1'):
            self.assertEqual(V.context_features(GOAL,speak,old),GOAL['values']+[1]+[float(o=='SPEAK') for o in V.A.OPTIONS]+[0,0,0])
        with self.assertRaisesRegex(ValueError,'CANDIDATES'):V.context_features(GOAL,speak,PROFILE)

    def test_permutation_absence_empty_and_invalid_complete_sets(self):
        c=context('RETAIN_OTHER');before=copy.deepcopy(c);row=c['candidates'][0]
        a=V.context_features(GOAL,row,PROFILE,candidates=c['candidates'])
        self.assertEqual(a,V.context_features(GOAL,row,PROFILE,candidates=list(reversed(c['candidates']))));self.assertEqual(c,before)
        absent=context(None);self.assertEqual(V.context_features(GOAL,absent['candidates'][0],PROFILE,candidates=absent['candidates'])[-3:],[0,0,0])
        bad=[[row,row],[row,{'option':'ACT','act':None}],[row,{'option':'REST','act':'ENTER_SLEEP'}],
            [row,{'option':'ACT','act':'FUTURE_SLEEP'}],[row,{'option':'ACT','act':'READ_MAIL','future':1}],
            [row,{'option':'ACT','act':'READ_MAIL'},{'option':'ACT','act':'ENTER_SLEEP'}]]
        for candidates in bad:
            with self.subTest(candidates=candidates),self.assertRaises(ValueError):V.context_features(GOAL,row,PROFILE,candidates=candidates)
        with self.assertRaisesRegex(ValueError,'NOT_AVAILABLE'):V.context_features(GOAL,{'option':'ACT','act':'ENTER_SLEEP'},PROFILE,candidates=absent['candidates'])

    def test_invalid_final_row_never_reaches_backbone_or_value_forward(self):
        directory=Path(tempfile.mkdtemp(prefix='current-act-invalid-'))
        head=fixed_head();binding={'format':'affect-live-n2','physiologyProfile':'P16-v1','manifestSha256':'a'*64,'weightsSha256':'b'*64}
        V.export_value(directory/'value',head,binding,list(V.A.OPTIONS),list(V.A.OPTIONS),list(V.A.OPTIONS))
        manifest=json.loads((directory/'value/manifest.json').read_text())
        hidden={'atMs':1000,'weightsSha256':'b'*64,'topHidden':[0,0]}
        bad={'goal':None,'candidates':[{'option':'SPEAK','act':None},{'option':'ACT','act':None}]}
        with mock.patch.object(head,'forward',side_effect=AssertionError('value called')) as forward:
            with self.assertRaises(ValueError):V.read_values(head,manifest,hidden,bad)
            forward.assert_not_called()
            empty=V.read_values(head,manifest,hidden,{'goal':None,'candidates':[]})
            self.assertEqual(empty['combined'],{o:0.0 for o in V.A.OPTIONS});forward.assert_not_called()
        network=V.PhysiologyActionValueNetwork(config(),candidate_profile=PROFILE,continuation_profile=V.CONTINUATION_PROFILE)
        with mock.patch.object(network.backbone,'read',side_effect=AssertionError('backbone called')) as read:
            with self.assertRaises(ValueError):network.forward_records(0,[event()],[{'atMs':1000,'eventCut':1,'context':bad}])
            read.assert_not_called()

    def test_non_act_shared_feature_has_real_gradient_and_same_parameter_budget(self):
        head=fixed_head();c=context();features=V.context_features(None,c['candidates'][0],PROFILE,candidates=c['candidates'])
        x=torch.tensor([features],dtype=torch.float64);h=torch.zeros((1,2),dtype=torch.float64)
        value=head(h,x)[0,2];value.backward();weight=head.hidden.weight
        analytic=float(weight.grad[0,16]);self.assertNotEqual(analytic,0)
        original=float(weight[0,16].detach());epsilon=1e-5
        with torch.no_grad():
            weight[0,16]=original+epsilon;plus=float(head(h,x)[0,2])
            weight[0,16]=original-epsilon;minus=float(head(h,x)[0,2]);weight[0,16]=original
        self.assertAlmostEqual(analytic,(plus-minus)/(2*epsilon),places=9)
        pins=[]
        for profile in V.CANDIDATE_PROFILES:
            torch.manual_seed(74);model=V.PhysiologyActionValueNetwork(config(),candidate_profile=profile,continuation_profile=V.CONTINUATION_PROFILE)
            self.assertEqual(sum(p.numel() for p in model.parameters()),23692);pins.append(V.A.parameter_pin(model))
        self.assertEqual(len(set(pins)),1)

    def test_native_cold_profile_only_changes_manifest_and_rejects_unknown_profile(self):
        root=Path(tempfile.mkdtemp(prefix='current-act-cold-'));print('RETAINED_CURRENT_ACT_COLD',root)
        binding={'format':'affect-live-n2','physiologyProfile':'P16-v1','manifestSha256':'a'*64,'weightsSha256':'b'*64}
        rows=[]
        for profile in V.CANDIDATE_PROFILES:
            head=fixed_head(profile);directory=root/profile
            pin=V.export_value(directory,head,binding,list(V.A.OPTIONS),list(V.A.OPTIONS),list(V.A.OPTIONS))
            manifest=json.loads((directory/'manifest.json').read_text());data=(directory/'weights.f32').read_bytes()
            cold=V.load_value(manifest,data,pin['weightsSha256']);self.assertEqual(V.native_bytes(cold),data)
            rows.append((manifest,data))
        self.assertTrue(all(data==rows[0][1] for _,data in rows))
        for manifest,_ in rows:self.assertEqual({**manifest,'candidateProfile':rows[0][0]['candidateProfile']},rows[0][0])
        for profile in (None,'available-act-kind-v2'):
            with self.assertRaises(ValueError):V.validate_manifest({**rows[-1][0],'candidateProfile':profile})

    def test_both_old_profiles_are_byte_and_value_exact_against_frozen_base(self):
        baseline=os.environ.get('PHYSIOLOGY_VALUE_BASELINE_PATH')
        if baseline:raw=Path(baseline).read_bytes()
        else:
            git=shutil.which('git')
            if git is None:self.skipTest('frozen baseline requires git or PHYSIOLOGY_VALUE_BASELINE_PATH')
            child=subprocess.run([git,'-c','gc.auto=0','-c','maintenance.auto=false','-c','core.hooksPath=NUL',
                'show','448381b1dc71a4d01f1fdece786edc7f7160b0b3:research/physiology-action-value-v2/model.py'],
                cwd=HERE.parent.parent,capture_output=True,timeout=20)
            if child.returncode:self.skipTest('frozen base object unavailable; supply PHYSIOLOGY_VALUE_BASELINE_PATH')
            raw=child.stdout
        self.assertIn(BASELINE_SHA,{hashlib.sha256(raw).hexdigest(),hashlib.sha256(raw.replace(b'\r\n',b'\n')).hexdigest()})
        old=types.ModuleType('_available_act_frozen_base');old.__file__=str(HERE/'model.py');sys.modules[old.__name__]=old
        exec(compile(raw,old.__file__,'exec'),old.__dict__)
        directory=Path(tempfile.mkdtemp(prefix='current-act-legacy-'));print('RETAINED_CURRENT_ACT_LEGACY',directory)
        binding={'format':'affect-live-n2','physiologyProfile':'P16-v1','manifestSha256':'a'*64,'weightsSha256':'b'*64}
        for profile in ('act-kind-v1','act-kind-collapsed-v1'):
            for continuation in (None,V.CONTINUATION_PROFILE):
                torch.manual_seed(83);before=old.DualValueHead(2,3,profile,continuation)
                torch.manual_seed(83);after=V.DualValueHead(2,3,profile,continuation)
                label=profile+('-dual' if continuation is None else '-triple')
                support=() if continuation is None else (list(V.A.OPTIONS),)
                old.export_value(directory/(label+'-old'),before,binding,list(V.A.OPTIONS),list(V.A.OPTIONS),*support)
                V.export_value(directory/(label+'-new'),after,binding,list(V.A.OPTIONS),list(V.A.OPTIONS),*support)
                for name in ('manifest.json','weights.f32'):
                    self.assertEqual((directory/(label+'-old')/name).read_bytes(),(directory/(label+'-new')/name).read_bytes())
                manifest=json.loads((directory/(label+'-old')/'manifest.json').read_text())
                hidden={'atMs':1000,'weightsSha256':'b'*64,'topHidden':[.1,-.2]}
                for goal in (None,GOAL):
                    for kind in (None,'READ_MAIL','RETAIN_OTHER','ENTER_SLEEP'):
                        self.assertEqual(old.read_values(before,manifest,hidden,context(kind,goal)),V.read_values(after,manifest,hidden,context(kind,goal)))

    def test_public_native_cli_matches_torch_float64_and_float32_for_current_sets(self):
        node=os.environ.get('NODE_EXECUTABLE') or shutil.which('node')
        if node is None:self.skipTest('Node executable unavailable')
        directory=Path(tempfile.mkdtemp(prefix='current-act-parity-'));print('RETAINED_CURRENT_ACT_PARITY',directory)
        torch.manual_seed(89);model=V.PhysiologyActionValueNetwork(config(),candidate_profile=PROFILE,continuation_profile=V.CONTINUATION_PROFILE).eval()
        b=M.export_native(directory/'backbone',model.backbone)
        binding={'format':b['format'],'physiologyProfile':'P16-v1','manifestSha256':b['manifestSha256'],'weightsSha256':b['weightsSha256']}
        v=V.export_value(directory/'value',model.value,binding,list(V.A.OPTIONS),list(V.A.OPTIONS),list(V.A.OPTIONS))
        bm=json.loads((directory/'backbone/manifest.json').read_text());vm=json.loads((directory/'value/manifest.json').read_text())
        contexts=[context('READ_MAIL'),context('ENTER_SLEEP'),context('RETAIN_OTHER'),context(None),context('ENTER_SLEEP',None)]
        contexts.append({**contexts[1],'candidates':list(reversed(contexts[1]['candidates']))})
        calls=[{'atMs':1000,'events':[event()] if i==0 else [],'context':c} for i,c in enumerate(contexts)]
        def pin(name,p):return {'manifestPath':str(directory/name/'manifest.json'),'weightsPath':str(directory/name/'weights.f32'),
            'manifestSha256':p['manifestSha256'],'weightsSha256':p['weightsSha256']}
        root=HERE.parent.parent
        sources=['src/affect-live-network-n2.ts','src/affect-n2-unit-scaling.ts','src/cognitive-action-value-v2.ts',
            'src/cognitive-action-value.ts','src/cognitive-decision-codec.ts','src/affect-live-state.ts','research/physiology-action-value-v2/parity.ts']
        request={'format':'physiology-action-value-v2-parity-request-v1','nodeVersion':subprocess.check_output([node,'--version'],text=True).strip(),
            'sourceSha256':{p:V.A.sha256(root/p) for p in sources},'backbone':pin('backbone',b),'value':pin('value',v),'startMs':0,'calls':calls}
        V.A.write_json(directory/'request.json',request)
        child=subprocess.run([node,'--max-old-space-size=128',str(HERE/'parity.ts'),'--request',str(directory/'request.json'),
            '--request-sha256',V.A.sha256(directory/'request.json'),'--output',str(directory/'ts.json')],capture_output=True,text=True,timeout=30)
        (directory/'node.stdout.log').write_text(child.stdout);(directory/'node.stderr.log').write_text(child.stderr)
        self.assertEqual(child.returncode,0,child.stderr);actual=json.loads((directory/'ts.json').read_text())
        self.assertEqual(actual['rows'][1]['value'],actual['rows'][-1]['value']);errors={}
        for dtype in (torch.float64,torch.float32):
            backbone=M.load_native(bm,(directory/'backbone/weights.f32').read_bytes(),b['weightsSha256'],dtype)
            head=V.load_value(vm,(directory/'value/weights.f32').read_bytes(),v['weightsSha256'],dtype);state=backbone.start(0);maximum=0
            for call,row in zip(calls,actual['rows'],strict=True):
                state,forecast,_=backbone.read(state,call['atMs'],call['events'])
                hidden={'atMs':call['atMs'],'weightsSha256':b['weightsSha256'],'topHidden':state.hidden[-1][0].tolist()}
                expected=V.read_values(head,vm,hidden,call['context'])
                left=[*hidden['topHidden'],*forecast['probabilities'][0].tolist()];right=[*row['hidden'][-1],*row['probabilities']]
                for field in ('task','physiology','continuation','combined'):
                    if expected[field] is None:self.assertIsNone(row['value'][field]);continue
                    left.extend(expected[field][o] for o in V.A.OPTIONS);right.extend(row['value'][field][o] for o in V.A.OPTIONS)
                maximum=max(maximum,max(abs(a-b) for a,b in zip(left,right,strict=True)))
            self.assertLess(maximum,2e-12 if dtype==torch.float64 else 2e-6);errors[str(dtype)]=maximum
        V.A.write_json(directory/'comparison.json',{'status':'PASS','maxAbsoluteError':errors,'optimizerUpdates':0,'calls':len(calls),'candidateProfile':PROFILE})

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()