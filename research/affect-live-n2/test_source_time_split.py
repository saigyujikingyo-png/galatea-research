"""Synthetic source-time mechanics only: no optimizer, device or study replay."""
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
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec);sys.modules[name]=result;spec.loader.exec_module(result)
    return result

M=module('_source_write_test_model',HERE/'model.py')
T=module('_source_write_test_train',HERE/'train.py')
A=module('_source_write_test_value',HERE.parent/'affect-action-value-1/model.py')
P=module('_source_write_test_parity',HERE/'parity.py')

def config(split=True,hidden=4,projection=3,gain='learned'):
    return {'hidden':hidden,'projection':projection,'layers':1,'gainMode':gain,
            'sourceVersions':{**{g:'synthetic-'+g+'/1' for g in M.GROUPS},'T15':M.TASK_SOURCE_VERSION},
            'e64Binding':None,'measurementProfile':M.MEASUREMENT_PROFILE,
            'taskFeedbackProfile':M.TASK_FEEDBACK_PROFILE,
            **({'writeProfile':M.WRITE_PROFILE} if split else {})}

def group(name,value=0.,seq=0,masked=False):
    n=M.group_dimensions(M.TASK_FEEDBACK_PROFILE)[name]
    values=[0.]*n;mask=[False]*n
    if name=='T15':values[0]=values[3]=1.;values[2]=value;mask[0]=mask[3]=True;mask[2]=not masked
    else:values[0]=value;mask[0]=not masked
    return {'sourceVersion':M.TASK_SOURCE_VERSION if name=='T15' else 'synthetic-'+name+'/1',
            'values':values,'mask':mask,'ageMs':None,
            **({'measurement':{'sourceEpoch':'synthetic-'+name,'sampleSeq':seq}} if name in ('B12','D6') else {})}

def event(t,name,value=0.,seq=0):
    return {'arrivalMs':t,'externalStimulus':False,'groups':{name:group(name,value,seq)}}

def analytic(split=True):
    model=M.LiveN2(config(split,2,1,'fixed')).double();model._native_tau=True
    with torch.no_grad():
        for p in model.parameters():p.zero_()
        for name,g in model.groups.items():g.weight[0,2 if name=='T15' else 0]=1.
        model.cells[0].weight_ih[4:,0]=1.;model.taus[0].fill_(10000.)
    return model

def retained(prefix):
    path=Path(tempfile.mkdtemp(prefix=prefix))
    print('RETAINED_SYNTHETIC: '+str(path))
    return path

class SourceTimeTests(unittest.TestCase):
    def test_profile_parameter_and_initial_weight_identity(self):
        a=config(False,16,64);b=config(True,16,64)
        torch.manual_seed(311);old=A.ActionValueNetwork(a,'MC')
        torch.manual_seed(311);new=A.ActionValueNetwork(b,'MC')
        self.assertEqual(sum(p.numel() for p in new.parameters()),21197)
        self.assertEqual(M.native_bytes(old.backbone),M.native_bytes(new.backbone))
        for name,tensor in old.state_dict().items():self.assertTrue(torch.equal(tensor,new.state_dict()[name]),name)
        for patch in ({'layers':2},{'hidden':3},{'writeProfile':'other'},
                      {'measurementProfile':None},{'taskFeedbackProfile':None}):
            with self.assertRaises(ValueError):M.LiveN2({**b,**patch})

    def test_arrival_clocks_first_same_time_and_independent_sources(self):
        prior={}
        dt,first,a=M.source_write_timing(event(0,'B12',1),prior)
        self.assertEqual((dt,first,prior),(0.,True,{}))
        dt,first,b=M.source_write_timing(event(1000,'D6'),a)
        self.assertEqual((dt,first),(0.,True))
        e={'arrivalMs':5000,'externalStimulus':False,'groups':{'B12':group('B12',0,1),'D6':group('D6',0,1)}}
        dt,first,c=M.source_write_timing(e,b)
        self.assertEqual((dt,first),(2250.,False));self.assertEqual(b,{'B12':0,'D6':1000})
        self.assertEqual(M.source_write_timing(event(5000,'B12',0,2),c)[0],0)
        self.assertTrue(M.source_write_timing(event(5000,'T15',-1),c)[1])
        # Finite inputs cannot overflow merely by summing four elapsed values.
        huge={'arrivalMs':1e308,'groups':{g:{} for g in M.GROUPS}}
        self.assertEqual(M.source_write_timing(huge,{g:0 for g in M.GROUPS})[0],1e308)

    def test_closed_form_density_query_and_zero_gap_fast_write(self):
        m=analytic();first=m.read(m.start(0),0,[event(0,'B12',1)])[0];initial=math.tanh(1)/2
        same=m.read(first,0,[event(0,'B12',0,1)])[0]
        self.assertAlmostEqual(same.hidden[0][0,0].item(),initial,14)
        self.assertAlmostEqual(same.hidden[0][0,1].item(),initial/2,14)
        one=m.read(first,4000,[event(4000,'B12',0,1)])[0]
        four=m.read(first,4000,[event(i*1000,'B12',0,i) for i in range(1,5)])[0]
        self.assertAlmostEqual(one.hidden[0][0,0].item(),initial*math.exp(-.45),14)
        self.assertAlmostEqual(one.hidden[0][0,0].item(),four.hidden[0][0,0].item(),14)
        self.assertAlmostEqual(four.hidden[0][0,1].item(),initial*math.exp(-.4)/16,14)
        mid=m.read(first,1700.125,[])[0]
        split=m.read(mid,4000,[event(4000,'B12',0,1)])[0]
        torch.testing.assert_close(split.hidden[0],one.hidden[0],rtol=1e-14,atol=1e-14)
        self.assertEqual(mid.source_arrivals,{'B12':0})

    def test_late_first_source_risk_and_t15_immediate_correction(self):
        m=analytic();first=m.read(m.start(0),0,[event(0,'B12',1)])[0]
        late=m.read(first,4000,[event(4000,'D6')])[0]
        self.assertAlmostEqual(late.hidden[0][0,0].item(),math.tanh(1)/4*math.exp(-.4),14)
        normal=m.read(first,4000,[event(4000,'B12',0,1)])[0]
        self.assertLess(late.hidden[0][0,0],normal.hidden[0][0,0])
        result=m.read(first,0,[event(0,'T15',-1)])[0]
        torch.testing.assert_close(result.hidden[0],torch.full((1,2),-math.tanh(1)/4,dtype=torch.float64),atol=1e-14,rtol=1e-14)
        missing=event(0,'T15',-1);missing['groups']['T15']['mask'][2]=False
        unknown=m.read(first,0,[missing])[0]
        self.assertFalse(torch.equal(result.hidden[0],unknown.hidden[0]))
        self.assertEqual(first.source_arrivals,{'B12':0})

    def test_duplicate_and_branch_clock_immutability(self):
        m=analytic();first=m.read(m.start(0),0,[event(0,'B12',1)])[0]
        duplicate=m.read(first,2000,[event(2000,'B12',1)])[0]
        self.assertEqual(duplicate.measurement_reports[0]['status'],'duplicate')
        self.assertEqual(duplicate.source_arrivals,{'B12':0})
        a=m.read(duplicate,4000,[event(4000,'B12',0,1)])[0]
        b=m.read(first,4000,[event(4000,'B12',0,1)])[0]
        torch.testing.assert_close(a.hidden[0],b.hidden[0],atol=1e-14,rtol=1e-14)
        m.read(first,2000,[event(2000,'D6')])
        self.assertEqual(first.source_arrivals,{'B12':0})
        self.assertEqual(m.start(0).source_arrivals,{})

    def test_mixed_batch_and_learned_gradient_match_finite_difference(self):
        torch.manual_seed(67);m=M.LiveN2(config()).double()
        old=torch.tensor([[.2,-.1,.3,.4],[.1,.2,-.2,.5]],dtype=torch.float64,requires_grad=True)
        groups={}
        for name,n in m.group_dimensions.items():
            x=torch.zeros((2,2*n+2),dtype=torch.float64)
            x[:,0]=torch.tensor([.7,-.3]);x[:,n]=1.;x[:,-1]=1.
            groups[name]=(x,torch.tensor([name=='B12',name=='T15']))
        dt=torch.tensor([300.,0.],dtype=torch.float64);valid=torch.ones(2,dtype=torch.bool)
        kwargs={'source_dt':torch.tensor([500.,0.],dtype=torch.float64),'source_initial':torch.tensor([False,False])}
        def calc():return m.event_batch((old,),groups,dt,torch.tensor([.1,0.],dtype=torch.float64),valid,**kwargs)[0][0]
        value=calc();coef=torch.tensor([[1.,-.3,.1,.5],[.2,.7,-.4,.3]],dtype=torch.float64)
        loss=(value*coef).sum();loss.backward()
        self.assertTrue(torch.isfinite(old.grad).all())
        self.assertGreater(m.taus[0].grad.abs().sum().item(),0)
        self.assertGreater(m.groups['B12'].gainProjection.grad.abs().sum().item(),0)
        for tensor,index in [(m.cells[0].bias_ih,4),(m.groups['B12'].gainBias,0),(m.taus[0],0)]:
            exact=tensor.grad[index].item();original=tensor[index].item();eps=1e-5
            with torch.no_grad():
                tensor[index]=original+eps;plus=(calc()*coef).sum().item()
                tensor[index]=original-eps;minus=(calc()*coef).sum().item();tensor[index]=original
            self.assertAlmostEqual(exact,(plus-minus)/(2*eps),delta=2e-7)
        # Row-specific first/T15 routing cannot leak across the batch.
        for row in range(2):
            gs={g:(x[row:row+1],p[row:row+1]) for g,(x,p) in groups.items()}
            result=m.event_batch((old[row:row+1],),gs,dt[row:row+1],torch.tensor([.1 if row==0 else 0.],dtype=torch.float64),valid[row:row+1],
                source_dt=kwargs['source_dt'][row:row+1],source_initial=kwargs['source_initial'][row:row+1])[0][0]
            torch.testing.assert_close(result,value[row:row+1],atol=1e-14,rtol=1e-14)

    def test_original_compiler_forecast_and_value_loops_use_same_clocks(self):
        labels={h:{'y':None,'status':'unknown','targetRef':None} for h in M.HEADS}
        events=[event(0,'B12',1),event(1000,'D6',.2),event(2000,'B12',1),event(3000,'B12',0,1),event(3000,'T15',-1)]
        scene={'startMs':0,'events':events,'points':[{'asOfMs':t,'labels':labels} for t in (0,500,2000,3000,4000)]}
        compiled=T.compile_scene(scene,measurement_profile=M.MEASUREMENT_PROFILE,
                                 task_feedback_profile=M.TASK_FEEDBACK_PROFILE,write_profile=M.WRITE_PROFILE)
        self.assertEqual(compiled['steps'][3]['events'][0]['sourceDt'],750)
        self.assertFalse(compiled['steps'][3]['events'][0]['sourceInitial'])
        batch=T.pack_batch([compiled],torch.device('cpu'),dtype=torch.float64)
        torch.manual_seed(7);m=M.LiveN2(config()).double()
        actual=torch.cat([x for _,x in m.chunks(batch,256)],dim=1)
        state=m.start(0);expected=[];index=0
        for point in scene['points']:
            take=[]
            while index<len(events) and events[index]['arrivalMs']<=point['asOfMs']:take.append(events[index]);index+=1
            state=m.read(state,point['asOfMs'],take)[0];expected.append(m.heads(state.hidden[-1]))
        torch.testing.assert_close(actual,torch.stack(expected,1),atol=1e-13,rtol=1e-13)
        torch.manual_seed(7);value=A.ActionValueNetwork(config(),'MC').double()
        value.backbone.load_state_dict(m.state_dict());batch['goals']=torch.zeros((1,5,4),dtype=torch.float64)
        forecast=torch.cat([x for _,x,_ in value.chunks(batch)],dim=1)
        torch.testing.assert_close(forecast,actual,atol=1e-13,rtol=1e-13)
        old=T.compile_scene(scene,measurement_profile=M.MEASUREMENT_PROFILE,task_feedback_profile=M.TASK_FEEDBACK_PROFILE)
        self.assertNotIn('writeProfile',old);self.assertNotIn('sourceDt',old['steps'][0]['events'][0])
        with self.assertRaises(ValueError):list(m.chunks(T.pack_batch([old],'cpu',dtype=torch.float64),256))

    def test_export_cold_default_shape_and_canonical_ts_torch_parity(self):
        root=retained('source-write-parity-');artifacts=[]
        torch.manual_seed(551)
        for index in range(3):
            cfg=config(split=index!=0)
            if index==2:
                cfg.update(transitionProfile=M.TRANSITION_PROFILE,inputUnits=M.INPUT_UNITS,
                    updateInitialization=M.UPDATE_INITIALIZATION,
                    readoutBaseline={'estimator':'scene-macro-known-v1','probabilities':[.2]*7,
                        'trainManifestSha256':'1'*64,'labelRuleSha256':'2'*64})
            model=M.LiveN2(cfg);directory=root/f'artifact-{index}';info=M.export_native(directory,model)
            manifest=json.loads((directory/'manifest.json').read_text());data=(directory/'weights.f32').read_bytes()
            cold=M.load_native(manifest,data,info['weightsSha256'])
            self.assertEqual(M.native_bytes(cold),data)
            self.assertEqual(manifest.get('writeProfile'),cfg.get('writeProfile'))
            artifacts.append({'id':f'synthetic-{index}','manifestPath':str(directory/'manifest.json'),
                'manifestSha256':info['manifestSha256'],'weightsPath':str(directory/'weights.f32'),
                'weightsSha256':info['weightsSha256']})
        node=shutil.which('node');self.assertIsNotNone(node)
        inputs={'format':'affect-live-n2-parity-inputs-v1','sourceSha256':P.source_pins(ROOT),
                'runtime':{'python':platform.python_version(),'torch':torch.__version__,
                           'node':subprocess.check_output([node,'--version'],text=True).strip()},'artifacts':artifacts}
        path=root/'inputs.json';path.write_text(json.dumps(inputs),encoding='utf-8')
        args=SimpleNamespace(source_root=str(ROOT),output=str(root/'actual-parity'),node=node,
                             inputs=str(path),inputs_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),self_test=False)
        grad=torch.is_grad_enabled()
        try:result=P.run(args)
        finally:torch.set_grad_enabled(grad)
        self.assertEqual(result['status'],'PASS');self.assertEqual(result['child']['exitCode'],0)
        self.assertTrue(result['childReaped']);self.assertFalse(result['training'])
        request=P.read_json(root/'actual-parity/request.json');native=P.read_json(root/'actual-parity/native.json')
        # The clock oracle must reject treating our duplicate as a new event.
        altered=copy.deepcopy(native)
        call=next(c for c in request['artifacts'][1]['traces'][0]['calls'] if c['toMs']==1002500)
        row=next(r for r in altered['artifacts'][1]['traces'][0]['rows'] if r['label']==call['label'])
        row['lastEventMs']=1002500
        errors=[];P.check_oracles(altered,request,P.TOL['float64'],{},errors,'native')
        self.assertTrue(any(e['key']=='native/clock/lastEventMs' for e in errors))

if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)