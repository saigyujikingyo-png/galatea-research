import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import test from 'node:test';
import {ACTION_VALUE_V2_CONTINUATION_PROFILE,ACTION_VALUE_V2_FATIGUE_TARGET,
 actionValueV2TensorLayout,loadActionValueV2,readActionValuesV2} from '../src/cognitive-action-value-v2.ts';
function fixture(kind='continuous-physiology-v1') {
 const rows=actionValueV2TensorLayout(2,1,ACTION_VALUE_V2_CONTINUATION_PROFILE);
 const bytes=Buffer.alloc(rows.reduce((n,r)=>n+r.length,0)*4),last=rows.find(r=>r.name==='out.bias')!;
 [.2,-.4,.1].forEach((x,i)=>bytes.writeFloatLE(x,4*(last.offset+i)));
 const sha=createHash('sha256').update(bytes).digest('hex');
 const manifest={format:'cognitive-action-value-v2',hidden:2,bottleneck:1,goalSchema:'task-goal4-v1',candidateProfile:'available-act-kind-v1',
  taskTarget:{kind:'same-goal-monte-carlo',halfLifeMs:60000,targetScale:1},
  physiologyTarget:{kind,halfLifeMs:1200000,horizonMs:2400000,targetScale:2},
  supportedTaskOptions:['SPEAK','ACT'],supportedPhysiologyOptions:['SPEAK','ACT','REST','SILENT'],
  continuationTaskProfile:ACTION_VALUE_V2_CONTINUATION_PROFILE,supportedContinuationOptions:['SPEAK','ACT','REST','SILENT'],
  backbone:{format:'affect-live-n2',physiologyProfile:'P16-v1',manifestSha256:'a'.repeat(64),weightsSha256:'b'.repeat(64)},weightsSha256:sha};
 return {manifest,bytes,sha};
}
const context={goal:null,candidates:[{option:'ACT' as const,act:'ENTER_SLEEP' as const},{option:'REST' as const,act:null}]};
const hidden={atMs:1000,weightsSha256:'b'.repeat(64),topHidden:[0,0]};

test('legacy target manifest and flat bytes retain exact native capture and three-head read',()=>{
 const f=fixture(),w=loadActionValueV2(f.manifest,f.bytes,f.sha);
 assert.equal(JSON.stringify(w.manifest),JSON.stringify(f.manifest));
 assert.equal(w.manifest.physiologyTarget.kind,'continuous-physiology-v1');
 const r=readActionValuesV2(w,hidden,context);assert.equal(r.task,null);assert(r.physiology.ACT<0);assert(r.continuation!.ACT>0);
 assert.equal(r.combined.ACT,r.physiology.ACT+r.continuation!.ACT);
});

test('fatigue target kind survives native loading with identical tensor layout and decision arithmetic',()=>{
 const old=fixture(),fresh=fixture(ACTION_VALUE_V2_FATIGUE_TARGET);
 assert.deepEqual(fresh.bytes,old.bytes);assert.equal(fresh.sha,old.sha);
 const a=loadActionValueV2(old.manifest,old.bytes,old.sha),b=loadActionValueV2(fresh.manifest,fresh.bytes,fresh.sha);
 assert.equal(b.manifest.physiologyTarget.kind,ACTION_VALUE_V2_FATIGUE_TARGET);
 assert.notEqual(JSON.stringify(a.manifest),JSON.stringify(b.manifest));
 assert.deepEqual(readActionValuesV2(a,hidden,context),readActionValuesV2(b,hidden,context));
 assert(Object.isFrozen(b.manifest.physiologyTarget));
});

test('target semantics remain closed: no unknown kind, changed horizon, scale or caller weight',()=>{
 const f=fixture(ACTION_VALUE_V2_FATIGUE_TARGET);
 for(const change of [{kind:null},{kind:'continuous-physiology-fatigue-v2'},{halfLifeMs:60000},{horizonMs:1200000},{targetScale:3},{fatigueWeight:0},{fatigueWeight:1}])
  assert.throws(()=>loadActionValueV2({...f.manifest,physiologyTarget:{...f.manifest.physiologyTarget,...change}},f.bytes,f.sha));
 assert.throws(()=>loadActionValueV2({...f.manifest,physiologyTarget:{...f.manifest.physiologyTarget,kind:undefined}},f.bytes,f.sha));
});
