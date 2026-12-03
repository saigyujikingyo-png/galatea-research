import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { decodeEdgeRecord } from '../src/edge-percept-contract.ts';
import { denseEventForN2 } from '../src/affect-feature-input.ts';
import type { AffectFeatureJournalEntry } from '../src/percept-history.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, consumeNativePerceptualAffect } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
const BODY='feature-body', SESSION='feature-session', CLOCK='feature-clock';
const ref=(seq:number)=>({body_id:BODY,session:SESSION,seq});
const heard=(seq:number)=>({...ref(seq),iface:'edge-perception/0.3',kind:'observed',sense:'mic',artifact:{asr:'synthetic'},label_ns:'synthetic',calib:{},
 t_start:99,t_end:100,clock:CLOCK,clock_unc:0,valid_until:null,stage:'final',segment:seq,content:'synthetic speech',confidence:.8,alternatives:[],lang:'en',
 affect_other:null,events:[],track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:1},retain:'text',self_output:false,raw_ref:null});
const features=(seq:number,source:number|null=2,group:'B12'|'D6'='B12')=>({...ref(seq),iface:'edge-perception/0.5',kind:'affect_features',
 t_start:99,t_end:100,clock:CLOCK,sourceRef:source===null?null:ref(source),groups:{[group]:{values:Array(group==='B12'?12:6).fill(.1),mask:Array(group==='B12'?12:6).fill(true),sourceVersion:'synthetic-'+group}}});
function fixture(t:TestContext,mode:true|'n2'|null='n2',featureSink?:(entries:readonly AffectFeatureJournalEntry[])=>void){
 const dir=mkdtempSync(join(tmpdir(),'affect-feature-native-'));t.diagnostic('retained '+dir);
 const clock=createManualLiveChoiceClock(1000);
 const options:PerceptualCycleOptions={instanceDirectory:dir,journalId:'feature-journal',body:{body_id:BODY,label:'synthetic'},
  observationVersion:'V2',clock:clock.sample,monotonic:clock.sample,send:()=> 'handed_over',...(mode===null?{}:{affectNetwork:mode}),
  ...(featureSink===undefined?{}:{affectFeatureSink:featureSink})};
 const owner=createPerceptualCycle(options);t.after(()=>owner.close());
 const connect=(value:PerceptualCycle=owner,seq=1)=>value.receive({...ref(seq),iface:'edge-perception/0.3',kind:'link_echo',nonce:value.probe().nonce,clocks:{[CLOCK]:100}});
 const take=(value:PerceptualCycle=owner)=>consumeNativePerceptualAffect(value.port,value.port.capture());
 return{owner,options,connect,take,clock};
}
test('refused microphone fallback is never an admitted B12 source, including reopened journal',t=>{
 for(const reopen of [false,true]){
  const f=fixture(t);assert.equal(f.connect().outcome,'ADMITTED');
  assert.equal(f.owner.receive({...heard(2),confidence:2}).outcome,'REFUSED');
  let owner=f.owner;
  if(reopen){owner.close();owner=createPerceptualCycle(f.options);t.after(()=>owner.close());assert.equal(f.connect(owner,10).outcome,'ADMITTED');}
  const r=owner.receive(features(11));assert.equal(r.outcome,'REFUSED');assert.equal(r.code,'AFFECT_FEATURE_SOURCE');
 }
});
test('admitted event-only source survives reopen; old feature is not replayed',t=>{
 const f=fixture(t);f.connect();assert.equal(f.owner.receive({...heard(2),content:null,confidence:null,retain:'event_only'}).outcome,'ADMITTED');
 assert.equal(f.owner.receive(features(3)).outcome,'ADMITTED');assert.equal(f.take()!.n2Events!.length,2);
 f.owner.close();const cold=createPerceptualCycle(f.options);t.after(()=>cold.close());assert.equal(f.take(cold)!.n2Events!.length,0);
 assert.equal(cold.receive(features(3)).outcome,'DUPLICATE');f.connect(cold,10);assert.equal(cold.receive(features(11)).outcome,'ADMITTED');
 assert.equal(f.take(cold)!.n2Events!.length,1);
});
test('dense arrivals share original cut, no extra stimulus or prompt text, and no repeat consumption',t=>{
 const f=fixture(t);f.connect();assert.equal(f.owner.receive(heard(2)).outcome,'ADMITTED');
 const before=f.owner.port.capture();const r=f.owner.receive(features(3));assert.equal(r.outcome,'ADMITTED');assert.equal(r.salient,null);assert.equal(r.trigger,undefined);
 const after=f.owner.port.capture();assert.equal(before.text,after.text);
 assert.equal(consumeNativePerceptualAffect(f.owner.port,before)!.n2Events!.length,1);
 const dense=consumeNativePerceptualAffect(f.owner.port,after)!.n2Events!;assert.equal(dense.length,1);
 const e=dense[0]!;assert.ok('arrivalMs' in e);assert.equal(e.arrivalMs,1000000);assert.equal(e.externalStimulus,false);assert.equal(e.groups.B12!.values[0],Math.fround(.1));
 assert.equal(f.take()!.n2Events!.length,0);assert.equal(f.owner.receive(features(3)).outcome,'DUPLICATE');assert.equal(f.take()!.n2Events!.length,0);
});
test('delayed vectors use receipt time and mapped age; absent clock remains unknown',t=>{
 const f=fixture(t);f.connect();f.owner.receive(heard(2));f.take();f.clock.advanceTo(1002);
 assert.equal(f.owner.receive(features(3)).outcome,'ADMITTED');
 const e=f.take()!.n2Events![0]!;assert.ok('arrivalMs' in e);assert.equal(e.arrivalMs,1002000);assert.equal(e.groups.B12!.ageMs,2000);
 assert.equal(f.owner.receive({...features(4,null,'D6'),clock:'unmapped'}).outcome,'ADMITTED');
 const u=f.take()!.n2Events![0]!;assert.ok('arrivalMs' in u);assert.equal(u.groups.D6!.ageMs,null);
});
test('old/off owners refuse new input without network events or manufactured opportunities',t=>{
 for(const mode of [true,null] as const){const f=fixture(t,mode);f.connect();f.owner.receive(heard(2));
  assert.equal(f.owner.receive(features(3)).code,'AFFECT_FEATURES_NOT_CONFIGURED');}
});
test('numeric wire closes dimensions, versions, original reference and floating-point meaning',()=>{
 const good=features(3);assert.equal(decodeEdgeRecord(good).kind,'affect_features');
 for(const patch of [{sourceRef:null},{sourceRef:ref(4)},{groups:{}},{groups:{B12:{values:[1],mask:[true],sourceVersion:'v'}}},
 {groups:{B12:{...good.groups.B12,values:Array(12).fill(NaN)}}},{extra:'text'}])assert.throws(()=>decodeEdgeRecord({...good,...patch}));
});


test('record plus n2 observes one original entry and consumes one canonical event',t=>{
 const entries:AffectFeatureJournalEntry[]=[];
 const f=fixture(t,'n2',batch=>entries.push(...batch));f.connect();f.owner.receive(heard(2));f.take();
 const input=features(3);assert.equal(f.owner.receive(input).outcome,'ADMITTED');assert.equal(entries.length,1);
 const entry=entries[0]!,batch=f.take()!;
 assert.deepEqual(batch.n2Events,[denseEventForN2(entry.record,entry.arrivalMs,entry.ageMs)]);
 assert.equal(f.take()!.n2Events!.length,0);
 assert.equal(f.owner.receive(input).outcome,'DUPLICATE');assert.equal(entries.length,1);assert.equal(f.take()!.n2Events!.length,0);
});
