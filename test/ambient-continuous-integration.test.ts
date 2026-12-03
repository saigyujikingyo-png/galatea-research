import assert from 'node:assert/strict';
import test from 'node:test';
import {createHash} from 'node:crypto';
import {mkdtempSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {DatabaseSync} from 'node:sqlite';
import {createPerceptualCycle,bindNativePerceptualAffectContinuous} from '../src/perceptual-cycle.ts';
import {createManualLiveChoiceClock} from '../src/passive-time.ts';
import {AMBIENT_CLASSES} from '../src/ambient-observation.ts';
import {liveNetworkN2TensorLayout,loadLiveNetworkN2,startLiveNetworkN2,readLiveNetworkN2} from '../src/affect-live-network-n2.ts';
import {NATIVE_N2_SOURCE_VERSION,nativeEventForN2} from '../src/affect-feature-input.ts';
const binding={modelSha256:'1'.repeat(64),preprocessSha256:'2'.repeat(64),classBindingSha256:'3'.repeat(64),classes:AMBIENT_CLASSES};
function wire(seq=2,sampleSeq=0,valid=true) {
 return {iface:'edge-perception/0.6',kind:'ambient_observation',body_id:'synthetic-body',session:'s',seq,
 producerEpoch:'synthetic-producer',sampleSeq,sampleStart:sampleSeq*4096,sampleEnd:(sampleSeq+1)*4096,
 sampleClock:{domain:'edge-audio-samples',sampleRate:16000},clock:'edge-mono',
 t_start:99.744+sampleSeq*.256,t_end:100+sampleSeq*.256,valid,inputPath:'raw-mic',binding,query:null,
 selfReference:{available:true,playing:true,contamination:'unknown'},values:valid?[.9,0,0,0,0,0,0,0,.8,0,0,0]:Array(12).fill(0)};
}
test('actual ambient ingress commits one causal A12 state, renders freshness and does not turn invalid into silence',t=>{
 const clock=createManualLiveChoiceClock(1000);
 const owner=createPerceptualCycle({instanceDirectory:mkdtempSync(join(tmpdir(),'native-ambient-')),
 journalId:'synthetic-ambient',body:{body_id:'synthetic-body',label:'Synthetic'},observationVersion:'V2',affectNetwork:'n2',
 clock:clock.sample,monotonic:clock.sample,ambient:{binding,inputPath:'raw-mic',maxAgeMs:30000},send:()=> 'handed_over'});
 t.after(()=>owner.close());
 const shape={hidden:1,projection:1,layers:1 as const,gainMode:'fixed' as const,ambientProfile:'A12-v1' as const};
 const rows=liveNetworkN2TensorLayout(shape),bytes=Buffer.alloc(rows.reduce((n,r)=>n+r.length,0)*4);
 const put=(name:string,i:number,v:number)=>bytes.writeFloatLE(v,(rows.find(x=>x.name===name)!.offset+i)*4);
 put('layers.0.tauMs',0,60000);put('groups.A12.weight',0,2);put('layers.0.weight_ih',2,1);
 const sha=createHash('sha256').update(bytes).digest('hex');
 const w=loadLiveNetworkN2({format:'affect-live-n2',...shape,weightsSha256:sha,measurementProfile:'source-sample-v1',
 sourceVersions:{native19:NATIVE_N2_SOURCE_VERSION,B12:'b',D6:'d',E64:'disabled',A12:'ambient-attention/1'},e64Binding:null},bytes,sha);
 let state=startLiveNetworkN2(w,1000000),count=0;
 const sub=bindNativePerceptualAffectContinuous(owner.port,{ambientProfile:'A12-v1',measurementProfile:'source-sample-v1',
 consume(input){const events=(input.n2Events??[]).map(e=>'arrivalMs' in e?e:nativeEventForN2(e));
 count+=events.filter(e=>e.groups.A12!==undefined).length;state=readLiveNetworkN2(w,state,input.asOfMs,events).session;},
 capture(at){return state=readLiveNetworkN2(w,state,at,[]).session;}});assert(sub);
 assert.equal(owner.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:'synthetic-body',session:'s',seq:1,
 nonce:owner.probe().nonce,clocks:{'edge-mono':100}}).outcome,'ADMITTED');
 const admitted=owner.receive(wire());assert.equal(admitted.outcome,'ADMITTED');assert.equal(admitted.salient,null);
 assert.equal(count,1);assert.equal(state.fallback,null);assert(state.hidden[0]![0]!>0);
 const snapshot=owner.port.capture();assert.match(snapshot.text,/low periodic sound/i);
 assert.match(snapshot.text,/own output|own sound|self|contribute/i);
 assert.equal(owner.receive(wire(3)).outcome,'DUPLICATE');assert.equal(count,1);
 clock.advanceTo(1000.256);assert.equal(owner.receive(wire(4,1,false)).outcome,'ADMITTED');assert.equal(count,1);
 const invalid=owner.port.capture();assert.notEqual(invalid.text,snapshot.text);
 assert.match(invalid.text,/unavailable|not observed|earlier/i);
 clock.advanceTo(1031);const old=owner.port.capture();assert.match(old.text,/earlier|unavailable|not observed/i);
});
test('a transaction failure cannot publish a candidate ambient sample to the continuous neural owner',t=>{
 const clock=createManualLiveChoiceClock(1000);
 const owner=createPerceptualCycle({instanceDirectory:mkdtempSync(join(tmpdir(),'native-ambient-commit-')),
 journalId:'synthetic-ambient',body:{body_id:'synthetic-body',label:'Synthetic'},observationVersion:'V2',affectNetwork:'n2',
 clock:clock.sample,monotonic:clock.sample,ambient:{binding,inputPath:'raw-mic',maxAgeMs:30000},send:()=> 'handed_over'});
 t.after(()=>owner.close());let count=0;
 bindNativePerceptualAffectContinuous(owner.port,{ambientProfile:'A12-v1',consume(input){count+=(input.n2Events??[]).filter(e=>'arrivalMs' in e&&e.groups.A12!==undefined).length;},capture(){return null;}});
 owner.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:'synthetic-body',session:'s',seq:1,nonce:owner.probe().nonce,clocks:{'edge-mono':100}});
 const original=DatabaseSync.prototype.exec;
 const mock=t.mock.method(DatabaseSync.prototype,'exec',function(this:DatabaseSync,sql:string){if(sql==='COMMIT')throw new Error('SYNTHETIC_COMMIT_LOSS');return original.call(this,sql);});
 try{const result=owner.receive(wire());assert.notEqual(result.outcome,'ADMITTED');assert.equal(count,0);}finally{mock.mock.restore();}
});
