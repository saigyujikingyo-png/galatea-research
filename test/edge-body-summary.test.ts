import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { BODY_SUMMARY_UNITS, captureEdgeBodySummaryConfig, decodeEdgeBodySummary } from '../src/edge-body-summary.ts';
import type { EdgeBodySummaryConfig, EdgeBodyControlCommand } from '../src/edge-body-summary.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import type { BodyControl } from '../src/core-body-control.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';

const source = {sourceId:'edge-intero:synthetic',bootId:'synthetic-boot',collectorInstance:'123:456',defs:'intero-summary/0.2'} as const;
const config:EdgeBodySummaryConfig = {clock:'edge-mono',source,windowMs:30000,maxReportDelayMs:5000,
  channels:[{id:'cpu_load',unit:'fraction',calibrationVersion:'engineering/1',low:0,high:1,fastTauMs:1000,slowTauMs:10000,maxAgeMs:10000}]};
function summary(seq:number,end=100,value:number|null=.25) {
  const values=Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k=>[k,{unknown:'unsupported'}]));
  values.cpu_load=value===null?{unknown:'missing'}:{value,n:30} as never;
  return {iface:'edge-perception/0.4',kind:'body_summary',body_id:'body',session:'session',seq,clock:'edge-mono',
    t_start:end-30,t_end:end,t_reported:end,collector:'edge-intero/0.2; intero-summary/0.2',source,values,unreadable_limits:[]};
}
function fixture(t:TestContext, enabled=true, handler?:(c:EffectorCommand)=>'handed_over'|'not_sent') {
  const dir=mkdtempSync(join(tmpdir(),'body-native-')),wall=createManualLiveChoiceClock(1000),mono=createManualLiveChoiceClock(1000);
  const sent:EffectorCommand[]=[];
  const options:PerceptualCycleOptions={instanceDirectory:dir,journalId:'body-journal',body:{body_id:'body',label:'synthetic'},
    clock:wall.sample,monotonic:mono.sample,send:c=>{sent.push(c);return handler?.(c)??'handed_over';},
    ...(enabled?{interoception:config}:{})};
  const cycle=createPerceptualCycle(options);t.after(()=>cycle.close());
  function link(owner=cycle,seq=1,edge=100){const p=owner.probe();return owner.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:'body',session:'session',seq,nonce:p.nonce,clocks:{'edge-mono':edge}});}
  return {cycle,options,dir,sent,wall,mono,link,advance:(n:number)=>{wall.advanceTo(n);mono.advanceTo(n);}};
}
function packet(cycle:PerceptualCycle,id='control-1'):BodyControl {
  const body=cycle.bodyState!(),now=body.clock();
  return {kind:'CORE_BODY_CONTROL_V1',requestId:id,linkSession:'session',generation:1,sequence:1,binding:body.expected,
    mode:'NORMAL_SLEEP',sourceObservedAtMs:1000000,sourceExpiresAtMs:1010000,issuedAtMs:now,expiresAtMs:now+1000,remainingTtlMs:1000,
    values:{gain:null,drive:[{channel:'reserve',value:.4}],gate:null,teaching:null}};
}
function receipt(c:EdgeBodyControlCommand,seq=30){return {iface:c.iface,kind:'body_control_receipt',body_id:c.body_id,session:c.session,seq,
  action:c.action,nonce:c.nonce,mode:c.control.mode,state:'applied',why:null,t:100,clock:c.clock};}

test('default has no body capability; old record remains not configured',t=>{
  const f=fixture(t,false);assert.equal(Object.hasOwn(f.cycle,'bodyState'),false);f.link();
  assert.equal(f.cycle.receive(summary(2)).code,'BODY_SUMMARY_NOT_CONFIGURED');
});
test('strict source, units and observed unknown are never substituted with healthy values',()=>{
  assert.throws(()=>captureEdgeBodySummaryConfig({...config,channels:[{...config.channels[0]!,unit:'percent'}]}),/BODY_SUMMARY_UNIT/);
  const r=decodeEdgeBodySummary(summary(2));assert.equal(r.values.cpu_load && 'value' in r.values.cpu_load && r.values.cpu_load.value,.25);
  assert.throws(()=>decodeEdgeBodySummary({...summary(2),extra:1}));
  assert.throws(()=>decodeEdgeBodySummary({...summary(2),source:{...source,defs:'invented'}}),/BODY_SUMMARY_DEFS/);
});
test('actual journal admits body and global seq gaps without opportunities or prompt values',t=>{
  const f=fixture(t),body=f.cycle.bodyState!();assert.equal(body.owner.snapshot().channels[0]!.validity,'UNKNOWN');
  f.link();assert.equal(f.cycle.receive(summary(10)).outcome,'ADMITTED');
  assert.equal(body.read().acceptedSequence,1);assert.equal(body.owner.snapshot().channels[0]!.raw,.25);
  f.advance(1001);assert.equal(f.cycle.receive(summary(20,101,.6)).salient,null);assert.equal(body.read().acceptedSequence,2);
  const row=body.owner.snapshot();assert.equal(row.sequence,2);assert.equal(row.channels[0]!.observedAtMs,1000999);
  assert.equal(row.channels[0]!.receivedAtMs,1001000);assert.equal(row.channels[0]!.expiresAtMs,1010999);
  const text=f.cycle.port.capture().text;assert.equal(text.includes('cpu_load'),false);assert.equal(text.includes('body_summary'),false);
  assert.equal(f.cycle.receive(summary(20,101,.6)).outcome,'DUPLICATE');assert.equal(body.read().acceptedSequence,2);
  assert.equal(f.cycle.receive({...summary(20,101,.7)}).code,'SEQ_CONFLICT');
});
test('source mismatch and clock uncertainty do not manufacture live Body samples',t=>{
  const f=fixture(t);f.link();
  assert.equal(f.cycle.receive({...summary(2),source:{...source,collectorInstance:'other'}}).code,'BODY_SUMMARY_SOURCE');
  assert.equal(f.cycle.bodyState!().read().acceptedSequence,0);
  assert.equal(f.cycle.receive({...summary(3),clock:'unknown-clock'}).code,'BODY_SUMMARY_SOURCE');
  assert.equal(f.cycle.bodyState!().owner.snapshot().channels[0]!.validity,'UNKNOWN');
});
test('source expiry stays original, and a step fences instead of silently rebinding',t=>{
  const f=fixture(t);f.link();f.cycle.receive(summary(2));f.advance(1011);f.cycle.bodyState!().owner.advance();
  assert.equal(f.cycle.bodyState!().owner.snapshot().channels[0]!.reason,'expired');
  f.link(f.cycle,3,1);assert.equal(f.cycle.bodyState!().read().sourceStatus,'fenced');
  assert.equal(f.cycle.bodyState!().owner.snapshot().status,'CLOSED');
});
test('body command uses original once commit, no presented-history coverage, and reports actual mode only',t=>{
  const f=fixture(t);f.link();f.cycle.receive(summary(2));const body=f.cycle.bodyState!();
  const before=f.cycle.port.capture();let checks=0;
  assert.equal(body.send(packet(f.cycle),()=>{checks++;return true;}),'handed_over');assert.equal(checks,1);
  const c=f.sent[0] as EdgeBodyControlCommand;assert.equal(c.kind,'body_control');assert.ok(c.t_until<101);assert.ok(c.t_until>100.99);
  assert.equal(f.cycle.receive(receipt(c)).outcome,'ADMITTED');assert.equal(body.read().lastControl!.state,'applied');
  assert.equal(body.send(packet(f.cycle),()=>{throw new Error('must not re-enter');}),'unknown');assert.equal(f.sent.length,1);
  assert.equal(f.cycle.port.capture().text,before.text);
  assert.equal(f.cycle.receive({...receipt(c,31),nonce:'0'.repeat(32)}).code,'BODY_CONTROL_RECEIPT');
});
test('final guard rejection is journaled not sent without a fake action receipt',t=>{
  const f=fixture(t);f.link();f.cycle.receive(summary(2));
  assert.equal(f.cycle.bodyState!().send(packet(f.cycle),()=>false),'not_sent');assert.equal(f.sent.length,0);
  assert.equal(f.cycle.bodyState!().read().lastControl,null);
});
test('synchronous receipt plus send not_sent stays UNKNOWN and retains the receipt',t=>{
  let owner:PerceptualCycle;const f=fixture(t,true,c=>{assert.equal(owner.receive(receipt(c as EdgeBodyControlCommand)).outcome,'ADMITTED');return 'not_sent';});owner=f.cycle;
  f.link();f.cycle.receive(summary(2));assert.equal(f.cycle.bodyState!().send(packet(f.cycle),()=>true),'unknown');
  assert.equal(f.cycle.bodyState!().read().lastControl!.state,'applied');
});
test('cold open retains original once rows but starts an unknown owner, never replaying old body',t=>{
  const f=fixture(t);f.link();f.cycle.receive(summary(2));f.cycle.bodyState!().send(packet(f.cycle),()=>true);f.cycle.close();
  f.advance(1001);const reopened=createPerceptualCycle(f.options);t.after(()=>reopened.close());
  assert.equal(reopened.bodyState!().read().acceptedSequence,0);assert.equal(reopened.bodyState!().owner.snapshot().channels[0]!.validity,'UNKNOWN');
  assert.equal(reopened.bodyState!().read().lastControl,null);assert.equal(f.sent.length,1);f.link(reopened,40,101);
  assert.equal(reopened.receive(summary(41,101)).outcome,'ADMITTED');
  assert.equal(reopened.bodyState!().send(packet(reopened),()=>true),'unknown');assert.equal(f.sent.length,1);
});
test('post-COMMIT uncertainty never installs a body sample or changes old owner values',t=>{
  const f=fixture(t);f.link();const body=f.cycle.bodyState!(),before=body.owner.snapshot();
  const original=PerceptualJournal.prototype.transaction;
  PerceptualJournal.prototype.transaction=function<T>(apply:()=>T):T {original.call(this,apply);throw new Error('synthetic post-COMMIT uncertainty');};
  try {assert.equal(f.cycle.receive(summary(2)).outcome,'REFUSED');assert.equal(body.read().acceptedSequence,0);assert.deepEqual(body.owner.snapshot(),before);}
  finally {PerceptualJournal.prototype.transaction=original;}
});
