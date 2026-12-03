import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough } from 'node:stream';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { HeardRecord } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, captureNativePerceptualLink, readNativePerceptualClockBounds } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../src/perceptual-cycle.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { runPerceptualStdio } from '../src/perceptual-stdio.ts';

const BODY='synthetic-advisory-body', SESSION='synthetic-advisory-session', CLOCK='edge-mono';
const tick=()=>new Promise<void>(resolve=>setImmediate(resolve));
const advisory={iface:'auditory-provisional/1',kind:'provisional',body_id:BODY,session:SESSION,job_id:0,
  speech_on:99,t_audio_end:100,t_observed:100,clock:CLOCK,source:'sensevoice',
  text:'PRIVATE_PROVISIONAL_SENTINEL',lang:'en',addressed:'unknown',ttl_ms:8000};
function heard():HeardRecord { return {iface:EDGE_IFACE,kind:'observed',sense:'mic',body_id:BODY,session:SESSION,seq:1,
  artifact:{asr:'synthetic'},label_ns:'synthetic',calib:{asr:'synthetic'},t_start:99,t_end:100,clock:CLOCK,clock_unc:0,
  valid_until:null,stage:'final',segment:0,content:'Synthetic final correction.',confidence:.9,alternatives:[],lang:'en',
  affect_other:null,events:[],track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:.9},retain:'text',
  self_output:false,raw_ref:null}; }
function perception(t:TestContext,nativeClock=false) {
  const directory=mkdtempSync(join(tmpdir(),'auditory-upstream-'));t.diagnostic('RETAINED_SYNTHETIC_ROOT: '+directory);
  const wall=createManualLiveChoiceClock(1000),mono=createManualLiveChoiceClock(1000);
  const options={instanceDirectory:directory,journalId:'synthetic-advisory-journal',
    body:{body_id:BODY,label:'Synthetic'},clock:wall.sample,...(nativeClock?{}:{monotonic:mono.sample}),send:()=> 'handed_over' as const};
  const owner=createPerceptualCycle(options);
  t.after(()=>owner.close());return {owner,mono,wall,options};
}
// Real stdin framing, driver and journal; Host is deliberately synthetic in these transport-only checks.
async function stdio(t:TestContext,mode:'enabled'|'disabled'|'throw') {
  const {owner}=perception(t),input=new PassThrough(),output=new PassThrough();let wire='';
  output.on('data',b=>{wire+=String(b);});const order:string[]=[],seen:unknown[]=[];let calls=0;
  const pending=runPerceptualStdio({input,output,createBindings:()=>({perception:owner,
    host:{async considerCognitive(request){calls++;order.push('consider');return {kind:'SELECTED',cycleId:request.requestId,option:'SILENT',delivery:null};}},
    select(){order.push('select');return Object.freeze({version:1 as const});},close(){},
    ...(mode==='disabled'?{}:{auditoryPreparation:{
      advisory(record:unknown){order.push('advisory');seen.push(record);if(mode==='throw')throw Error('private error');},
      afterReceive(result:{outcome:string},record:unknown){order.push('after:'+result.outcome);seen.push(record);},
      interrupt(){order.push('interrupt');},close(){order.push('close');}}})})});
  await tick();const probe=JSON.parse(wire.trim().split('\n')[0]!).probe;
  input.write(JSON.stringify({iface:EDGE_IFACE,kind:'link_echo',body_id:BODY,session:SESSION,seq:0,nonce:probe.nonce,clocks:{[CLOCK]:100}})+'\n');
  await tick();return {owner,input,pending,order,seen,get calls(){return calls;},get wire(){return wire;}};
}

test('independent advisory has no sequence, journal or Host call; final original input alone schedules',async t=>{
  const f=await stdio(t,'enabled');const before=f.owner.port.capture().text,ingressBefore=f.wire.split('"type":"ingress"').length;
  f.input.write(JSON.stringify(advisory)+'\n');await tick();
  assert.equal(f.calls,0);assert.equal(f.owner.port.capture().text,before);
  assert.equal(f.wire.includes(advisory.text),false);assert.equal(f.wire.split('"type":"ingress"').length,ingressBefore);
  assert.deepEqual(f.seen.at(-1),advisory);
  f.input.write(JSON.stringify(heard())+'\n');await tick();await tick();
  assert.equal(f.calls,1);const final=f.order.lastIndexOf('after:ADMITTED');
  assert(final>=0&&final<f.order.indexOf('interrupt'));assert(f.order.indexOf('interrupt')<f.order.indexOf('select'));
  assert(f.owner.port.capture().text.includes('Synthetic final correction.'));assert(!f.owner.port.capture().text.includes(advisory.text));
  f.input.end();const result=await f.pending;assert.equal(result.reason,'EOF');assert(f.order.includes('close'));
});

test('default-off and failed optional advisory preserve original formal input and disclose no advisory body',async t=>{
  for(const mode of ['disabled','throw'] as const){const f=await stdio(t,mode);
    f.input.write(JSON.stringify(advisory)+'\n');f.input.write(JSON.stringify(heard())+'\n');await tick();await tick();
    assert.equal(f.calls,1);assert(!f.wire.includes(advisory.text));assert(!f.wire.includes('private error'));
    f.input.end();assert.equal((await f.pending).reason,'EOF');
  }
});

test('original passive LinkEcho bounds do not renew from arrival or survive a changed native link',t=>{
  const customFixture=perception(t),custom=customFixture.owner;
  custom.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:BODY,session:SESSION,seq:0,nonce:custom.probe().nonce,clocks:{[CLOCK]:100}});
  assert.equal(readNativePerceptualClockBounds(custom.port,SESSION,CLOCK,100),null);
  delete customFixture.options.monotonic;
  assert.equal(readNativePerceptualClockBounds(custom.port,SESSION,CLOCK,100),null);
  const nativeFixture=perception(t,true),{owner}=nativeFixture;assert.equal(readNativePerceptualClockBounds(owner.port,SESSION,CLOCK,100),null);
  nativeFixture.options.monotonic=customFixture.mono.sample;
  const connect=(session:string,seq:number)=>owner.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:BODY,session,seq,
    nonce:owner.probe().nonce,clocks:{[CLOCK]:100}});
  assert.equal(connect(SESSION,0).outcome,'ADMITTED');const link=captureNativePerceptualLink(owner.port)!;
  const bounds=readNativePerceptualClockBounds(owner.port,SESSION,CLOCK,100)!;assert(bounds);assert(Object.isFrozen(bounds));
  assert.deepEqual(readNativePerceptualClockBounds(owner.port,SESSION,CLOCK,100),bounds);
  assert.equal(readNativePerceptualClockBounds({...owner.port,capture:()=>owner.port.capture()},SESSION,CLOCK,100),null);
  assert.equal(connect('synthetic-new-session',1).outcome,'ADMITTED');assert.equal(link.current(),false);
  assert.equal(readNativePerceptualClockBounds(owner.port,SESSION,CLOCK,100),null);
});


test('synchronous advisory close reentry returns the original Promise and closes original bindings once',async t=>{
  const {owner}=perception(t);let stops=0,preparationCloses=0,reentered:Promise<void>|undefined;
  const driver=createPerceptualDriver({perception:owner,
    host:{async considerCognitive(request){return {kind:'SELECTED',cycleId:request.requestId,option:'SILENT',delivery:null};}},
    select:()=>({version:1}),close(){stops++;},
    auditoryPreparation:{advisory(){},afterReceive(){},interrupt(){},close(){preparationCloses++;reentered=driver.close();}}});
  const original=driver.close();assert.equal(reentered,original);assert.equal(driver.close(),original);await original;
  assert.equal(stops,1);assert.equal(preparationCloses,1);
});
