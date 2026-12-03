import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { LIVE_NETWORK_FORMAT, LIVE_NETWORK_KINDS, LIVE_NETWORK_LIMITS, loadLiveNetwork } from '../src/affect-live-network.ts';
import type { AffectNativeFact } from '../src/affect-event-input.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { SayCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { bindNativePerceptualAffectContinuous, captureNativeWakingLink, createPerceptualCycle, projectNativeBodyVisualSleep } from '../src/perceptual-cycle.ts';
import { createWakingNativeForecast } from '../src/waking-native-forecast.ts';

// One analytical GRU unit makes a real own_speech event visible in the forecast trace.
function weights() {
  const n = LIVE_NETWORK_LIMITS.inputs;
  const wih = new Array<number>(3*n).fill(0);
  wih[2*n + LIVE_NETWORK_KINDS.indexOf('own_speech')] = 5;
  const bytes = Buffer.from(Float32Array.from([...wih, 0,0,0, 0,0,0, 0,0,0, 60000, 2,0,0, 0,0,0]).buffer);
  const sha = createHash('sha256').update(bytes).digest('hex');
  return loadLiveNetwork({format:LIVE_NETWORK_FORMAT,inputs:n,hidden:1,weightsSha256:sha},bytes,sha);
}

function fixture(t: TestContext) {
  const clock = createManualLiveChoiceClock(100), sent: SayCommand[] = [], facts: AffectNativeFact[] = [];
  const body = 'synthetic-receipt-body', domain = 'synthetic-receipt-clock';
  const owner = createPerceptualCycle({instanceDirectory:mkdtempSync(join(tmpdir(),'waking-forecast-receipt-')),
    journalId:'receipt-test',body:{body_id:body,label:'Synthetic'},clock:clock.sample,monotonic:clock.sample,
    observationVersion:'V2',affectNetwork:'n2',affectEventSink:rows=>facts.push(...rows),
    send(command) { assert.equal(command.kind,'say'); if(command.kind==='say') sent.push(command); return 'handed_over'; }});
  const forecast = createWakingNativeForecast({weights:weights(),wake:()=>captureNativeWakingLink(owner.port)});
  // This port deliberately has no eye, acoustic observation, or value state to lend the forecast.
  const binding = bindNativePerceptualAffectContinuous(owner.port,{
    measurementProfile:'source-sample-v1',wakingForecast:forecast,consume(){},capture(){return null;}
  });
  assert(binding); t.after(()=>{binding.close();owner.close();});
  let seq = 0;
  function connect(session: string) {
    assert.equal(owner.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:body,session,seq:++seq,
      nonce:owner.probe().nonce,clocks:{[domain]:clock.sample()}}).outcome,'ADMITTED');
  }
  function speak(requestId: string) {
    const result=owner.port.commit({requestId,snapshot:owner.port.capture(),selectedOption:'SPEAK',
      action:{kind:'output',option:'SPEAK',utterance:{mode:'SAY',say:requestId}},validateBeforeSend:()=>true});
    const command=sent.at(-1)!;
    assert.deepEqual(result.commands.map(c=>[c.actionId,c.state]),[[command.action,'HANDED_OVER']]);
    return command;
  }
  function settle(command: SayCommand) {
    const packet={iface:EDGE_IFACE,kind:'playback',body_id:body,session:command.session,seq:++seq,
      action:command.action,nonce:command.nonce,played_units:[...command.text].length,total_units:[...command.text].length,
      complete:true,interrupted_by:null,t_start:clock.sample()-.02,t_end:clock.sample(),clock:domain};
    assert.equal(owner.receive(packet).outcome,'ADMITTED');
    assert.equal(owner.receive(packet).outcome,'DUPLICATE');
    const matching=facts.filter(f=>f.kind==='said'&&f.actionId===command.action&&f.nonce===command.nonce);
    assert.equal(matching.length,1);
    assert(matching[0]!.kind==='said'&&matching[0]!.complete);
    assert.equal(matching[0]!.session,command.session);
    const output=JSON.parse(owner.port.capture().text).now.your_output;
    assert(output.some((row:{you_said?:string})=>row.you_said===command.text));
  }
  const cut=()=>binding.read(owner.port.capture())?.forecastCut;
  return {clock,sent,owner,forecast,connect,speak,settle,cut};
}

for (const crossing of ['sleep', 'connection'] as const) {
  test('a delayed playback still settles its own action across '+crossing+' and only a new awake action enters the forecast', t=>{
    const f=fixture(t); f.connect('session-one');
    const first=f.speak('seed-current-wake'); f.clock.advanceTo(100.1); f.settle(first);
    const original=f.cut(); assert.equal(f.forecast.resolve(original).eventCount,1);
    assert.equal(f.forecast.resolve(original).status,'applied');
    const old=f.speak('sent-before-boundary');
    f.clock.advanceTo(100.25);
    if(crossing==='sleep') {
      projectNativeBodyVisualSleep(f.owner.port,true); assert.equal(f.forecast.resolve(original).status,'unavailable');
      f.clock.advanceTo(100.5); projectNativeBodyVisualSleep(f.owner.port,false);
    } else {
      f.connect('session-two');
      f.clock.advanceTo(100.5);
    }
    assert.equal(f.forecast.resolve(original).status,'unavailable');
    const awake=f.cut(); assert.equal(f.forecast.resolve(awake).status,'at-rest');
    assert.equal(f.forecast.resolve(awake).eventCount,0);
    // Its physical playback could finish after waking. The original command still belongs to the old owner.
    f.clock.advanceTo(100.6); f.settle(old);
    const afterOld=f.forecast.resolve(f.cut());
    assert.deepEqual({status:afterOld.status,events:afterOld.eventCount},{status:'at-rest',events:0});
    const fresh=f.speak('sent-in-current-wake'); f.clock.advanceTo(100.9); f.settle(fresh);
    const final=f.forecast.resolve(f.cut());
    assert.equal(final.status,'applied'); assert.equal(final.eventCount,1);
    assert.equal(f.forecast.resolve(awake).eventCount,0);
    assert.deepEqual(f.sent.map(c=>c.text),['seed-current-wake','sent-before-boundary','sent-in-current-wake']);
  });
}
