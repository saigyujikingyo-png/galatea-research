import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { loadWakingAffectProfile } from '../examples/cp1-waking-affect-profile.ts';
import { createExpressionHabituation, expressionCoordinates, fitExpressionDirections, readAffectExpression } from '../src/affect-expression-directions.ts';
import { loadLiveNetwork, readLiveNetwork, startLiveNetwork } from '../src/affect-live-network.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { bindNativePerceptualAffectContinuous, createPerceptualCycle, captureNativeWakingLink } from '../src/perceptual-cycle.ts';
import { createWakingNativeForecast } from '../src/waking-native-forecast.ts';

function weights(active = true) {
  const h = 3, w = new Float32Array(3*h*20 + 3*h*h + 6*h + h + 3*h + 3);
  if (active) { w[2*h*20] = 1.25; w[(2*h+1)*20+3] = 1.5; w[(2*h+2)*20+6] = 1; }
  w.fill(32000, 3*h*20 + 3*h*h + 6*h, 3*h*20 + 3*h*h + 7*h);
  const bytes = new Uint8Array(w.buffer), hash = createHash('sha256').update(bytes).digest('hex');
  return loadLiveNetwork({ format: 'affect-live-n1', hidden: h, inputs: 20, weightsSha256: hash }, bytes, hash);
}

test('two signed learned contrasts unmix and return to rest on the original time base', () => {
  const w = weights(), basis = fitExpressionDirections(w); assert(basis);
  const mixture = basis.addressed.map((a,i) => .65*a - .33*basis.interrupted[i]!);
  const [a,i] = expressionCoordinates(basis, mixture);
  assert(Math.abs(a-.65)<1e-8 && Math.abs(i+.33)<1e-8);
  const rest = startLiveNetwork(w, 0); assert.equal(readAffectExpression(basis, rest, 0), undefined);
  const moved = readLiveNetwork(w, rest, 5000, [{kind: 'addressed',tMs:5000}]).session;
  const live = readAffectExpression(basis, moved, 5000); assert(live && live.energy! > 0);
  assert.equal(readAffectExpression(basis, moved, 4999), undefined);
  assert.equal(readAffectExpression(basis, moved, 605000), undefined);
  assert.equal(fitExpressionDirections(weights(false)), null);
});

test('repetition is stimulus-specific, new arousal recovers and self output cannot start voice expression', () => {
  const trace = createExpressionHabituation();
  const first = trace.observe([{kind:'partner_arousal',tMs:1000,values:{arousal:.1}}]);
  let repeat = first;
  for (let i=2;i<=8;i++) repeat=trace.observe([{kind:'partner_arousal',tMs:i*1000,values:{arousal:.1}}]);
  assert(repeat < first/2);
  assert.equal(trace.observe([{kind:'own_speech',tMs:8500}]), repeat);
  assert(trace.observe([{kind:'partner_arousal',tMs:9000,values:{arousal:1}}]) > repeat);
  assert.equal(trace.observe([{kind:'startle',tMs:9500}]), 1);
  assert(trace.observe([{kind:'partner_arousal',tMs:240000,values:{arousal:.1}}]) > .99);
  let linked=true;
  const forecast=createWakingNativeForecast({weights:weights(), expressionDirections:true,
    wake:()=>({sinceMs:0,generation:1,current:()=>linked})});
  forecast.consume({asOfMs:100,events:[{kind:'own_speech',tMs:100}],overflow:false});
  assert.equal(forecast.capture(100)?.expression, undefined);
  forecast.consume({asOfMs:200,events:[{kind:'addressed',tMs:200}],overflow:false});
  const cut=forecast.capture(200);assert(cut);assert(cut.expression?.(200));
  linked=false;assert.equal(cut.expression?.(300),undefined);
});

test('normal SAY uses the captured state, keeps explicit voice and text, and writes no prosody in control', t => {
  function run(enabled:boolean, explicit:boolean, network = weights()) {
    const clock = createManualLiveChoiceClock(1000), sent:EffectorCommand[] = [];
    const body = { body_id: 'expression-body', label:'Synthetic body' };
    const owner = createPerceptualCycle({ instanceDirectory:mkdtempSync(join(tmpdir(),'expression-')),
      journalId:'test', body, observationVersion:'V2', affectNetwork:'n2',
      clock:clock.sample, monotonic:clock.sample, send: c => { sent.push(c); return 'not_sent'; } });
    t.after(()=>owner.close());
    const forecast = createWakingNativeForecast({weights:network, wake:()=>captureNativeWakingLink(owner.port),
      ...(enabled ? {expressionDirections:true as const} : {})});
    const binding=bindNativePerceptualAffectContinuous(owner.port,{capture:()=>null, consume:()=>{}, wakingForecast:forecast});
    assert(binding); t.after(()=>binding.close());
    const session='expression-synthetic', n=owner.probe().nonce;
    assert.equal(owner.receive({iface:EDGE_IFACE,kind:'link_echo',body_id:body.body_id,session,seq:1,
      clocks:{edge:100},nonce:n}).outcome,'ADMITTED');
    owner.port.capture();
    clock.advanceTo(1001);
    assert.equal(owner.receive({iface:EDGE_IFACE,kind:'observed',sense:'mic',body_id:body.body_id,session,seq:2,
      artifact:{asr:'synthetic'},label_ns:'synthetic',calib:{},clock:'edge',clock_unc:0,t_start:100.5,t_end:101,
      valid_until:null,stage:'final',segment:1,content:'Synthetic greeting.',confidence:1,alternatives:[],lang:'en',
      affect_other:null,events:[],track_id:null,speaker_hyp:null,addressed:{value:'to_her',confidence:1},
      retain:'text',self_output:false,raw_ref:null}).outcome,'ADMITTED');
    const snapshot=owner.port.capture();
    owner.port.commit({requestId:'expression-test',snapshot,validateBeforeSend:()=>true,
      action:{kind:'output',option:'SPEAK',utterance:{mode:'SAY',say:'The same sentence.',lang:'en',
        ...(explicit ? {prosody:{energy:-.35}} : {})}}});
    const say=sent.find(x=>x.kind==='say'); assert(say?.kind==='say'); assert.equal(say.text,'The same sentence.');
    return say.prosody;
  }
  assert.equal(run(false,false),undefined);
  assert(run(true,false)?.energy! > 0);
  assert.deepEqual(run(true,true),{energy:-.35});
  const path=process.env.WAKING_FIELD09_SPEC;
  if (path) {
    const active=loadWakingAffectProfile({...JSON.parse(readFileSync(path,'utf8')),expressionDirections:true});
    assert.equal(active.spec.expressionDirections,true); assert(active.nativeForecast);
    assert.equal(run(false,false,active.nativeForecast),undefined);
    const voice=run(true,false,active.nativeForecast); assert(voice); assert(voice.energy! > 0);
    assert.deepEqual(run(true,true,active.nativeForecast),{energy:-.35});
    t.diagnostic('same supervised waking weights, normal SAY: '+JSON.stringify(voice));
  }
});
