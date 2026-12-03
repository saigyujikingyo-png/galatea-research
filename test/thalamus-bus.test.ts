import assert from 'node:assert/strict';
import test from 'node:test';
import {encodeThalamus,decodeThalamus,createThalamusReceiver,linearProbe} from '../src/thalamus-bus.ts';
import type {ThalamusPacket} from '../src/thalamus-bus.ts';
import {createThalamicSpeech} from '../src/thalamic-speech.ts';
import type {LatentFrame,LatentSpeechSource} from '../src/latent-speech.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type {SayCommand,PlaybackRecord} from '../src/edge-percept-contract.ts';

const base:ThalamusPacket={channel:'turn',status:'fresh',adapter:3,clock_domain:83n,seq:1n,turn:8n,revision:2n,
  edge_elapsed_ms:4.5,values:new Float32Array([1,0,0,0,0,0,0,0])};
test('fixed binary envelope, sequence rejection, adapter mismatch and local-domain freshness',()=>{
  let now=954000,log='',probes=0;
  const observe=linearProbe({turn:[1,0,0,0,0,0,0,0]},l=>{log+=l;});
  const rx=createThalamusReceiver('edge',83n,{turn:3},()=>now,p=>{probes++;observe(p);p.values[0]=999;});
  const b=encodeThalamus(base);assert.equal(b.length,88);assert.equal(Buffer.from(b.slice(0,4)).toString(),'THL1');
  assert.equal(rx.receive(b),true);now+=11;assert.equal(rx.read('turn')?.sinceReceiptMs,11);assert.equal(rx.read('turn')?.packet.values[0],1);
  assert.equal(rx.receive(b),false);assert.equal(probes,1);assert.equal(JSON.parse(log).score,1);
  for(const bad of [encodeThalamus({...base,adapter:2}),encodeThalamus({...base,clock_domain:82n}),b.subarray(1)])assert.throws(()=>rx.receive(bad));
  for(const off of [7,14,52]){const copy=b.slice();copy[off]=42;assert.throws(()=>decodeThalamus(copy));}
});
test('offline, open but empty and stale make different inputs at the actual pre-decode boundary',async()=>{
  const receiver=createThalamusReceiver('edge',83n,{spatial:3,execution:3},()=>12000,undefined,0);
  const down:Uint8Array[]=[];
  const weight=Array.from({length:10},()=>Array<number>(12).fill(0));
  weight[0]![8]=-.7;weight[0]![9]=.1;weight[0]![11]=-.2;weight[0]![0]=1;
  const turn={turn:8n,revision:2n};
  const bridge=createThalamicSpeech({edge:receiver,coreDomain:91n,adapter:3,projections:[{channel:'spatial',maxAgeMs:60,weight}],
    turnFor:()=>turn,sendVector:b=>down.push(b)});
  const source=bridge.bind({async generate(req,emit){
    req.validateBeforeSend();const row=req.controlBias!.slice();emit({kind:'readout',values:row});return '';
  }});
  const inputs:number[]=[];
  for(const [idx,status] of (['offline','empty','stale','fresh'] as const).entries()){
    const values=new Float32Array(8);if(status==='fresh')values[0]=1;
    receiver.receive(encodeThalamus({...base,channel:'spatial',status,seq:BigInt(idx+1),values}));
    await source.generate({requestId:'unit',messages:[],signal:new AbortController().signal,validateBeforeSend:()=>true},(f:LatentFrame)=>{
      if(f.kind==='readout')inputs.push(f.values[0]!);
    });
  }
  assert.deepEqual(inputs.map(x=>Math.round(x*10)),[-7,1,-2,10]);
  const cmd={kind:'say',action:'synthetic-action',nonce:'synthetic-nonce',text:'陆琪107'} as SayCommand;
  assert.equal(bridge.sent(cmd,turn,'unit'),false);
  assert.equal(down.length,0);
});

test('extreme feedback is bounded only on the readout residual and a nonfinite sample is never committed',async()=>{
  const rx=createThalamusReceiver('edge',83n,{body:3},()=>1750,undefined,0);
  const weights=Array.from({length:10},()=>Array<number>(10).fill(100));
  const bridge=createThalamicSpeech({edge:rx,coreDomain:91n,adapter:3,feedbackNormLimit:.75,
    turnFor:()=>({turn:8n,revision:2n}),sendVector:()=>{},projections:[{channel:'body',maxAgeMs:90,weight:weights}]});
  const original=new Float32Array(6).fill(1e4);
  rx.receive(encodeThalamus({...base,channel:'body',values:original}));
  const source=bridge.bind({async generate(req){assert(req.controlBias);const norm=Math.hypot(...req.controlBias);
    assert(Math.abs(norm-.75)<1e-6);return '';}});
  await source.generate({requestId:'pressure',messages:[],signal:new AbortController().signal,validateBeforeSend:()=>true},()=>{});
  const wire=encodeThalamus({...base,channel:'body',seq:2n,values:original});
  new DataView(wire.buffer,wire.byteOffset).setFloat32(56,NaN,true);
  assert.throws(()=>rx.receive(wire));
  assert.equal(rx.read('body')?.packet.seq,1n);
  assert.deepEqual(rx.read('body')?.packet.values,original);
});

const activeTurn={turn:42n,revision:3n};
const nativeSession={body_id:'synthetic-edge',session:'original-session'};
const request=(requestId:string)=>({requestId,messages:[],signal:new AbortController().signal,validateBeforeSend:()=>true});
function command(id:string,text='hello'):SayCommand {
  return {iface:EDGE_IFACE,kind:'say',...nativeSession,action:id,nonce:'1'.repeat(32),text,lang:null};
}
function nativeReceipt(id:string,seq:number):PlaybackRecord {
  return {iface:EDGE_IFACE,kind:'playback',...nativeSession,seq,action:id,nonce:'1'.repeat(32),played_units:3,total_units:5,
    complete:false,interrupted_by:'stopped',t_start:1,t_end:2,clock:'edge-mono'};
}
function execution(seq:number) {
  return encodeThalamus({channel:'execution_ref',status:'fresh',adapter:1,clock_domain:9n,seq:BigInt(seq)+1n,
    ...activeTurn,edge_elapsed_ms:15.625,values:new Float32Array([3,5,0,0])});
}
const spokenRow=[1,0,0,0,0,0,0,0,0,0];
const spokenSource:LatentSpeechSource={async generate(_request,receive) {
  receive({kind:'readout',values:spokenRow});
  receive({kind:'clause',text:'hello'});
  return 'hello';
}};

test('freshness uses both age bounds, ages empty observations, and detects a backwards read',async()=>{
  let now=0;
  const w=Array.from({length:10},()=>Array<number>(12).fill(0));
  w[0]![0]=1; w[0]![9]=.25; w[0]![11]=-.5;
  for (const bound of [undefined,10] as const) {
    now=0;
    const rx=createThalamusReceiver('edge',83n,{spatial:3},()=>now,undefined,bound);
    const b=createThalamicSpeech({edge:rx,coreDomain:1n,adapter:3,turnFor:()=>({turn:base.turn,revision:base.revision}),
      sendVector(){},projections:[{channel:'spatial',maxAgeMs:50,weight:w}]});
    let observed=99;
    const source=b.bind({async generate(input){observed=input.controlBias![0]!;return '';}});
    const read=async (t:number)=>{now=t;await source.generate(request('age'),()=>{});return observed;};
    rx.receive(encodeThalamus({...base,channel:'spatial',edge_elapsed_ms:5}));
    const sample=rx.read('spatial')!;
    assert.equal(sample.ageLowerBoundMs,5);
    assert.equal(sample.ageUpperBoundMs,bound===undefined ? null : 15);
    assert.equal(await read(0),bound===undefined ? 0 : 1);
    assert.equal(await read(40),0);
    assert.equal(await read(46),-.5);
    rx.receive(encodeThalamus({...base,channel:'spatial',seq:2n,status:'empty',edge_elapsed_ms:0,values:new Float32Array(8)}));
    assert.equal(await read(46),bound===undefined ? 0 : .25);
    assert.equal(await read(106),-.5);
    now=54;
    assert.throws(()=>rx.read('spatial'));
    assert.equal(await read(54),0);
  }
});

test('the execution reference uses the original safe integer and admits distinct reordered receipts only once',()=>{
  const fixture='54484c31010a02000100000004000000090000000000000025000000000000002a00000000000000030000000000000000007a4110000000000040400000a0400000000000000000';
  assert.equal(Buffer.from(execution(36)).toString('hex'),fixture);
  const rx=createThalamusReceiver('edge',9n,{execution_ref:1},()=>0);
  assert(rx.receive(execution(37)));
  assert(rx.receive(execution(36)));
  assert.equal(rx.receive(execution(36)),false);
  assert.equal(rx.read('execution_ref')!.packet.seq,38n);
  assert.equal(rx.executionRef(36)?.seq,37n);
  assert(rx.receive(execution(Number.MAX_SAFE_INTEGER)));
  assert.equal(rx.executionRef(Number.MAX_SAFE_INTEGER)?.seq,1n<<53n);
  assert.equal(rx.receive(execution(37)),false);
  assert.equal(rx.executionRef(36),null);
  const original=decodeThalamus(execution(36));
  for (const changes of [{seq:(1n<<53n)+1n},{turn:0n},{status:'stale' as const},
      ...[[3.5,5,0,0],[6,5,0,0],[3,5,1,0],[3,5,0,9],[0,0,1,0],[1,65537,0,0]].map(v=>({values:Float32Array.from(v)}))]) {
    assert.throws(()=>encodeThalamus({...original,...changes}));
  }
  const corrupt=execution(36);new DataView(corrupt.buffer).setFloat32(68,1,true);
  assert.throws(()=>decodeThalamus(corrupt));
});

test('native action, request, first clause and session bind one sent row; old and reordered vectors cannot cross-settle',async()=>{
  const rx=createThalamusReceiver('edge',9n,{execution:1,execution_ref:1},()=>10);
  const down:Uint8Array[]=[];
  const bridge=createThalamicSpeech({edge:rx,coreDomain:12n,adapter:1,executionSource:nativeSession,
    turnFor:()=>activeTurn,sendVector:bytes=>down.push(bytes),projections:[]});
  const source=bridge.bind(spokenSource);
  for (const id of ['first','second','third']) {
    const cmd=command(id);
    await source.generate(request(id),f=>{
      if(f.kind!=='clause')return;
      assert.equal(bridge.sent(cmd,activeTurn),false);
      assert.equal(bridge.sent(cmd,activeTurn,'different-request'),false);
      assert.equal(bridge.sent({...cmd,text:'other'},activeTurn,id),false);
      assert.equal(bridge.sent({...cmd,session:'foreign'},activeTurn,id),false);
      assert.equal(bridge.sent(cmd,{...activeTurn,revision:4n},id),false);
      assert(bridge.sent(cmd,activeTurn,id));
      assert.equal(bridge.sent(cmd,activeTurn,id),false);
    });
    assert.equal(bridge.sent(cmd,activeTurn,id),false);
  }
  assert.equal(down.length,3);
  assert.equal(decodeThalamus(down[0]!).channel,'intent');
  assert.equal(decodeThalamus(down[0]!).edge_elapsed_ms,null);
  rx.receive(encodeThalamus({...decodeThalamus(execution(36)),channel:'execution'}));
  assert.equal(bridge.acknowledge(nativeReceipt('first',36)),null);
  assert(rx.receive(execution(37)));
  const second=nativeReceipt('second',37);
  assert.equal(bridge.acknowledge({...second,session:'foreign'}),null);
  assert.equal(bridge.acknowledge({...second,nonce:'2'.repeat(32)}),null);
  assert.equal(bridge.acknowledge(second)?.action,'second');
  assert.equal(bridge.acknowledge(second),null);
  assert.equal(bridge.reconcileExecution(36),null);
  assert(rx.receive(execution(36)));
  const original=bridge.reconcileExecution(36)!;
  assert.deepEqual(original.source,{...nativeSession,seq:36});
  assert.equal(original.action,'first');
  assert.equal(original.playedUnits,3);
  assert.equal(bridge.reconcileExecution(36),null);
  assert.equal(bridge.acknowledge(nativeReceipt('third',38)),null);
});

test('optional loss, overflow and capacity preserve the original physical witness or a known preflight refusal',async()=>{
  let invalidTurn=false, throwOnSend=false, vectors=0;
  const rx=createThalamusReceiver('edge',83n,{spatial:3},()=>0,undefined,0);
  const w=Array.from({length:10},()=>Array<number>(12).fill(Number.MAX_VALUE));
  rx.receive(encodeThalamus({...base,channel:'spatial',turn:42n,revision:3n,values:new Float32Array(8).fill(2)}));
  const b=createThalamicSpeech({edge:rx,coreDomain:12n,adapter:3,executionSource:nativeSession,
    turnFor(){if(invalidTurn)throw Error('owner lookup');return activeTurn;},
    sendVector(){vectors++;if(throwOnSend)throw Error('observation unavailable');},
    projections:[{channel:'spatial',maxAgeMs:100,weight:w}]});
  const witness=Promise.resolve('hello');
  let calls=0, lastFrame:((f:LatentFrame)=>void)|null=null;
  const source=b.bind({generate(r,f){
    calls++;lastFrame=f;assert.deepEqual(r.controlBias,Array(10).fill(0));
    f({kind:'readout',values:spokenRow});f({kind:'clause',text:'hello'});
    return witness;
  }});
  for(let i=0;i<130;i++) {
    const id=String(i);
    throwOnSend=i===129;
    const got=source.generate(request(id),f=>{if(f.kind==='clause')assert.equal(b.sent(command(id),activeTurn,id),!throwOnSend);});
    assert.equal(got,witness);
    await got;
  }
  assert.equal(vectors,130);
  assert.equal(calls,130);
  const afterSettlement=lastFrame as unknown as (f:LatentFrame)=>void;
  assert.throws(()=>afterSettlement({kind:'readout',values:spokenRow}),/WITHDRAWN_VECTOR_TURN/);
  invalidTurn=true;
  const refused=source.generate(request('no-owner'),()=>{});
  assert.equal(Object.getPrototypeOf(refused),Promise.prototype);
  await assert.rejects(refused,/owner lookup/);
  assert.equal(calls,130);
  invalidTurn=false;
  const thrown=Error('physical ownership unknown');
  assert.throws(()=>b.bind({generate(){throw thrown;}}).generate(request('real-throw'),()=>{}),e=>e===thrown);
  const malformed=Object.freeze({then(){throw Error('do not assimilate');}}) as unknown as Promise<string>;
  assert.equal(b.bind({generate(){return malformed;}}).generate(request('real-malformed'),()=>{}),malformed);
});

test('a rejected, silent, superseded or withdrawn request leaves no claim for another SAY',async()=>{
  const rx=createThalamusReceiver('edge',9n,{},()=>0);
  const b=createThalamicSpeech({edge:rx,coreDomain:12n,adapter:1,turnFor:()=>activeTurn,sendVector(){assert.fail();},projections:[]});
  const cause=Error('producer failed');
  const reject=b.bind({generate(_r,f){f({kind:'readout',values:spokenRow});return Promise.reject(cause);}});
  await assert.rejects(reject.generate(request('failed'),()=>{}),e=>e===cause);
  assert.equal(b.sent(command('next'),activeTurn,'failed'),false);
  const quiet=b.bind({async generate(_r,f){f({kind:'readout',values:[0,0,1,0,0,0,0,0,0,0]});return '';}});
  await quiet.generate(request('quiet'),()=>{});
  assert.equal(b.sent(command('next'),activeTurn,'quiet'),false);
  let resolve!: (value:string)=>void;
  const first=new Promise<string>(done=>{resolve=done;});
  let delayed!: (f:LatentFrame)=>void;
  const held=b.bind({generate(_r,f){delayed=f;f({kind:'readout',values:spokenRow});return first;}});
  const pending=held.generate(request('old'),()=>{});
  await quiet.generate(request('same-turn-new'),()=>{});
  assert.throws(()=>delayed({kind:'clause',text:'hello'}),/WITHDRAWN_VECTOR_TURN/);
  resolve('');await pending;
  const aborted=held.generate(request('withdrawn'),()=>{});
  b.withdraw(activeTurn);
  assert.throws(()=>delayed({kind:'clause',text:'hello'}),/WITHDRAWN_VECTOR_TURN/);
  await aborted;
});

test('a refused preflight cannot withdraw an admitted request in the same bridge',async()=>{
  const rx=createThalamusReceiver('edge',9n,{},()=>0);
  const b=createThalamicSpeech({edge:rx,coreDomain:12n,adapter:1,turnFor:id=>id==='absent'?null:activeTurn,
    sendVector(){},projections:[]});
  let emit!: (f:LatentFrame)=>void, finish!: (value:string)=>void;
  const complete=new Promise<string>(done=>{finish=done;});
  const source=b.bind({generate(_r,f){emit=f;return complete;}});
  let sent=false;
  const admitted=source.generate(request('active'),f=>{
    if(f.kind==='clause')sent=b.sent(command('active'),activeTurn,'active');
  });
  await assert.rejects(source.generate(request('absent'),()=>{}),/UNKNOWN_VECTOR_TURN/);
  emit({kind:'readout',values:spokenRow});
  emit({kind:'clause',text:'hello'});
  assert(sent);
  finish('hello');await admitted;
});
