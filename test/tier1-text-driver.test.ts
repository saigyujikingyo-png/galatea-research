import assert from 'node:assert/strict';
import { EventEmitter } from 'node:events';
import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:https';
import { join } from 'node:path';
import { PassThrough } from 'node:stream';
import type { ChildProcess } from 'node:child_process';
import { spawn, spawnSync } from 'node:child_process';
import type { AddressInfo } from 'node:net';
import { test } from 'node:test';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createTier1Driver, TIER1_LIMITS } from '../src/tier1-text-driver.ts';
import type { Tier1Dependencies, Tier1Plan, Tier1Receipt } from '../src/tier1-text-driver.ts';
import { superviseTier1 } from '../scripts/tier1-text-driver.ts';
import { admission, encodeKeys, tick, until } from './fixtures/text-instance-launcher-child.ts';
import { SOURCE_ROOT, envelope, fixture, response, vllmEnvelope } from './fixtures/tier1-text-driver-fixture.ts';
import { TLS_A } from './fixtures/tier1-generation-tls-material.ts';

test('Tier1 actual HTTP and TLS launcher: vLLM null fields and annotations admit one ENTER or REST', async t => {
  for (const choice of ['ENTER','REST']) await t.test(choice,async t => {
    const requests:Array<{ method:string|undefined; url:string|undefined; body:unknown }> = [];
    const server = createServer({ key:TLS_A.key,cert:TLS_A.certificate },async (request,reply) => {
      const parts:Buffer[] = []; for await (const chunk of request) parts.push(Buffer.from(chunk));
      requests.push({ method:request.method,url:request.url,body:JSON.parse(Buffer.concat(parts).toString('utf8')) as unknown });
      reply.writeHead(200,{ 'Content-Type':'application/json' }); reply.end(vllmEnvelope(choice));
    });
    await new Promise<void>(resolve => server.listen(0,'127.0.0.1',resolve));
    t.after(() => new Promise<void>(resolve => server.close(() => resolve())));
    const f = await fixture(), port = (server.address() as AddressInfo).port;
    const p = { ...f.plan,model:{ ...f.plan.model,endpoint:'https://127.0.0.1:' + port + '/v1/chat/completions' } };
    const driver = createTier1Driver(f.input(p),{ memory:admission() });
    t.after(() => driver.stop());
    const first = driver.start(); assert.equal(driver.start(),first);
    const report = await first;
    assert.equal(report.verdict,'PASS',JSON.stringify(report));
    assert.equal(report.hostTerminal?.choice,choice);
    assert.deepEqual(report.counts,{ E:0,G:1,S:1,considerCalls:1,fetchDelegationsN:1,offers:0 });
    assert.deepEqual(report.callsConsumed,{ before:0,after:1 });
    assert.equal(report.durableReservedForRequest,'UNKNOWN');
    assert.equal(report.backendEvidence,'NOT_VERIFIED');
    assert.equal(report.deviceIdentity,'NOT_VERIFIED_BY_DRIVER');
    assert.equal(report.before?.live.state,'AWAY'); assert.equal(report.before?.live.lastCycle,null);
    assert.equal(report.after?.state,'CLOSED'); assert.equal(report.after?.live.actualPending,false);
    assert.equal(report.raw?.eofObserved,true); assert.equal(report.raw?.cancelState,'NOT_REQUESTED');
    assert.equal(report.raw?.outcome,'ACCEPTED'); assert.equal(report.raw?.settled,true);
    assert.equal(report.raw?.vendorPresent,0x1ff); assert.equal(report.raw?.vendorNonNull,0);
    assert.equal(report.raw?.usageUnverified,true); assert.equal(report.raw?.completionTokens,4);
    assert.equal(driver.start(),first); assert.equal(requests.length,1);
    assert.equal(requests[0]!.method,'POST'); assert.equal(requests[0]!.url,'/v1/chat/completions');
    const body = requests[0]!.body as Record<string,unknown>;
    assert.equal(body.model,p.model.alias); assert.equal(body.max_tokens,256);
    assert.equal(body.temperature,1); assert.equal(body.top_p,0.95); assert.equal(body.stream,false);
    assert.deepEqual(body.chat_template_kwargs,{ enable_thinking:false,medium_effort:false });
    assert(!JSON.stringify(report).includes('synthetic-unverified-label'));
    assert(!JSON.stringify(report).includes('synthetic-tier1-hidden-reasoning'));
  });
});

test('Tier1 actual HTTP and TLS launcher: vLLM unknown/null and non-null vendor fields reject once', async t => {
  for (const fault of ['UNKNOWN_NULL_FIELD','NON_NULL_VENDOR'] as const) await t.test(fault,async t => {
    const body = JSON.parse(vllmEnvelope()) as Record<string,unknown>;
    if (fault === 'UNKNOWN_NULL_FIELD') body.synthetic_unknown_vllm_field = null;
    else (body.choices as Array<Record<string,unknown>>)[0]!.stop_reason = 0;
    const requests:Array<{ method:string|undefined; url:string|undefined }> = [];
    const server = createServer({ key:TLS_A.key,cert:TLS_A.certificate },async (request,reply) => {
      for await (const _chunk of request) { /* Consume the original request before replying. */ }
      requests.push({ method:request.method,url:request.url });
      reply.writeHead(200,{ 'Content-Type':'application/json' }); reply.end(JSON.stringify(body));
    });
    await new Promise<void>(resolve => server.listen(0,'127.0.0.1',resolve));
    t.after(() => new Promise<void>(resolve => server.close(() => resolve())));
    const f = await fixture(), port = (server.address() as AddressInfo).port;
    const p = { ...f.plan,model:{ ...f.plan.model,endpoint:'https://127.0.0.1:' + port + '/v1/chat/completions' } };
    const driver = createTier1Driver(f.input(p),{ memory:admission() });
    t.after(() => driver.stop());
    const first = driver.start(); assert.equal(driver.start(),first);
    const report = await first;
    assert.equal(report.verdict,'FAIL',JSON.stringify(report));
    assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.equal(report.hostTerminalObservation,'OBSERVED');
    assert.deepEqual(report.counts,{ E:0,G:1,S:1,considerCalls:1,fetchDelegationsN:1,offers:0 });
    assert.deepEqual(report.callsConsumed,{ before:0,after:1 });
    assert.equal(report.durableReservedForRequest,'UNKNOWN');
    assert.equal(report.raw?.httpStatus,200); assert.equal(report.raw?.json,'PARSED');
    assert.equal(report.raw?.outcome,'REJECTED');
    assert.equal(report.raw?.failureStage,fault === 'UNKNOWN_NULL_FIELD' ? 'ENVELOPE' : 'CHOICE');
    assert.equal(report.raw?.vendorPresent,0x1ff);
    assert.equal(report.raw?.vendorNonNull,fault === 'NON_NULL_VENDOR' ? 0x40 : 0);
    assert.equal(report.raw?.eofObserved,true); assert.equal(report.raw?.settled,true);
    assert.equal(report.raw?.abortObserved,false); assert.equal(report.raw?.cancelState,'FULFILLED');
    assert.notEqual(report.close,null); assert.equal(report.after?.state,'CLOSED');
    assert.equal(report.after?.live.actualPending,false); assert.equal(report.after?.live.logicalPending,false);
    assert.equal(driver.start(),first); assert.equal(await driver.start(),report);
    assert.deepEqual(requests,[{ method:'POST',url:'/v1/chat/completions' }]);
    assert(!JSON.stringify(report).includes('synthetic-tier1-hidden-reasoning'));
  });
});

test('Tier1 requires fresh, hash-bound owner evidence before any vault or fetch',async t => {
  for (const fault of ['MISSING','EXPIRED','FUTURE','WRONG_OWNER','GENERATION_REBIND','PROOF_BYTES','SOURCE_BYTES','HIDDEN_REFS','INPUT_ROUTE']) {
    await t.test(fault,async () => {
      const f = await fixture(); let p = f.plan, e = f.evidence, n = 0;
      if (fault === 'MISSING') e = { ...e,proofs:e.proofs.slice(1) };
      if (fault === 'EXPIRED') e = { ...e,expiresAtMs:Date.now()-1 };
      if (fault === 'FUTURE') e = { ...e,observedAtMs:Date.now()+10_000 };
      if (fault === 'WRONG_OWNER') e = { ...e,ownerRequestId:'synthetic-other-owner' };
      if (fault === 'GENERATION_REBIND') writeFileSync(e.generationFence.path,'SYNTHETIC generation B');
      if (fault === 'PROOF_BYTES') writeFileSync(e.proofs[0]!.path,'SYNTHETIC changed identity proof');
      if (fault === 'SOURCE_BYTES') p = { ...p,source:{ ...p.source,codeSha256:'0'.repeat(64) } };
      if (fault === 'HIDDEN_REFS') p = { ...p,choice:{ refs:[{ id:'synthetic-hidden' }] } } as Tier1Plan;
      if (fault === 'INPUT_ROUTE') p = { ...p,runtime:{ ...p.runtime,takeInput:true } } as Tier1Plan;
      const report = await createTier1Driver(f.input(p,e),{ memory:admission(),fetch:async () => { n++; return response(); } }).start();
      assert.equal(report.verdict,'NOT_RUN',JSON.stringify(report)); assert.equal(report.counts.G,0); assert.equal(n,0);
      assert.equal(report.counts.fetchDelegationsN,0); assert.equal(report.hostTerminalObservation,'NOT_OBSERVED');
      assert.equal(existsSync(join(f.directory,'vault')),false);
    });
  }
});

test('Tier1 final fetch fence preserves a consumed reservation when generation changes',async () => {
  const f = await fixture(); let n = 0;
  const driver = createTier1Driver(f.input(),{ memory:admission(),fetch:async () => { n++; return response(); },
    observe:r => { if (r.phase === 'CHOOSING') writeFileSync(f.evidence.generationFence.path,'SYNTHETIC generation B'); } });
  const report = await driver.start();
  assert.equal(report.verdict,'INCONCLUSIVE'); assert.equal(report.hostTerminal?.kind,'UNKNOWN');
  assert.equal(report.counts.fetchDelegationsN,0); assert.equal(n,0); assert.equal(report.callsConsumed.after,1);
  assert.equal(report.counts.S,0); assert.equal(report.counts.considerCalls,1);
  assert.equal(report.raw?.fetchStarted,true); assert.equal(report.durableReservedForRequest,'UNKNOWN');
  assert.equal(driver.start(),driver.start());
});

test('Tier1 post-gate proof checks retain the original host-clock send deadline',async t => {
  // processClock is captured when the native modules load. A fresh test process
  // controls that clock before import, while the independent driver stage clock
  // stays at zero. No production clock injection or deadline change is exposed.
  const script = `
    import { performance } from 'node:perf_hooks';
    import { pathToFileURL } from 'node:url';
    import { join } from 'node:path';
    const [root,amount,point] = process.argv.slice(1);
    const nativeNow = performance.now.bind(performance);
    let offset = 0;
    Object.defineProperty(performance,'now',{ configurable:true,value:() => nativeNow()+offset });
    const { createTier1Driver } = await import(pathToFileURL(join(root,'src/tier1-text-driver.ts')).href);
    const { processClock } = await import(pathToFileURL(join(root,'src/passive-time.ts')).href);
    const { fixture,response } = await import(pathToFileURL(join(root,'test/fixtures/tier1-text-driver-fixture.ts')).href);
    const { admission } = await import(pathToFileURL(join(root,'test/fixtures/text-instance-launcher-child.ts')).href);
    const f = await fixture();
    let driver, checks = 0, jumped = false, n = 0, choiceAt = null, ageAtFetch = null, abortedAtFetch = null;
    driver = createTier1Driver(f.input(),{
      memory:admission(),monotonic:() => 0,
      wall:() => {
        if (!jumped && driver?.snapshot().raw?.stage === 'FETCH' && ++checks === Number(point)) {
          offset += Number(amount); jumped = true;
        }
        return Date.now();
      },
      observe:r => { if (r.phase === 'CHOOSING' && choiceAt === null) choiceAt = processClock(); },
      fetch:async (_url,init) => {
        n++; ageAtFetch = processClock()-choiceAt; abortedAtFetch = init.signal.aborted; return response();
      },
    });
    const receipt = await driver.start();
    console.log(JSON.stringify({ jumped,checks,n,ageAtFetch,abortedAtFetch,receipt,realModelCalls:0 }));
  `;
  for (const [name,advance,point] of [
    ['within deadline after final proof check',1000,2],
    ['expired during first proof check',60100,1],
    ['expired during final proof check',60100,2],
  ] as const) await t.test(name,() => {
    const child = spawnSync(process.execPath,['--no-warnings','--input-type=module','--eval',script,SOURCE_ROOT,String(advance),String(point)],
      { windowsHide:true,encoding:'utf8',timeout:15000,maxBuffer:32768 });
    assert.equal(child.error,undefined); assert.equal(child.status,0,child.stderr); assert.equal(child.stderr,'');
    const result = JSON.parse(child.stdout) as { jumped:boolean;checks:number;n:number;ageAtFetch:number|null;
      abortedAtFetch:boolean|null;receipt:Tier1Receipt;realModelCalls:number };
    assert.equal(result.jumped,true); assert.equal(result.checks,point); assert.equal(result.realModelCalls,0);
    const report = result.receipt;
    assert.equal(report.counts.considerCalls,1); assert.equal(report.callsConsumed.after,1);
    assert.equal(report.durableReservedForRequest,'UNKNOWN'); assert.equal(report.raw?.fetchStarted,true);
    assert.equal(report.raw?.settled,true); assert.equal(report.after?.live.actualPending,false);
    assert.equal(report.after?.state,'CLOSED'); assert.equal(report.counts.offers,0);
    if (advance < 60000) {
      assert.equal(result.n,1); assert.equal(report.counts.S,1); assert.equal(report.counts.fetchDelegationsN,1);
      assert(result.ageAtFetch! >= advance && result.ageAtFetch! < 60000); assert.equal(result.abortedAtFetch,false);
      assert.equal(report.verdict,'PASS'); assert.equal(report.hostTerminal?.choice,'ENTER');
    } else {
      assert.equal(result.n,0); assert.equal(report.counts.S,0); assert.equal(report.counts.fetchDelegationsN,0);
      assert.equal(result.ageAtFetch,null); assert.equal(report.code,'TIER1_CHOICE_DEADLINE');
      assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.equal(report.verdict,'INCONCLUSIVE');
      assert.equal(report.raw?.outcome,'REJECTED'); assert.equal(report.raw?.failureStage,'FETCH');
    }
  });
});

test('Tier1 rejects overall acceptance when owner proof changes after the one fetch',async () => {
  const f = await fixture();
  const report = await createTier1Driver(f.input(),{ memory:admission(),fetch:async () => {
    writeFileSync(f.evidence.generationFence.path,'SYNTHETIC revoked generation A'); return response();
  } }).start();
  assert.equal(report.counts.S,1); assert.equal(report.counts.fetchDelegationsN,1); assert.equal(report.counts.offers,0);
  assert.equal(report.raw?.outcome,'ACCEPTED'); assert.equal(report.hostTerminal?.kind,'DECIDED');
  assert.equal(report.verdict,'INCONCLUSIVE'); assert.equal(report.code,'TIER1_PROOF_HASH');
  assert.equal(report.after?.state,'CLOSED'); assert.equal(report.backendEvidence,'NOT_VERIFIED');
});

test('Tier1 reserve-after-commit throw: N0 and memory0 never authorize a second start',async () => {
  const f = await fixture(); let injections = 0, n = 0, durableObserved = false;
  const original = AnchoredVault.prototype.reserve;
  AnchoredVault.prototype.reserve = function(requestId?:string):void {
    original.call(this,requestId);
    if (requestId === f.plan.requestId) {
      durableObserved = this.requestReceipt(requestId)?.reserved === true; injections++;
      throw new Error('SYNTHETIC_AFTER_DURABLE_RESERVATION');
    }
  };
  try {
    const driver = createTier1Driver(f.input(),{ memory:admission(),fetch:async () => { n++; return response(); } });
    const first = driver.start(), report = await first;
    assert.equal(injections,1); assert.equal(durableObserved,true);
    assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.equal(report.callsConsumed.after,0);
    assert.equal(report.counts.fetchDelegationsN,0); assert.equal(report.durableReservedForRequest,'UNKNOWN');
    assert.equal(driver.start(),first); assert.equal(n,0); assert.equal(report.verdict,'INCONCLUSIVE');
  } finally { AnchoredVault.prototype.reserve = original; }
});

test('Tier1 counts a throwing fetch delegation once and refuses another launcher on the same vault',async () => {
  const f = await fixture(); let n = 0;
  const fetcher = (() => { n++; throw new Error('SYNTHETIC_FETCH_THROW'); }) as typeof fetch;
  const driver = createTier1Driver(f.input(),{ memory:admission(),fetch:fetcher });
  const first = driver.start(), report = await first;
  assert.equal(report.counts.fetchDelegationsN,1); assert.equal(report.callsConsumed.after,1); assert.equal(n,1);
  assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.equal(report.verdict,'INCONCLUSIVE');
  assert.equal(driver.start(),first);
  const second = await createTier1Driver(f.input(),{ memory:admission(),fetch:fetcher }).start();
  assert.equal(second.counts.G,null); assert.equal(second.counts.fetchDelegationsN,0); assert.equal(n,1);
  assert.equal(second.hostTerminalObservation,'NOT_OBSERVED'); assert.equal(second.verdict,'INCONCLUSIVE');
});

test('Tier1 preserves invalid protocol and unsupported AWAY choices without repair or fallback',async t => {
  for (const fault of ['BAD_ENVELOPE','BAD_CHOICE','PUBLIC_TEXT']) await t.test(fault,async () => {
    const f = await fixture(); let n = 0;
    const report = await createTier1Driver(f.input(),{ memory:admission(),fetch:async () => {
      n++; return fault === 'BAD_ENVELOPE' ? new Response('{broken',{ headers:{ 'content-type':'application/json' } }) : response(fault);
    } }).start();
    assert.equal(n,1); assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.notEqual(report.verdict,'PASS');
    assert.equal(report.counts.offers,0); assert.equal(report.counts.E,0); assert.equal(report.counts.considerCalls,1);
    assert.equal(report.verdict,'FAIL');
  });
});

test('Tier1 stop before child send forbids fetch, and reentrant start retains the original promise',async () => {
  const f = await fixture(); let same:Promise<Tier1Receipt>|undefined, n = 0;
  const driver = createTier1Driver(f.input(),{ memory:admission(),fetch:async () => { n++; return response(); },
    observe:r => { if (r.phase === 'CHOOSING') { same = driver.start(); driver.stop(); } } });
  const first = driver.start(), report = await first;
  assert.equal(same,first); assert.equal(n,0); assert.equal(report.counts.fetchDelegationsN,0);
  assert.deepEqual(report.events.map(x => x.kind),['STOP_APPLIED']); assert.notEqual(report.verdict,'PASS');
});

test('Tier1 stop after delegated fetch keeps original UNKNOWN and waits for cancellation settlement',async t => {
  const f = await fixture(); let cancelCalls = 0, release!:() => void;
  const cancelDone = new Promise<void>(resolve => { release = resolve; });
  const driver = createTier1Driver(f.input(),{ memory:admission(),fetch:async () => new Response(new ReadableStream<Uint8Array>({
    cancel() { cancelCalls++; return cancelDone; },
  }),{ headers:{ 'content-type':'application/json' } }) });
  t.after(() => { driver.stop(); release(); });
  const running = driver.start();
  await until(() => driver.snapshot().raw?.stage === 'READ'); driver.stop();
  await until(() => driver.snapshot().raw?.cancelState === 'PENDING');
  assert.equal(driver.snapshot().after?.live.actualPending,true); assert.equal(driver.snapshot().raw?.settled,false);
  release(); const report = await running;
  assert.equal(cancelCalls,1); assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.notEqual(report.verdict,'PASS');
  assert.equal(report.raw?.settled,true); assert.equal(report.after?.live.actualPending,false);
  assert.deepEqual(report.events.map(x => x.kind),['FETCH_DELEGATED','STOP_APPLIED']);
  assert(report.events[0]!.sequence < report.events[1]!.sequence);
});

test('Tier1 bounded settlement expiry retains RAW_HELD and a late value cannot change the returned UNKNOWN',async () => {
  const f = await fixture(); let time = 0, release!:(value:Response) => void;
  const held = new Promise<Response>(resolve => { release = resolve; });
  const deps:Tier1Dependencies = { memory:admission(),fetch:() => held,monotonic:() => time,
    sleep:async ms => { time += ms; await tick(); } };
  const driver = createTier1Driver(f.input(),deps), running = driver.start();
  await until(() => driver.snapshot().counts.fetchDelegationsN === 1); driver.stop();
  const report = await running;
  assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.equal(report.after?.live.actualPending,true);
  assert.equal(report.raw?.settled,false); assert.equal(report.close?.physicalPendingAtClose,true);
  assert(time <= TIER1_LIMITS.settlementMs); assert.equal(report.remoteStopped,'UNKNOWN');
  release(response()); await until(() => driver.snapshot().raw?.settled === true);
  assert.equal(report.raw?.settled,false); assert.equal(report.hostTerminal?.kind,'UNKNOWN');
  assert.equal(driver.snapshot().hostTerminal?.kind,'UNKNOWN'); assert.equal(driver.start(),running);
});

test('Tier1 original 60-second host deadline stays UNKNOWN after late raw settlement',{ timeout:75_000 },async t => {
  const f = await fixture(); let release!:(value:Response) => void, terminal!:(value:Tier1Receipt) => void;
  const held = new Promise<Response>(resolve => { release = resolve; });
  const observed = new Promise<Tier1Receipt>(resolve => { terminal = resolve; });
  const driver = createTier1Driver(f.input(),{ memory:admission(),fetch:() => held,
    observe:r => { if (r.hostTerminalObservation === 'OBSERVED') terminal(r); } });
  t.after(() => { driver.stop(); release(response()); });
  const at = performance.now(), running = driver.start(), beforeLate = await observed;
  assert(performance.now()-at >= 59_000,'The production 60-second host deadline must remain unchanged');
  assert.equal(beforeLate.hostTerminal?.kind,'UNKNOWN'); assert.equal(beforeLate.after?.live.actualPending,true);
  release(response()); const report = await running;
  assert.equal(report.hostTerminal?.kind,'UNKNOWN'); assert.notEqual(report.verdict,'PASS');
  assert.equal(report.raw?.abortObserved,true); assert.equal(report.raw?.settled,true);
  assert.equal(report.after?.live.actualPending,false); assert.equal(report.counts.fetchDelegationsN,1);
  assert.equal(report.counts.offers,0); assert.equal(driver.start(),running);
});

test('Tier1 owner CLI forks one real child, refuses source drift, and writes a new bounded receipt',async t => {
  const f = await fixture();
  const input = f.input({ ...f.plan,source:{ ...f.plan.source,codeSha256:'0'.repeat(64) } });
  const request = join(f.directory,'request.json'), evidence = join(f.directory,'evidence.json'), receipt = join(f.directory,'receipt.json');
  writeFileSync(request,input.planJson,{ flag:'wx' }); writeFileSync(evidence,input.evidenceJson,{ flag:'wx' });
  const child = spawn(process.execPath,['--no-warnings',join(SOURCE_ROOT,'scripts/tier1-text-driver.ts'),
    '--request',request,'--request-sha256',input.planSha256,'--evidence',evidence,'--evidence-sha256',input.evidenceSha256,'--receipt',receipt],
    { windowsHide:true,stdio:['pipe','pipe','pipe'] });
  t.after(() => { if (child.exitCode === null) child.kill(); });
  let stdout = '', stderr = '';
  child.stdout.on('data',(data:Buffer) => { stdout += data.toString('utf8'); });
  child.stderr.on('data',(data:Buffer) => { stderr += data.toString('utf8'); });
  child.stdin.end(JSON.stringify({ tlsKey:input.material.tlsKey,tlsCertificate:input.material.tlsCertificate,
    ...encodeKeys(input.material.keys),apiKey:input.material.apiKey }));
  const code = await new Promise<number|null>((resolve,reject) => { child.once('error',reject); child.once('close',resolve); });
  assert.equal(code,2,stderr); assert.equal(stderr,'');
  const bytes = readFileSync(receipt,'utf8'), report = JSON.parse(bytes) as Awaited<ReturnType<typeof superviseTier1>>;
  assert.equal(report.ack,'ACCEPTED'); assert.equal(report.resultAtParent,'RECEIVED');
  assert.equal(report.final?.code,'TIER1_SOURCE_HASH'); assert.equal(report.final?.verdict,'NOT_RUN');
  assert.equal(report.final?.counts.G,0); assert.equal(report.final?.counts.fetchDelegationsN,0);
  assert.equal(report.childExit?.code,0); assert.equal(report.childClose?.code,0);
  assert.equal(existsSync(join(f.directory,'vault')),false); assert(Buffer.byteLength(bytes) < TIER1_LIMITS.receiptBytes);
  assert(![bytes,stdout,stderr].some(text => /SYNTHETIC_SECRET|PRIVATE KEY|BEGIN CERTIFICATE/u.test(text)));
  assert(![bytes,stdout,stderr].some(text => text.includes(input.material.apiKey!)));
});

function supervisorFixture() {
  let now = 0, next = 0;
  const timers = new Map<number,{ at:number; callback:() => void }>(), commands:unknown[] = [];
  const child = new EventEmitter() as ChildProcess;
  Object.assign(child,{ connected:true,stdout:new PassThrough(),stderr:new PassThrough(),
    send(message:unknown) { commands.push(message); return true; },kill() { return true; } });
  const schedule = (callback:() => void,ms:number):ReturnType<typeof setTimeout> => {
    const id = ++next; timers.set(id,{ at:now+ms,callback }); return id as unknown as ReturnType<typeof setTimeout>;
  };
  const clear = (id:ReturnType<typeof setTimeout>):void => { timers.delete(id as unknown as number); };
  const advance = (to:number):void => {
    for (;;) {
      const due = [...timers].filter(([,v]) => v.at <= to).sort((a,b) => a[1].at-b[1].at)[0];
      if (!due) break; now = due[1].at; timers.delete(due[0]); due[1].callback();
    }
    now = to;
  };
  const bootstrap = { planJson:'{}',planSha256:'0'.repeat(64),evidenceJson:'{}',evidenceSha256:'0'.repeat(64),materialJson:'{}' };
  return { child,commands,advance,bootstrap,dependencies:{ spawn:() => child,now:() => now,schedule,clear } };
}
test('Tier1 parent ACK timeout keeps original 20-second result listener and never resends START',async () => {
  const f = supervisorFixture(), result = superviseTier1(f.bootstrap,f.dependencies);
  const native = await fixture();
  const observation = await createTier1Driver(native.input(),{ memory:admission(),fetch:async () => response() }).start();
  assert.equal(observation.verdict,'PASS');
  f.advance(20_000);
  f.child.emit('message',{ kind:'FINAL',receipt:observation });
  f.child.emit('exit',0,null); f.child.emit('close',0,null);
  const report = await result;
  assert.equal(report.ack,'NOT_OBSERVED'); assert.equal(report.ackWait,'TIMED_OUT');
  assert.equal(report.resultAtParent,'RECEIVED'); assert.equal(report.elapsedMs,20_000);
  assert.equal(report.final?.hostTerminalObservation,'OBSERVED'); assert.equal(report.final?.hostTerminal?.choice,'ENTER');
  assert.equal(report.final?.verdict,'PASS'); assert.equal(f.commands.length,1);
});

test('Tier1 parent requires complete, consistent child event history',async t => {
  // Native local receipt as shape control; the following event variants are
  // synthetic IPC frames from the trusted fake-child seam, not device evidence.
  const f = await fixture();
  const native = await createTier1Driver(f.input(),{ memory:admission(),fetch:async () => response() }).start();
  assert.equal(native.verdict,'PASS');
  const fetchEvent = { sequence:1,monotonicMs:1,kind:'FETCH_DELEGATED' };
  const stopEvent = { sequence:2,monotonicMs:2,kind:'STOP_APPLIED' };
  const pass = { ...native,events:[fetchEvent] };
  const terminal = { kind:'UNKNOWN' as const,code:'PAUSED' as const,cycleId:native.hostTerminal!.cycleId! };
  const live = { ...native.after!.live,lastCycle:{ ...native.after!.live.lastCycle!,result:terminal } };
  const stopped = { ...pass,verdict:'INCONCLUSIVE',code:'TIER1_STOPPED',localStopApplied:true,hostTerminal:terminal,
    after:{ ...native.after!,live },close:{ ...native.close!,live },events:[fetchEvent,stopEvent] };
  const beforeSend = { ...stopped,counts:{ ...stopped.counts,S:0,fetchDelegationsN:0 },events:[{ ...stopEvent,sequence:1 }] };
  const receive = async (receipt:unknown,progress?:unknown) => {
    const f = supervisorFixture(), result = superviseTier1(f.bootstrap,f.dependencies);
    if (progress !== undefined) f.child.emit('message',{ kind:'PROGRESS',receipt:progress });
    f.child.emit('message',{ kind:'FINAL',receipt }); f.child.emit('exit',0,null); f.child.emit('close',0,null);
    return result;
  };
  await t.test('one fetch with no stop remains PASS',async () => {
    const result = await receive(pass); assert.equal(result.code,null); assert.equal(result.final?.verdict,'PASS');
  });
  await t.test('fetch then stop retains N1 and UNKNOWN even after raw settlement',async () => {
    const result = await receive(stopped);
    assert.equal(result.code,null); assert.equal(result.final?.verdict,'INCONCLUSIVE');
    assert.equal(result.final?.counts.fetchDelegationsN,1); assert.equal(result.final?.hostTerminal?.kind,'UNKNOWN');
    assert.equal(result.final?.raw?.settled,true); assert.equal(result.final?.localStopApplied,true);
  });
  await t.test('stop before delegation retains N0 without refunding consumed memory count',async () => {
    const result = await receive(beforeSend); assert.equal(result.code,null);
    assert.equal(result.final?.counts.fetchDelegationsN,0); assert.equal(result.final?.callsConsumed.after,1);
  });
  for (const [name,receipt] of [
    ['concealed stop before fetch',{ ...pass,events:[{ ...stopEvent,sequence:1 },{ ...fetchEvent,sequence:2,monotonicMs:2 }] }],
    ['acknowledged stop before fetch',{ ...stopped,events:[{ ...stopEvent,sequence:1 },{ ...fetchEvent,sequence:2,monotonicMs:2 }] }],
    ['missing fetch event',{ ...pass,events:[] }],
    ['missing stop event',{ ...stopped,events:[fetchEvent] }],
    ['duplicate fetch',{ ...pass,events:[fetchEvent,{ ...fetchEvent,sequence:2 }] }],
    ['duplicate stop',{ ...beforeSend,events:[{ ...stopEvent,sequence:1 },stopEvent] }],
    ['gapped sequence',{ ...pass,events:[{ ...fetchEvent,sequence:2 }] }],
    ['repeated sequence',{ ...stopped,events:[fetchEvent,{ ...stopEvent,sequence:1 }] }],
    ['clock regression',{ ...stopped,events:[{ ...fetchEvent,monotonicMs:2 },{ ...stopEvent,monotonicMs:1 }] }],
    ['nonfinite clock',{ ...pass,events:[{ ...fetchEvent,monotonicMs:NaN }] }],
    ['missing clock',{ ...pass,events:[{ sequence:1,kind:'FETCH_DELEGATED' }] }],
    ['extra field',{ ...pass,events:[{ ...fetchEvent,unbound:true }] }],
    ['unknown event',{ ...pass,events:[{ ...fetchEvent,kind:'REMOTE_STOPPED' }] }],
  ] as const) await t.test(name,async () => {
    const result = await receive(receipt);
    assert.equal(result.code,'TIER1_CHILD_PROTOCOL'); assert.equal(result.final,null);
    assert.equal(result.resultAtParent,'NOT_OBSERVED'); assert.equal(result.endCounts,'UNKNOWN');
  });
  await t.test('FINAL cannot erase a prior observed stop',async () => {
    const result = await receive(pass,beforeSend);
    assert.equal(result.code,'TIER1_CHILD_PROTOCOL'); assert.equal(result.final,null);
    assert.equal(result.lastChildObservation?.localStopApplied,true);
  });
  await t.test('FINAL cannot rewrite a prior timestamp',async () => {
    const result = await receive({ ...stopped,events:[fetchEvent,{ ...stopEvent,monotonicMs:3 }] },stopped);
    assert.equal(result.code,'TIER1_CHILD_PROTOCOL'); assert.equal(result.final,null);
  });
  await t.test('accepted prefix owns its snapshot independently of later fake-child mutation',async () => {
    const f = supervisorFixture(), result = superviseTier1(f.bootstrap,f.dependencies);
    const progress = structuredClone(beforeSend);
    f.child.emit('message',{ kind:'PROGRESS',receipt:progress });
    Object.assign(progress,pass);
    f.child.emit('message',{ kind:'FINAL',receipt:pass }); f.child.emit('exit',0,null); f.child.emit('close',0,null);
    const report = await result; assert.equal(report.code,'TIER1_CHILD_PROTOCOL'); assert.equal(report.final,null);
  });
});

test('Tier1 parent enforces cumulative receipt and stdio caps and refuses partial FINAL',async t => {
  await t.test('receipt collection',async () => {
    const f = supervisorFixture(), result = superviseTier1(f.bootstrap,f.dependencies);
    const refused = assert.rejects(result,/TIER1_PROCESS_RECEIPT_LIMIT/u);
    const receipt = createTier1Driver({} as never).snapshot();
    const message = { kind:'PROGRESS',receipt };
    const size = Buffer.byteLength(JSON.stringify(message));
    for (let used=0;used <= TIER1_LIMITS.receiptBytes;used+=size) f.child.emit('message',message);
    f.child.emit('exit',0,null); f.child.emit('close',0,null);
    await refused; assert.equal(f.commands.length,2);
  });
  for (const stream of ['stdout','stderr'] as const) await t.test(stream,async () => {
    const f = supervisorFixture(), result = superviseTier1(f.bootstrap,f.dependencies);
    f.child[stream]!.emit('data',Buffer.alloc(TIER1_LIMITS.stdioBytes)); assert.equal(f.commands.length,1);
    f.child[stream]!.emit('data',Buffer.from('x')); assert.equal(f.commands.length,2);
    f.child.emit('exit',0,null); f.child.emit('close',0,null);
    const report = await result; assert.equal(report.code,'TIER1_STDIO_LIMIT'); assert.equal(report.final,null);
    assert.equal(report[stream+'Bytes' as 'stdoutBytes'|'stderrBytes'],TIER1_LIMITS.stdioBytes+1);
  });
  await t.test('partial FINAL',async () => {
    const f = supervisorFixture(), result = superviseTier1(f.bootstrap,f.dependencies);
    f.child.emit('message',{ kind:'FINAL',receipt:{ kind:'TIER1_TEXT_DRIVER_OBSERVATION',phase:'FINISHED',verdict:'PASS' } });
    f.child.emit('exit',0,null); f.child.emit('close',0,null);
    const report = await result; assert.equal(report.code,'TIER1_CHILD_PROTOCOL');
    assert.equal(report.resultAtParent,'NOT_OBSERVED'); assert.equal(report.final,null); assert.equal(report.endCounts,'UNKNOWN');
  });
  await t.test('incomplete PASS facts',async () => {
    const f = supervisorFixture(), result = superviseTier1(f.bootstrap,f.dependencies);
    const receipt = { ...createTier1Driver({} as never).snapshot(),phase:'FINISHED',verdict:'PASS' };
    f.child.emit('message',{ kind:'FINAL',receipt }); f.child.emit('exit',0,null); f.child.emit('close',0,null);
    const report = await result; assert.equal(report.code,'TIER1_CHILD_PROTOCOL'); assert.equal(report.final,null);
  });
});

test('Tier1 parent missing FINAL does not invent a host UNKNOWN, zero counts, or child stop application',async () => {
  const f = supervisorFixture(), abort = new AbortController();
  const result = superviseTier1(f.bootstrap,{ ...f.dependencies,signal:abort.signal });
  f.child.emit('message',{ kind:'ACK' });
  f.advance(1_000); abort.abort(); f.advance(31_000);
  const report = await result;
  assert.equal(report.resultAtParent,'NOT_OBSERVED'); assert.equal(report.final,null); assert.equal(report.endCounts,'UNKNOWN');
  assert.equal(report.parentStopRequestedAtMs,1_000); assert.equal(report.stopMessageSent,true);
  assert.equal(report.childExit,null); assert.equal(report.childClose,null); assert.equal(report.killRequested,true);
  assert.equal(report.remoteStopped,'UNKNOWN'); assert.equal(f.commands.length,2);
});

test('Tier1 parent deadline includes setup time',async () => {
  const f = supervisorFixture(); f.advance(10_000);
  const result = superviseTier1(f.bootstrap,{ ...f.dependencies,startedAtMs:0 });
  f.advance(150_000); assert.equal(f.commands.length,2);
  f.advance(180_000); const report = await result;
  assert.equal(report.elapsedMs,180_000); assert.equal(report.parentStopRequestedAtMs,150_000);
  assert.equal(report.killRequested,true); assert.equal(report.resultAtParent,'NOT_OBSERVED');
});
