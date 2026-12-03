import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { setTimeout as delay } from 'node:timers/promises';
import test from 'node:test';
import { createLinuxMemoryHybridHost } from '../src/linux-memory-hybrid-host.ts';
import type { LinuxMemoryHybridHost, LinuxMemoryHybridHostConfig } from '../src/linux-memory-hybrid-host.ts';
import { HybridInferenceSession } from '../src/hybrid-inference.ts';
import { HYBRID_PROTOCOL } from '../src/hybrid-profile.ts';
import type { HybridBinding, HybridProfile } from '../src/hybrid-profile.ts';
import type { RawTextResponseProfile } from '../src/raw-text-http.ts';

const hash = 'a'.repeat(64);
function profile():HybridProfile { return { version:1, profileId:'fixture/host',
  model:{ id:'fixture/model', revision:'a'.repeat(40), sha256:hash, precision:'fixture/fp32' },
  tokenizer:{ id:'fixture/tokenizer', revision:hash, sha256:hash }, processor:{ id:'fixture/processor', revision:hash, sha256:hash },
  chatTemplateSha256:hash, adapterSha256:null, routerAuxSha256:null,
  runtime:{ id:'fixture/runtime', buildSha256:hash, kernelSha256:hash, cacheLayoutSha256:hash, topologySha256:hash },
  modelModalities:['text'], stateFamilies:['attention-kv','ssm','convolution','position-prefix'], protocol:HYBRID_PROTOCOL }; }
function binding():HybridBinding { return { namespace:{ tenantId:'fixture/tenant', subjectId:'fixture/subject', personaId:'fixture/persona', relationshipId:'fixture/relation' },
  scopeId:'fixture/scope', generation:0, consentRevision:0, runtimeEpoch:0, permissionEpoch:0,
  sessionId:'fixture/session', purpose:'memory-proposal', evaluationGroup:'fixture/eval', sourceRefs:[{ id:'fixture/source', revision:1 }] }; }
const proposal = { kind:'claim', statement:'Synthetic supervised memory.', basis:'self_report', validFrom:null, validTo:null };
const work = (requestId = 'fixture/request') => ({ requestId, selectedEvidence:[{ speakerId:'fixture/subject', speakerRole:'subject' as const,
  mode:'self_report' as const, selectedText:'Synthetic evidence.', occurredAt:null }] });
const meminfo = (available = 8) => `MemTotal: 16 kB\nMemAvailable: ${available} kB\n`;
function replyBody() { return JSON.stringify({ choices:[{ index:0, finish_reason:'stop', message:{ role:'assistant', content:JSON.stringify(proposal) } }] }); }
function response() { return new Response(replyBody(), { headers:{ 'content-type':'application/json' } }); }
function nullAnnotationsResponse() { return new Response(JSON.stringify({ choices:[{ index:0, finish_reason:'stop',
  message:{ role:'assistant', content:JSON.stringify(proposal), annotations:null, reasoning:'fixture/hidden-reasoning' } }]
}), { headers:{ 'content-type':'application/json' } }); }
function config():LinuxMemoryHybridHostConfig { return {
  http:{ endpoint:'http://127.0.0.1:1/chat', model:'fixture/model', protocol:'openai-chat-completions' },
  profile:profile(), binding:binding(), memory:{ minimumAvailableBytes:1024, maxSampleAgeMs:100 },
  pollIntervalMs:60_000, validateCurrent:() => true, validateBeforeSend:() => true,
}; }
function deferred<T>() {
  let resolve!:(value:T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve };
}
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }
function fixture(options:Partial<LinuxMemoryHybridHostConfig> = {}, fetcher:typeof fetch = async () => response()) {
  const control = { text:meminfo(), now:1, reads:0, fetched:0 };
  const host = createLinuxMemoryHybridHost({ ...config(), ...options }, { platform:'linux',
    clock:() => control.now, readMeminfo:() => { control.reads++; return control.text; },
    fetch:(...args) => { control.fetched++; return fetcher(...args); } });
  return { host, control };
}

test('Host forwards and snapshots the explicit vLLM response profile without sending it', async () => {
  const http = { ...config().http, responseProfile:'vllm-0.31-final-v1' as RawTextResponseProfile };
  let payload:Record<string, unknown> | undefined;
  const f = fixture({ http }, async (_url, init) => {
    payload = JSON.parse(String(init?.body)) as Record<string, unknown>; return nullAnnotationsResponse();
  });
  try {
    http.responseProfile = 'strict-openai-final-v1';
    assert.deepEqual(await f.host.propose(work()), proposal); assert.equal(f.control.fetched, 1);
    assert.equal(f.host.status(work().requestId)?.state, 'completed');
    assert.deepEqual(Object.keys(payload!).sort(), ['max_tokens','messages','model','stream']);
    assert.equal(payload!.model, 'fixture/model'); assert.equal(payload!.stream, false);
    assert(!JSON.stringify(payload).includes('vllm-0.31-final-v1'));
  } finally { f.host.close(); }
});

test('Host keeps default and explicit strict null rejection after caller mutation', async () => {
  for (const selected of [undefined, 'strict-openai-final-v1'] as const) {
    const http = { ...config().http };
    if (selected !== undefined) http.responseProfile = selected;
    const f = fixture({ http }, async () => nullAnnotationsResponse());
    try {
      http.responseProfile = 'vllm-0.31-final-v1';
      await assert.rejects(f.host.propose(work()), /HYBRID_BACKEND_FAILED/u);
      assert.equal(f.control.fetched, 1); assert.equal(f.host.status(work().requestId)?.state, 'unknown_after_dispatch');
      assert.equal(f.host.status(work().requestId)?.transportSettled, true);
    } finally { f.host.close(); }
  }
});

test('Host rejects invalid response profiles and unknown HTTP config keys before fetch', () => {
  let fetched = 0;
  const dependencies = { platform:'linux' as NodeJS.Platform, readMeminfo:() => meminfo(), clock:() => 1,
    fetch:async () => { fetched++; return nullAnnotationsResponse(); } };
  for (const responseProfile of [null, 0, 'auto', 'vllm-0.31', {}, []])
    assert.throws(() => createLinuxMemoryHybridHost(
      { ...config(), http:{ ...config().http, responseProfile } } as unknown as LinuxMemoryHybridHostConfig, dependencies), /RAW_TEXT_RESPONSE_PROFILE/u);
  assert.throws(() => createLinuxMemoryHybridHost({ ...config(), http:{ ...config().http,
    responseProfile:'vllm-0.31-final-v1', unknown:true } } as LinuxMemoryHybridHostConfig, dependencies), /HYBRID_WIRE_SHAPE/u);
  assert.equal(fetched, 0);
});

test('Host samples at construction; a real idle timer detects low memory without another Host call', async () => {
  let permissions = 0;
  const f = fixture({ pollIntervalMs:5, validateCurrent:() => { permissions++; return true; },
    validateBeforeSend:() => { permissions++; return true; } });
  try {
    const initial = f.host.snapshot();
    assert.equal(f.control.reads, 1); assert.equal(initial.state, 'ACTIVE'); assert.equal(initial.timerArmed, true);
    f.control.text = meminfo(0);
    await delay(50); // No propose/status/snapshot/tick call drives the supervisor.
    const stopped = f.host.snapshot();
    assert.equal(stopped.state, 'TRIPPED'); assert.equal(stopped.reason, 'LOW_MEMORY');
    assert.equal(stopped.timerArmed, false); assert.equal(stopped.fenceState, 'FENCED');
    assert.deepEqual(stopped.fenceReceipt, { logicalFenced:true, backendStopConfirmed:false, epoch:1 });
    assert.equal(initial.state, 'ACTIVE'); assert.equal(initial.memory.observation?.availableBytes, 8192);
    const reads = f.control.reads; f.control.text = meminfo(); await delay(20);
    assert.equal(f.control.reads, reads); assert.equal(f.control.fetched, 0); assert.equal(permissions, 0);
    assert.throws(() => f.host.propose(work()), /HYBRID_CLOSED/u);
  } finally { f.host.close(); }
});

test('Host pressure fencing retains UNKNOWN through ignored abort and delayed body cancellation', async () => {
  const pending = deferred<Response>(), cleanup = deferred<void>(); let signal:AbortSignal | undefined, canceled = 0;
  const f = fixture({ pollIntervalMs:5 }, (_url, init) => { signal = init!.signal!; return pending.promise; });
  const result = f.host.propose(work()), rejected = assert.rejects(result, /HYBRID_FENCED/u);
  try {
    f.control.text = meminfo(0); await rejected;
    assert.equal(signal?.aborted, true); assert.equal(f.host.status(work().requestId)?.transportSettled, false);
    assert.equal(f.host.status(work().requestId)?.state, 'unknown_after_dispatch');
    assert.throws(() => f.host.propose(work()), /HYBRID_UNKNOWN/u);
    assert.throws(() => f.host.propose(work('fixture/new')), /HYBRID_CLOSED/u);
    pending.resolve(new Response(new ReadableStream<Uint8Array>({
      start(controller) { controller.enqueue(new TextEncoder().encode(replyBody())); },
      cancel() { canceled++; return cleanup.promise; },
    }), { headers:{ 'content-type':'application/json' } }));
    await tick(); assert.equal(canceled, 1); assert.equal(f.host.status(work().requestId)?.transportSettled, false);
    assert.equal(f.control.fetched, 1);
    cleanup.resolve(); await tick();
    assert.equal(f.host.status(work().requestId)?.transportSettled, true);
    assert.equal(f.host.status(work().requestId)?.state, 'unknown_after_dispatch');
    assert.throws(() => f.host.propose(work()), /HYBRID_UNKNOWN/u);
  } finally { pending.resolve(response()); cleanup.resolve(); f.host.close(); }
});

test('caller cancellation retains the same physical slot until actual settlement and never retries the old ID', async () => {
  const pending = deferred<Response>(), cleanup = deferred<void>(), abort = new AbortController();
  let fetched = 0;
  const f = fixture({}, () => ++fetched === 1 ? pending.promise : Promise.resolve(response()));
  const result = f.host.propose({ ...work(), signal:abort.signal });
  abort.abort(); await assert.rejects(result, /HYBRID_ABORTED/u);
  try {
    assert.equal(f.host.snapshot().state, 'ACTIVE');
    assert.throws(() => f.host.propose(work('fixture/new')), /HYBRID_LANE_BUSY/u);
    pending.resolve(new Response(new ReadableStream({ cancel() { return cleanup.promise; } }), { headers:{ 'content-type':'application/json' } }));
    await tick(); assert.throws(() => f.host.propose(work('fixture/new')), /HYBRID_LANE_BUSY/u);
    assert.equal(f.host.status(work().requestId)?.transportSettled, false); assert.equal(f.control.fetched, 1);
    cleanup.resolve(); await tick();
    assert.equal(f.host.status(work().requestId)?.transportSettled, true);
    assert.equal(f.host.status(work().requestId)?.state, 'unknown_after_dispatch');
    assert.throws(() => f.host.propose(work()), /HYBRID_UNKNOWN/u);
    assert.deepEqual(await f.host.propose(work('fixture/new')), proposal); assert.equal(f.control.fetched, 2);
  } finally { pending.resolve(response()); cleanup.resolve(); f.host.close(); }
});

test('the existing optional session timeout retains UNKNOWN and the physical slot until ignored-abort fetch settles', async () => {
  const pending = deferred<Response>(), f = fixture({ timeoutMs:5 }, () => pending.promise);
  try {
    await assert.rejects(f.host.propose(work()), /HYBRID_TIMEOUT/u);
    assert.equal(f.host.status(work().requestId)?.transportSettled, false);
    assert.throws(() => f.host.propose(work('fixture/new')), /HYBRID_LANE_BUSY/u);
    assert.throws(() => f.host.propose(work()), /HYBRID_UNKNOWN/u);
    pending.resolve(response()); await tick();
    assert.equal(f.host.status(work().requestId)?.transportSettled, true);
    assert.equal(f.host.status(work().requestId)?.state, 'unknown_after_dispatch'); assert.equal(f.control.fetched, 1);
  } finally { pending.resolve(response()); f.host.close(); }
});

test('all four gates resample and invoke their original validator; completed replay does not send again', async () => {
  const phases:string[] = [];
  const f = fixture({ validateCurrent:context => { phases.push(context.phase); assert(Object.isFrozen(context.binding)); return true; },
    validateBeforeSend:context => { phases.push('send'); assert.equal(context.requestId, work().requestId); return true; } });
  try {
    assert.deepEqual(await f.host.propose(work()), proposal);
    assert.deepEqual(await f.host.propose(work()), proposal);
    assert.deepEqual(phases, ['dispatch','send','deliver','replay']);
    assert.equal(f.control.reads, 5); assert.equal(f.control.fetched, 1);
    f.control.text = meminfo(0);
    assert.throws(() => f.host.propose(work()), /HYBRID_CURRENTNESS_DENIED/u);
    assert.equal(f.host.status(work().requestId)?.state, 'completed');
    assert.equal(f.host.snapshot().fenceState, 'PENDING'); assert.equal(f.host.snapshot().timerArmed, false);
    await tick(); assert.equal(f.host.snapshot().fenceState, 'FENCED');
  } finally { f.host.close(); }
});

test('memory or currentness denial at dispatch/send/deliver/replay is terminal and cannot be bypassed by a new ID', async () => {
  for (const stage of ['dispatch','send','deliver','replay']) for (const denial of ['memory','permission']) {
    let enabled = stage !== 'replay';
    const check = (phase:string) => enabled && phase === stage && denial === 'permission' ? false : true;
    const f = fixture({ validateCurrent:context => {
      if (denial === 'memory' && enabled && stage === 'send' && context.phase === 'dispatch') f.control.text = meminfo(0);
      return check(context.phase);
    }, validateBeforeSend:() => check('send') }, async () => {
      if (denial === 'memory' && enabled && stage === 'deliver') f.control.text = meminfo(0);
      return response();
    });
    try {
      if (stage === 'replay') { await f.host.propose(work()); enabled = true; }
      if (denial === 'memory' && (stage === 'dispatch' || stage === 'replay')) f.control.text = meminfo(0);
      if (stage === 'dispatch' || stage === 'replay') assert.throws(() => f.host.propose(work()), /HYBRID_CURRENTNESS_DENIED/u);
      else await assert.rejects(f.host.propose(work()), /HYBRID_(FENCED|CURRENTNESS_DENIED)/u);
      const stopped = f.host.snapshot();
      assert.equal(stopped.state, 'TRIPPED'); assert.equal(stopped.reason, denial === 'memory' ? 'LOW_MEMORY' : 'CURRENTNESS_DENIED');
      await tick(); assert.equal(f.host.snapshot().fenceReceipt?.epoch, 1);
      assert.throws(() => f.host.propose(work('fixture/new')), /HYBRID_CLOSED/u);
      assert.equal(f.control.fetched, stage === 'dispatch' || stage === 'send' ? 0 : 1);
      assert.equal(f.host.status(work().requestId)?.state, stage === 'dispatch' ? undefined : stage === 'replay' ? 'completed' : 'unknown_after_dispatch');
    } finally { f.host.close(); }
  }
});

test('denied Promise/thenable stays observed even when its validator closes, trips time, or catches a reentry error', async () => {
  for (const stage of ['dispatch','send','deliver','replay']) for (const kind of ['promise','thenable'])
    for (const mutation of ['close','slow','backward','reentry']) {
    let enabled = stage !== 'replay', observed = 0;
    const denied = (phase:string):unknown => {
      if (!enabled || phase !== stage) return true;
      if (mutation === 'close') f.host.close();
      else if (mutation === 'slow') f.control.now += 100;
      else if (mutation === 'backward') f.control.now--;
      else assert.throws(() => f.host.propose(work('fixture/reentrant')), /MEMORY_HOST_REENTRY/u);
      if (kind === 'promise') return Promise.reject(Error('fixture/private-permission'));
      return { then(_yes:unknown, no:(reason:Error) => void) { observed++; no(Error('fixture/private-thenable'));
        return Promise.reject(Error('fixture/private-returned-promise')); } };
    };
    const f = fixture({ validateCurrent:context => denied(context.phase), validateBeforeSend:() => denied('send') });
    try {
      if (stage === 'replay') { await f.host.propose(work()); enabled = true; }
      if (stage === 'dispatch' || stage === 'replay') assert.throws(() => f.host.propose(work()), /HYBRID_CURRENTNESS_DENIED/u);
      else await assert.rejects(f.host.propose(work()), /HYBRID_(FENCED|CURRENTNESS_DENIED)/u);
      await tick(); // node:test also fails on an unhandled rejection from either denied value.
      const snapshot = f.host.snapshot();
      assert.equal(snapshot.fenceState, 'FENCED'); assert.equal(snapshot.fenceReceipt?.epoch, 1);
      assert.equal(snapshot.reason, mutation === 'close' ? 'CLOSED' : mutation === 'slow' ? 'STALE_SAMPLE' : mutation === 'backward' ? 'CLOCK_FAULT' : 'REENTRY');
      assert.equal(observed, kind === 'thenable' ? 1 : 0);
      assert(!JSON.stringify(snapshot).includes('private'));
    } finally { f.host.close(); }
  }
});

test('close and swallowed reentry/validator exceptions also deny literal true during asynchronous delivery', async () => {
  for (const stage of ['dispatch','send','deliver','replay']) for (const operation of ['close','propose','status','throw']) {
    let enabled = stage !== 'replay';
    const validate = (phase:string) => {
      if (!enabled || phase !== stage) return true;
      if (operation === 'close') f.host.close();
      else if (operation === 'throw') throw Error('fixture/private-validator');
      else try { operation === 'propose' ? f.host.propose(work('fixture/reentry')) : f.host.status(work().requestId); } catch { /* adversarial swallow */ }
      return true;
    };
    const f = fixture({ validateCurrent:context => validate(context.phase), validateBeforeSend:() => validate('send') });
    try {
      if (stage === 'replay') { await f.host.propose(work()); enabled = true; }
      if (stage === 'dispatch' || stage === 'replay') assert.throws(() => f.host.propose(work()), /HYBRID_CURRENTNESS_DENIED/u);
      else await assert.rejects(f.host.propose(work()), /HYBRID_(FENCED|CURRENTNESS_DENIED)/u);
      await tick();
      assert.equal(f.host.snapshot().reason, operation === 'close' ? 'CLOSED' : operation === 'throw' ? 'CURRENTNESS_FAILED' : 'REENTRY');
      assert.equal(f.host.snapshot().fenceState, 'FENCED');
      assert.equal(f.control.fetched, stage === 'dispatch' || stage === 'send' ? 0 : 1);
    } finally { f.host.close(); }
  }
});

test('Host returns the exact session Promise and stores the real fence receipt only once', async () => {
  const originalPropose = HybridInferenceSession.prototype.propose, originalClose = HybridInferenceSession.prototype.close;
  let raw:ReturnType<HybridInferenceSession['propose']> | undefined, receipt:ReturnType<HybridInferenceSession['close']> | undefined, closes = 0;
  const f = fixture();
  try {
    HybridInferenceSession.prototype.propose = function(input) { raw = originalPropose.call(this, input); return raw; };
    const result = f.host.propose(work()); assert.equal(result, raw);
    HybridInferenceSession.prototype.propose = originalPropose;
    assert.deepEqual(await result, proposal);
    HybridInferenceSession.prototype.close = function() { closes++; receipt = originalClose.call(this); return receipt; };
    f.host.close(); f.host.close();
    assert.equal(closes, 0); assert.equal(f.host.snapshot().fenceState, 'PENDING');
    assert.equal(f.host.snapshot().fenceReceipt, null); assert.equal(f.host.snapshot().timerArmed, false);
    await tick();
    assert.equal(closes, 1); assert.equal(f.host.snapshot().fenceReceipt, receipt); assert(Object.isFrozen(receipt));
    f.host.close(); await tick(); assert.equal(closes, 1);
  } finally { HybridInferenceSession.prototype.propose = originalPropose; HybridInferenceSession.prototype.close = originalClose; f.host.close(); }
});

test('a failed deferred session close is a fixed sanitized failure, never a fabricated receipt or automatic retry', async () => {
  const original = HybridInferenceSession.prototype.close, f = fixture(); let closes = 0;
  try {
    HybridInferenceSession.prototype.close = function() { closes++; throw Error('fixture/private-close'); };
    f.host.close(); await tick();
    const snapshot = f.host.snapshot();
    assert.equal(snapshot.fenceState, 'FAILED'); assert.equal(snapshot.fenceReceipt, null);
    assert.equal(snapshot.fenceFailure, 'MEMORY_HOST_FENCE_FAILED'); assert(!JSON.stringify(snapshot).includes('private'));
    f.host.close(); await tick(); assert.equal(closes, 1);
    assert.throws(() => f.host.propose(work()), /HYBRID_CURRENTNESS_DENIED/u);
    assert.equal(f.control.fetched, 0);
  } finally { HybridInferenceSession.prototype.close = original; f.host.close(); }
});

test('startup failure never arms the timer; read failures and memory/clock seam reentry stop it permanently', async () => {
  for (const mode of ['initial-low','read-failure','read-reentry','clock-close']) {
    let host:LinuxMemoryHybridHost | undefined, reads = 0;
    host = createLinuxMemoryHybridHost({ ...config(), pollIntervalMs:5 }, { platform:'linux',
      readMeminfo:() => {
        reads++;
        if (mode === 'initial-low') return meminfo(0);
        if (host && mode === 'read-failure') throw Error('fixture/private-read');
        if (host && mode === 'read-reentry') { try { host.propose(work()); } catch { /* swallowed */ } }
        return meminfo();
      }, clock:() => { if (host && mode === 'clock-close') host.close(); return 1; }, fetch:async () => response() });
    try {
      if (mode === 'initial-low') { assert.equal(host.snapshot().timerArmed, false); assert.equal(reads, 1); }
      await delay(40);
      assert.equal(host.snapshot().reason, mode === 'initial-low' ? 'LOW_MEMORY' : mode === 'read-failure' ? 'READ_FAILED' : mode === 'read-reentry' ? 'REENTRY' : 'CLOSED');
      assert.equal(host.snapshot().fenceState, 'FENCED'); assert.equal(host.snapshot().timerArmed, false);
      const stoppedReads = reads; await delay(20); assert.equal(reads, stoppedReads);
    } finally { host.close(); }
  }
});

test('Host accepts only closed configuration, bounded native intervals and numeric loopback; snapshots are detached observations', async () => {
  const dependencies = { platform:'linux' as NodeJS.Platform, readMeminfo:() => meminfo(), clock:() => 1, fetch:async () => response() };
  for (const pollIntervalMs of [0,-1,0.5,NaN,Infinity,2_147_483_648])
    assert.throws(() => createLinuxMemoryHybridHost({ ...config(), pollIntervalMs }, dependencies), /MEMORY_HOST_POLL_INTERVAL/u);
  for (const endpoint of ['http://localhost/chat','https://example.com/chat','http://192.0.2.68/chat'])
    assert.throws(() => createLinuxMemoryHybridHost({ ...config(), http:{ ...config().http, endpoint } }, dependencies), /MEMORY_HOST_ENDPOINT/u);
  assert.throws(() => createLinuxMemoryHybridHost({ ...config(), reset:true } as LinuxMemoryHybridHostConfig, dependencies), /HYBRID_WIRE_SHAPE/u);
  assert.throws(() => createLinuxMemoryHybridHost(config(), { ...dependencies, setTimeout } as typeof dependencies), /HYBRID_WIRE_SHAPE/u);
  let getter = 0;
  assert.throws(() => createLinuxMemoryHybridHost({ ...config(), get pollIntervalMs() { getter++; return 10; } }, dependencies), /HYBRID_WIRE_SHAPE/u);
  assert.equal(getter, 0);
  const mutable = { ...config(), http:{ ...config().http }, memory:{ ...config().memory }, binding:{ ...binding() } };
  let observedSession = '';
  mutable.validateCurrent = context => { observedSession = context.binding.sessionId; return true; };
  const host = createLinuxMemoryHybridHost(mutable, dependencies);
  try {
    mutable.http.endpoint = 'http://192.0.2.68/chat'; mutable.memory.minimumAvailableBytes = 999999; mutable.binding.sessionId = 'changed';
    mutable.pollIntervalMs = 1; mutable.validateCurrent = () => false; dependencies.readMeminfo = () => meminfo(0);
    assert.deepEqual(await host.propose(work()), proposal); assert.equal(observedSession, 'fixture/session');
    // rebindSource derives from the construction-time copy, never the caller's mutated binding.
    observedSession = '';
    assert.equal(host.rebindSource({ sourceRef:{ id:'fixture/next', revision:2 } }), 'REBOUND'); assert.equal(observedSession, 'fixture/session');
    const snapshot = host.snapshot(); assert.equal(snapshot.pollIntervalMs, 60_000); assert.equal(snapshot.memory.config.minimumAvailableBytes, 1024);
    for (const item of [host,snapshot,snapshot.memory,snapshot.memory.config,snapshot.memory.observation]) assert(Object.isFrozen(item));
    assert.deepEqual(Object.keys(host).sort(), ['close','extractSelected','propose','rebindSource','snapshot','status']);
    assert.equal(snapshot.semantics, 'OBSERVATION_ONLY_NOT_PERMISSION_OR_RESERVATION');
    host.close(); assert.equal(snapshot.state, 'ACTIVE'); assert.equal(host.snapshot().state, 'CLOSED');
  } finally { host.close(); }
  await tick();
});

test('native Linux /proc + owned loopback + recursive timer close cleanly in a fresh Node process without pressure allocation',
  { skip:process.platform !== 'linux' ? 'Requires native Linux /proc; local development is synthetic only' : false }, () => {
    const code = `
      import assert from 'node:assert/strict';
      import { createServer } from 'node:http';
      import { setTimeout as delay } from 'node:timers/promises';
      import { createLinuxMemoryHybridHost } from ${JSON.stringify(new URL('../src/linux-memory-hybrid-host.ts', import.meta.url).href)};
      let posts = 0;
      const server = createServer((request, response) => {
        posts++; request.resume(); response.writeHead(200, {'content-type':'application/json'}); response.end(${JSON.stringify(replyBody())});
      });
      await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
      const selected = ${JSON.stringify(config())};
      selected.http.endpoint = 'http://127.0.0.1:' + server.address().port + '/chat';
      selected.memory = {minimumAvailableBytes:1,maxSampleAgeMs:5000}; selected.pollIntervalMs = 5;
      selected.validateCurrent = () => true; selected.validateBeforeSend = () => true;
      const host = createLinuxMemoryHybridHost(selected);
      let blocked;
      try {
        const initial = host.snapshot(); assert.equal(initial.state, 'ACTIVE');
        await delay(40);
        assert(host.snapshot().memory.observation.readCompletedAtMs > initial.memory.observation.readCompletedAtMs);
        assert.deepEqual(await host.propose(${JSON.stringify(work())}), ${JSON.stringify(proposal)}); assert.equal(posts, 1);
        blocked = createLinuxMemoryHybridHost({...selected,memory:{...selected.memory,minimumAvailableBytes:initial.memory.observation.totalBytes + 1}});
        assert.equal(blocked.snapshot().reason, 'LOW_MEMORY'); assert.equal(blocked.snapshot().timerArmed, false);
        host.close(); blocked.close(); await delay(0);
        assert.equal(host.snapshot().fenceState, 'FENCED'); assert.equal(host.snapshot().timerArmed, false);
        assert.equal(blocked.snapshot().fenceState, 'FENCED');
      } finally {
        host.close(); blocked?.close(); server.closeAllConnections(); await new Promise(resolve => server.close(resolve));
      }
      console.log(JSON.stringify({nativeLinux:true,arch:process.arch,posts,cleanExit:true}));
    `;
    const child = spawnSync(process.execPath, ['--input-type=module','-e',code], { encoding:'utf8', timeout:10_000, maxBuffer:65_536 });
    assert.equal(child.error, undefined); assert.equal(child.signal, null);
    assert.equal(child.status, 0, child.stderr); assert.equal(JSON.parse(child.stdout.trim()).posts, 1);
  });
