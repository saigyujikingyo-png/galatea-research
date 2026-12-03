import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import test from 'node:test';
import { createLinuxMemoryAdmission, LINUX_MEMORY_ADMISSION_LIMITS } from '../src/linux-memory-admission.ts';
import type { LinuxMemoryAdmission, LinuxMemoryAdmissionConfig } from '../src/linux-memory-admission.ts';
import { createHybridHttpBackend } from '../src/hybrid-http.ts';
import { HybridBackendLane, HybridInferenceSession } from '../src/hybrid-inference.ts';
import { HYBRID_PROTOCOL } from '../src/hybrid-profile.ts';
import type { HybridBinding, HybridProfile } from '../src/hybrid-profile.ts';
import { createRawTextHttpPort } from '../src/raw-text-http.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';

const config = { minimumAvailableBytes:1024, maxSampleAgeMs:10 };
const meminfo = (available = 8, total = 16) => `MemTotal:       ${total} kB\nMemFree: 0 kB\nMemAvailable:   ${available} kB\nHugePages_Total: 0\n`;
function fixture() {
  const control = { now:100, text:meminfo(), reads:0, clocks:0 };
  const admission = createLinuxMemoryAdmission(config, { platform:'linux',
    readMeminfo:() => { control.reads++; return control.text; }, clock:() => { control.clocks++; return control.now; } });
  return { admission, control };
}
function deferred<T>() {
  let resolve!:(value:T) => void;
  const promise = new Promise<T>(yes => { resolve = yes; }); return { promise, resolve };
}
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }

test('memory admission parses exact kB values, retains only observation, and treats zero as a real low value', () => {
  const f = fixture(); let checks = 0;
  assert.equal(f.admission.check(() => { checks++; return true; }), true);
  const snapshot = f.admission.snapshot();
  assert.deepEqual(snapshot.observation, { totalBytes:16384, availableBytes:8192, readStartedAtMs:100, readCompletedAtMs:100 });
  assert.equal(snapshot.semantics, 'OBSERVATION_ONLY_NOT_PERMISSION_OR_RESERVATION');
  assert(Object.isFrozen(snapshot)); assert(Object.isFrozen(snapshot.config)); assert(Object.isFrozen(snapshot.observation));
  const clocks = f.control.clocks; f.control.now = 200;
  assert.deepEqual(f.admission.snapshot(), snapshot); assert.equal(f.control.clocks, clocks);
  f.control.text = meminfo(0);
  assert.equal(f.admission.check(() => { checks++; return true; }), false);
  assert.equal(f.admission.snapshot().observation?.availableBytes, 0);
  assert.equal(f.admission.snapshot().reason, 'LOW_MEMORY'); assert.equal(checks, 1);
  f.control.text = meminfo();
  assert.equal(f.admission.check(() => true), false); assert.equal(f.control.reads, 2);
  assert.equal(snapshot.observation?.availableBytes, 8192, 'old snapshot remains observation, never permission');
});

test('memory admission rejects missing/duplicate/malformed fields, invalid arithmetic, and overlong input without fallback', () => {
  const invalid = [
    'MemTotal: 16 kB\nMemFree: 8 kB\n', 'MemAvailable: 8 kB\n',
    meminfo() + 'MemTotal: 16 kB\n', meminfo() + 'MemAvailable: 8 kB\n',
    meminfo().replace('16 kB', '16 MB'), meminfo().replace('8 kB', '8 KB'),
    meminfo().replace('16 kB', '-16 kB'), meminfo().replace('16 kB', '1.5 kB'),
    meminfo().replace('16 kB', '9007199254740991 kB'),
    meminfo(17), meminfo(0, 0), meminfo() + 'MemAvailable = 8 kB\n', meminfo() + '\0',
  ];
  for (const text of invalid) {
    const f = fixture(); f.control.text = text;
    assert.equal(f.admission.check(() => { assert.fail('invalid sample must deny before currentness'); }), false);
    assert.equal(f.admission.snapshot().reason, 'INVALID_SAMPLE'); assert.equal(f.admission.snapshot().observation, null);
    f.control.text = meminfo(); assert.equal(f.admission.check(() => true), false); assert.equal(f.control.reads, 1);
  }
  const oversized = fixture(); oversized.control.text = 'x'.repeat(LINUX_MEMORY_ADMISSION_LIMITS.sampleBytes + 1);
  assert.equal(oversized.admission.check(() => true), false); assert.equal(oversized.admission.snapshot().reason, 'SAMPLE_TOO_LARGE');
  const bounded = fixture(); bounded.control.text += ' '.repeat(LINUX_MEMORY_ADMISSION_LIMITS.sampleBytes - bounded.control.text.length);
  assert.equal(bounded.admission.check(() => true), true);
});

test('memory admission sanitizes read/currentness errors and rejects non-Linux without reading', () => {
  const sentinel = 'fixture/private-source-or-callback';
  const failed = createLinuxMemoryAdmission(config, { platform:'linux', readMeminfo:() => { throw Error(sentinel); }, clock:() => 1 });
  assert.equal(failed.check(() => true), false); assert.equal(failed.snapshot().reason, 'READ_FAILED');
  assert(!JSON.stringify(failed.snapshot()).includes(sentinel));
  const f = fixture(); assert.equal(f.admission.check(() => { throw Error(sentinel); }), false);
  assert.equal(f.admission.snapshot().reason, 'CURRENTNESS_FAILED'); assert(!JSON.stringify(f.admission.snapshot()).includes(sentinel));
  for (const platform of ['win32','darwin'] as const) {
    const unsupported = createLinuxMemoryAdmission(config, { platform, readMeminfo:() => { assert.fail('must not read'); }, clock:() => { assert.fail('must not sample'); } });
    assert.equal(unsupported.check(() => true), false); assert.equal(unsupported.snapshot().reason, 'UNSUPPORTED_PLATFORM');
  }
  if (process.platform !== 'linux') {
    const native = createLinuxMemoryAdmission(config);
    assert.equal(native.check(() => true), false); assert.equal(native.snapshot().reason, 'UNSUPPORTED_PLATFORM');
  }
});

test('memory admission snapshots closed configuration/dependencies and close cannot reopen it', () => {
  for (const field of ['minimumAvailableBytes','maxSampleAgeMs'] as const) for (const value of [-1,1.5,NaN,Infinity,Number.MAX_SAFE_INTEGER + 1])
    assert.throws(() => createLinuxMemoryAdmission({ ...config, [field]:value }), /MEMORY_ADMISSION_CONFIG/u);
  assert.throws(() => createLinuxMemoryAdmission({ ...config, maxSampleAgeMs:0 }), /MEMORY_ADMISSION_CONFIG/u);
  assert.throws(() => createLinuxMemoryAdmission({ ...config, path:'/tmp/synthetic' } as LinuxMemoryAdmissionConfig), /MEMORY_ADMISSION_CONFIG/u);
  let getter = 0;
  assert.throws(() => createLinuxMemoryAdmission({ get minimumAvailableBytes() { getter++; return 0; }, maxSampleAgeMs:10 }), /MEMORY_ADMISSION_CONFIG/u);
  assert.equal(getter, 0);
  const mutable = { ...config }, dependencies = { platform:'linux' as NodeJS.Platform, readMeminfo:() => meminfo(), clock:() => 1 };
  const admission = createLinuxMemoryAdmission(mutable, dependencies);
  mutable.minimumAvailableBytes = 1_000_000; mutable.maxSampleAgeMs = 1;
  dependencies.platform = 'win32'; dependencies.readMeminfo = () => { throw Error('changed'); };
  assert.equal(admission.check(() => true), true); assert.deepEqual(admission.snapshot().config, config);
  admission.close(); admission.close(); assert.equal(admission.check(() => true), false);
  assert.equal(admission.snapshot().state, 'CLOSED'); assert.equal(admission.snapshot().observation, null);
});

test('slow reads/currentness and clock faults lock admission, including backward time across separate checks', () => {
  for (const stage of ['read','currentness'] as const) {
    let now = 100;
    const admission = createLinuxMemoryAdmission(config, { platform:'linux', clock:() => now,
      readMeminfo:() => { if (stage === 'read') now += 10; return meminfo(); } });
    assert.equal(admission.check(() => { if (stage === 'currentness') now += 10; return true; }), false);
    assert.equal(admission.snapshot().reason, 'STALE_SAMPLE'); now = 200;
    assert.equal(admission.check(() => true), false);
  }
  for (const stage of ['read','currentness','between'] as const) {
    let now = 100;
    const admission = createLinuxMemoryAdmission(config, { platform:'linux', clock:() => now,
      readMeminfo:() => { if (stage === 'read') now = 99; return meminfo(); } });
    if (stage === 'between') { assert.equal(admission.check(() => true), true); now = 99; }
    assert.equal(admission.check(() => { if (stage === 'currentness') now = 99; return true; }), false);
    assert.equal(admission.snapshot().reason, 'CLOCK_FAULT');
  }
  for (const clock of [() => NaN, () => Infinity, () => -1, () => { throw Error('fixture/private-clock'); }]) {
    const admission = createLinuxMemoryAdmission(config, { platform:'linux', clock, readMeminfo:() => meminfo() });
    assert.equal(admission.check(() => true), false); assert.equal(admission.snapshot().reason, 'CLOCK_FAULT');
  }
});

test('reentrant check or close from read/clock/currentness cannot grant admission', () => {
  for (const stage of ['read','clock','currentness'] as const) {
    let admission!:LinuxMemoryAdmission;
    admission = createLinuxMemoryAdmission(config, { platform:'linux',
      readMeminfo:() => { if (stage === 'read') admission.close(); return meminfo(); },
      clock:() => { if (stage === 'clock') admission.close(); return 1; } });
    assert.equal(admission.check(() => { if (stage === 'currentness') admission.close(); return true; }), false);
    assert.equal(admission.snapshot().state, 'CLOSED');
  }
  const f = fixture();
  assert.equal(f.admission.check(() => { assert.equal(f.admission.check(() => true), false); return true; }), false);
  assert.equal(f.admission.snapshot().reason, 'REENTRY');
});

const hash = 'a'.repeat(64);
function profile():HybridProfile { return { version:1, profileId:'fixture/memory',
  model:{ id:'fixture/model', revision:'a'.repeat(40), sha256:hash, precision:'fixture/fp32' },
  tokenizer:{ id:'fixture/tokenizer', revision:hash, sha256:hash }, processor:{ id:'fixture/processor', revision:hash, sha256:hash },
  chatTemplateSha256:hash, adapterSha256:null, routerAuxSha256:null,
  runtime:{ id:'fixture/runtime', buildSha256:hash, kernelSha256:hash, cacheLayoutSha256:hash, topologySha256:hash },
  modelModalities:['text'], stateFamilies:['attention-kv','ssm','convolution','position-prefix'], protocol:HYBRID_PROTOCOL }; }
function binding():HybridBinding { return { namespace:{ tenantId:'fixture/tenant', subjectId:'fixture/subject', personaId:'fixture/persona', relationshipId:'fixture/relation' },
  scopeId:'fixture/scope', generation:0, consentRevision:0, runtimeEpoch:0, permissionEpoch:0,
  sessionId:'fixture/session', purpose:'memory-proposal', evaluationGroup:'fixture/eval', sourceRefs:[{ id:'fixture/source', revision:1 }] }; }
const proposal = { kind:'claim', statement:'Synthetic memory admission.', basis:'self_report', validFrom:null, validTo:null };
const work = (requestId = 'fixture/request') => ({ requestId, selectedEvidence:[{ speakerId:'fixture/subject', speakerRole:'subject' as const,
  mode:'self_report' as const, selectedText:'Synthetic evidence.', occurredAt:null }] });
function replyBody() { return JSON.stringify({ choices:[{ index:0, finish_reason:'stop', message:{ role:'assistant', content:JSON.stringify(proposal) } }] }); }
const httpConfig = { endpoint:'http://127.0.0.1:1/chat', model:'fixture/model', protocol:'openai-chat-completions' as const };
function connect(admission:LinuxMemoryAdmission, raw:RawTextPort, currentness:(phase:string) => unknown = () => true) {
  const backend = createHybridHttpBackend({ rawText:raw, profile:profile(), validateBeforeSend:() => admission.check(() => currentness('send')) });
  const lane = new HybridBackendLane(backend);
  const session = () => new HybridInferenceSession({ lane, profile:profile(), binding:binding(),
    validateCurrent:context => admission.check(() => currentness(context.phase)) });
  return { lane, session };
}
async function loopback() {
  let posts = 0;
  const server = createServer((req, res) => { posts++; req.resume(); res.writeHead(200, { 'content-type':'application/json' }); res.end(replyBody()); });
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  return { endpoint:`http://127.0.0.1:${(server.address() as AddressInfo).port}/chat`, posts:() => posts,
    async close() { server.closeAllConnections(); await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve())); } };
}

test('memory admission shares dispatch/send/deliver/replay gates with one loopback send; nonce/session/replay cannot bypass a trip', async () => {
  const f = fixture(), owned = await loopback(), phases:string[] = [];
  const shared = connect(f.admission, createRawTextHttpPort({ ...httpConfig, endpoint:owned.endpoint }), phase => { phases.push(phase); return true; });
  const owner = shared.session(), peer = shared.session();
  try {
    assert.deepEqual(await owner.propose(work()), proposal); assert.deepEqual(await owner.propose(work()), proposal);
    assert.deepEqual(phases, ['dispatch','send','deliver','replay']); assert.equal(f.control.reads, 4); assert.equal(owned.posts(), 1);
    f.control.text = meminfo(0);
    assert.throws(() => owner.propose(work()), /HYBRID_CURRENTNESS_DENIED/u);
    assert.equal(owner.status('fixture/request')?.state, 'completed', 'replay denial does not rewrite the old completed record');
    f.control.text = meminfo();
    assert.throws(() => owner.propose(work('fixture/new-nonce')), /HYBRID_CURRENTNESS_DENIED/u);
    assert.throws(() => peer.propose(work('fixture/new-session')), /HYBRID_CURRENTNESS_DENIED/u);
    assert.equal(owned.posts(), 1); assert.equal(f.admission.snapshot().state, 'TRIPPED');
  } finally { owner.close(); peer.close(); await owned.close(); }
});

test('memory drop after dispatch admission is caught by the final send gate with zero fetch and consumed UNKNOWN', async () => {
  const f = fixture(); let fetched = 0;
  const raw = createRawTextHttpPort(httpConfig, { fetch:async () => { fetched++; return new Response(replyBody(), { headers:{ 'content-type':'application/json' } }); } });
  const shared = connect(f.admission, raw, phase => { if (phase === 'dispatch') f.control.text = meminfo(0); return true; });
  const owner = shared.session();
  try {
    await assert.rejects(owner.propose(work()), /HYBRID_BACKEND_FAILED/u);
    assert.equal(fetched, 0); assert.equal(owner.status('fixture/request')?.state, 'unknown_after_dispatch');
    assert.equal(owner.status('fixture/request')?.transportSettled, true);
    assert.throws(() => owner.propose(work()), /HYBRID_UNKNOWN/u); assert.equal(fetched, 0);
  } finally { owner.close(); }
});

test('denied currentness still locks admission after stale or backward time and recovery cannot reopen it', () => {
  for (const mutation of ['slow','backward'] as const) {
    const f = fixture();
    assert.equal(f.admission.check(() => { f.control.now = mutation === 'slow' ? 110 : 99; return false; }), false);
    assert.equal(f.admission.snapshot().state, 'TRIPPED');
    assert.equal(f.admission.snapshot().reason, mutation === 'slow' ? 'STALE_SAMPLE' : 'CLOCK_FAULT');
    f.control.now = 111;
    assert.equal(f.admission.check(() => true), false); assert.equal(f.control.reads, 1);
  }
});

test('nonliteral permission survives slow/backward/closing callbacks while gates observe rejected promises and thenables', async () => {
  for (const gate of ['raw','hybrid'] as const) for (const mutation of ['slow','backward','close'] as const)
    for (const kind of ['promise','thenable'] as const) {
    const f = fixture(); let fetched = 0;
    const raw = createRawTextHttpPort(httpConfig, { fetch:async () => { fetched++; return new Response(replyBody()); } });
    const denied = () => {
      if (mutation === 'slow') f.control.now += 10;
      else if (mutation === 'backward') f.control.now--;
      else f.admission.close();
      if (kind === 'promise') return Promise.reject(Error('fixture/private-permission-rejection'));
      return { then(_yes:unknown, no:(error:Error) => void) { no(Error('fixture/private-thenable-rejection'));
        return Promise.reject(Error('fixture/private-returned-rejection')); } };
    };
    if (gate === 'raw') await assert.rejects(raw.generate({ requestId:'fixture/denied', signal:new AbortController().signal,
      messages:[{ role:'user', content:'Synthetic' }], validateBeforeSend:() => f.admission.check(denied) }), /RAW_TEXT_SEND_DENIED/u);
    else {
      const owner = connect(f.admission, raw, denied).session();
      try { assert.throws(() => owner.propose(work()), /HYBRID_CURRENTNESS_DENIED/u); } finally { owner.close(); }
    }
    await tick(); assert.equal(fetched, 0);
    assert.equal(f.admission.snapshot().state, mutation === 'close' ? 'CLOSED' : 'TRIPPED');
    assert.equal(f.admission.snapshot().reason, mutation === 'close' ? 'CLOSED' : mutation === 'slow' ? 'STALE_SAMPLE' : 'CLOCK_FAULT');
    f.control.now = 111;
    assert.equal(f.admission.check(() => true), false); assert.equal(f.control.reads, 1);
  }
  for (const denied of [false, undefined, null, 1, 'true', {}, { then() {} }]) {
    const f = fixture(); assert.equal(f.admission.check(() => denied), denied);
  }
});

test('supervisor tick fences outside gates while ignored abort and delayed cancellation hold raw/lane until settlement', async () => {
  const f = fixture(), pending = deferred<Response>(), cleanup = deferred<void>(); let fetched = 0, canceled = 0;
  const raw = createRawTextHttpPort(httpConfig, { fetch:() => { fetched++; return pending.promise; } });
  const shared = connect(f.admission, raw), owner = shared.session(), peer = shared.session();
  const active = owner.propose(work()), outcome = assert.rejects(active, /HYBRID_FENCED/u);
  try {
    await tick(); f.control.text = meminfo(0);
    assert.equal(f.admission.check(() => true), false);
    assert.deepEqual(owner.invalidate('fixture/memory-pressure'), { logicalFenced:true, backendStopConfirmed:false, epoch:1 });
    await outcome;
    assert.equal(owner.status('fixture/request')?.transportSettled, false);
    pending.resolve(new Response(new ReadableStream<Uint8Array>({
      start(controller) { controller.enqueue(new TextEncoder().encode(replyBody())); },
      cancel() { canceled++; return cleanup.promise; },
    }), { headers:{ 'content-type':'application/json' } }));
    await tick(); assert.equal(canceled, 1);
    await assert.rejects(raw.generate({ requestId:'fixture/raw-peer', signal:new AbortController().signal,
      messages:[{ role:'user', content:'Synthetic' }], validateBeforeSend:() => true }), /RAW_TEXT_BUSY/u);
    assert.throws(() => peer.propose(work('fixture/peer')), /HYBRID_LANE_BUSY/u);
    assert.equal(owner.status('fixture/request')?.transportSettled, false); assert.equal(fetched, 1);
    cleanup.resolve(); await tick();
    assert.equal(owner.status('fixture/request')?.transportSettled, true);
    assert.equal(owner.status('fixture/request')?.state, 'unknown_after_dispatch');
    assert.throws(() => owner.propose(work()), /HYBRID_UNKNOWN/u);
    assert.throws(() => peer.propose(work('fixture/peer')), /HYBRID_CURRENTNESS_DENIED/u); assert.equal(fetched, 1);
  } finally { pending.resolve(new Response(replyBody())); cleanup.resolve(); owner.close(); peer.close(); }
});

test('native Linux fixed /proc/meminfo path admits a low test threshold through loopback and rejects above MemTotal without allocation',
  { skip:process.platform !== 'linux' ? 'Linux native /proc/meminfo is unavailable; synthetic and unsupported paths are tested separately' : false }, async () => {
    const admission = createLinuxMemoryAdmission({ minimumAvailableBytes:1, maxSampleAgeMs:5000 });
    assert.equal(admission.check(() => true), true);
    const total = admission.snapshot().observation!.totalBytes;
    const denied = createLinuxMemoryAdmission({ minimumAvailableBytes:total + 1, maxSampleAgeMs:5000 });
    const owned = await loopback(), raw = createRawTextHttpPort({ ...httpConfig, endpoint:owned.endpoint });
    const owner = connect(admission, raw).session(), blocked = connect(denied, raw).session();
    try {
      assert.deepEqual(await owner.propose(work()), proposal); assert.equal(owned.posts(), 1);
      assert.throws(() => blocked.propose(work('fixture/high-threshold')), /HYBRID_CURRENTNESS_DENIED/u);
      assert.equal(denied.snapshot().reason, 'LOW_MEMORY'); assert.equal(owned.posts(), 1);
    } finally { owner.close(); blocked.close(); admission.close(); denied.close(); await owned.close(); }
  });
