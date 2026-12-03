import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test, type TestContext } from 'node:test';
import { RawOperationPermit } from '../src/interaction.ts';
import { CoreError } from '../src/validation.ts';
import { createStaticImagePerception } from '../src/static-image-perception.ts';
import type { StaticImagePerceptionConfig, StaticImagePerceptionResult, StaticImageRequest,
  StaticImageWorkerCall, StaticImageWorkerReceipt } from '../src/static-image-perception.ts';
import { epoch, ready, replace, reset } from './scene-authority-fixtures.ts';

// Independent contract tests: actual Store/SF0/permit gates; only worker I/O is synthetic.
const workerId = 'synthetic-independent-image-worker';
const model = Object.freeze({ id: 'synthetic-image-model', version: 'frozen-v1' });
const literal = 'Synthetic model claim: Cafe\u0301 is printed on the cup.';
const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
const signal = () => new AbortController().signal;
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = Object.freeze(new Promise<T>(yes => { resolve = yes; }));
  return { promise, resolve };
}
async function within<T>(promise: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([promise, new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error('independent harness deadline exceeded')), 2000);
    })]);
  } finally { if (timer !== undefined) clearTimeout(timer); }
}
function receipt(call: StaticImageWorkerCall): StaticImageWorkerReceipt {
  return { version: 1, kind: 'static_image_worker_receipt', workerId, requestId: call.requestId,
    requestDigest: call.requestDigest, mediaSha256: call.mediaSha256, model: { ...call.model },
    question: call.question, status: 'COMPLETED', literalText: literal };
}
function fixture(t: TestContext) {
  const native = ready(t, 'observation');
  const consumer = native.service.register(native.binding);
  reset(native.service, native.binding, consumer);
  const frame = replace(native.service, native.binding, consumer).frame;
  // Fixed synthetic 1x1 PNG; these tests do not claim image decoding or model quality.
  const bytes = Uint8Array.from(Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', 'base64'));
  const root = { id: native.root.id, revision: native.root.revision };
  const request: StaticImageRequest = { version: 1, kind: 'static_image_request', id: 'synthetic-image-request',
    epoch: epoch(native.scope), sourceRefs: [root], media: { sha256: sha256(bytes), modality: 'image',
      acquisition: 'synthetic', sourceRef: root, capturedAt: 1000, acquiredAt: 1000 }, validUntil: 200_000,
    model: { ...model }, question: 'What text is printed on the synthetic cup?', task: 'directed_qa', normalization: 'NFC' };
  const source = { service: native.service, binding: native.binding, consumer, frame };
  const permit = new RawOperationPermit(), generation = new AbortController(), calls: StaticImageWorkerCall[] = [];
  const config = (process?: (call: StaticImageWorkerCall) => Promise<string>): StaticImagePerceptionConfig => ({
    source, permit, worker: { id: workerId, model, generation: generation.signal, process(call) {
      calls.push(call); call.validateBeforeUse();
      return process ? process(call) : Object.freeze(Promise.resolve(JSON.stringify(receipt(call))));
    } }, authorize: () => true, requestJson: JSON.stringify(request), bytes, timeoutMs: 1000,
  });
  return { ...native, source, request, bytes, permit, generation, calls, config };
}
function bodyFree(result: StaticImagePerceptionResult) {
  assert.notEqual(result.status, 'COMPLETED');
  assert.deepEqual(Object.keys(result).sort(), ['code', 'status']);
  assert.ok(!JSON.stringify(result).includes(literal));
}
async function refusedBeforeWorker(config: StaticImagePerceptionConfig) {
  let operation;
  try { operation = createStaticImagePerception(config); }
  catch (error) { assert.ok(error instanceof CoreError, 'a factory refusal must be a native error'); return; }
  const result = await operation.execute(signal());
  assert.equal(result.status, 'NOT_STARTED'); bodyFree(result);
}

test('native scene source yields only an attributed model claim, with unchanged caller bytes and Store', async t => {
  const f = fixture(t), original = f.bytes.slice(), database = f.store.snapshot(), writes = f.persisted();
  const phases: string[] = [];
  const operation = createStaticImagePerception({ ...f.config(call => {
    assert.notEqual(call.bytes, f.bytes); assert.deepEqual(call.bytes, original);
    assert.equal(call.mediaSha256, sha256(original));
    assert.equal(call.question, f.request.question); assert.deepEqual(call.model, model);
    return Object.freeze(Promise.resolve(JSON.stringify(receipt(call))));
  }), authorize(context) { phases.push(context.phase); return true; } });
  assert.deepEqual(operation.snapshot(), { state: 'READY', permitBusy: false });
  const result = await operation.execute(signal());
  assert.equal(result.status, 'COMPLETED'); if (result.status !== 'COMPLETED') return;
  const view = result.observation, declaration = view.declaration;
  assert.equal(view.ok, true); assert.equal(view.freshness, 'CURRENT');
  assert.equal(view.sourceAuthentication, 'NOT_AUTHENTICATED'); assert.equal(view.factAdmission, 'NOT_ESTABLISHED');
  assert.equal(view.authorization, 'NOT_GRANTED');
  assert.deepEqual(declaration.sourceRefs, f.request.sourceRefs);
  assert.deepEqual(declaration.epoch, f.request.epoch); assert.deepEqual(declaration.media, f.request.media);
  assert.equal(declaration.observedAt, 100_000); assert.equal(declaration.provenance.kind, 'derived');
  assert.equal(declaration.evidence.kind, 'model_claim'); assert.equal(declaration.evidence.literalText, literal);
  assert.deepEqual(declaration.evidence.normalization, { form: 'NFC', text: literal.normalize('NFC') });
  assert.deepEqual(declaration.consent, { status: 'UNKNOWN', purposes: [], receiptHash: null });
  assert.deepEqual(declaration.retention, { mode: 'none' });
  assert.equal(result.requestDigest, f.calls[0]!.requestDigest); assert.match(result.receiptSha256, /^[a-f0-9]{64}$/);
  assert.ok(phases.includes('before') && phases.includes('after'));
  assert.deepEqual(f.bytes, original); assert.deepEqual(f.store.snapshot(), database); assert.equal(f.persisted(), writes);
  assert.equal(f.calls.length, 1); assert.equal(f.permit.active, false);
  const repeated = await operation.execute(signal());
  assert.deepEqual(repeated, { status: 'NOT_STARTED', code: 'ALREADY_USED' });
  assert.equal(f.calls.length, 1);
});

for (const fault of ['copy-frame', 'copy-binding', 'copy-consumer', 'wrong-service', 'reset-frame', 'revoked', 'acknowledged', 'pause-resume'] as const)
test(`invalid native source ${fault} reaches no worker`, async t => {
  const f = fixture(t), source = { ...f.source };
  if (fault === 'copy-frame') source.frame = { ...source.frame };
  if (fault === 'copy-binding') source.binding = { ...source.binding };
  if (fault === 'copy-consumer') source.consumer = { ...source.consumer };
  if (fault === 'wrong-service') source.service = fixture(t).service;
  if (fault === 'reset-frame') {
    source.consumer = f.service.register(f.binding);
    source.frame = f.service.pull(f.binding, source.consumer)!.frame;
  }
  if (fault === 'revoked') f.store.revoke(f.scope, f.root);
  if (fault === 'acknowledged') f.service.acknowledge(f.binding, source.consumer, source.frame);
  if (fault === 'pause-resume') {
    f.service.pause(f.binding); f.service.resume(f.binding); f.service.stage(f.binding, JSON.stringify(f.packet));
  }
  await refusedBeforeWorker({ ...f.config(), source });
  assert.equal(f.calls.length, 0); assert.equal(f.permit.active, false);
});

for (const fault of ['bytes-hash', 'model-version', 'event-root'] as const)
test(`request ${fault} mismatch cannot dispatch`, async t => {
  const f = fixture(t), request = structuredClone(f.request);
  if (fault === 'bytes-hash') request.media.sha256 = '0'.repeat(64);
  if (fault === 'model-version') request.model.version = 'different-version';
  if (fault === 'event-root') {
    const other = f.event('unbound-synthetic-root');
    request.sourceRefs = [{ id: other.id, revision: other.revision }];
    request.media.sourceRef = { ...request.sourceRefs[0]! };
  }
  await refusedBeforeWorker({ ...f.config(), requestJson: JSON.stringify(request) });
  assert.equal(f.calls.length, 0); assert.equal(f.permit.active, false);
});

for (const field of ['workerId', 'requestId', 'requestDigest', 'mediaSha256', 'model', 'question'] as const)
test(`settled worker receipt with a wrong ${field} is body-free REJECTED`, async t => {
  const f = fixture(t), operation = createStaticImagePerception(f.config(call => {
    const value = receipt(call);
    if (field === 'model') value.model.version = 'wrong-version';
    else value[field] = field.endsWith('Digest') || field === 'mediaSha256' ? '0'.repeat(64) : 'wrong-bound-value';
    return Object.freeze(Promise.resolve(JSON.stringify(value)));
  }));
  const result = await operation.execute(signal());
  assert.equal(result.status, 'REJECTED'); bodyFree(result);
  assert.equal(f.calls.length, 1); assert.equal(f.permit.active, false);
});

for (const answer of [false, 'truthy-string', Promise.resolve(true)] as const)
test(`a host use check returning ${typeof answer} cannot replace explicit true`, async t => {
  const f = fixture(t);
  await refusedBeforeWorker({ ...f.config(), authorize: () => answer });
  assert.equal(f.calls.length, 0); assert.equal(f.permit.active, false);
});

for (const phase of ['before', 'after'] as const)
test(`native revocation inside the ${phase} authorization callback closes the following boundary`, async t => {
  const f = fixture(t); let revoked = false;
  const operation = createStaticImagePerception({ ...f.config(), authorize(context) {
    if (context.phase === phase && !revoked) { revoked = true; f.store.revoke(f.scope, f.root); }
    return true;
  } });
  const result = await operation.execute(signal());
  assert.ok(revoked); assert.equal(result.status, phase === 'before' ? 'NOT_STARTED' : 'REJECTED');
  bodyFree(result); assert.equal(f.calls.length, phase === 'before' ? 0 : 1); assert.equal(f.permit.active, false);
});

test('native source revocation by the worker callback cannot release a model claim', { timeout: 10_000 }, async t => {
  const f = fixture(t), operation = createStaticImagePerception(f.config(call => {
    f.store.revoke(f.scope, f.root);
    return Object.freeze(Promise.resolve(JSON.stringify(receipt(call))));
  }));
  const result = await operation.execute(signal());
  assert.ok(result.status === 'REJECTED' || result.status === 'UNKNOWN'); bodyFree(result);
  await within(f.permit.waitForIdle(t.signal)); assert.equal(f.calls.length, 1); assert.equal(f.permit.active, false);
});

for (const reason of ['caller-abort', 'timeout', 'worker-generation'] as const)
test(`${reason} keeps the real shared permit until settlement and drops the late result`, { timeout: 10_000 }, async t => {
  const f = fixture(t), raw = deferred<string>(), entered = deferred<void>(), controller = new AbortController();
  const operation = createStaticImagePerception({ ...f.config(() => { entered.resolve(); return raw.promise; }),
    timeoutMs: reason === 'timeout' ? 50 : 30_000 });
  const pending = operation.execute(controller.signal);
  try {
    await within(entered.promise);
    if (reason === 'caller-abort') controller.abort();
    if (reason === 'worker-generation') f.generation.abort();
    const result = await within(pending);
    assert.equal(result.status, 'UNKNOWN'); bodyFree(result);
    assert.equal(f.calls[0]!.signal.aborted, true);
    assert.equal(f.permit.active, true); assert.equal(operation.snapshot().permitBusy, true);
    const next = f.config();
    await refusedBeforeWorker({ ...next, worker: { ...next.worker, generation: signal() },
      requestJson: JSON.stringify({ ...f.request, id: 'synthetic-next-explicit-request' }) });
    assert.equal(f.calls.length, 1); assert.equal(f.permit.active, true);
  } finally {
    controller.abort(); const call = f.calls[0]; raw.resolve(call ? JSON.stringify(receipt(call)) : '{}');
    await within(f.permit.waitForIdle(t.signal)); await within(pending);
  }
  assert.equal(f.permit.active, false);
  assert.deepEqual(operation.snapshot(), { state: 'UNKNOWN', permitBusy: false });
  const repeated = await operation.execute(signal());
  assert.deepEqual(repeated, { status: 'NOT_STARTED', code: 'ALREADY_USED' }); assert.equal(f.calls.length, 1);
});

for (const behavior of ['throw', 'thenable'] as const)
test(`${behavior} after worker entry cannot counterfeit a physical settlement witness`, { timeout: 10_000 }, async t => {
  const f = fixture(t); let assimilated = 0;
  const operation = createStaticImagePerception({ ...f.config(call => {
    if (behavior === 'throw') throw new Error('synthetic worker threw after possible dispatch');
    return { then(resolve: (value: string) => void) { assimilated++; resolve(JSON.stringify(receipt(call))); } } as unknown as Promise<string>;
  }), timeoutMs: 50 });
  const result = await operation.execute(signal());
  assert.equal(result.status, 'UNKNOWN'); bodyFree(result);
  assert.equal(assimilated, 0); assert.equal(f.calls.length, 1);
  assert.equal(f.permit.active, true); assert.equal(operation.snapshot().permitBusy, true);
  await refusedBeforeWorker({ ...f.config(), requestJson: JSON.stringify({ ...f.request, id: 'blocked-new-request' }) });
  assert.equal(f.calls.length, 1);
  t.diagnostic('Synthetic witness unavailable: this isolated permit intentionally remains held; no external work was started.');
});

test('a settled UNKNOWN receipt releases only the local lifetime and never supplies an observation', async t => {
  const f = fixture(t), operation = createStaticImagePerception(f.config(call => {
    const { literalText: _discarded, ...bound } = receipt(call) as Extract<StaticImageWorkerReceipt, { status: 'COMPLETED' }>;
    return Object.freeze(Promise.resolve(JSON.stringify({ ...bound, status: 'UNKNOWN' })));
  }));
  const result = await operation.execute(signal());
  assert.equal(result.status, 'UNKNOWN'); bodyFree(result);
  assert.equal(f.permit.active, false); assert.equal(f.calls.length, 1);
});

test('caller buffer reuse during processing cannot mutate the detached worker bytes', async t => {
  const f = fixture(t), captured = f.bytes.slice(), database = f.store.snapshot();
  const operation = createStaticImagePerception(f.config(call => {
    assert.deepEqual(call.bytes, captured); assert.equal(call.mediaSha256, sha256(captured));
    f.bytes.fill(17); assert.deepEqual(call.bytes, captured);
    return Object.freeze(Promise.resolve(JSON.stringify(receipt(call))));
  }));
  const result = await operation.execute(signal());
  assert.equal(result.status, 'COMPLETED'); assert.deepEqual(f.bytes, new Uint8Array(captured.length).fill(17));
  assert.deepEqual(f.store.snapshot(), database); assert.equal(f.calls.length, 1);
});

// New architecture-review counterexamples, frozen before running the reviewed worker head.
for (const phase of ['before', 'after'] as const)
test(`synchronous ${phase} authorization cannot outrun the original deadline`, { timeout: 10_000 }, async t => {
  const f = fixture(t); let delayed = false;
  const operation = createStaticImagePerception({ ...f.config(), timeoutMs: 30, authorize(context) {
    if (context.phase === phase && !delayed) {
      delayed = true;
      const until = performance.now() + 80;
      while (performance.now() < until) { /* Deliberately prevent the event-loop timeout from firing. */ }
    }
    return true;
  } });
  const result = await within(operation.execute(t.signal));
  assert.ok(delayed);
  assert.equal(result.status, phase === 'before' ? 'NOT_STARTED' : 'REJECTED'); bodyFree(result);
  assert.equal(f.calls.length, phase === 'before' ? 0 : 1); assert.equal(f.permit.active, false);
});

for (const reason of ['proxy', 'code-getter'] as const)
test(`a native worker rejection with ${reason} is settled without executing error hooks`, async t => {
  const f = fixture(t); let hookReads = 0;
  const hook = () => { hookReads++; throw new Error('synthetic error object hook must not run'); };
  const hostile = reason === 'proxy'
    ? new Proxy(Object.create(null) as object, { getPrototypeOf: hook, get: hook, getOwnPropertyDescriptor: hook })
    : Object.defineProperty(new CoreError('SYNTHETIC_UNTRUSTED_CODE'), 'code', { get: hook });
  const operation = createStaticImagePerception(f.config(() => Object.freeze(Promise.reject(hostile))));
  const execution = await operation.execute(t.signal).then(value => ({ value }), error => ({ error }));
  assert.ok('value' in execution, 'execute must return sanitized metadata instead of rejecting through an error hook');
  const result = execution.value;
  assert.equal(result.status, 'REJECTED'); bodyFree(result);
  assert.equal(hookReads, 0); assert.equal(f.calls.length, 1); assert.equal(f.permit.active, false);
});
