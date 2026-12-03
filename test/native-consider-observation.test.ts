import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { RequestBudget } from '../src/interaction.ts';
import { MemoryStore } from '../src/store.ts';
import { PublishedMemoryLiveChoiceHostError } from '../src/published-memory-live-choice-host.ts';
import { createRawTextHttpPort, createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { launchTextInstance, readNativeConsiderObservation, readNativeSevenOpportunityObservation } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceChoiceRequest } from '../src/text-instance-launcher.ts';
import type { NativeConsiderObservation, SevenObservationIntent } from '../src/native-seven-observation-types.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, tempRoot, tick } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

const prompt = 'Fresh ordinary observation fixture input.';
const text = 'Fresh ordinary observation fixture output.';
const sha = (value: string) => createHash('sha256').update(value, 'utf8').digest('hex');
function response(content: string): Response {
  return new Response(JSON.stringify({
    id: 'ordinary-fixture', object: 'chat.completion', created: 0, model: 'synthetic-model',
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 11 },
  }), { status: 200, headers: { 'content-type': 'application/json' } });
}
function model(diagnostics = true) {
  const bodies: string[] = [], steps: Array<() => Response | Promise<Response>> = [], releases: Array<() => void> = [];
  const fetcher = (async (url: Parameters<typeof fetch>[0], init?: RequestInit) => {
    assert.equal(String(url), 'http://127.0.0.1:9/v1/chat/completions'); assert(init);
    assert.equal(typeof init.body, 'string'); bodies.push(init.body as string);
    const step = steps.shift(); assert(step, 'UNPLANNED_SYNTHETIC_FETCH'); return step();
  }) as typeof fetch;
  const config = { endpoint: 'http://127.0.0.1:9/v1/chat/completions', protocol: 'openai-chat-completions' as const,
    model: 'synthetic-model', maxTokens: 256,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: 0, topP: 1 } };
  const raw = diagnostics ? createRawTextHttpPortWithDiagnostics(config, { fetch: fetcher }).port
    : createRawTextHttpPort(config, { fetch: fetcher });
  return { raw, bodies,
    answer(content: string, beforeReturn?: () => void) { steps.push(() => { beforeReturn?.(); return response(content); }); },
    hold(content: string) {
      let resolve!: (value: Response) => void, started!: () => void, released = false;
      const pending = new Promise<Response>(done => { resolve = done; });
      const entered = new Promise<void>(done => { started = done; });
      const release = () => { if (!released) { released = true; resolve(response(content)); } };
      releases.push(release); steps.push(() => { started(); return pending; }); return { entered, release };
    },
    releaseHeld() { for (const release of releases) release(); },
  };
}
async function fixture(t: TestContext, m: ReturnType<typeof model>, maxCalls = 3, timeoutMs = 5000) {
  const root = tempRoot(), memory = admission();
  let instance: TextInstance | undefined;
  t.diagnostic('SYNTHETIC_ROOT=' + root);
  t.after(async () => {
    const closing = instance?.close(); m.releaseHeld();
    try { await closing; await tick(); } finally { memory.close(); }
    if (instance !== undefined) assert.equal(instance.snapshot().live.actualPending, false);
  });
  // Portable owned fixtures; the run creator retains failures/UNKNOWN and owns any later cleanup.
  provision(root); mkdirSync(join(root, 'inbox'), { mode: 0o700 });
  const port = await freePort(), config = configFor({
    root, keys: generateKeySet(), port, raw: m.raw, memory, mode: 'create', scopeId: null, maxCalls,
  });
  instance = await launchTextInstance({ ...config, choice: { ...config.choice, timeoutMs },
    inbox: { mode: 'create', directory: join(root, 'inbox'), journalId: 'ordinary-observation-fixture', ttlMs: 60_000 } });
  const client = tlsClient(t, port), session = await login(client, () => instance!.issuePairingCode());
  await receive(client, session, prompt); assert(instance.inbox);
  const incoming = instance.inbox.received()[0]; assert(incoming);
  const selectedInbox = instance.inbox.save(incoming.reference).receipt.identity;
  return { instance, selectedInbox, request: (requestId: string) => ({ requestId, selection: instance!.select(emptySlots()) }) };
}
function read(observation: NativeConsiderObservation) {
  const snapshot = readNativeConsiderObservation(observation); assert(snapshot); return snapshot;
}
function intent(requestId: string): SevenObservationIntent {
  return { planId: 'scap-' + sha('ordinary-test-plan'), protocolSha256: sha('ordinary-test-protocol'),
    datasetSha256: sha('ordinary-test-dataset'), opportunityId: 'op-' + sha(requestId),
    promptId: 'ordinary-test-input', languageId: 'en', promptSha256: sha(prompt),
    capId: 'cap256', maxTokens: 256, nativeRequestId: requestId };
}

// Real launcher/host/raw factory only. No caller-created native observations or source registration.
test('ordinary ENTER captures its original raw request and partial usage, then one explicit seven uses a new selection', async t => {
  const m = model(), f = await fixture(t, m, 2);
  const auxiliaryId = 'observed-auxiliary', targetId = 'observed-target', targetIntent = intent(targetId);
  m.answer(decision('ENTER'));
  const observation = await f.instance.considerObserved(f.request(auxiliaryId)), auxiliary = read(observation);
  assert.deepEqual(auxiliary.nativeResult, { kind: 'DECIDED', cycleId: auxiliaryId, choice: 'ENTER', delivery: null });
  assert.equal(auxiliary.format, 'NATIVE_CONSIDER_OBSERVATION_V1'); assert.equal(auxiliary.nativeRequestId, auxiliaryId);
  assert.equal(auxiliary.collectionStatus, 'RECORDED'); assert.equal(auxiliary.asOf, 'HOST_RETURN');
  assert.equal(auxiliary.designConditions, 'NOT_EVALUATED'); assert.equal(auxiliary.source.run.id, f.instance.descriptor.scopeId);
  assert.equal(auxiliary.rawBinding, 'BOUND'); assert.equal(auxiliary.raw?.requestId, auxiliaryId);
  assert.equal(auxiliary.raw?.actualBodyUtf8, m.bodies[0]); assert.equal(auxiliary.raw?.postInvocationCount, 1);
  assert.equal(auxiliary.raw?.diagnostic?.promptTokens, 11);
  assert.equal(auxiliary.raw?.diagnostic?.completionTokens, null); assert.equal(auxiliary.raw?.diagnostic?.totalTokens, null);
  assert.equal(auxiliary.callsConsumedBefore, 0); assert.equal(auxiliary.callsConsumedAfter, 1);
  assert.equal(auxiliary.publicText, null); assert.equal(auxiliary.durableReservedForRequest, 'UNKNOWN');
  assert(Object.isFrozen(auxiliary)); assert(Object.isFrozen(auxiliary.source)); assert(Object.isFrozen(auxiliary.raw));
  assert.equal(readNativeConsiderObservation({ ...observation }), null);
  assert.equal(readNativeConsiderObservation(JSON.parse(JSON.stringify(auxiliary))), null);
  assert.equal(readNativeConsiderObservation(new Proxy(observation, {})), null);
  assert.equal(readNativeSevenOpportunityObservation(observation), null);
  const current = f.instance.snapshot().live;
  assert.equal(current.state, 'PARTICIPATING'); assert.equal(current.logicalPending, false); assert.equal(current.actualPending, false);
  m.answer(JSON.stringify({ version: 1, option: 'SPEAK', text }));
  const targetObservation = await f.instance.considerSevenObserved(f.request(targetId), targetIntent, f.selectedInbox);
  const target = readNativeSevenOpportunityObservation(targetObservation); assert(target);
  assert.equal(readNativeConsiderObservation(targetObservation), null);
  assert.equal(target.nativeResult.kind, 'SELECTED'); assert.equal(target.publicText, text);
  assert.equal(target.raw?.requestId, targetId); assert.equal(target.callsConsumedBefore, 1); assert.equal(target.callsConsumedAfter, 2);
  assert.equal(m.bodies.length, 2);
  assert.deepEqual(m.bodies.map(body => (JSON.parse(body) as { max_tokens: number }).max_tokens), [256, 256]);
});

test('request is copied before an observe callback can mutate ID, selection or receipt context; ordinary spaces stay valid', async t => {
  const getter = Object.getOwnPropertyDescriptor(RequestBudget.prototype, 'usage')!.get!;
  let callback: (() => void) | null = null, mutations = 0;
  t.mock.getter(RequestBudget.prototype, 'usage', function(this: RequestBudget) {
    const action = callback; callback = null; action?.();
    return Reflect.apply(getter, this, []) as RequestBudget['usage'];
  });
  const m = model(), f = await fixture(t, m);
  const receiptContext = f.instance.openReceiptContext();
  const request: { requestId: string; selection: TextInstanceChoiceRequest['selection'];
    receiptContext?: NonNullable<TextInstanceChoiceRequest['receiptContext']> } = { ...f.request(' ordinary A '), receiptContext };
  callback = () => { mutations++; request.requestId = 'later-B'; request.selection = { version: 1 }; delete request.receiptContext; };
  m.answer(decision('ENTER'));
  const snapshot = read(await f.instance.considerObserved(request));
  assert.equal(mutations, 1); assert.equal(request.requestId, 'later-B');
  assert.equal(snapshot.nativeRequestId, ' ordinary A '); assert.equal(snapshot.raw?.requestId, ' ordinary A ');
  assert.deepEqual(snapshot.nativeResult, { kind: 'DECIDED', cycleId: ' ordinary A ', choice: 'ENTER', delivery: null });
  assert.equal(snapshot.rawBinding, 'BOUND'); assert.equal(snapshot.callsConsumedAfter, 1); assert.equal(m.bodies.length, 1);
});

for (const state of ['AWAY', 'PAUSED', 'CLOSED'] as const) {
  test('bad ordinary request keeps original ' + state + ' precedence without invoking an accessor', async t => {
    const m = model(), f = await fixture(t, m), valid = f.request(' valid early ID ');
    let invoked = 0;
    const bad = { requestId: 'bad-shape', get selection(): TextInstanceChoiceRequest['selection'] {
      invoked++; throw new Error('MUST_NOT_READ_ACCESSOR');
    } };
    if (state === 'PAUSED') f.instance.pause();
    if (state === 'CLOSED') await f.instance.close();
    const expected = { kind: 'NOT_STARTED', code: state === 'AWAY' ? 'INVALID_REQUEST' : state };
    assert.deepEqual(await f.instance.consider(bad), expected);
    const snapshot = read(await f.instance.considerObserved(bad));
    assert.deepEqual(snapshot.nativeResult, expected); assert.equal(invoked, 0);
    assert.equal(snapshot.nativeRequestId, null); assert.equal(snapshot.rawBinding, 'NOT_ENTERED'); assert.equal(snapshot.raw, null);
    assert.equal(snapshot.callsConsumedBefore, 0); assert.equal(snapshot.callsConsumedAfter, 0); assert.equal(m.bodies.length, 0);
    if (state !== 'AWAY') {
      const early = read(await f.instance.considerObserved(valid));
      assert.equal(early.nativeRequestId, valid.requestId); assert.deepEqual(early.nativeResult, expected);
      assert.equal('cycleId' in early.nativeResult, false); assert.equal(early.rawBinding, 'NOT_ENTERED');
    }
  });
}

test('published selecting BUSY is captured in place without a second host call or getter read', async t => {
  const original = MemoryStore.prototype.retrievalSnapshotForRun;
  let callback: (() => void) | null = null;
  t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this: MemoryStore, ...args: Parameters<typeof original>) {
    const snapshot = Reflect.apply(original, this, args) as ReturnType<typeof original>;
    const action = callback; callback = null; action?.(); return snapshot;
  });
  const m = model(), f = await fixture(t, m), pending: Array<Promise<NativeConsiderObservation>> = [];
  let getters = 0, callbacks = 0;
  const bad = { requestId: 'selecting-input', get selection(): TextInstanceChoiceRequest['selection'] {
    getters++; throw new Error('MUST_NOT_READ_ACCESSOR');
  } };
  callback = () => { callbacks++; pending.push(f.instance.considerObserved(bad)); };
  assert.throws(() => f.instance.select(emptySlots()), (error: unknown) =>
    error instanceof PublishedMemoryLiveChoiceHostError && error.code === 'SELECTION_REFUSED');
  assert.equal(callbacks, 1); assert.equal(pending.length, 1);
  const snapshot = read(await pending[0]!);
  assert.deepEqual(snapshot.nativeResult, { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(snapshot.nativeRequestId, null); assert.equal(snapshot.rawBinding, 'NOT_ENTERED');
  assert.equal(snapshot.callsConsumedBefore, 0); assert.equal(snapshot.callsConsumedAfter, 0);
  assert.equal(getters, 0); assert.equal(m.bodies.length, 0);
});

test('finite HOST_RETURN capture stays in the original track slot when its callback closes the launcher', async t => {
  const getter = Object.getOwnPropertyDescriptor(RequestBudget.prototype, 'usage')!.get!;
  const closeVault = AnchoredVault.prototype.close, events: string[] = [];
  let callback: (() => void) | null = null;
  t.mock.getter(RequestBudget.prototype, 'usage', function(this: RequestBudget) {
    const action = callback; callback = null; action?.();
    return Reflect.apply(getter, this, []) as RequestBudget['usage'];
  });
  t.mock.method(AnchoredVault.prototype, 'close', function(this: AnchoredVault) {
    events.push('vault-close'); return Reflect.apply(closeVault, this, []);
  });
  const m = model(), f = await fixture(t, m), closing: Array<ReturnType<TextInstance['close']>> = [];
  m.answer(decision('ENTER'), () => { callback = () => {
    closing.push(f.instance.close()); events.push('capture-after-close-call');
  }; });
  const observation = await f.instance.considerObserved(f.request('close-during-capture')), snapshot = read(observation);
  assert.equal(closing.length, 1);
  await closing[0]!;
  assert.deepEqual(events, ['capture-after-close-call', 'vault-close']);
  assert.deepEqual(snapshot.nativeResult, { kind: 'DECIDED', cycleId: 'close-during-capture', choice: 'ENTER', delivery: null });
  assert.equal(snapshot.callsConsumedBefore, 0); assert.equal(snapshot.callsConsumedAfter, 1);
  assert.equal(snapshot.rawBinding, 'BOUND'); assert.equal(snapshot.collectionStatus, 'RECORDED');
  assert.equal(f.instance.snapshot().state, 'CLOSED'); assert.equal(read(observation), snapshot);
});

test('ordinary timeout and concurrent bad-request BUSY preserve original physical hold and one frozen return', { timeout: 15_000 }, async t => {
  const m = model(), f = await fixture(t, m, 2, 1000), held = m.hold(decision('ENTER'));
  const pending = f.instance.considerObserved(f.request('held-ordinary'));
  await held.entered;
  let invoked = 0;
  const busy = read(await f.instance.considerObserved({ requestId: 'busy-input',
    get selection(): TextInstanceChoiceRequest['selection'] { invoked++; throw new Error('MUST_NOT_READ_ACCESSOR'); } }));
  assert.deepEqual(busy.nativeResult, { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.equal(busy.nativeRequestId, null); assert.equal(busy.rawBinding, 'NOT_ENTERED'); assert.equal(invoked, 0);
  const observation = await pending, snapshot = read(observation), frozen = JSON.stringify(snapshot);
  assert.deepEqual(snapshot.nativeResult, { kind: 'UNKNOWN', cycleId: 'held-ordinary', code: 'TIMEOUT' });
  assert.equal(snapshot.rawBinding, 'BOUND'); assert.equal(snapshot.raw?.settlement, 'NOT_OBSERVED');
  assert.equal(snapshot.raw?.postInvocationCount, 1); assert.equal(snapshot.physicalPendingAtHostReturn, true);
  assert.equal(snapshot.callsConsumedBefore, 0); assert.equal(snapshot.callsConsumedAfter, 1);
  assert.equal(snapshot.raw?.diagnostic?.promptTokens, null); assert.equal(snapshot.publicText, null);
  held.release(); await tick(); // Cleanup only; no wait loop, second consider or late-update interface.
  assert.equal(f.instance.snapshot().live.actualPending, false); assert.equal(f.instance.snapshot().live.state, 'AWAY');
  assert.equal(read(observation), snapshot); assert.equal(JSON.stringify(read(observation)), frozen); assert.equal(m.bodies.length, 1);
});

test('plain default factory remains raw-unbound and default consider still returns its ordinary result', async t => {
  const m = model(false), f = await fixture(t, m, 2);
  m.answer(decision('REST'));
  const original = await f.instance.consider(f.request('plain-default'));
  assert.deepEqual(original, { kind: 'DECIDED', cycleId: 'plain-default', choice: 'REST', delivery: null });
  assert.equal(readNativeConsiderObservation(original), null);
  m.answer(decision('REST'));
  const snapshot = read(await f.instance.considerObserved(f.request('plain-observed')));
  assert.deepEqual(snapshot.nativeResult, { kind: 'DECIDED', cycleId: 'plain-observed', choice: 'REST', delivery: null });
  assert.equal(snapshot.rawBinding, 'UNBOUND'); assert.equal(snapshot.raw, null);
  assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 2); assert.equal(m.bodies.length, 2);
});

test('ordinary PUBLIC_TEXT captures actual offer-entry text without turning it into a delivery assertion', async t => {
  const m = model(), f = await fixture(t, m, 2); m.answer(decision('ENTER'));
  assert.equal(read(await f.instance.considerObserved(f.request('enter-public'))).nativeResult.kind, 'DECIDED');
  m.answer(decision('PUBLIC_TEXT', text));
  const snapshot = read(await f.instance.considerObserved(f.request('ordinary-public')));
  assert.equal(snapshot.nativeResult.kind, 'DECIDED');
  if (snapshot.nativeResult.kind === 'DECIDED') assert.equal(snapshot.nativeResult.choice, 'PUBLIC_TEXT');
  assert.equal(snapshot.publicText, text); assert.equal(snapshot.rawBinding, 'BOUND');
  assert.equal(snapshot.raw?.returnedContentUtf8Sha256, sha(decision('PUBLIC_TEXT', text)));
  assert.notEqual(snapshot.raw?.returnedContentUtf8Sha256, sha(text)); assert.equal(m.bodies.length, 2);
});

test('last-call exhaustion remains a raw-bound ordinary send-gate rejection with zero new post', async t => {
  const m = model(), f = await fixture(t, m, 1); m.answer(decision('ENTER'));
  const first = read(await f.instance.considerObserved(f.request('last-call')));
  assert.equal(first.nativeResult.kind, 'DECIDED'); assert.equal(first.callsConsumedAfter, 1);
  const snapshot = read(await f.instance.considerObserved(f.request('exhausted-call')));
  assert.deepEqual(snapshot.nativeResult, { kind: 'UNKNOWN', cycleId: 'exhausted-call', code: 'RAW_FAILURE' });
  assert.equal(snapshot.rawBinding, 'BOUND'); assert.equal(snapshot.raw?.sendGate, 'REJECTED');
  assert.equal(snapshot.raw?.postInvocationCount, 0); assert.equal(snapshot.raw?.diagnostic?.fetchStarted, false);
  assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 1);
  assert.equal(snapshot.durableReservedForRequest, 'UNKNOWN'); assert.equal(m.bodies.length, 1);
});
