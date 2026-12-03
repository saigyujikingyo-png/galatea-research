import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { PublishedMemoryLiveChoiceHostError } from '../src/published-memory-live-choice-host.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { launchTextInstance, readNativeSevenOpportunityObservation } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceSnapshot } from '../src/text-instance-launcher.ts';
import type { InboxIdentity } from '../src/text-instance-inbox-journal.ts';
import type { NativeSevenOpportunityObservation, SevenObservationIntent } from '../src/native-seven-observation-types.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, tempRoot, tick } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

// Test-only two-stage mechanism. No formal plan, model, old data, scheduler or initial-state override.
// The same fixed-cap factory serves both phases: this does not isolate a seven-only cap effect.
type Cap = SevenObservationIntent['maxTokens'];
type PairInput = Readonly<{
  auxiliaryRequestId: string;
  targetIntent: SevenObservationIntent;
  selectedInbox: InboxIdentity;
}>;
type PairResult = {
  before: TextInstanceSnapshot | null;
  auxiliaryInvoked: boolean;
  auxiliaryResult: Awaited<ReturnType<TextInstance['consider']>> | null;
  auxiliaryError: unknown;
  afterAux: TextInstanceSnapshot | null;
  auxiliaryRaw: null;
  auxiliaryUsage: 'UNKNOWN';
  targetInvoked: boolean;
  targetObservation: NativeSevenOpportunityObservation | null;
  targetError: unknown;
};

// Both request IDs are fixed by the caller before any selection or native entry.
// No wait/retry follows a failed precondition. Snapshots are separate reads, not new admission proof.
async function runPair(instance: TextInstance, input: PairInput): Promise<PairResult> {
  const auxiliaryRequestId = input.auxiliaryRequestId, targetRequestId = input.targetIntent.nativeRequestId;
  assert.notEqual(auxiliaryRequestId, targetRequestId);
  const result: PairResult = {
    before: null, auxiliaryInvoked: false, auxiliaryResult: null, auxiliaryError: null, afterAux: null,
    // Ordinary consider exposes no original raw Promise; even fixture usage cannot fill this gap.
    auxiliaryRaw: null, auxiliaryUsage: 'UNKNOWN',
    targetInvoked: false, targetObservation: null, targetError: null,
  };
  try {
    result.before = instance.snapshot();
    const selection = instance.select(emptySlots());
    result.auxiliaryInvoked = true;
    result.auxiliaryResult = await instance.consider({ requestId: auxiliaryRequestId, selection });
    result.afterAux = instance.snapshot();
  } catch (error) {
    result.auxiliaryError = error; // Includes an actual selection refusal before consider was invoked.
    return result;
  }
  const auxiliary = result.auxiliaryResult, after = result.afterAux;
  if (auxiliary?.kind !== 'DECIDED' || auxiliary.choice !== 'ENTER' || after === null
    || after.live.state !== 'PARTICIPATING' || after.live.logicalPending !== false
    || after.live.actualPending !== false) return result;
  try {
    // Selecting earlier would retire the auxiliary selection; selecting here does not bypass any gate.
    const selection = instance.select(emptySlots());
    result.targetInvoked = true;
    result.targetObservation = await instance.considerSevenObserved(
      { requestId: targetRequestId, selection }, input.targetIntent, input.selectedInbox);
  } catch (error) {
    result.targetError = error; // An invoked call with no observation is distinct from no target call.
  }
  return result;
}

const prompt = 'New synthetic input for the auxiliary participation pair.';
const publicText = 'New synthetic response from the target phase.';
const seven = () => JSON.stringify({ version: 1, option: 'SPEAK', text: publicText });
const sha = (text: string) => createHash('sha256').update(text, 'utf8').digest('hex');
function pairInput(maxTokens: Cap, selectedInbox: InboxIdentity): PairInput {
  const auxiliaryRequestId = 'aux-' + randomUUID(), targetRequestId = 'target-' + randomUUID();
  // Synthetic declarations only; these hashes do not claim a real dataset, protocol or permission.
  const targetIntent: SevenObservationIntent = Object.freeze({
    planId: 'scap-' + sha('auxiliary-participation-test-plan'),
    protocolSha256: sha('auxiliary-participation-test-only'),
    datasetSha256: sha('auxiliary-participation-test-input'),
    opportunityId: 'op-' + sha(targetRequestId), promptId: 'auxiliary-participation-fixture',
    languageId: 'en', promptSha256: sha(prompt),
    capId: maxTokens === 256 ? 'cap256' : maxTokens === 512 ? 'cap512' : 'cap1024',
    maxTokens, nativeRequestId: targetRequestId,
  });
  return Object.freeze({ auxiliaryRequestId, targetIntent, selectedInbox });
}
function response(content: string): Response {
  return new Response(JSON.stringify({
    id: 'synthetic-pair-response', object: 'chat.completion', created: 0, model: 'synthetic-pair-model',
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 11 },
  }), { status: 200, headers: { 'content-type': 'application/json' } });
}
function model(maxTokens: Cap = 256) {
  const bodies: string[] = [], steps: Array<() => Response | Promise<Response>> = [], releases: Array<() => void> = [];
  const fetcher = (async (url: Parameters<typeof fetch>[0], init?: RequestInit) => {
    assert.equal(String(url), 'http://127.0.0.1:9/v1/chat/completions');
    assert(init); assert.equal(init.method, 'POST'); assert.equal(typeof init.body, 'string');
    bodies.push(init.body as string);
    const step = steps.shift(); assert(step, 'UNPLANNED_SYNTHETIC_FETCH'); return step();
  }) as typeof fetch;
  const raw = createRawTextHttpPortWithDiagnostics({
    endpoint: 'http://127.0.0.1:9/v1/chat/completions', protocol: 'openai-chat-completions',
    model: 'synthetic-pair-model', maxTokens,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 },
  }, { fetch: fetcher }).port; // Never read latest diagnostics as an auxiliary observation.
  return {
    raw, bodies, maxTokens,
    answer(content: string) { steps.push(() => response(content)); },
    fail() { steps.push(() => { throw new Error('SYNTHETIC_TARGET_TRANSPORT_FAILURE'); }); },
    hold(content: string) {
      let resolve!: (value: Response) => void, released = false;
      const pending = new Promise<Response>(done => { resolve = done; });
      const release = () => { if (!released) { released = true; resolve(response(content)); } };
      releases.push(release); steps.push(() => pending); return release;
    },
    releaseHeld() { for (const release of releases) release(); },
  };
}
async function fixture(t: TestContext, m: ReturnType<typeof model>, maxCalls = 2, timeoutMs = 5000) {
  const root = tempRoot(), memory = admission();
  let instance: TextInstance | undefined;
  t.diagnostic('SYNTHETIC_ROOT=' + root);
  // Leave exact fixture paths for the run creator; never delete another run or failed/UNKNOWN evidence.
  t.after(async () => {
    const closing = instance?.close(); // Fence first, before releasing any held synthetic response.
    m.releaseHeld();
    try { await closing; await tick(); } finally { memory.close(); }
    if (instance !== undefined) assert.equal(instance.snapshot().live.actualPending, false);
  });
  provision(root); mkdirSync(join(root, 'inbox'), { mode: 0o700 });
  const port = await freePort();
  const config = configFor({ root, keys: generateKeySet(), port, raw: m.raw, memory, mode: 'create', scopeId: null, maxCalls });
  instance = await launchTextInstance({
    ...config, choice: { ...config.choice, timeoutMs },
    inbox: { mode: 'create', directory: join(root, 'inbox'), journalId: 'auxiliary-pair-fixture', ttlMs: 60_000 },
  });
  const client = tlsClient(t, port), session = await login(client, () => instance!.issuePairingCode());
  await receive(client, session, prompt);
  assert(instance.inbox);
  const received = instance.inbox.received()[0]; assert(received);
  const selectedInbox = instance.inbox.save(received.reference).receipt.identity;
  const input = pairInput(m.maxTokens, selectedInbox);
  return { instance, memory, input };
}
function targetSnapshot(result: PairResult) {
  assert.equal(result.targetInvoked, true); assert.equal(result.targetError, null);
  assert(result.targetObservation);
  const snapshot = readNativeSevenOpportunityObservation(result.targetObservation); assert(snapshot);
  return snapshot;
}
function stopped(result: PairResult) {
  assert.equal(result.targetInvoked, false); assert.equal(result.targetObservation, null); assert.equal(result.targetError, null);
}
function entered(result: PairResult, requestId: string) {
  assert.equal(result.auxiliaryInvoked, true); assert.equal(result.auxiliaryError, null);
  assert.deepEqual(result.auxiliaryResult, { kind: 'DECIDED', cycleId: requestId, choice: 'ENTER', delivery: null });
  assert.equal(result.before?.live.callsConsumed, 0); assert.equal(result.afterAux?.live.callsConsumed, 1);
  assert.equal(result.afterAux?.live.state, 'PARTICIPATING');
  assert.equal(result.afterAux?.live.logicalPending, false); assert.equal(result.afterAux?.live.actualPending, false);
  assert.equal(result.auxiliaryRaw, null); assert.equal(result.auxiliaryUsage, 'UNKNOWN');
}

for (const cap of [256, 512, 1024] as const) {
  test('auxiliary ENTER then one seven target shares fixed cap ' + cap, async t => {
    const m = model(cap), f = await fixture(t, m);
    m.answer(decision('ENTER')); m.answer(seven());
    const result = await runPair(f.instance, f.input); entered(result, f.input.auxiliaryRequestId);
    const snapshot = targetSnapshot(result);
    assert.equal(snapshot.association, 'BOUND'); assert.equal(snapshot.rawBinding, 'BOUND');
    assert.equal(snapshot.nativeResult.kind, 'SELECTED'); assert.equal(snapshot.publicText, publicText);
    assert.equal(snapshot.collectionStatus, 'RECORDED'); assert.equal(snapshot.asOf, 'HOST_RETURN');
    assert.equal(snapshot.designConditions, 'NOT_EVALUATED');
    assert.equal(snapshot.intent?.nativeRequestId, f.input.targetIntent.nativeRequestId);
    assert.deepEqual(snapshot.source.selectedInbox, f.input.selectedInbox);
    assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 2);
    assert.equal(f.instance.snapshot().live.callsConsumed, 2);
    assert.equal(m.bodies.length, 2);
    // The fake fetch records actual synthetic transport arguments, not remote execution proof.
    assert.deepEqual(m.bodies.map(body => (JSON.parse(body) as { max_tokens: number }).max_tokens), [cap, cap]);
    assert.equal(m.bodies[0]!.includes(prompt), false); assert.equal(m.bodies[1]!.includes(prompt), true);
    assert.equal(snapshot.raw?.requestId, f.input.targetIntent.nativeRequestId);
    assert.equal(snapshot.raw?.actualBodyUtf8, m.bodies[1]); assert.equal(snapshot.raw?.actualMaxTokens, cap);
    assert.equal(snapshot.raw?.postInvocationCount, 1);
    assert.equal(snapshot.raw?.diagnostic?.promptTokens, 11);
    assert.equal(snapshot.raw?.diagnostic?.completionTokens, null); assert.equal(snapshot.raw?.diagnostic?.totalTokens, null);
    assert.equal(snapshot.durableReservedForRequest, 'UNKNOWN');
  });
}

test('auxiliary REST leaves the target uninvoked rather than inventing a seven terminal', async t => {
  const m = model(), f = await fixture(t, m); m.answer(decision('REST'));
  const result = await runPair(f.instance, f.input); stopped(result);
  assert.equal(result.auxiliaryInvoked, true); assert.equal(result.auxiliaryError, null);
  assert.deepEqual(result.auxiliaryResult, { kind: 'DECIDED', cycleId: f.input.auxiliaryRequestId, choice: 'REST', delivery: null });
  assert.equal(result.afterAux?.live.state, 'AWAY'); assert.equal(result.afterAux?.live.callsConsumed, 1);
  assert.equal(m.bodies.length, 1);
});

test('original memory gate returns auxiliary NOT_STARTED and no target call', async t => {
  const m = model(), f = await fixture(t, m); f.memory.close();
  const result = await runPair(f.instance, f.input); stopped(result);
  assert.equal(result.auxiliaryInvoked, true); assert.equal(result.auxiliaryError, null);
  assert.deepEqual(result.auxiliaryResult, { kind: 'NOT_STARTED', code: 'MEMORY_DENIED' });
  assert.equal(result.before?.live.callsConsumed, 0); assert.equal(result.afterAux?.live.callsConsumed, 0);
  assert.equal(m.bodies.length, 0);
});

test('auxiliary INVALID_DECISION remains UNKNOWN and never becomes participation', async t => {
  const m = model(), f = await fixture(t, m); m.answer(decision('UNRECOGNIZED'));
  const result = await runPair(f.instance, f.input); stopped(result);
  assert.equal(result.auxiliaryError, null);
  assert.deepEqual(result.auxiliaryResult, { kind: 'UNKNOWN', cycleId: f.input.auxiliaryRequestId, code: 'INVALID_DECISION' });
  assert.equal(result.afterAux?.live.state, 'AWAY'); assert.equal(result.afterAux?.live.callsConsumed, 1);
  assert.equal(m.bodies.length, 1);
});

test('auxiliary timeout with physical hold stops; late release is cleanup only', { timeout: 15_000 }, async t => {
  const m = model(), f = await fixture(t, m, 2, 1000), release = m.hold(decision('ENTER'));
  const result = await runPair(f.instance, f.input); stopped(result);
  assert.equal(result.auxiliaryError, null);
  assert.deepEqual(result.auxiliaryResult, { kind: 'UNKNOWN', cycleId: f.input.auxiliaryRequestId, code: 'TIMEOUT' });
  assert.equal(result.afterAux?.live.logicalPending, false); assert.equal(result.afterAux?.live.actualPending, true);
  assert.equal(result.afterAux?.live.callsConsumed, 1); assert.equal(m.bodies.length, 1);
  const originalResult = result.auxiliaryResult, originalAfter = result.afterAux;
  release(); await tick(); // One event-loop turn for cleanup, never a polling/retry path into runPair.
  assert.equal(f.instance.snapshot().live.actualPending, false);
  assert.equal(f.instance.snapshot().live.state, 'AWAY');
  assert.equal(result.auxiliaryResult, originalResult); assert.equal(result.afterAux, originalAfter);
  assert.equal(result.afterAux?.live.actualPending, true); stopped(result); assert.equal(m.bodies.length, 1);
});

test('closed instance selection preserves its real exception and no auxiliary terminal', async t => {
  const m = model(), f = await fixture(t, m); await f.instance.close();
  const result = await runPair(f.instance, f.input); stopped(result);
  assert.equal(result.before?.state, 'CLOSED'); assert.equal(result.auxiliaryInvoked, false);
  assert.equal(result.auxiliaryResult, null); assert.equal(result.afterAux, null);
  assert(result.auxiliaryError instanceof PublishedMemoryLiveChoiceHostError);
  assert.equal(result.auxiliaryError.code, 'CLOSED'); assert.equal(m.bodies.length, 0);
});

test('auxiliary consumes the last call; the original target reserve gate rejects without a second fetch', async t => {
  const m = model(), f = await fixture(t, m, 1); m.answer(decision('ENTER'));
  const result = await runPair(f.instance, f.input); entered(result, f.input.auxiliaryRequestId);
  const snapshot = targetSnapshot(result);
  assert.deepEqual(snapshot.nativeResult, { kind: 'UNKNOWN', cycleId: f.input.targetIntent.nativeRequestId, code: 'RAW_FAILURE' });
  assert.equal(snapshot.collectionStatus, 'RECORDED'); assert.equal(snapshot.publicText, null);
  assert.equal(snapshot.rawBinding, 'BOUND'); assert.equal(snapshot.raw?.sendGate, 'REJECTED');
  assert.equal(snapshot.raw?.postInvocationCount, 0); assert.equal(snapshot.raw?.diagnostic?.fetchStarted, false);
  assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 1);
  assert.equal(snapshot.durableReservedForRequest, 'UNKNOWN'); assert.equal(m.bodies.length, 1);
});

test('target transport UNKNOWN preserves both consumed calls and does not issue a third request', async t => {
  const m = model(), f = await fixture(t, m); m.answer(decision('ENTER')); m.fail();
  const result = await runPair(f.instance, f.input); entered(result, f.input.auxiliaryRequestId);
  const snapshot = targetSnapshot(result);
  assert.deepEqual(snapshot.nativeResult, { kind: 'UNKNOWN', cycleId: f.input.targetIntent.nativeRequestId, code: 'RAW_FAILURE' });
  assert.equal(snapshot.collectionStatus, 'RECORDED'); assert.equal(snapshot.publicText, null);
  assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 2);
  assert.equal(snapshot.raw?.postInvocationCount, 1); assert.equal(m.bodies.length, 2);
  assert.equal(snapshot.raw?.diagnostic?.promptTokens, null); assert.equal(snapshot.raw?.diagnostic?.completionTokens, null);
  assert.equal(snapshot.raw?.diagnostic?.totalTokens, null);
});
