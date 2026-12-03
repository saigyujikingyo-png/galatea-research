import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createRawTextHttpPort, createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { readNativeSevenOpportunityObservation } from '../src/text-instance-launcher.ts';
import type { SevenObservationIntent, NativeSevenOpportunityObservation } from '../src/native-seven-observation-types.ts';
import { admission, configFor, decision, emptySlots, freePort, launcher, provision, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

// Native launcher/worker/host and real HTTP factory, with an in-process synthetic fetch only.
// No model, remote endpoint, old prompt, formal opportunity, or native observation registration shortcut.
const seven = (option: string, text?: string) => JSON.stringify({ version: 1, option, ...(text === undefined ? {} : { text }) });
const sha = (text: string) => createHash('sha256').update(text, 'utf8').digest('hex');
function intent(requestId: string, prompt = 'new synthetic observation prompt'): SevenObservationIntent {
  return { planId: 'scap-' + '1'.repeat(64), protocolSha256: '2'.repeat(64), datasetSha256: '3'.repeat(64),
    opportunityId: 'op-' + '4'.repeat(64), promptId: 'new-observation-fixture', languageId: 'en', promptSha256: sha(prompt),
    capId: 'cap256', maxTokens: 256, nativeRequestId: requestId };
}
function response(content: string, finish = 'stop', usage: object = { prompt_tokens: 11 }) {
  return new Response(JSON.stringify({ id: 'synthetic-observation', object: 'chat.completion', created: 0,
    model: 'synthetic-model', choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: finish }], usage }),
  { status: 200, headers: { 'content-type': 'application/json' } });
}
function model(diagnostics = true) {
  const steps: Array<() => Response | Promise<Response>> = [], bodies: string[] = [];
  const syntheticFetch = (async (url: Parameters<typeof fetch>[0], init?: RequestInit) => {
    assert.equal(String(url), 'http://127.0.0.1:9/v1/chat/completions');
    assert.equal(typeof init?.body, 'string'); bodies.push(init!.body as string);
    const next = steps.shift(); assert(next, 'UNPLANNED_SYNTHETIC_FETCH'); return next();
  }) as typeof fetch;
  const config = { endpoint: 'http://127.0.0.1:9/v1/chat/completions', protocol: 'openai-chat-completions' as const,
    model: 'synthetic-model', maxTokens: 256,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: 0, topP: 1 } };
  const raw = diagnostics ? createRawTextHttpPortWithDiagnostics(config, { fetch: syntheticFetch }).port
    : createRawTextHttpPort(config, { fetch: syntheticFetch });
  return { raw, bodies,
    answer(content: string, finish = 'stop', usage?: object) { steps.push(() => response(content, finish, usage)); },
    hold(content: string) {
      let release!: () => void;
      const pending = new Promise<Response>(resolve => { release = () => resolve(response(content)); });
      steps.push(() => pending); return release;
    },
  };
}
async function fixture(t: TestContext, raw: RawTextPort, withInbox = false) {
  const root = tempRoot(), memory = admission(), keys = generateKeySet(), port = await freePort();
  t.diagnostic('SYNTHETIC_ROOT=' + root); provision(root);
  const config = configFor({ root, keys, port, raw, memory, mode: 'create', scopeId: null });
  if (withInbox) mkdirSync(join(root, 'inbox'), { mode: 0o700 });
  const instance = await launcher(t)({ ...config, ...(withInbox ? { inbox: {
    mode: 'create' as const, directory: join(root, 'inbox'), journalId: 'observation-fixture', ttlMs: 60_000,
  } } : {}) });
  t.after(() => memory.close());
  const request = (requestId: string) => ({ requestId, selection: instance.select(emptySlots()) });
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  return { instance, request, idle, port };
}
function read(observation: NativeSevenOpportunityObservation) {
  const snapshot = readNativeSevenOpportunityObservation(observation); assert(snapshot); return snapshot;
}
async function enter(f: Awaited<ReturnType<typeof fixture>>, m: ReturnType<typeof model>) {
  m.answer(decision('ENTER'));
  assert.deepEqual(await f.instance.consider(f.request('fixture-enter')),
    { kind: 'DECIDED', cycleId: 'fixture-enter', choice: 'ENTER', delivery: null });
  await f.idle();
}

test('observed AWAY refusal binds before entry; clones, getters and later retagging cannot mint or change source', async t => {
  const m = model(), f = await fixture(t, m.raw), input = { ...intent('away') };
  const original = { ...input }, pending = f.instance.considerSevenObserved(f.request('away'), input);
  input.opportunityId = 'op-' + '5'.repeat(64); input.promptId = 'later-label';
  const observation = await pending, snapshot = read(observation);
  assert.deepEqual(snapshot.nativeResult, { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' });
  assert(snapshot.intent); assert.equal(Object.getPrototypeOf(snapshot.intent), null);
  assert.deepEqual({ ...snapshot.intent }, original); assert.equal(snapshot.association, 'BOUND');
  assert.equal(snapshot.collectionStatus, 'RECORDED'); assert.equal(snapshot.asOf, 'HOST_RETURN');
  assert.equal(snapshot.designConditions, 'NOT_EVALUATED'); assert.equal(snapshot.rawBinding, 'NOT_ENTERED');
  assert.equal(snapshot.raw, null); assert.equal(snapshot.publicText, null);
  assert.equal(snapshot.callsConsumedBefore, 0); assert.equal(snapshot.callsConsumedAfter, 0); assert.equal(m.bodies.length, 0);
  assert.equal(readNativeSevenOpportunityObservation({ ...observation }), null);
  assert.equal(readNativeSevenOpportunityObservation(JSON.parse(JSON.stringify(snapshot))), null);
  assert.equal(readNativeSevenOpportunityObservation(new Proxy(observation, {})), null);
  assert(Object.isFrozen(snapshot)); assert(Object.isFrozen(snapshot.intent)); assert(Object.isFrozen(snapshot.source.routeGeneration));
  await assert.rejects(({ ...f.instance }).considerSevenObserved(f.request('clone'), intent('clone')), /INVALID_CONFIG/);
  let invoked = false;
  const bad = { ...intent('getter'), get promptSha256(): string { invoked = true; throw new Error('MUST_NOT_RUN'); } };
  const unavailable = read(await f.instance.considerSevenObserved(f.request('getter'), bad));
  assert.equal(invoked, false); assert.equal(unavailable.associationFailure, 'INVALID_INTENT');
  assert.deepEqual(unavailable.nativeResult, snapshot.nativeResult); assert.equal(m.bodies.length, 0);
});

test('real factory survives anchored rawView and binds exact selected inbox, body and actual offered text', async t => {
  const m = model(), f = await fixture(t, m.raw, true), prompt = 'Fresh synthetic letter for this observation only.';
  const client = tlsClient(t, f.port), session = await login(client, () => f.instance.issuePairingCode());
  await receive(client, session, prompt);
  const selected = f.instance.inbox!.save(f.instance.inbox!.received()[0]!.reference).receipt.identity;
  await enter(f, m);
  const text = 'Fresh synthetic answer.'; m.answer(seven('SPEAK', text));
  const observation = await f.instance.considerSevenObserved(f.request('body'), intent('body', prompt), selected);
  const snapshot = read(observation); assert.equal(snapshot.association, 'BOUND'); assert.equal(snapshot.rawBinding, 'BOUND');
  assert.deepEqual(snapshot.source.selectedInbox, selected); assert.equal(snapshot.source.run.id, f.instance.descriptor.scopeId);
  assert.equal(snapshot.nativeResult.kind, 'SELECTED'); assert.equal(snapshot.publicText, text);
  assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 2);
  const raw = snapshot.raw!; assert.equal(raw.requestId, 'body'); assert.equal(raw.actualBodyUtf8, m.bodies[1]);
  assert.equal(raw.actualBodyUtf8Sha256, sha(m.bodies[1]!)); assert.equal(raw.actualBodyUtf8Bytes, Buffer.byteLength(m.bodies[1]!));
  assert.equal(raw.actualMaxTokens, 256); assert.equal(raw.sendGate, 'PASSED'); assert.equal(raw.postInvocationCount, 1);
  const envelope = JSON.parse(raw.actualBodyUtf8!), carrier = JSON.parse(envelope.messages[1].content);
  assert.equal(carrier.purpose, 'cognitive-seven-choice'); assert.equal(carrier.input.kind, 'DURABLE_INBOX_INPUT');
  assert.equal(carrier.input.input.text, prompt); assert.equal(envelope.max_tokens, 256);
  assert.equal(raw.returnedContentUtf8Sha256, sha(seven('SPEAK', text)));
  assert.notEqual(raw.returnedContentUtf8Sha256, sha(text)); assert(raw.responseBodySha256);
  assert.equal(raw.diagnostic?.promptTokens, 11); assert.equal(raw.diagnostic?.completionTokens, null);
  assert.equal(raw.diagnostic?.totalTokens, null); assert.equal(snapshot.durableReservedForRequest, 'UNKNOWN');
  await f.idle();
  const before = m.bodies.length;
  const duplicate = read(await f.instance.considerSevenObserved(f.request('body'), intent('body', prompt)));
  assert.deepEqual(duplicate.nativeResult, { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(duplicate.raw, null); assert.equal(duplicate.rawBinding, 'NOT_ENTERED'); assert.equal(m.bodies.length, before);
});

test('missing diagnostic opt-in and a copied port never become raw provenance; native results remain unchanged', async t => {
  for (const kind of ['not-opted-in', 'copied-port'] as const) {
    const m = model(kind === 'copied-port'), raw = kind === 'copied-port' ? Object.freeze({ ...m.raw }) : m.raw;
    const f = await fixture(t, raw); await enter(f, m); m.answer(seven('ACT'));
    const snapshot = read(await f.instance.considerSevenObserved(f.request(kind), intent(kind)));
    assert.deepEqual(snapshot.nativeResult, { kind: 'REFUSED', cycleId: kind, option: 'ACT', code: 'NO_BOUND_ACTION' });
    assert.equal(snapshot.rawBinding, 'UNBOUND'); assert.equal(snapshot.raw, null); assert.equal(snapshot.publicText, null);
    assert.equal(snapshot.callsConsumedAfter, 2); assert.equal(m.bodies.length, 2); await f.idle();
  }
});

test('HOST_RETURN closes with the tracked capture while physical raw is pending; late settlement cannot rewrite it', { timeout: 15_000 }, async t => {
  const m = model(), f = await fixture(t, m.raw); await enter(f, m);
  const release = m.hold(seven('SPEAK', 'Late synthetic response must not be offered.')); t.after(release);
  const pending = f.instance.considerSevenObserved(f.request('held'), intent('held'));
  await until(() => m.bodies.length === 2);
  const closing = f.instance.close();
  const [observation, report] = await Promise.all([pending, closing]);
  const snapshot = read(observation), frozen = JSON.stringify(snapshot);
  assert.deepEqual(snapshot.nativeResult, { kind: 'UNKNOWN', cycleId: 'held', code: 'CLOSED' });
  assert.equal(snapshot.collectionStatus, 'RECORDED'); assert.equal(snapshot.rawBinding, 'BOUND');
  assert.equal(snapshot.raw?.settlement, 'NOT_OBSERVED'); assert.equal(snapshot.raw?.postInvocationCount, 1);
  assert.equal(snapshot.raw?.diagnostic?.fetchStarted, true); assert.equal(snapshot.raw?.responseBodySha256, null);
  assert.equal(snapshot.physicalPendingAtHostReturn, true); assert.equal(report.physicalPendingAtClose, true);
  assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 2); assert.equal(snapshot.publicText, null);
  release(); await f.idle();
  assert.equal(readNativeSevenOpportunityObservation(observation), snapshot);
  assert.equal(JSON.stringify(read(observation)), frozen); assert.equal(m.bodies.length, 2);
});

test('durable reserve commit then throw remains gate refusal with zero delegation and unknown durable reservation', async t => {
  const original = AnchoredVault.prototype.reserve; let injected = 0;
  t.mock.method(AnchoredVault.prototype, 'reserve', function(this: AnchoredVault, requestId: string) {
    const result = Reflect.apply(original, this, [requestId]);
    if (requestId === 'reserve-throw') { injected++; throw new Error('SYNTHETIC_POST_RESERVE_THROW'); }
    return result;
  });
  const m = model(), f = await fixture(t, m.raw); await enter(f, m);
  const snapshot = read(await f.instance.considerSevenObserved(f.request('reserve-throw'), intent('reserve-throw')));
  assert.equal(injected, 1); assert.deepEqual(snapshot.nativeResult, { kind: 'UNKNOWN', cycleId: 'reserve-throw', code: 'RAW_FAILURE' });
  assert.equal(snapshot.rawBinding, 'BOUND'); assert.equal(snapshot.raw?.sendGate, 'REJECTED');
  assert.equal(snapshot.raw?.postInvocationCount, 0); assert.equal(snapshot.raw?.diagnostic?.fetchStarted, false);
  assert.equal(snapshot.callsConsumedBefore, 1); assert.equal(snapshot.callsConsumedAfter, 1);
  assert.equal(snapshot.durableReservedForRequest, 'UNKNOWN'); assert.equal(m.bodies.length, 1);
  assert.equal(snapshot.publicText, null); await f.idle();
});
