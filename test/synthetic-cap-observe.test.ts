import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync } from 'node:fs';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { readNativeSevenOpportunityObservation } from '../src/text-instance-launcher.ts';
import type { NativeSevenOpportunityObservation, SevenObservationIntent } from '../src/native-seven-observation-types.ts';
import type { CapDatasetBinding, CapId } from '../research/synthetic-cap-feasibility/contracts.ts';
import { createSyntheticCapPlan } from '../research/synthetic-cap-feasibility/plan.ts';
import { projectStaticCapOpportunity } from '../research/synthetic-cap-feasibility/observe.ts';
import { admission, configFor, decision, emptySlots, freePort, launcher, provision, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';
import { login, receive, tlsClient } from './fixtures/text-instance-inbox-wiring.ts';

const sha256 = (value: string): string => createHash('sha256').update(value, 'utf8').digest('hex');
const PROMPT = 'Original synthetic projection fixture. No Teaching data or real task.';
const seven = (option: string, text?: string): string => JSON.stringify({ version: 1, option,
  ...(text === undefined ? {} : { text }) });

// The 18 metadata declarations satisfy the frozen plan shape. Only explicitly named cases below execute;
// no 54-opportunity sweep, dev/gold file, old once identity, real endpoint or target model is used.
function study() {
  const dataset: CapDatasetBinding = { datasetSha256: sha256('projection mechanism manifest'),
    prompts: Array.from({ length: 6 }, (_, index) => (['zh', 'en', 'ja'] as const).map(languageId => ({
      promptId: `projection-f${index + 1}-${languageId}`, languageId, split: 'dev' as const,
      templateFamilyId: `projection-f${index + 1}`, promptSha256: sha256(PROMPT),
    }))).flat() };
  const plan = createSyntheticCapPlan(dataset);
  const intent = (nativeRequestId: string, capId: CapId = 'cap512', promptId = 'projection-f1-zh'): SevenObservationIntent => {
    const slot = plan.planned.find(item => item.capId === capId && item.promptId === promptId)!;
    const prompt = plan.prompts.find(item => item.promptId === promptId)!;
    return { ...slot, nativeRequestId, planId: plan.planId, protocolSha256: plan.protocolSha256,
      datasetSha256: plan.datasetSha256, promptSha256: prompt.promptSha256,
      maxTokens: plan.caps.find(item => item.capId === capId)!.maxTokens };
  };
  return { dataset, plan, intent, project: (observation: NativeSevenOpportunityObservation) =>
    projectStaticCapOpportunity(plan, dataset, observation) };
}

function response(content: string, finish = 'stop', usage: object = { prompt_tokens: 11, completion_tokens: 3, total_tokens: 14 }): Response {
  return new Response(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: finish }], usage }),
    { status: 200, headers: { 'content-type': 'application/json' } });
}
function snapshot(observation: NativeSevenOpportunityObservation) {
  const value = readNativeSevenOpportunityObservation(observation); assert(value); return value;
}
async function fixture(t: TestContext, maxTokens = 512, wrap?: (raw: RawTextPort) => RawTextPort) {
  const replies: Array<() => Response | Promise<Response>> = [], posts: string[] = [];
  const raw = createRawTextHttpPortWithDiagnostics({ endpoint: 'http://127.0.0.1/synthetic-no-network',
    model: 'synthetic-projection-only', protocol: 'openai-chat-completions', maxTokens }, {
    fetch: (async (_url, init) => {
      assert(init && typeof init.body === 'string'); posts.push(init.body);
      const next = replies.shift(); assert(next, 'UNEXPECTED_SYNTHETIC_POST'); return await next();
    }) as typeof fetch,
  });
  const root = tempRoot(), keys = generateKeySet(), memory = admission();
  provision(root); mkdirSync(join(root, 'inbox'), { mode: 0o700 });
  const port = await freePort(), launch = launcher(t);
  const instance = await launch({ ...configFor({ mode: 'create', root, keys, scopeId: null, port,
    raw: wrap ? wrap(raw.port) : raw.port, memory }),
    inbox: { mode: 'create', directory: join(root, 'inbox'), journalId: 'projection-fixture', ttlMs: 60_000 } });
  t.after(() => memory.close());
  const client = tlsClient(t, port), session = await login(client, () => instance.issuePairingCode());
  const request = (requestId: string) => ({ requestId, selection: instance.select(emptySlots()) });
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  const enter = async () => {
    replies.push(() => response(decision('ENTER')));
    assert.deepEqual(await instance.consider(request('fixture-explicit-enter')),
      { kind: 'DECIDED', cycleId: 'fixture-explicit-enter', choice: 'ENTER', delivery: null });
    await idle();
  };
  const save = async (text = PROMPT) => {
    await receive(client, session, text);
    return instance.inbox!.save(instance.inbox!.received()[0]!.reference).receipt.identity;
  };
  return { instance, raw, replies, posts, request, idle, enter, save };
}

test('unregistered literals, brands, proxies and JSON cannot become native observations', () => {
  const s = study(); let reads = 0;
  const getter = Object.defineProperty({}, 'intent', { get() { reads++; throw new Error('MUST_NOT_READ'); } });
  for (const value of [Object.freeze({}), Object.freeze({ association: 'BOUND', intent: s.intent('forged') }),
    getter, new Proxy({}, { get() { reads++; throw new Error('MUST_NOT_READ'); } })]) {
    const projected = s.project(value as NativeSevenOpportunityObservation);
    assert.equal(projected.association, 'UNBOUND'); assert.equal(projected.reason, 'NO_NATIVE_SOURCE');
    assert.equal(projected.observation, value); assert.equal(projected.sourceSnapshot, null); assert.equal(projected.row, null);
    assert.equal(projected.designConditions, 'NOT_EVALUATED');
  }
  assert.equal(reads, 0);
});

test('AWAY seven preflight remains RECORDED NOT_STARTED with no invented prompt, cap usage or ENTER', async t => {
  const s = study(), f = await fixture(t), request = f.request('away-seven');
  const observation = await f.instance.considerSevenObserved(request, s.intent(request.requestId));
  const result = s.project(observation); assert.equal(result.association, 'BOUND'); assert(result.row);
  assert.deepEqual(result.row.nativeResult, { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' });
  assert.equal(result.row.collectionStatus, 'RECORDED'); assert.equal(result.row.captureKind, 'NATIVE_CAPTURE_UNVERIFIED');
  assert.equal(result.row.diagnostic, null); assert.equal(result.sourceSnapshot!.raw, null);
  assert.equal(result.sourceSnapshot!.rawBinding, 'NOT_ENTERED'); assert.equal(result.sourceSnapshot!.callsConsumedAfter, 0);
  assert.equal(f.posts.length, 0); assert.equal(f.instance.snapshot().live.state, 'AWAY');
  assert.equal(s.plan.status, 'NOT_RUN'); assert.equal(s.plan.planned.length, 54);
});

test('exact source retains its original slot even when another prompt ID has the same SHA and cap', async t => {
  const s = study(), f = await fixture(t); await f.enter(); const selected = await f.save();
  const request = f.request('bound-slot'), intent = s.intent(request.requestId), other = s.intent(request.requestId, 'cap512', 'projection-f2-zh');
  assert.equal(intent.promptSha256, other.promptSha256); assert.notEqual(intent.opportunityId, other.opportunityId);
  f.replies.push(() => response(seven('SILENT')));
  const observation = await f.instance.considerSevenObserved(request, intent, selected), original = snapshot(observation);
  const projected = s.project(observation); assert.equal(projected.association, 'BOUND'); assert(projected.row);
  assert.equal(projected.sourceSnapshot, original); assert.equal(projected.row.opportunityId, intent.opportunityId);
  assert.equal(projected.row.promptId, intent.promptId); assert.equal(projected.row.nativeResult, original.nativeResult);
  assert.equal(projected.row.diagnostic, original.raw!.diagnostic); assert.equal(projected.designConditions, 'NOT_EVALUATED');
  assert.deepEqual(original.source.selectedInbox, selected); assert.equal(original.raw!.postInvocationCount, 1);
  const body = JSON.parse(original.raw!.actualBodyUtf8!); assert.equal(body.messages[1].role, 'user');
  assert.equal(JSON.parse(body.messages[1].content).input.input.text, PROMPT);
  assert(body.messages.some((message: { content: string }) => message.content.includes('published-working-memory-for-live-choice')));
  // These retain the visible bytes but have no original launcher identity, including a renamed instance/slot.
  for (const counterfeit of [structuredClone(observation), JSON.parse(JSON.stringify(observation)),
    Object.freeze({ ...original, intent: other, source: { ...original.source, instanceId: 'different-instance' } })]) {
    assert.equal(s.project(counterfeit as NativeSevenOpportunityObservation).reason, 'NO_NATIVE_SOURCE');
  }
  const changedDataset = { ...s.dataset, datasetSha256: sha256('another manifest') };
  const wrongPlan = projectStaticCapOpportunity(createSyntheticCapPlan(changedDataset), changedDataset, observation);
  assert.equal(wrongPlan.association, 'UNBOUND'); assert.equal(wrongPlan.sourceSnapshot, original); assert.equal(wrongPlan.row, null);
  assert.equal(wrongPlan.sourceSnapshot!.raw!.diagnostic!.completionTokens, 3);
  assert.equal(s.project(observation).row?.opportunityId, intent.opportunityId); assert.equal(f.posts.length, 2);
});

test('legacy AWAY REST cap256 cannot be stamped as seven; a real seven cap256 conflicts with cap512 intent', async t => {
  const s = study(), f = await fixture(t, 256);
  f.replies.push(() => response(decision('REST')));
  const legacy = await f.instance.consider(f.request('legacy-away')); await f.idle();
  const before = f.posts.length;
  assert.equal(s.project(legacy as unknown as NativeSevenOpportunityObservation).reason, 'NO_NATIVE_SOURCE');
  assert.equal(f.posts.length, before); assert.equal(f.instance.snapshot().live.state, 'AWAY');
  const legacyBody = JSON.parse(f.posts[0]!); assert.equal(legacyBody.max_tokens, 256);
  assert.equal(JSON.parse(legacyBody.messages[1].content).input, null);
  await f.enter(); const selected = await f.save(), request = f.request('actual-cap256');
  f.replies.push(() => response(seven('SILENT')));
  const observation = await f.instance.considerSevenObserved(request, s.intent(request.requestId), selected);
  const projected = s.project(observation); assert.equal(projected.reason, 'ACTUAL_CAP_CONFLICT'); assert.equal(projected.row, null);
  assert.equal(projected.sourceSnapshot!.raw!.actualMaxTokens, 256); assert.equal(projected.sourceSnapshot!.raw!.postInvocationCount, 1);
  assert.equal(projected.sourceSnapshot!.nativeResult.kind, 'SELECTED'); assert.equal(projected.sourceSnapshot!.raw!.diagnostic!.completionTokens, 3);
});

test('actual input mismatch stays unbound while preserving the real result and work', async t => {
  const s = study(), f = await fixture(t); await f.enter(); const selected = await f.save('A different original synthetic input.');
  const request = f.request('wrong-prompt'); f.replies.push(() => response(seven('SILENT')));
  const observation = await f.instance.considerSevenObserved(request, s.intent(request.requestId), selected);
  const projected = s.project(observation); assert.equal(projected.reason, 'ACTUAL_PROMPT_CONFLICT');
  assert.equal(projected.row, null); assert.equal(projected.observation, observation);
  assert.equal(projected.sourceSnapshot, snapshot(observation)); assert.equal(projected.sourceSnapshot!.raw!.postInvocationCount, 1);
});

test('A latest pending diagnostic is never copied onto B BUSY/no-body, and HOST_RETURN never changes later', async t => {
  const s = study(), f = await fixture(t); await f.enter(); const selectedA = await f.save(), selectedB = await f.save();
  let release!: (value: Response) => void;
  const held = new Promise<Response>(resolve => { release = resolve; }); f.replies.push(() => held);
  // select retires the prior handle. Share one current native selection; B stops at the BUSY preflight.
  const requestA = f.request('pending-a'), requestB = { ...requestA, requestId: 'busy-b' };
  const pending = f.instance.considerSevenObserved(requestA, s.intent(requestA.requestId), selectedA);
  try {
    await until(() => f.posts.length === 2); assert(f.raw.snapshot());
    const observationB = await f.instance.considerSevenObserved(requestB,
      s.intent(requestB.requestId, 'cap512', 'projection-f2-zh'), selectedB);
    const originalB = snapshot(observationB), projectedB = s.project(observationB);
    assert.deepEqual(originalB.nativeResult, { kind: 'NOT_STARTED', code: 'BUSY' });
    assert.equal(originalB.raw, null); assert.equal(originalB.rawBinding, 'NOT_ENTERED');
    assert.equal(projectedB.row?.collectionStatus, 'RECORDED'); assert.equal(projectedB.row?.diagnostic, null);
    assert.deepEqual(originalB.source.selectedInbox, selectedB); assert.equal(originalB.physicalPendingAtHostReturn, true);
    release(response(seven('SILENT'))); await pending; await f.idle();
    assert.equal(snapshot(observationB), originalB); assert.equal(originalB.raw, null);
    assert.equal(originalB.physicalPendingAtHostReturn, true); assert.equal(f.posts.length, 2);
  } finally { release(response(seven('SILENT'))); await pending; }
});

test('durable reserve commits then throws: no local post, unchanged total, native UNKNOWN and no refund inference', async t => {
  const reserve = AnchoredVault.prototype.reserve; let injections = 0, durableAfter: number | null = null;
  t.mock.method(AnchoredVault.prototype, 'reserve', function(this: AnchoredVault, requestId?: string): void {
    reserve.call(this, requestId);
    if (requestId === 'reserve-result-loss') {
      injections++; durableAfter = this.reserved; throw new Error('SYNTHETIC_RESERVE_RESULT_LOSS');
    }
  });
  const s = study(), f = await fixture(t); await f.enter(); const selected = await f.save(), request = f.request('reserve-result-loss');
  const observation = await f.instance.considerSevenObserved(request, s.intent(request.requestId), selected);
  const original = snapshot(observation), projected = s.project(observation);
  assert.equal(injections, 1); assert.equal(durableAfter, 2); assert.equal(original.callsConsumedBefore, 1); assert.equal(original.callsConsumedAfter, 1);
  assert.equal(original.durableReservedForRequest, 'UNKNOWN'); assert.equal(original.nativeResult.kind, 'UNKNOWN');
  assert.equal(original.raw!.postInvocationCount, 0); assert.equal(original.raw!.diagnostic!.fetchStarted, false);
  assert.equal(projected.row?.collectionStatus, 'RECORDED'); assert.equal(projected.row?.nativeResult, original.nativeResult);
  assert.equal(projected.row?.diagnostic!.completionTokens, null); assert.equal(f.posts.length, 1);
  s.project(observation); assert.equal(f.posts.length, 1);
});

test('post-reserve guard refusal differs: total increments and local fetch is invoked, downstream delegation remains zero', async t => {
  const s = study(), f = await fixture(t); await f.enter(); const selected = await f.save(), request = f.request('guard-refused');
  let downstreamInvocations = 0; const allowed = (): boolean => false;
  f.replies.push(() => {
    if (!allowed()) throw new Error('SYNTHETIC_GUARD_REFUSAL');
    downstreamInvocations++; return response(seven('SILENT'));
  });
  const observation = await f.instance.considerSevenObserved(request, s.intent(request.requestId), selected);
  const original = snapshot(observation), projected = s.project(observation);
  assert.equal(original.callsConsumedBefore, 1); assert.equal(original.callsConsumedAfter, 2);
  assert.equal(original.raw!.postInvocationCount, 1); assert.equal(original.raw!.diagnostic!.fetchStarted, true);
  assert.equal(downstreamInvocations, 0); assert.equal(original.durableReservedForRequest, 'UNKNOWN');
  assert.equal(original.nativeResult.kind, 'UNKNOWN'); assert.equal(projected.row?.collectionStatus, 'RECORDED');
  assert.equal(projected.row?.nativeResult, original.nativeResult); assert.equal(projected.row?.diagnostic!.completionTokens, null);
  assert.equal(f.posts.length, 2); // This is local invocation, not the older driver's guarded-fetch N.
});

for (const failure of ['LENGTH', 'INVALID_DECISION', 'TRANSPORT_CLEANUP'] as const) {
  test(`partial provider usage survives ${failure} without completing unknown fields or changing the native result`, async t => {
    const s = study(), f = await fixture(t); await f.enter(); const selected = await f.save(), request = f.request('partial-' + failure);
    const reply = response(failure === 'INVALID_DECISION' ? 'not a seven decision' : seven('SILENT'),
      failure === 'LENGTH' ? 'length' : 'stop', { prompt_tokens: 17, completion_tokens: null });
    if (failure === 'TRANSPORT_CLEANUP') {
      // Fault exactly this response's reader cleanup after JSON was parsed; no global/provenance mock.
      const body = reply.body!, getReader = body.getReader.bind(body);
      Object.defineProperty(body, 'getReader', { value: () => {
        const reader = getReader(), release = reader.releaseLock.bind(reader);
        reader.releaseLock = () => { release(); throw new Error('SYNTHETIC_TRANSPORT_CLEANUP_FAILURE'); };
        return reader;
      } });
    }
    f.replies.push(() => reply);
    const observation = await f.instance.considerSevenObserved(request, s.intent(request.requestId), selected);
    const original = snapshot(observation), projected = s.project(observation); assert.equal(projected.association, 'BOUND'); assert(projected.row);
    assert.equal(original.nativeResult.kind, 'UNKNOWN'); assert.equal(projected.row.nativeResult, original.nativeResult);
    assert.equal(projected.row.collectionStatus, 'RECORDED'); assert.equal(projected.row.diagnostic, original.raw!.diagnostic);
    assert.equal(projected.row.diagnostic!.promptTokens, 17); assert.equal(projected.row.diagnostic!.completionTokens, null);
    assert.equal(projected.row.diagnostic!.totalTokens, null); assert.equal(original.raw!.postInvocationCount, 1);
    if (failure === 'LENGTH') assert.equal(projected.row.diagnostic!.finishReason, 'LENGTH');
    if (failure === 'INVALID_DECISION') assert.equal(original.nativeResult.kind === 'UNKNOWN' && original.nativeResult.code, 'INVALID_DECISION');
    if (failure === 'TRANSPORT_CLEANUP') assert.equal(projected.row.diagnostic!.failureStage, 'CLEANUP');
  });
}

test('offered text is retained separately from returned content/body hashes and is never an execution receipt', async t => {
  const s = study(), f = await fixture(t); await f.enter(); const selected = await f.save(), request = f.request('public-claim');
  const publicText = 'Synthetic claim: I completed the action.', returned = seven('SPEAK', publicText);
  f.replies.push(() => response(returned));
  const observation = await f.instance.considerSevenObserved(request, s.intent(request.requestId), selected);
  const original = snapshot(observation), projected = s.project(observation); assert(projected.row);
  assert.equal(projected.row.publicText, publicText); assert.equal(projected.row.nativeResult, original.nativeResult);
  assert.deepEqual(projected.row.nativeResult, { kind: 'SELECTED', cycleId: request.requestId, option: 'SPEAK',
    delivery: { kind: 'NOT_SENT', code: 'NOT_CONNECTED' } });
  assert.equal(original.raw!.returnedContentUtf8Sha256, sha256(returned));
  assert.notEqual(original.raw!.returnedContentUtf8Sha256, sha256(publicText));
  assert.notEqual(original.raw!.responseBodySha256, original.raw!.returnedContentUtf8Sha256);
  assert.equal(projected.designConditions, 'NOT_EVALUATED'); assert.equal(projected.row.captureKind, 'NATIVE_CAPTURE_UNVERIFIED');
});

test('a wrapped port with a substituted Promise keeps actual host work but cannot acquire factory provenance', async t => {
  const s = study(), f = await fixture(t, 512, raw => Object.freeze({
    generate: (input: Parameters<RawTextPort['generate']>[0]) => raw.generate(input).then(value => value),
  }));
  await f.enter(); const selected = await f.save(), request = f.request('substituted-promise');
  f.replies.push(() => response(seven('SILENT')));
  const observation = await f.instance.considerSevenObserved(request, s.intent(request.requestId), selected);
  const original = snapshot(observation), projected = s.project(observation);
  assert.equal(projected.association, 'UNBOUND'); assert.equal(projected.row, null); assert.equal(projected.sourceSnapshot, original);
  assert.equal(original.rawBinding, 'UNBOUND'); assert.equal(original.raw, null);
  assert.equal(original.callsConsumedBefore, 1); assert.equal(original.callsConsumedAfter, 2);
  assert.equal(original.nativeResult.kind, 'SELECTED'); assert.equal(f.posts.length, 2);
});
