import assert from 'node:assert/strict';
import { test } from 'node:test';
import { AnchoredSelectedTextControlError } from '../src/anchored-selected-text-control.ts';
import { approveTextInstanceMemory } from '../src/text-instance-memory-flow.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { emptySlots, assertDuplicateRefused, rejectsWith, until } from './fixtures/text-instance-launcher-child.ts';
import { login, memoryFlowFixture, tlsClient } from './fixtures/text-instance-memory-flow.ts';

const quote = { nativeId: 'synthetic-amber-source', exactText: 'Synthetic amber quotation, exactly as selected.\nSecond line.' };
const lookup = { query: 'amber', limit: 4 };
const refused = (code: string) => (error: unknown) => error instanceof AnchoredSelectedTextControlError && error.code === code;

function approve(instance: TextInstance, nativeId = quote.nativeId, exactText = quote.exactText) {
  const sourceRef = instance.admitSelected({ nativeId, exactText });
  const result = approveTextInstanceMemory(instance, { nativeId, sourceRef, exactText }, lookup);
  assert.equal(result.kind, 'PUBLISHED_REFERENCE');
  if (result.kind !== 'PUBLISHED_REFERENCE') throw new Error('SYNTHETIC_REFERENCE_MISSING');
  assert.notEqual(result.memoryRef.id, sourceRef.id);
  assert.equal(result.memoryRef.id, result.approval.id);
  assert(Object.isFrozen(result)); assert(Object.isFrozen(result.memoryRef));
  return { sourceRef, ...result };
}

function quotedMemory(body: { messages: Array<{ role: string; content: string }> }) {
  const contexts = body.messages.filter(message => message.role === 'user').map(message => JSON.parse(message.content))
    .filter(context => context.purpose === 'published-working-memory-for-live-choice');
  assert.equal(contexts.length, 1);
  const context = contexts[0];
  assert.deepEqual(Object.keys(context).sort(), ['purpose', 'selectedBy', 'slots', 'version']);
  assert.equal(context.version, 1); assert.equal(context.selectedBy, 'host');
  return context.slots;
}

test('memory flow: real operator remembers, explicitly reopens and selects, then corrects and revokes in new runs', async t => {
  const f = await memoryFlowFixture(t), initial = await f.config(), first = await f.launch(initial);
  const firstClient = tlsClient(t, initial.tls.port), firstSession = await login(firstClient, first.issuePairingCode);
  const other = approve(first, 'synthetic-other-source', 'Synthetic amber distractor.');
  const selected = approve(first);
  assert.equal(first.recall(lookup).length, 2);
  assert.equal(first.snapshot().live.state, 'AWAY'); assert.equal(f.model.bodies.length, 0);
  assert.throws(() => first.select({ ...emptySlots(), goal: selected.memoryRef }), /SELECTION_REFUSED/);
  assert.equal(first.snapshot().state, 'OPEN');
  assert.equal((await first.close()).physicalPendingAtClose, false);

  const open = await f.config(first.descriptor.scopeId, [selected.memoryRef]), second = await f.launch(open);
  assert.deepEqual(open.authority, initial.authority); assert.deepEqual(open.vault, initial.vault);
  assert.deepEqual(open.scope.identity, initial.scope.identity); assert.equal(open.contact.routeLease, initial.contact.routeLease);
  assert.equal(second.snapshot().live.state, 'AWAY'); assert.equal(f.model.bodies.length, 0);
  const secondClient = tlsClient(t, open.tls.port);
  assert.equal((await secondClient.call('GET', '/api/live/events?serverEpoch=' + firstSession.epoch, firstSession)).status, 401);
  const secondSession = await login(secondClient, second.issuePairingCode);
  assert.notEqual(secondSession.epoch, firstSession.epoch);
  const recalled = second.recall(lookup).find(record => record.id === selected.memoryRef.id)!;
  assert.equal(recalled.statement, quote.exactText); assert.deepEqual(recalled.sourceRefs, [selected.sourceRef]);
  f.model.plans.push({ choice: 'ENTER' });
  const selection = second.select({ ...emptySlots(), goal: { id: recalled.id, revision: recalled.revision } });
  assert.deepEqual(await second.consider({ requestId: 'explicit-enter-memory', selection }),
    { kind: 'DECIDED', cycleId: 'explicit-enter-memory', choice: 'ENTER', delivery: null });
  await until(() => !second.snapshot().live.actualPending);
  const prompt = quotedMemory(f.model.bodies[0]!);
  assert.deepEqual(prompt, { goal: { ref: selected.memoryRef, kind: 'episode', basis: 'quotation',
    statement: quote.exactText, validFrom: null, validTo: null }, adoptedConclusion: null, openQuestion: null, nextStep: null });
  assert.notEqual(prompt.goal.ref.id, other.memoryRef.id);

  const replacementText = 'Synthetic corrected cobalt quotation.';
  const revised = second.correctSource({ nativeId: quote.nativeId, sourceRef: selected.sourceRef, replacementText });
  assert.deepEqual(revised, { id: selected.sourceRef.id, revision: 2 });
  assert.equal(second.snapshot().state, 'RUN_ENDED');
  assert.deepEqual(await second.consider({ requestId: 'after-correction', selection }), { kind: 'NOT_STARTED', code: 'CLOSED' });
  assert.throws(second.issuePairingCode, /SERVICE_CLOSED/);
  assert.throws(() => second.recall(lookup), refused('CLOSED'));
  await second.close();

  const third = await f.launch(await f.config(first.descriptor.scopeId));
  assert.throws(() => approveTextInstanceMemory(third, { ...quote, sourceRef: revised }, lookup), refused('APPROVAL_MISMATCH'));
  assert.throws(() => approveTextInstanceMemory(third, { nativeId: quote.nativeId, sourceRef: selected.sourceRef,
    exactText: replacementText }, { query: 'cobalt', limit: 4 }), refused('SOURCE_CHANGED'));
  const corrected = approveTextInstanceMemory(third, { nativeId: quote.nativeId, sourceRef: revised, exactText: replacementText },
    { query: 'cobalt', limit: 4 });
  assert.equal(corrected.kind, 'PUBLISHED_REFERENCE');
  if (corrected.kind !== 'PUBLISHED_REFERENCE') throw new Error('SYNTHETIC_CORRECTION_MISSING');
  assert.notEqual(corrected.memoryRef.id, selected.memoryRef.id);
  assert.equal(corrected.memoryRef.revision, 1); assert.equal(revised.revision, 2);
  assert.equal(third.recall({ query: quote.exactText, limit: 4 }).length, 0);
  assert.equal(f.model.bodies.length, 1); await third.close();

  const fourth = await f.launch(await f.config(first.descriptor.scopeId, [corrected.memoryRef]));
  assert.equal(fourth.snapshot().live.state, 'AWAY');
  f.model.plans.push({ choice: 'ENTER' });
  const correctedSelection = fourth.select({ ...emptySlots(), goal: corrected.memoryRef });
  assert.equal((await fourth.consider({ requestId: 'explicit-corrected-enter', selection: correctedSelection })).kind, 'DECIDED');
  await until(() => !fourth.snapshot().live.actualPending);
  const correctedPrompt = quotedMemory(f.model.bodies[1]!);
  assert.deepEqual(correctedPrompt, { goal: { ref: corrected.memoryRef, kind: 'episode', basis: 'quotation',
    statement: replacementText, validFrom: null, validTo: null }, adoptedConclusion: null, openQuestion: null, nextStep: null });
  assert.equal(correctedPrompt.goal.statement, replacementText);
  assert.equal(correctedPrompt.goal.statement.includes(quote.exactText), false);
  fourth.revokeSource({ nativeId: quote.nativeId, sourceRef: revised });
  assert.equal(fourth.snapshot().state, 'RUN_ENDED');
  assert.deepEqual(await fourth.consider({ requestId: 'after-revoke', selection: correctedSelection }), { kind: 'NOT_STARTED', code: 'CLOSED' });
  await fourth.close();
  const fifth = await f.launch(await f.config(first.descriptor.scopeId));
  assert.equal(fifth.recall({ query: 'cobalt', limit: 4 }).length, 0);
  assert.equal(fifth.recall({ query: quote.exactText, limit: 4 }).length, 0);
  assert.equal(f.model.bodies.length, 2);
  f.complete();
});

test('memory flow: native id, namespace, exact text and revision mismatches never produce a memory reference', async t => {
  const f = await memoryFlowFixture(t), initial = await f.config(), first = await f.launch(initial);
  const sourceRef = first.admitSelected(quote), other = first.admitSelected({ ...quote, nativeId: 'other-native' });
  for (const candidate of [{ ...quote, nativeId: 'other-native', sourceRef }, { ...quote, sourceRef: other },
    { ...quote, sourceRef: { ...sourceRef, revision: sourceRef.revision + 1 } }])
    assert.throws(() => approveTextInstanceMemory(first, candidate, lookup), refused('SOURCE_CHANGED'));
  assert.throws(() => approveTextInstanceMemory(first, { ...quote, sourceRef, exactText: quote.exactText + ' ' }, lookup), refused('APPROVAL_MISMATCH'));
  let getters = 0;
  const accessor = Object.defineProperty({ ...quote, sourceRef }, 'exactText', { enumerable: true, get() { getters++; return quote.exactText; } });
  assert.throws(() => approveTextInstanceMemory(first, accessor, lookup), refused('INVALID_INPUT'));
  assert.equal(getters, 0); assert.equal(first.recall(lookup).length, 0); await first.close();
  const open = await f.config(first.descriptor.scopeId);
  const foreign = await f.launch({ ...open, quotation: { ...open.quotation, namespace: 'synthetic-other-namespace' } });
  const foreignRef = foreign.admitSelected(quote);
  assert.notEqual(foreignRef.id, sourceRef.id);
  assert.throws(() => approveTextInstanceMemory(foreign, { ...quote, sourceRef }, lookup), refused('SOURCE_CHANGED'));
  assert.equal(foreign.recall(lookup).length, 0); assert.equal(f.model.bodies.length, 0);
  f.complete();
});

test('memory flow: lookup miss or refusal preserves publication but returns no substitute or inferred revision', async t => {
  const f = await memoryFlowFixture(t), first = await f.launch(await f.config());
  const distractor = approve(first, 'distractor', 'Synthetic amber distractor only.');
  const sourceRef = first.admitSelected(quote);
  const missed = approveTextInstanceMemory(first, { ...quote, sourceRef }, { query: 'distractor', limit: 1 });
  assert.equal(missed.kind, 'REFERENCE_UNAVAILABLE');
  if (missed.kind !== 'REFERENCE_UNAVAILABLE') throw new Error('SYNTHETIC_EXPECTED_MISS');
  assert.equal(missed.reason, 'NOT_RECALLED'); assert.equal(missed.memoryRef, null);
  assert.equal(missed.approval.currentStatus, 'active'); assert.notEqual(missed.approval.id, distractor.memoryRef.id);
  const found = first.recall(lookup).find(record => record.id === missed.approval.id)!;
  assert.deepEqual(found.sourceRefs, [sourceRef]);
  const another = { nativeId: 'invalid-lookup-source', exactText: 'Synthetic amber invalid lookup.' };
  const invalidLookup = approveTextInstanceMemory(first, { ...another, sourceRef: first.admitSelected(another) }, { query: '', limit: 4 });
  assert.equal(invalidLookup.kind, 'REFERENCE_UNAVAILABLE');
  if (invalidLookup.kind !== 'REFERENCE_UNAVAILABLE') throw new Error('SYNTHETIC_EXPECTED_REFUSAL');
  assert.equal(invalidLookup.reason, 'RECALL_REFUSED'); assert.equal(invalidLookup.recallCode, 'INVALID_INPUT');
  assert(first.recall(lookup).some(record => record.id === invalidLookup.approval.id));
  assert.equal(first.snapshot().state, 'OPEN'); assert.equal(f.model.bodies.length, 0);
  f.complete();
});

test('memory flow: publication does not confer recall permission', async t => {
  const f = await memoryFlowFixture(t), config = await f.config();
  const instance = await f.launch({ ...config, quotation: { ...config.quotation,
    permissions: { ...config.quotation.permissions, recall: false } } });
  const sourceRef = instance.admitSelected(quote), result = approveTextInstanceMemory(instance, { ...quote, sourceRef }, lookup);
  assert.equal(result.kind, 'REFERENCE_UNAVAILABLE');
  if (result.kind !== 'REFERENCE_UNAVAILABLE') throw new Error('SYNTHETIC_EXPECTED_RECALL_DENIAL');
  assert.equal(result.recallCode, 'NOT_ALLOWED'); assert.equal(result.memoryRef, null);
  assert.equal(instance.snapshot().state, 'OPEN'); assert.equal(f.model.bodies.length, 0);
  f.complete();
});

test('memory flow: corrected or revoked cached references and event references cannot enter a new selection', async t => {
  const f = await memoryFlowFixture(t), first = await f.launch(await f.config()), published = approve(first);
  const revised = first.correctSource({ nativeId: quote.nativeId, sourceRef: published.sourceRef, replacementText: 'Synthetic cobalt replacement.' });
  await first.close();
  for (const reference of [published.memoryRef, revised, { ...published.memoryRef, revision: 999 }]) {
    const next = await f.launch(await f.config(first.descriptor.scopeId, [reference]));
    assert.throws(() => next.select({ ...emptySlots(), goal: reference }), /SELECTION_REFUSED/);
    assert.equal(f.model.bodies.length, 0); await next.close();
  }
  const current = await f.launch(await f.config(first.descriptor.scopeId));
  const replacement = approveTextInstanceMemory(current, { nativeId: quote.nativeId, sourceRef: revised,
    exactText: 'Synthetic cobalt replacement.' }, { query: 'cobalt', limit: 4 });
  assert.equal(replacement.kind, 'PUBLISHED_REFERENCE');
  if (replacement.kind !== 'PUBLISHED_REFERENCE') throw new Error('SYNTHETIC_REFERENCE_MISSING');
  current.revokeSource({ nativeId: quote.nativeId, sourceRef: revised }); await current.close();
  const revoked = await f.launch(await f.config(first.descriptor.scopeId, [replacement.memoryRef]));
  assert.throws(() => revoked.select({ ...emptySlots(), goal: replacement.memoryRef }), /SELECTION_REFUSED/);
  assert.equal(f.model.bodies.length, 0);
  f.complete();
});

test('memory flow: approval during ignored abort cannot settle the shared operator port or replay UNKNOWN', async t => {
  const f = await memoryFlowFixture(t, 'ignored-abort'), first = await f.launch(await f.config());
  f.model.plans.push({ choice: 'ENTER', hold: true });
  const pending = first.consider({ requestId: 'held-memory-run', selection: first.select(emptySlots()) });
  await until(() => f.model.releases.length === 1);
  const published = approve(first);
  assert.equal(first.snapshot().live.actualPending, true);
  assert.equal((await first.close()).physicalPendingAtClose, true);
  const outcome = await pending;
  assert.deepEqual(outcome, { kind: 'UNKNOWN', cycleId: 'held-memory-run', code: 'CLOSED' });
  const open = await f.config(first.descriptor.scopeId, [published.memoryRef]);
  await assert.rejects(f.launch(open), rejectsWith('RAW_HELD'));
  assert.equal(f.model.bodies.length, 1); assert.equal(first.snapshot().live.callsConsumed, 1);
  f.model.releases.shift()!(); await until(() => !first.snapshot().live.actualPending);
  const next = await f.launch(open);
  assert.equal(next.snapshot().live.state, 'AWAY');
  assert.deepEqual(next.reconcileReceipt('held-memory-run'), { kind: 'UNCHANGED',
    receipt: { state: 'unknown', reserved: true, deliveryId: null } });
  assertDuplicateRefused(await next.consider({ requestId: 'held-memory-run', selection: next.select(emptySlots()) }));
  assert.equal(f.model.bodies.length, 1); assert.equal(next.snapshot().live.callsConsumed, 1);
  assert.equal(outcome.kind, 'UNKNOWN');
  f.complete();
});
