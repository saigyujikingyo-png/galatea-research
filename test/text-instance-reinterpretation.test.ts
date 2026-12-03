import assert from 'node:assert/strict';
import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import type { SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceConfig } from '../src/text-instance-launcher.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';

// Manual-only synthetic cases. Root must first integrate the native Store sibling method;
// there is no substitute implementation or skip for that dependency. Retain all temporary evidence.
const identity = { tenantId: 'synthetic-reinterpretation', subjectId: 'subject', personaId: 'persona', relationshipId: 'relationship' };
const sourceBinding = { namespace: 'synthetic-selected', speakerId: 'synthetic-editor', speakerRole: 'third_party' as const, mode: 'quotation' as const };
const legacy = { admit: true, publishQuote: true, recall: true, correct: true, revoke: true };
const oldText = 'SYNTH_OLD_ROOT: the synthetic note describes water retained by a rain garden.';
const oldStatement = 'SYNTH_PRIOR_R: the selected note suggests short-term water storage.';
const newText = 'SYNTH_NEW_ROOT: a separate selected note describes gradual infiltration after storage.';
const statement = 'SYNTH_REINTERPRET_R: the new note and prior inference suggest storage followed by infiltration; originals unchecked.';
const code = (expected: string) => (error: unknown) => (error as { code?: unknown }).code === expected;
const seven = (option: string) => JSON.stringify({ version: 1, option });
const sortedRefs = (refs: readonly SourceRef[]) => [...refs].sort((a, b) => a.id.localeCompare(b.id));

function controlFixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'selected-reinterpretation-control-'));
  assert(!root.toLowerCase().includes('onedrive'));
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'separate-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic',
    storageDomain: 'synthetic-payload', authority, keys: generateKeySet() }, 8,
  { clock: { wall: () => 1000, monotonic: () => 100 } });
  t.after(() => {
    try { vault.close(); } finally { authority.close(); t.diagnostic(`REINTERPRETATION_TEMP_RETAINED: ${root}`); }
  });
  const store = vault.store, scope = store.ensureScope(identity);
  const config = () => ({ vault, run: store.beginRun(store.scope(scope.id)), identity, sourceBinding, permissions: legacy });
  return { store, vault, config };
}

async function instanceFixture(t: TestContext) {
  const root = tempRoot(), memory = admission(), script = scriptedRaw();
  let instance: TextInstance | undefined;
  t.after(async () => {
    try {
      if (instance) { await instance.close(); await until(() => !instance!.snapshot().live.actualPending); }
    } finally { memory.close(); t.diagnostic(`REINTERPRETATION_TEMP_RETAINED: ${root}`); }
  });
  provision(root);
  const config = configFor({ mode: 'create', root, keys: generateKeySet(), scopeId: null,
    port: await freePort(), raw: script.raw, memory });
  const permissions = { ...config.quotation.permissions, publishInference: true, publishReinterpretation: true };
  instance = await launchTextInstance({ ...config, quotation: { ...config.quotation, permissions } });
  permissions.publishReinterpretation = false;
  const current = instance;
  return { instance: current, script, idle: () => until(() => !current.snapshot().live.actualPending) };
}

test('legacy and inference-only permissions do not authorize reinterpretation or inspect denied input', t => {
  const f = controlFixture(t), config = f.config();
  let reads = 0;
  const hostile = new Proxy({}, { ownKeys() { reads++; throw new Error('DENIED_INPUT_MUST_NOT_BE_READ'); } });
  for (const permissions of [legacy, { ...legacy, publishInference: true },
    { ...legacy, publishInference: true, publishReinterpretation: false }]) {
    const control = createAnchoredSelectedTextControl({ ...config, permissions }), head = f.vault.head;
    assert.throws(() => Reflect.apply(control.approveReinterpretation, control, [hostile]), code('NOT_ALLOWED'));
    assert.deepEqual(f.vault.head, head);
  }
  assert.equal(reads, 0);
  const quoteControl = createAnchoredSelectedTextControl(config);
  const quoteSource = quoteControl.admitSelected({ nativeId: 'legacy-quote', exactText: oldText });
  const quote = quoteControl.approveQuote({ nativeId: 'legacy-quote', sourceRef: quoteSource, exactText: oldText });
  assert.equal(f.store.read(config.run, { id: quote.id, revision: 1 })!.basis, 'quotation');
  const inferenceControl = createAnchoredSelectedTextControl({ ...config, permissions: { ...legacy, publishInference: true } });
  const sourceRef = inferenceControl.admitSelected({ nativeId: 'legacy-inference', exactText: newText });
  const inference = inferenceControl.approveInference({ nativeId: 'legacy-inference', sourceRef, exactText: newText,
    statement: oldStatement, validTo: 61_000 });
  assert.equal(f.store.read(config.run, { id: inference.id, revision: inference.revision })!.basis, 'inference');
});

test('closed approval is prewrite and an explicitly corrected new event can publish with only reinterpretation permission', t => {
  const f = controlFixture(t), initial = f.config();
  const writer = createAnchoredSelectedTextControl({ ...initial, permissions: { ...legacy, publishInference: true } });
  const oldSource = writer.admitSelected({ nativeId: 'old-root', exactText: oldText });
  const prior = writer.approveInference({ nativeId: 'old-root', sourceRef: oldSource, exactText: oldText,
    statement: oldStatement, validTo: 61_000 });
  const priorInferenceRef = { id: prior.id, revision: prior.revision };
  const oldRecord = f.store.read(initial.run, priorInferenceRef);
  const first = writer.admitSelected({ nativeId: 'new-root', exactText: 'Synthetic preliminary selected note.' });
  const sourceRef = writer.correctSource({ nativeId: 'new-root', sourceRef: first, replacementText: newText });
  assert.equal(sourceRef.revision, 2);
  const current = f.config();
  const control = createAnchoredSelectedTextControl({ ...current, permissions: { ...legacy,
    publishQuote: false, publishInference: false, recall: false, publishReinterpretation: true } });
  const input = { nativeId: 'new-root', sourceRef, exactText: newText, priorInferenceRef, statement, validTo: 121_000 };
  const head = f.vault.head;
  let reads = 0;
  const malformed: unknown[] = [
    { ...input, extra: true }, { nativeId: input.nativeId, sourceRef, exactText: newText, statement, validTo: input.validTo },
    { ...input, get priorInferenceRef() { reads++; return priorInferenceRef; } },
    { ...input, priorInferenceRef: { ...priorInferenceRef, extra: true } },
    new Proxy(input, { ownKeys() { reads++; throw new Error('MUST_NOT_READ_PROXY'); } }),
    ...['', ' \n\t', '\0', '\ud800', 'x'.repeat(4097)].map(value => ({ ...input, statement: value })),
    ...[null, undefined, -1, 1.5, Number.MAX_SAFE_INTEGER + 1, Infinity, NaN, '121000'].map(value => ({ ...input, validTo: value })),
  ];
  for (const invalid of malformed)
    assert.throws(() => Reflect.apply(control.approveReinterpretation, control, [invalid]), code('INVALID_INPUT'));
  assert.equal(reads, 0); assert.deepEqual(f.vault.head, head);
  const receipt = control.approveReinterpretation(input);
  assert(Object.isFrozen(receipt)); assert.deepEqual(Object.keys(receipt).sort(), ['currentStatus', 'id', 'revision']);
  assert.equal(receipt.currentStatus, 'active'); assert.notEqual(receipt.id, prior.id);
  const committed = f.vault.head;
  assert.deepEqual(control.approveReinterpretation(input), receipt); assert.deepEqual(f.vault.head, committed);
  assert.throws(() => control.recall({ query: 'SYNTH_REINTERPRET_R', limit: 1 }), code('NOT_ALLOWED'));
  const snapshot = f.store.retrievalSnapshotForRun(current.run, [{ id: receipt.id, revision: receipt.revision }]);
  const child = snapshot.selected[0]!;
  assert.equal(child.memory.statement, statement); assert.equal(child.memory.kind, 'belief'); assert.equal(child.memory.basis, 'inference');
  assert.equal(child.memory.validFrom, null); assert.equal(child.memory.validTo, input.validTo, 'the approved deadline is not clamped');
  assert.deepEqual(sortedRefs(child.memory.sourceRefs), sortedRefs([sourceRef, priorInferenceRef]));
  assert.deepEqual(sortedRefs(child.rootEventRefs), sortedRefs([oldSource, sourceRef]));
  assert.deepEqual(f.store.receiptSourceWindow(current.run, [{ id: receipt.id, revision: receipt.revision }]), { asOf: 1000, expiresAt: 61_000 });
  assert.deepEqual(f.store.read(current.run, priorInferenceRef), oldRecord);
  assert.equal(f.store.selectedEventForRun(current.run, { source: sourceBinding.namespace, eventKey: 'old-root' })!.evidence.selectedText, oldText);
  assert.equal(f.store.selectedEventForRun(current.run, { source: sourceBinding.namespace, eventKey: 'new-root' })!.evidence.selectedText, newText);
});

test('launcher validates both optional permissions before custody access', async t => {
  const root = tempRoot(), memory = admission(), script = scriptedRaw();
  t.after(() => { memory.close(); t.diagnostic(`REINTERPRETATION_TEMP_RETAINED: ${root}`); });
  const config = configFor({ mode: 'create', root, keys: generateKeySet(), scopeId: null,
    port: await freePort(), raw: script.raw, memory });
  let reads = 0;
  const badPermissions: unknown[] = [
    ...[undefined, null, 1, 'true'].map(value => ({ ...legacy, publishReinterpretation: value })),
    { ...legacy, publishReinterpretation: true, publishInference: undefined },
    { ...legacy, publishReinterpretation: true, extra: true },
    { ...legacy, get publishReinterpretation() { reads++; return true; } },
    new Proxy({ ...legacy, publishReinterpretation: true }, { ownKeys() { reads++; throw new Error('MUST_NOT_READ_PROXY'); } }),
  ];
  const open = t.mock.method(LocalSqliteAuthority, 'open', () => { assert.fail('invalid permission must not open custody'); });
  for (const permissions of badPermissions) {
    await assert.rejects(launchTextInstance({ ...config, quotation: { ...config.quotation,
      permissions: permissions as TextInstanceConfig['quotation']['permissions'] } }), code('INVALID_CONFIG'));
  }
  open.mock.restore();
  assert.equal(reads, 0); assert.equal(existsSync(config.vault.directory), false);
  assert.equal(existsSync(config.authority.directory), false); assert.equal(script.calls.length, 0);
});

test('native dual-source publication reaches explicit RECALL and PWS while preserving the prior record', async t => {
  const f = await instanceFixture(t), instance = f.instance, selectionBefore = instance.select(emptySlots());
  const oldSource = instance.admitSelected({ nativeId: 'native-old', exactText: oldText });
  const prior = instance.approveInference({ nativeId: 'native-old', sourceRef: oldSource, exactText: oldText,
    statement: oldStatement, validTo: Number.MAX_SAFE_INTEGER - 1000 });
  const priorInferenceRef = { id: prior.id, revision: prior.revision };
  const oldRecord = instance.recall({ query: 'SYNTH_PRIOR_R', limit: 1 })[0]!;
  assert.equal(oldRecord.id, prior.id);
  const sourceRef = instance.admitSelected({ nativeId: 'native-new', exactText: newText });
  const input = { nativeId: 'native-new', sourceRef, exactText: newText, priorInferenceRef, statement, validTo: Number.MAX_SAFE_INTEGER };
  const before = instance.snapshot();
  const search = t.mock.method(MemoryStore.prototype, 'search', () => { assert.fail('approval must not search the scope'); });
  const receipt = instance.approveReinterpretation(input), ref = { id: receipt.id, revision: receipt.revision };
  assert.deepEqual(instance.approveReinterpretation(input), receipt);
  search.mock.restore();
  assert.deepEqual(instance.snapshot(), before); assert.equal(f.script.calls.length, 0);
  assert.deepEqual(instance.recall({ query: 'SYNTH_PRIOR_R', limit: 1 }), [oldRecord]);
  f.script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'reinterpret-enter', selection: selectionBefore })).kind, 'DECIDED');
  await f.idle();
  assert(!f.script.calls[0]!.messages.includes(statement)); assert(!f.script.calls[0]!.messages.includes(oldStatement));

  instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [ref],
    read: true, choiceUse: true, disclosure: 'NONE' });
  f.script.answer(seven('RECALL'));
  const result = await instance.considerSeven({ requestId: 'reinterpret-recall', selection: instance.select(emptySlots()),
    recall: { query: 'SYNTH_REINTERPRET_R', limit: 1 } });
  await f.idle();
  if (result.kind !== 'SELECTED' || result.option !== 'RECALL') assert.fail('Native RECALL did not return candidates');
  assert.equal(result.delivery, null); assert.equal(f.script.calls.length, 2);
  assert(!f.script.calls[1]!.messages.includes(statement));
  const afterRecall = instance.snapshot(), view = instance.inspectRecallCandidates(result.candidates);
  assert.equal(view.candidates.length, 1); assert(Object.isFrozen(view) && Object.isFrozen(view.candidates));
  const child = view.candidates[0]!;
  assert.deepEqual({ id: child.memory.id, revision: child.memory.revision }, ref);
  assert.equal(child.memory.statement, statement); assert.equal(child.memory.basis, 'inference'); assert.equal(child.memory.kind, 'belief');
  assert.equal(child.memory.validFrom, null); assert.equal(child.memory.validTo, input.validTo);
  assert.deepEqual(sortedRefs(child.memory.sourceRefs), sortedRefs([sourceRef, priorInferenceRef]));
  assert.deepEqual(sortedRefs(child.rootEventRefs), sortedRefs([oldSource, sourceRef]));
  assert(Object.isFrozen(child.memory) && Object.isFrozen(child.memory.sourceRefs) && Object.isFrozen(child.rootEventRefs));
  assert.deepEqual(instance.readRecallCandidates(result.candidates), [ref]);
  assert.deepEqual(instance.snapshot(), afterRecall); assert.equal(f.script.calls.length, 2);

  const selection = instance.select({ ...emptySlots(), openQuestion: ref });
  assert.equal(f.script.calls.length, 2, 'selection alone does not start a cycle');
  f.script.answer(seven('SILENT'));
  const next = await instance.considerSeven({ requestId: 'reinterpret-use', selection });
  await f.idle();
  if (next.kind !== 'SELECTED' || next.option !== 'SILENT') assert.fail('Explicit PWS use did not finish silently');
  assert.equal(next.delivery, null); assert.equal(f.script.calls.length, 3);
  const messages = JSON.parse(f.script.calls[2]!.messages) as Array<{ role: string; content: string }>;
  const encoded = messages.find(message => message.role === 'user'
    && message.content.includes('"purpose":"published-working-memory-for-live-choice"'));
  assert(encoded);
  assert.deepEqual(JSON.parse(encoded.content), { version: 1, purpose: 'published-working-memory-for-live-choice', selectedBy: 'host',
    slots: { goal: null, adoptedConclusion: null, openQuestion: { ref, kind: 'belief', basis: 'inference',
      statement, validFrom: null, validTo: input.validTo }, nextStep: null } });
  for (const original of [oldText, newText, oldStatement]) assert(!f.script.calls[2]!.messages.includes(original));
  assert(!JSON.stringify(instance.snapshot()).includes(statement));
});
