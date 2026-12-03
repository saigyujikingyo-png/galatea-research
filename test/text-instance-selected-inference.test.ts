import assert from 'node:assert/strict';
import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceConfig } from '../src/text-instance-launcher.ts';
import { admission, configFor, decision, emptySlots, freePort, provision, scriptedRaw, tempRoot, until } from './fixtures/text-instance-launcher-child.ts';

// Source for explicit manual execution only. All documents, identities, clocks and raw responses are synthetic.
// Keep temporary evidence, including failures; no model, external file reader or tool executor is connected.
const identity = { tenantId: 'synthetic-inference', subjectId: 'subject', personaId: 'persona', relationshipId: 'relationship' };
const sourceBinding = { namespace: 'synthetic-selected', speakerId: 'synthetic-editor', speakerRole: 'third_party' as const, mode: 'quotation' as const };
const legacyPermissions = { admit: true, publishQuote: true, recall: true, correct: true, revoke: true };
const exactText = 'SYNTH_CUE_A: the synthetic excerpt describes a rain garden holding runoff before infiltration.';
const statement = 'SYNTH_CUE_A: the selected excerpt suggests rainwater storage; the original document was not checked.';
const code = (expected: string) => (error: unknown) => (error as { code?: unknown }).code === expected;
const seven = (option: string) => JSON.stringify({ version: 1, option });

function controlFixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'selected-inference-control-'));
  assert(!root.toLowerCase().includes('onedrive'));
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'separate-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic',
    storageDomain: 'synthetic-payload', authority, keys: generateKeySet() }, 8,
  { clock: { wall: () => 1000, monotonic: () => 100 } });
  t.after(() => {
    try { vault.close(); } finally { authority.close(); t.diagnostic(`SELECTED_INFERENCE_TEMP_RETAINED: ${root}`); }
  });
  const store = vault.store, scope = store.ensureScope(identity);
  const config = () => ({ vault, run: store.beginRun(store.scope(scope.id)), identity, sourceBinding, permissions: legacyPermissions });
  return { store, vault, config };
}

async function instanceFixture(t: TestContext) {
  const root = tempRoot(), keys = generateKeySet(), memory = admission(), script = scriptedRaw();
  let instance: TextInstance | undefined;
  t.after(async () => {
    try {
      if (instance) { await instance.close(); await until(() => !instance!.snapshot().live.actualPending); }
    } finally { memory.close(); t.diagnostic(`SELECTED_INFERENCE_TEMP_RETAINED: ${root}`); }
  });
  provision(root);
  const config = configFor({ mode: 'create', root, keys, scopeId: null, port: await freePort(), raw: script.raw, memory });
  const permissions = { ...config.quotation.permissions, publishInference: true };
  instance = await launchTextInstance({ ...config, quotation: { ...config.quotation, permissions } });
  // The launcher must have copied the own boolean before opening storage/listening.
  permissions.publishInference = false;
  const current = instance;
  return { instance: current, script, idle: () => until(() => !current.snapshot().live.actualPending) };
}

test('explicit inference publishes native metadata with no implicit recall and exact duplicate keeps the original result', t => {
  const f = controlFixture(t), config = f.config();
  const control = createAnchoredSelectedTextControl({ ...config,
    permissions: { ...legacyPermissions, recall: false, publishQuote: false, publishInference: true } });
  const sourceRef = control.admitSelected({ nativeId: 'selected-a', exactText });
  const input = { nativeId: 'selected-a', sourceRef, exactText, statement, validTo: 61_000 };
  const calls = f.vault.reserved;
  const receipt = control.approveInference(input);
  assert.deepEqual(Object.keys(receipt).sort(), ['currentStatus', 'id', 'revision']);
  assert.equal(receipt.currentStatus, 'active'); assert.equal(receipt.revision, 1);
  assert.notEqual(receipt.id, sourceRef.id); assert(Object.isFrozen(receipt));
  const head = f.vault.head;
  assert.deepEqual(control.approveInference(input), receipt);
  assert.deepEqual(f.vault.head, head, 'duplicate publication does not mutate durable state');
  assert.equal(f.vault.reserved, calls, 'explicit publication makes no model claim');
  assert.throws(() => control.recall({ query: 'SYNTH_CUE_A', limit: 1 }), code('NOT_ALLOWED'));
  const memory = f.store.read(config.run, { id: receipt.id, revision: receipt.revision });
  assert(memory);
  assert.equal(memory.kind, 'belief'); assert.equal(memory.basis, 'inference');
  assert.equal(memory.statement, statement); assert.equal(memory.validFrom, null); assert.equal(memory.validTo, input.validTo);
  assert.deepEqual(memory.sourceRefs, [sourceRef]); assert.equal(memory.recordedAt, 1000);
});

test('malformed approval is prewrite and a Unicode boundary statement can still consume the original source once', t => {
  const f = controlFixture(t), control = createAnchoredSelectedTextControl({ ...f.config(),
    permissions: { ...legacyPermissions, publishInference: true } });
  const sourceRef = control.admitSelected({ nativeId: 'scalar-a', exactText });
  const input = { nativeId: 'scalar-a', sourceRef, exactText, statement, validTo: 61_000 };
  const head = f.vault.head;
  let reads = 0;
  const approve = (value: unknown) => Reflect.apply(control.approveInference, control, [value]);
  const malformed: unknown[] = [
    { ...input, extra: true }, { nativeId: input.nativeId, sourceRef, exactText, statement },
    { ...input, get statement() { reads++; return statement; } },
    new Proxy(input, { ownKeys() { reads++; throw new Error('MUST_NOT_READ_PROXY'); } }),
    ...['', ' \n\t', '\0', '\ud800', 'x'.repeat(4097)].map(value => ({ ...input, statement: value })),
    ...[null, undefined, -1, 1.5, Number.MAX_SAFE_INTEGER + 1, Infinity, NaN, '61000'].map(value => ({ ...input, validTo: value })),
  ];
  for (const invalid of malformed) assert.throws(() => approve(invalid), code('INVALID_INPUT'));
  assert.equal(reads, 0); assert.deepEqual(f.vault.head, head);
  const boundary = '\u{1F41F}'.repeat(2048);
  const receipt = control.approveInference({ ...input, statement: boundary });
  assert.equal(receipt.currentStatus, 'active');
  assert.equal(control.recall({ query: '\u{1F41F}', limit: 1 })[0]!.statement, boundary);
});

test('launcher rejects malformed optional inference permission before custody access and legacy permissions keep quotation behavior', async t => {
  const root = tempRoot(), memoryAdmission = admission(), script = scriptedRaw();
  let instance: TextInstance | undefined;
  t.after(async () => {
    try { await instance?.close(); } finally { memoryAdmission.close(); t.diagnostic(`SELECTED_INFERENCE_TEMP_RETAINED: ${root}`); }
  });
  const config = configFor({ mode: 'create', root, keys: generateKeySet(), scopeId: null,
    port: await freePort(), raw: script.raw, memory: memoryAdmission });
  let reads = 0;
  const badPermissions: unknown[] = [
    ...[undefined, null, 1, 'true'].map(value => ({ ...legacyPermissions, publishInference: value })),
    { ...legacyPermissions, publishInference: true, extra: true },
    { ...legacyPermissions, get publishInference() { reads++; return true; } },
    new Proxy({ ...legacyPermissions, publishInference: true }, { ownKeys() { reads++; throw new Error('MUST_NOT_READ_PROXY'); } }),
  ];
  const open = t.mock.method(LocalSqliteAuthority, 'open', () => { assert.fail('invalid config must not open custody'); });
  for (const permissions of badPermissions) {
    await assert.rejects(launchTextInstance({ ...config, quotation: { ...config.quotation,
      permissions: permissions as TextInstanceConfig['quotation']['permissions'] } }), code('INVALID_CONFIG'));
  }
  open.mock.restore();
  assert.equal(reads, 0); assert.equal(existsSync(config.vault.directory), false);
  assert.equal(existsSync(config.authority.directory), false); assert.equal(script.calls.length, 0);
  provision(root);
  instance = await launchTextInstance(config);
  const sourceRef = instance.admitSelected({ nativeId: 'legacy-a', exactText });
  assert.throws(() => instance!.approveInference({ nativeId: 'legacy-a', sourceRef, exactText, statement,
    validTo: Number.MAX_SAFE_INTEGER }), code('NOT_ALLOWED'));
  const receipt = instance.approveQuote({ nativeId: 'legacy-a', sourceRef, exactText });
  const recalledQuote = instance.recall({ query: 'SYNTH_CUE_A', limit: 1 })[0]!;
  assert.equal(recalledQuote.id, receipt.id); assert.equal(recalledQuote.basis, 'quotation'); assert.equal(recalledQuote.kind, 'episode');
  assert.equal(recalledQuote.statement, exactText); assert.equal(recalledQuote.validTo, null);
});

test('native instance approval reaches explicit grant, RECALL inspection and selected PWS without automatic use', async t => {
  const f = await instanceFixture(t), instance = f.instance;
  const selectionBeforeApproval = instance.select(emptySlots());
  const sourceRef = instance.admitSelected({ nativeId: 'native-a', exactText });
  const before = instance.snapshot();
  const input = { nativeId: 'native-a', sourceRef, exactText, statement, validTo: Number.MAX_SAFE_INTEGER };
  const receipt = instance.approveInference(input), ref = { id: receipt.id, revision: receipt.revision };
  assert.deepEqual(instance.approveInference(input), receipt);
  assert.deepEqual(instance.snapshot(), before); assert.equal(f.script.calls.length, 0);
  assert(!JSON.stringify(instance.snapshot()).includes(statement));
  f.script.answer(decision('ENTER'));
  assert.equal((await instance.consider({ requestId: 'inference-enter', selection: selectionBeforeApproval })).kind, 'DECIDED');
  await f.idle();
  assert(!f.script.calls[0]!.messages.includes(statement), 'publication did not select or grant the memory');

  instance.replaceContextGrant({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [ref],
    read: true, choiceUse: true, disclosure: 'NONE' });
  const empty = instance.select(emptySlots());
  f.script.answer(seven('RECALL'));
  const result = await instance.considerSeven({ requestId: 'inference-recall', selection: empty,
    recall: { query: 'SYNTH_CUE_A', limit: 1 } });
  await f.idle();
  if (result.kind !== 'SELECTED' || result.option !== 'RECALL') assert.fail('Native RECALL did not return its candidates');
  assert.equal(result.delivery, null); assert.equal(f.script.calls.length, 2);
  assert(!f.script.calls[1]!.messages.includes(statement), 'RECALL runs after the bound decision, without a second model call');
  const afterRecall = instance.snapshot();
  const view = instance.inspectRecallCandidates(result.candidates);
  assert.equal(view.candidates.length, 1); assert(Object.isFrozen(view) && Object.isFrozen(view.candidates));
  const item = view.candidates[0]!;
  assert.deepEqual({ id: item.memory.id, revision: item.memory.revision }, ref);
  assert.equal(item.memory.statement, statement); assert.equal(item.memory.kind, 'belief'); assert.equal(item.memory.basis, 'inference');
  assert.equal(item.memory.validFrom, null); assert.equal(item.memory.validTo, input.validTo);
  assert.deepEqual(item.memory.sourceRefs, [sourceRef]); assert.deepEqual(item.rootEventRefs, [sourceRef]);
  assert(Object.isFrozen(item.memory) && Object.isFrozen(item.memory.sourceRefs));
  assert.deepEqual(instance.readRecallCandidates(result.candidates), [ref]);
  assert.deepEqual(instance.snapshot(), afterRecall); assert.equal(f.script.calls.length, 2);

  const selected = instance.select({ ...emptySlots(), openQuestion: ref });
  assert.equal(f.script.calls.length, 2, 'selection alone must not start a cycle');
  f.script.answer(seven('SILENT'));
  const next = await instance.considerSeven({ requestId: 'inference-explicit-use', selection: selected });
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
  assert(!f.script.calls[2]!.messages.includes(exactText), 'PWS carries the selected inference, not original evidence text');
  assert(!JSON.stringify(instance.snapshot()).includes(statement));
});
