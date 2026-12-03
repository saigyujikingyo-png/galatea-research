import assert from 'node:assert/strict';
import { chmodSync, mkdtempSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredSelectedTextControlError, createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';

// Independent source against the frozen legacy selected-input capture contract and main 960c686.
// No current author tests or implementation candidate were read. Manual execution only: NOT_RUN.
// The callback is the real schema-2 vault wall clock, not a replaced validateRun or fake Store.
// All inputs, keys, authority and retained files are synthetic. No provider, device or network port.
type Control = ReturnType<typeof createAnchoredSelectedTextControl>;
type Config = Parameters<typeof createAnchoredSelectedTextControl>[0];
type Inference = Parameters<Control['approveInference']>[0];
type Reinterpretation = Parameters<Control['approveReinterpretation']>[0];
const WHO = { tenantId: 'synthetic-capture', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const SOURCE = { namespace: 'synthetic-selected-capture', speakerId: 'synthetic-observer',
  speakerRole: 'third_party' as const, mode: 'quotation' as const };
const ALLOWED = { admit: true, publishQuote: true, publishInference: true, publishReinterpretation: true,
  recall: true, correct: true, revoke: true };
const DENIED = { admit: false, publishQuote: false, publishInference: false, publishReinterpretation: false,
  recall: false, correct: false, revoke: false };
const ENTRYPOINTS = ['admitSelected', 'approveQuote', 'approveInference', 'approveReinterpretation',
  'recall', 'correctSource', 'revokeSource'] as const;
const NOW = 100_000;
const pointer = ({ id, revision }: SourceRef): SourceRef => ({ id, revision });
const sortedRefs = (refs: readonly SourceRef[]) => refs.map(pointer).sort((a, b) => a.id.localeCompare(b.id));
const refused = (code: string) => (error: unknown) => error instanceof AnchoredSelectedTextControlError
  && error.code === code && error.message === code;

function fixture(t: TestContext, schemaVersion: 1 | 2 = 2) {
  const parent = realpathSync(tmpdir());
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'ISOLATED_TEMP_REQUIRED');
  const withinSource = relative(realpathSync(fileURLToPath(new URL('../', import.meta.url))), parent);
  assert(withinSource === '..' || withinSource.startsWith('..' + sep) || isAbsolute(withinSource), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  const root = mkdtempSync(join(parent, 'selected-input-capture-'));
  if (process.platform !== 'win32') chmodSync(root, 0o700);
  t.diagnostic('SYNTHETIC_CAPTURE_TEMP_RETAINED: ' + root);
  const keys = generateKeySet(), controls: Control[] = [];
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-capture-authority', custodyDomain: 'synthetic-custody' };
  const storage = { directory: join(root, 'vault'), vaultId: 'synthetic-capture-vault', identity: 'synthetic-instance',
    storageDomain: 'synthetic-payload', schemaVersion };
  let now = NOW, wallReads = 0, nextWall: (() => void) | undefined;
  const options = { clock: { wall: () => {
    wallReads++; const callback = nextWall; nextWall = undefined; callback?.(); return now;
  }, monotonic: () => 1000 } };
  let authority: LocalSqliteAuthority | undefined, vault: AnchoredVault | undefined;
  const close = () => {
    nextWall = undefined;
    for (const control of controls) control.close();
    const ownedVault = vault, ownedAuthority = authority; vault = undefined; authority = undefined;
    try { ownedVault?.close(); } finally { ownedAuthority?.close(); }
  };
  t.after(() => { try { close(); } finally { keys.storageDEK.fill(0); keys.ingressKey.fill(0); } });
  authority = LocalSqliteAuthority.create(authorityConfig);
  vault = AnchoredVault.create({ ...storage, authority, keys }, 4, options);
  const scopeId = vault.store.ensureScope(WHO).id;
  vault.claim('synthetic-preserved-unknown', 'synthetic-preserved-fingerprint');
  vault.reserve('synthetic-preserved-unknown'); vault.terminal('synthetic-preserved-unknown', 'unknown');
  const config = (permissions: Config['permissions'] = ALLOWED): Config => ({ vault: vault!,
    run: vault!.store.beginRun(vault!.store.scope(scopeId)), identity: WHO, sourceBinding: SOURCE, permissions });
  const mount = (value = config(), authority?: symbol) => {
    const control = createAnchoredSelectedTextControl(value, authority); controls.push(control); return control;
  };
  const safety = () => ({ reserved: vault!.reserved, unknown: vault!.status.unknownRequests,
    ingress: vault!.status.ingressCount, source: vault!.status.lastSourceRef, ack: vault!.status.lastAcknowledgedDeliveryId });
  const originalSafety = safety();
  return { config, mount, safety, originalSafety, scopeId,
    get vault() { return vault!; }, get store() { return vault!.store; }, get scope() { return vault!.store.scope(scopeId); },
    wallReads: () => wallReads,
    onNextWall(callback: () => void) { assert.equal(nextWall, undefined); nextWall = callback; },
    setWall(value: number) { now = value; },
    authorityRow() { return authority!.inspect(storage.vaultId)!; },
    reopen() {
      close(); authority = LocalSqliteAuthority.open(authorityConfig);
      vault = AnchoredVault.open({ ...storage, authority, keys }, 4, options);
    },
  };
}
type Fixture = ReturnType<typeof fixture>;
function selected(control: Control, nativeId: string, exactText = 'SYNTHETIC observation ' + nativeId, authority?: symbol) {
  return { nativeId, exactText, sourceRef: pointer(control.admitSelected({ nativeId, exactText }, authority)) };
}
function inference(control: Control, nativeId: string) {
  const source = selected(control, nativeId);
  const input: Inference = { ...source, sourceRef: pointer(source.sourceRef),
    statement: 'SYNTHETIC tentative interpretation ' + nativeId, validTo: NOW + 10_000 };
  return { source, input, ref: pointer(control.approveInference(input)) };
}
function rows(f: Fixture) {
  const image = f.store.snapshot(), database = new DatabaseSync(':memory:');
  try {
    database.deserialize(image);
    return {
      nodes: database.prepare('SELECT id,revision,status,body FROM nodes ORDER BY id').all(),
      jobs: database.prepare('SELECT id,refs,status,result_id FROM jobs ORDER BY id').all(),
    };
  } finally { database.close(); image.fill(0); }
}
function noWrite(f: Fixture, action: () => void) {
  const before = f.store.snapshot(), head = f.vault.head;
  action();
  assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  assert.deepEqual(f.safety(), f.originalSafety);
}
function poison() {
  let reads = 0;
  const trap = () => { reads++; throw new Error('SYNTHETIC_POISON_INPUT'); };
  return { value: new Proxy({}, { get: trap, ownKeys: trap, getPrototypeOf: trap, getOwnPropertyDescriptor: trap }), reads: () => reads };
}

for (const schema of [1, 2] as const) test(`schema ${schema}: valid wall replacements cannot change inference statement, TTL or nested selected ref`, t => {
  const f = fixture(t, schema), control = f.mount();
  const a = selected(control, 'original-A'), b = selected(control, 'unrelated-B');
  const original: Inference = { ...a, sourceRef: pointer(a.sourceRef), statement: 'SYNTHETIC entry-approved A', validTo: NOW + 1000 };
  const caller: Inference = { ...original, sourceRef: pointer(original.sourceRef) };
  let entered = 0;
  f.onNextWall(() => {
    entered++;
    caller.nativeId = b.nativeId; caller.exactText = b.exactText;
    Object.assign(caller.sourceRef, b.sourceRef);
    caller.statement = 'SYNTHETIC callback-replacement B'; caller.validTo = NOW + 9000;
  });
  const receipt = control.approveInference(caller);
  assert.equal(entered, 1); assert.equal(caller.nativeId, b.nativeId); assert.deepEqual(caller.sourceRef, b.sourceRef);
  const record = f.store.read(f.scope, pointer(receipt)); assert(record);
  assert.equal(record.statement, original.statement); assert.equal(record.validTo, original.validTo);
  assert.equal(record.kind, 'belief'); assert.equal(record.basis, 'inference'); assert.deepEqual(record.sourceRefs, [a.sourceRef]);
  const facts = rows(f); assert.equal(facts.jobs.length, 1);
  assert.deepEqual(JSON.parse(facts.jobs[0]!.refs as string), [a.sourceRef]); assert.equal(facts.jobs[0]!.result_id, receipt.id);
  assert.match(String(facts.jobs[0]!.id), /^selected-v1:/u);
  noWrite(f, () => assert.deepEqual(control.approveInference(original), receipt));
  f.reopen();
  const persisted = f.store.read(f.scope, pointer(receipt)); assert(persisted);
  assert.equal(persisted.statement, original.statement); assert.equal(persisted.validTo, original.validTo);
  assert.deepEqual(persisted.sourceRefs, [a.sourceRef]); assert.equal(rows(f).jobs.length, 1);
  assert.deepEqual(f.safety(), f.originalSafety);
});

test('schema 2: a valid alternative parent and selected event cannot redirect reinterpretation or its original once slot', t => {
  const f = fixture(t), control = f.mount(), parentA = inference(control, 'prior-A'), parentB = inference(control, 'prior-B');
  const a = selected(control, 'new-A'), b = selected(control, 'new-B');
  const original: Reinterpretation = { ...a, sourceRef: pointer(a.sourceRef), priorInferenceRef: pointer(parentA.ref),
    statement: 'SYNTHETIC entry-approved joint inference A', validTo: NOW + 2000 };
  const caller: Reinterpretation = { ...original, sourceRef: pointer(original.sourceRef), priorInferenceRef: pointer(original.priorInferenceRef) };
  let entered = 0;
  f.onNextWall(() => {
    entered++; caller.nativeId = b.nativeId; caller.exactText = b.exactText;
    Object.assign(caller.sourceRef, b.sourceRef); Object.assign(caller.priorInferenceRef, parentB.ref);
    caller.statement = 'SYNTHETIC callback joint inference B'; caller.validTo = NOW + 8000;
  });
  const receipt = control.approveReinterpretation(caller);
  assert.equal(entered, 1); assert.deepEqual(caller.priorInferenceRef, parentB.ref);
  const record = f.store.read(f.scope, pointer(receipt)); assert(record);
  assert.equal(record.statement, original.statement); assert.equal(record.validTo, original.validTo);
  assert.deepEqual(sortedRefs(record.sourceRefs), sortedRefs([a.sourceRef, parentA.ref]));
  const facts = rows(f), slot = facts.jobs.find(job => job.result_id === receipt.id); assert(slot);
  assert.equal(facts.jobs.length, 3); assert.deepEqual(sortedRefs(JSON.parse(slot.refs as string)), sortedRefs([a.sourceRef, parentA.ref]));
  assert(!facts.jobs.some(job => (JSON.parse(job.refs as string) as SourceRef[]).some(ref => ref.id === b.sourceRef.id)));
  assert.equal(f.store.read(f.scope, parentA.ref)!.statement, parentA.input.statement);
  assert.equal(f.store.read(f.scope, parentB.ref)!.statement, parentB.input.statement);
  noWrite(f, () => assert.deepEqual(control.approveReinterpretation(original), receipt));
  f.reopen();
  const persisted = f.store.read(f.scope, pointer(receipt)); assert(persisted);
  assert.equal(persisted.statement, original.statement); assert.equal(persisted.validTo, original.validTo);
  assert.deepEqual(sortedRefs(persisted.sourceRefs), sortedRefs([a.sourceRef, parentA.ref]));
  assert.deepEqual(rows(f).jobs, facts.jobs); assert.deepEqual(f.safety(), f.originalSafety);
});

test('schema 2: revoking A cannot switch to unrelated B and the consumed selected extraction rows survive reopen', t => {
  const f = fixture(t), control = f.mount(), a = inference(control, 'revoked-A'), b = inference(control, 'preserved-B');
  const caller = { nativeId: a.source.nativeId, sourceRef: pointer(a.source.sourceRef) };
  const before = rows(f), slots = before.jobs.map(({ id, refs, result_id }) => ({ id, refs, result_id }));
  let entered = 0;
  f.onNextWall(() => { entered++; caller.nativeId = b.source.nativeId; Object.assign(caller.sourceRef, b.source.sourceRef); });
  assert.equal(control.revokeSource(caller), undefined); assert.equal(entered, 1);
  assert.deepEqual(caller.sourceRef, b.source.sourceRef);
  const after = rows(f);
  assert.equal(after.nodes.find(row => row.id === a.source.sourceRef.id)!.status, 'revoked');
  assert.equal(after.nodes.find(row => row.id === a.ref.id)!.status, 'revoked');
  for (const id of [b.source.sourceRef.id, b.ref.id])
    assert.deepEqual(after.nodes.find(row => row.id === id), before.nodes.find(row => row.id === id));
  assert.deepEqual(after.jobs.map(({ id, refs, result_id }) => ({ id, refs, result_id })), slots);
  assert.equal(after.jobs.find(job => job.result_id === a.ref.id)!.status, 'revoked');
  assert.deepEqual(after.jobs.find(job => job.result_id === b.ref.id), before.jobs.find(job => job.result_id === b.ref.id));
  assert.equal(f.store.read(f.scope, a.ref), null); assert.equal(f.store.read(f.scope, b.ref)!.statement, b.input.statement);
  const hostile = poison(), count = f.wallReads();
  assert.throws(() => Reflect.apply(control.revokeSource, control, [hostile.value]), refused('CLOSED'));
  assert.equal(hostile.reads(), 0); assert.equal(f.wallReads(), count); assert.deepEqual(f.safety(), f.originalSafety);
  f.reopen();
  assert.deepEqual(rows(f), after); assert.equal(f.store.read(f.scope, a.ref), null);
  assert.equal(f.store.read(f.scope, b.ref)!.statement, b.input.statement); assert.deepEqual(f.safety(), f.originalSafety);
});

test('all seven pure permission/closed gates precede poisoned input and a stale native run', t => {
  const f = fixture(t), seed = f.mount(), event = selected(seed, 'stale-run-event');
  const control = f.mount(f.config(DENIED)), hostile = poison();
  f.store.revoke(f.scope, event.sourceRef); // Actual native run invalidation, before the public call.
  noWrite(f, () => {
    const count = f.wallReads();
    for (const entry of ENTRYPOINTS)
      assert.throws(() => Reflect.apply(control[entry], control, [hostile.value]), refused('NOT_ALLOWED'));
    assert.equal(f.wallReads(), count); assert.equal(hostile.reads(), 0);
    control.close();
    for (const entry of ENTRYPOINTS)
      assert.throws(() => Reflect.apply(control[entry], control, [hostile.value]), refused('CLOSED'));
    assert.equal(f.wallReads(), count); assert.equal(hostile.reads(), 0);
  });
});

test('native schema-2 current callback sees BUSY before permissions or poisoned input on every legacy entry', t => {
  const f = fixture(t), seed = f.mount(), a = inference(seed, 'busy-visible');
  const control = f.mount(f.config({ ...DENIED, recall: true })), hostile = poison(), errors: unknown[] = [];
  let entered = 0, beforeNested = -1, afterNested = -1;
  noWrite(f, () => {
    f.onNextWall(() => {
      entered++; beforeNested = f.wallReads();
      for (const entry of ENTRYPOINTS) {
        let error: unknown;
        try { Reflect.apply(control[entry], control, [hostile.value]); } catch (caught) { error = caught; }
        errors.push(error);
      }
      afterNested = f.wallReads();
    });
    const found = control.recall({ query: 'SYNTHETIC', limit: 20 });
    assert.deepEqual(found.map(pointer), [a.ref]);
  });
  assert.equal(entered, 1); assert.equal(errors.length, ENTRYPOINTS.length);
  for (const error of errors) assert(refused('BUSY')(error));
  assert.equal(beforeNested, afterNested); assert.equal(hostile.reads(), 0);
});

for (const malformed of ['statement', 'nested-revision', 'extra-field', 'nested-accessor'] as const)
  test(`an invalid ${malformed} cannot be repaired into an approval by the first native wall callback`, t => {
    const f = fixture(t), control = f.mount(), a = selected(control, 'not-yet-consumed');
    const original: Inference = { ...a, sourceRef: pointer(a.sourceRef), statement: 'SYNTHETIC valid original approval', validTo: NOW + 1000 };
    const caller: Inference & { extra?: boolean } = { ...original, sourceRef: pointer(original.sourceRef) };
    let getters = 0, entered = 0;
    if (malformed === 'statement') caller.statement = '';
    else if (malformed === 'nested-revision') caller.sourceRef.revision = 0;
    else if (malformed === 'extra-field') caller.extra = true;
    else Object.defineProperty(caller.sourceRef, 'id', { enumerable: true, configurable: true,
      get() { getters++; throw new Error('SYNTHETIC_NESTED_GETTER'); } });
    noWrite(f, () => {
      f.onNextWall(() => {
        entered++;
        caller.statement = original.statement; caller.sourceRef.revision = original.sourceRef.revision;
        delete caller.extra;
        Object.defineProperty(caller.sourceRef, 'id', { enumerable: true, configurable: true, writable: true, value: original.sourceRef.id });
      });
      assert.throws(() => control.approveInference(caller), refused('INVALID_INPUT'));
    });
    assert.equal(entered, 1, 'capture failure must still visit original native currentness');
    assert.equal(getters, 0); assert.deepEqual(caller, original); assert.equal(rows(f).jobs.length, 0);
    // This explicit valid call is a new preflight attempt; the rejected input never claimed a slot.
    const receipt = control.approveInference(original), record = f.store.read(f.scope, pointer(receipt)); assert(record);
    assert.equal(record.statement, original.statement); assert.deepEqual(record.sourceRefs, [a.sourceRef]);
    assert.equal(rows(f).jobs.length, 1); assert.deepEqual(f.safety(), f.originalSafety);
  });

for (const fault of ['stale-run', 'close-during-current', 'wall-throw', 'wall-rollback'] as const)
  test(`${fault} retains native error priority over an invalid captured input`, t => {
    const f = fixture(t), control = f.mount(), a = selected(control, 'current-A'), b = selected(control, 'unrelated-current-B');
    const caller: Inference = { ...a, sourceRef: { id: a.sourceRef.id, revision: 0 },
      statement: 'SYNTHETIC malformed source revision', validTo: NOW + 1000 };
    if (fault === 'stale-run') f.store.revoke(f.scope, b.sourceRef);
    const before = f.authorityRow().head;
    let entered = 0;
    f.onNextWall(() => {
      entered++;
      if (fault === 'close-during-current') control.close();
      else if (fault === 'wall-throw') throw new Error('SYNTHETIC_CLOCK_DETAILS_MUST_NOT_ESCAPE');
      else if (fault === 'wall-rollback') f.setWall(NOW - 1);
    });
    assert.throws(() => control.approveInference(caller),
      refused(fault === 'close-during-current' ? 'CLOSED' : 'OPERATION_REFUSED'));
    assert.equal(entered, 1); assert.deepEqual(f.authorityRow().head, before, 'no native publication/checkpoint may follow failed currentness');
    const hostile = poison(), count = f.wallReads();
    assert.throws(() => Reflect.apply(control.approveInference, control, [hostile.value]), refused('CLOSED'));
    assert.equal(hostile.reads(), 0); assert.equal(f.wallReads(), count);
    // Do not try to read/revive a poisoned vault after a real clock fault. Its files remain retained.
    if (fault === 'stale-run' || fault === 'close-during-current') {
      assert.equal(rows(f).jobs.length, 0); assert.deepEqual(f.safety(), f.originalSafety);
    }
  });

test('a wall callback cannot replace the already-supplied private inbox authority symbol or consume its quotation slot', t => {
  const f = fixture(t), originalAuthority = Symbol('synthetic-inbox-domain'), wrongAuthority = Symbol('synthetic-inbox-domain');
  const control = f.mount(f.config(), originalAuthority), a = selected(control, 'private-domain-A', 'SYNTHETIC committed inbox quotation', originalAuthority);
  const request = { ...a, sourceRef: pointer(a.sourceRef) };
  let supplied = wrongAuthority, entered = 0;
  noWrite(f, () => {
    f.onNextWall(() => { entered++; supplied = originalAuthority; });
    assert.throws(() => control.approveQuote(request, supplied), refused('NOT_ALLOWED'));
  });
  assert.equal(entered, 1); assert.equal(supplied, originalAuthority); assert.equal(rows(f).jobs.length, 0);
  const receipt = control.approveQuote(request, originalAuthority);
  const record = f.store.read(f.scope, { id: receipt.id, revision: 1 }); assert(record);
  assert.equal(record.statement, a.exactText); assert.deepEqual(record.sourceRefs, [a.sourceRef]);
  noWrite(f, () => assert.deepEqual(control.approveQuote(request, originalAuthority), receipt));
  assert.equal(rows(f).jobs.length, 1);
  // Native inbox arguments and the existing frozen seven-choice RECALL route are separate protected paths.
});
