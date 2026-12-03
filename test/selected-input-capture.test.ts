// Source-only regressions. Manual runs use fresh external TEMP/TMP; retain all printed fixture roots.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { chmodSync, mkdtempSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { DatabaseSync } from 'node:sqlite';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { AnchoredSelectedTextControlError, bindSelectedTextRecall, createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { MemoryStore } from '../src/store.ts';
import type { SourceRef } from '../src/contracts.ts';

type Control = ReturnType<typeof createAnchoredSelectedTextControl>;
type Config = Parameters<typeof createAnchoredSelectedTextControl>[0];
const WHO = { tenantId:'synthetic-capture', subjectId:'subject', personaId:'persona', relationshipId:'private' };
const SOURCE = { namespace:'synthetic-selected', speakerId:'synthetic-observer',
  speakerRole:'third_party' as const, mode:'quotation' as const };
const ALLOWED = { admit:true, publishQuote:true, publishInference:true, publishReinterpretation:true,
  recall:true, correct:true, revoke:true, revokeInference:true };
const METHODS = ['admitSelected','approveQuote','approveInference','approveReinterpretation','recall','correctSource','revokeSource'] as const;
const NOW = 100_000;
const asRef = ({ id, revision }:SourceRef):SourceRef => ({ id, revision });
const denied = (expected:string) => (error:unknown) => error instanceof AnchoredSelectedTextControlError
  && error.code === expected && error.message === expected;

function fixture(t:TestContext, schemaVersion:1|2 = 2) {
  const parent = realpathSync(tmpdir());
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'ISOLATED_TEMP_REQUIRED');
  const withinSource = relative(realpathSync(fileURLToPath(new URL('../', import.meta.url))), parent);
  assert(withinSource === '..' || withinSource.startsWith('..' + sep) || isAbsolute(withinSource), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  const root = mkdtempSync(join(parent, 'selected-input-capture-'));
  if (process.platform !== 'win32') chmodSync(root, 0o700);
  t.diagnostic('SYNTHETIC_CAPTURE_TEMP_RETAINED: ' + root);
  const keys = generateKeySet(), controls:Control[] = [];
  const authority = LocalSqliteAuthority.create({ directory:join(root, 'authority'), authorityId:'synthetic-authority', custodyDomain:'synthetic-custody' });
  let wallHook:(() => void)|undefined, wallCalls = 0;
  const vault = AnchoredVault.create({ directory:join(root, 'vault'), vaultId:'synthetic-vault', identity:'synthetic-instance',
    storageDomain:'synthetic-payload', schemaVersion, authority, keys }, 4,
    { clock:{ wall:() => { wallCalls++; const hook = wallHook; wallHook = undefined; hook?.(); return NOW; }, monotonic:() => 1_000 } });
  t.after(() => {
    for (const control of controls) control.close();
    try { vault.close(); } finally { authority.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); }
  });
  const store = vault.store, scopeId = store.ensureScope(WHO).id;
  const config = ():Config => ({ vault, run:store.beginRun(store.scope(scopeId)), identity:WHO, sourceBinding:SOURCE, permissions:ALLOWED });
  const mount = (value = config(), authority?:symbol):Control => {
    const control = createAnchoredSelectedTextControl(value, authority); controls.push(control); return control;
  };
  return { vault, store, scopeId, config, mount, get scope() { return store.scope(scopeId); },
    get wallCalls() { return wallCalls; }, onWall(hook:(() => void)|undefined) { wallHook = hook; } };
}
type Fixture = ReturnType<typeof fixture>;
function select(control:Control, nativeId:string) {
  const exactText = `SYNTHETIC selected ${nativeId}`;
  return { nativeId, exactText, sourceRef:control.admitSelected({ nativeId, exactText }) };
}
function approved(control:Control, nativeId:string, statement = `SYNTHETIC inference ${nativeId}`) {
  const selected = select(control, nativeId), input = { ...selected, statement, validTo:NOW + 10_000 };
  return { ...selected, ref:asRef(control.approveInference(input)) };
}
function event(f:Fixture, nativeId:string) {
  return f.store.selectedEventForRun(f.config().run, { source:SOURCE.namespace, eventKey:nativeId });
}
function jobs(store:MemoryStore) {
  const image = store.snapshot(), db = new DatabaseSync(':memory:');
  try { db.deserialize(image); return db.prepare('SELECT id,refs,result_id,status FROM jobs ORDER BY id').all(); }
  finally { db.close(); image.fill(0); }
}
function noWrite(f:Fixture, action:() => void) {
  const before = f.store.snapshot(), head = f.vault.head;
  action(); assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
}

for (const schema of [1, 2] as const) {
  test(`schema ${schema}: admission captures the original native ID and exact text`, t => {
    const f = fixture(t, schema), control = f.mount(), input = { nativeId:'A', exactText:'SYNTHETIC original A' };
    let callbacks = 0;
    f.onWall(() => { callbacks++; input.nativeId = 'B'; input.exactText = 'SYNTHETIC replacement B'; });
    const ref = control.admitSelected(input);
    assert.equal(callbacks, 1); assert.deepEqual(event(f, 'A')!.ref, ref);
    assert.equal(event(f, 'A')!.evidence.selectedText, 'SYNTHETIC original A'); assert.equal(event(f, 'B'), null);
    assert(!Object.isFrozen(input), 'capture does not freeze caller-owned objects');
  });

  test(`schema ${schema}: quotation approval consumes only the originally selected source slot`, t => {
    const f = fixture(t, schema), control = f.mount(), a = select(control, 'A'), b = select(control, 'B');
    const input = { ...a, sourceRef:asRef(a.sourceRef) }; let callbacks = 0;
    f.onWall(() => { callbacks++; input.nativeId = b.nativeId; input.exactText = b.exactText; Object.assign(input.sourceRef, b.sourceRef); });
    const receipt = control.approveQuote(input), record = f.store.read(f.scope, { id:receipt.id, revision:1 })!;
    assert.equal(callbacks, 1); assert.equal(record.statement, a.exactText); assert.deepEqual(record.sourceRefs, [a.sourceRef]);
    const state = jobs(f.store); assert.equal(state.length, 1);
    assert.deepEqual(JSON.parse(state[0]!.refs as string), [a.sourceRef]);
    assert.equal(control.approveQuote(a).id, receipt.id);
    assert.notEqual(control.approveQuote(b).id, receipt.id, 'B remains an independent unconsumed selected slot');
  });

  test(`schema ${schema}: inference approval preserves the approved statement and absolute TTL`, t => {
    const f = fixture(t, schema), control = f.mount(), a = select(control, 'A');
    const input = { ...a, statement:'SYNTHETIC original inference', validTo:NOW + 2_000 }; let callbacks = 0;
    f.onWall(() => { callbacks++; input.statement = 'SYNTHETIC changed inference'; input.validTo = NOW + 50_000; });
    const receipt = control.approveInference(input), record = f.store.read(f.scope, receipt)!;
    assert.equal(callbacks, 1); assert.equal(record.statement, 'SYNTHETIC original inference');
    assert.equal(record.validTo, NOW + 2_000); assert.deepEqual(record.sourceRefs, [a.sourceRef]);
    noWrite(f, () => assert.throws(() => control.approveInference(input), denied('APPROVAL_MISMATCH')));
  });

  test(`schema ${schema}: reinterpretation preserves the original prior and new selected event`, t => {
    const f = fixture(t, schema), control = f.mount(), a = approved(control, 'A'), b = approved(control, 'B');
    const selected = select(control, 'F'), input = { ...selected, sourceRef:asRef(selected.sourceRef), priorInferenceRef:asRef(a.ref),
      statement:'SYNTHETIC original joint inference', validTo:NOW + 5_000 }; let callbacks = 0;
    f.onWall(() => { callbacks++; Object.assign(input.priorInferenceRef, b.ref); input.statement = 'SYNTHETIC changed joint'; input.validTo = NOW + 20_000; });
    const result = control.approveReinterpretation(input), record = f.store.read(f.scope, result)!;
    assert.equal(callbacks, 1); assert.equal(record.statement, 'SYNTHETIC original joint inference'); assert.equal(record.validTo, NOW + 5_000);
    assert.deepEqual(new Set(record.sourceRefs.map(ref => ref.id)), new Set([selected.sourceRef.id, a.ref.id]));
    noWrite(f, () => assert.throws(() => control.approveReinterpretation(input), denied('IDEMPOTENCY_CONFLICT')));
    assert.equal(f.store.read(f.scope, a.ref)!.kind, 'belief'); assert.equal(f.store.read(f.scope, b.ref)!.kind, 'belief');
  });

  test(`schema ${schema}: source correction retains its original target and replacement`, t => {
    const f = fixture(t, schema), control = f.mount(), a = select(control, 'A'), b = select(control, 'B');
    const input = { nativeId:a.nativeId, sourceRef:asRef(a.sourceRef), replacementText:'SYNTHETIC approved correction' }; let callbacks = 0;
    f.onWall(() => { callbacks++; input.nativeId = b.nativeId; Object.assign(input.sourceRef, b.sourceRef); input.replacementText = 'SYNTHETIC unapproved correction'; });
    assert.deepEqual(control.correctSource(input), { id:a.sourceRef.id, revision:2 }); assert.equal(callbacks, 1);
    assert.equal(event(f, 'A')!.evidence.selectedText, 'SYNTHETIC approved correction');
    assert.deepEqual(event(f, 'B')!.ref, b.sourceRef); assert.equal(event(f, 'B')!.evidence.selectedText, b.exactText);
    assert.throws(() => control.correctSource(input), denied('CLOSED'));
  });

  test(`schema ${schema}: source revocation cannot be redirected to the unrelated B branch`, t => {
    const f = fixture(t, schema), control = f.mount(), a = approved(control, 'A'), b = approved(control, 'B');
    const input = { nativeId:a.nativeId, sourceRef:asRef(a.sourceRef) }, epoch = f.scope.runtimeEpoch; let callbacks = 0;
    f.onWall(() => { callbacks++; input.nativeId = b.nativeId; Object.assign(input.sourceRef, b.sourceRef); });
    control.revokeSource(input);
    assert.equal(callbacks, 1); assert.equal(f.scope.runtimeEpoch, epoch + 1);
    assert.equal(f.store.read(f.scope, a.ref), null); assert.equal(f.store.read(f.scope, b.ref)!.statement, 'SYNTHETIC inference B');
    assert.equal(event(f, 'B')!.evidence.selectedText, b.exactText);
    assert.throws(() => control.revokeSource(input), denied('CLOSED'));
  });

  test(`schema ${schema}: public recall retains the original query and limit`, t => {
    const f = fixture(t, schema), control = f.mount(), a = approved(control, 'A', 'SYNTHETIC ALPHAMARK');
    approved(control, 'B', 'SYNTHETIC BETAMARK');
    const input = { query:'ALPHAMARK', limit:1 }; let callbacks = 0;
    f.onWall(() => { callbacks++; input.query = 'BETAMARK'; input.limit = 20; });
    const result = control.recall(input);
    assert.equal(callbacks, 1); assert.deepEqual(result.map(record => record.id), [a.ref.id]);
  });
}

test('bound recall captures both mutable array entries and nested refs without granting scope search', t => {
  const f = fixture(t), config = f.config(), control = f.mount(config);
  const a = approved(control, 'A'), b = approved(control, 'B'), c = approved(control, 'C');
  const binding = bindSelectedTextRecall(control, f.vault, config.run, WHO), pool = [asRef(a.ref)];
  const query = { query:'SYNTHETIC', limit:4 }; let callbacks = 0;
  f.onWall(() => { callbacks++; Object.assign(pool[0]!, b.ref); pool.push(asRef(c.ref)); query.query = 'missing'; query.limit = 1; });
  assert.deepEqual(binding.recall(query, pool), [a.ref]); assert.equal(callbacks, 1);
  assert(!Object.isFrozen(pool) && !Object.isFrozen(pool[0]));
  noWrite(f, () => assert.deepEqual(binding.recall({ query:'SYNTHETIC', limit:4 }, []), []));
});

test('public recall keeps limit 20 while bound recall accepts at most four already granted refs', t => {
  const f = fixture(t), config = f.config(), control = f.mount(config);
  const refs = ['A','B','C','D','E'].map(id => approved(control, id).ref);
  assert.equal(control.recall({ query:'SYNTHETIC', limit:20 }).length, 5);
  assert.doesNotThrow(() => control.recall({ query:' ', limit:20 }));
  const binding = bindSelectedTextRecall(control, f.vault, config.run, WHO);
  const granted = Object.freeze(refs.slice(0, 4).map(ref => Object.freeze(asRef(ref))));
  assert.deepEqual(new Set(binding.recall(Object.freeze({ query:'SYNTHETIC', limit:4 }), granted).map(ref => ref.id)), new Set(granted.map(ref => ref.id)));
  noWrite(f, () => assert.throws(() => binding.recall({ query:'SYNTHETIC', limit:5 }, granted), denied('INVALID_INPUT')));
  noWrite(f, () => assert.throws(() => binding.recall({ query:' ', limit:4 }, granted), denied('INVALID_INPUT')));
  assert.equal(binding.available(), true);
});

test('invalid bound refs retain native CoreError mapping and query errors still take priority', t => {
  const f = fixture(t), seed = f.mount(), a = approved(seed, 'A'); let getters = 0;
  const sparse = Array<SourceRef>(1), extra = Object.assign([asRef(a.ref)], { extra:true });
  const bad:unknown[] = [null, sparse, extra, [asRef(a.ref), asRef(a.ref)], Array.from({ length:5 }, (_, i) => ({ id:String(i), revision:1 })),
    [{ ...a.ref, revision:0 }], [{ ...a.ref, extra:true }], [{ id:'', revision:1 }], [{ id:'x'.repeat(129), revision:1 }],
    [{ get id() { getters++; return a.ref.id; }, revision:1 }], new Proxy([], { ownKeys() { getters++; return []; } })];
  for (const refs of bad) {
    const config = f.config(), control = f.mount(config), binding = bindSelectedTextRecall(control, f.vault, config.run, WHO);
    noWrite(f, () => assert.throws(() => binding.recall({ query:'SYNTHETIC', limit:4 }, refs as SourceRef[]), denied('OPERATION_REFUSED')));
    assert.equal(binding.available(), false); assert.throws(() => control.recall({ query:'SYNTHETIC', limit:1 }), denied('CLOSED'));
  }
  const config = f.config(), control = f.mount(config), binding = bindSelectedTextRecall(control, f.vault, config.run, WHO);
  noWrite(f, () => assert.throws(() => binding.recall({ query:'', limit:4 }, bad.at(-1) as SourceRef[]), denied('INVALID_INPUT')));
  assert.equal(binding.available(), true); assert.equal(getters, 0);
});

test('bound ref IDs keep the original native text rules rather than the stricter control source-ref rules', t => {
  const f = fixture(t), native = MemoryStore.prototype.searchPublishedRefsForRun;
  const observed:string[] = [];
  const wrapped = t.mock.method(MemoryStore.prototype, 'searchPublishedRefsForRun', function(this:MemoryStore,
    ...args:Parameters<MemoryStore['searchPublishedRefsForRun']>) {
    observed.push(args[1][0]!.id); return native.apply(this, args);
  });
  try {
    for (const id of [' ', '\ud800', 'x'.repeat(128)]) {
      const config = f.config(), control = f.mount(config), binding = bindSelectedTextRecall(control, f.vault, config.run, WHO);
      noWrite(f, () => assert.throws(() => binding.recall({ query:'SYNTHETIC', limit:1 }, [{ id, revision:1 }]), denied('OPERATION_REFUSED')));
      assert.equal(observed.at(-1), id, 'well-shaped native IDs reach native lookup even when no record exists');
    }
    assert.equal(observed.length, 3);
  } finally { wrapped.mock.restore(); }
});

test('all local permission and closed gates precede capture, getters and native wall access', t => {
  const f = fixture(t), config = f.config(), control = f.mount({ ...config, permissions:{ admit:false, publishQuote:false,
    publishInference:false, publishReinterpretation:false, recall:false, correct:false, revoke:false } });
  let reads = 0; const hostile = new Proxy({}, { ownKeys() { reads++; throw new Error('unreachable'); } });
  const before = f.wallCalls;
  for (const method of METHODS) assert.throws(() => Reflect.apply(control[method], control, [hostile]), denied('NOT_ALLOWED'));
  control.close();
  for (const method of METHODS) assert.throws(() => Reflect.apply(control[method], control, [hostile]), denied('CLOSED'));
  assert.equal(reads, 0); assert.equal(f.wallCalls, before);
});

test('native wall reentry remains busy before it can inspect another operation input', t => {
  const f = fixture(t), control = f.mount(); let reads = 0, callbacks = 0;
  const hostile = { get nativeId() { reads++; return 'B'; }, exactText:'SYNTHETIC B' };
  f.onWall(() => {
    callbacks++;
    for (const method of METHODS) assert.throws(() => Reflect.apply(control[method], control, [hostile]), denied('BUSY'));
  });
  control.admitSelected({ nativeId:'A', exactText:'SYNTHETIC A' });
  assert.equal(callbacks, 1); assert.equal(reads, 0);
});

test('malformed input cannot be repaired by the first clock, while valid input cannot be corrupted', t => {
  const f = fixture(t), control = f.mount(), bad = { nativeId:'bad', exactText:undefined as unknown as string }; let callbacks = 0;
  f.onWall(() => { callbacks++; bad.exactText = 'SYNTHETIC repaired too late'; });
  noWrite(f, () => assert.throws(() => control.admitSelected(bad), denied('INVALID_INPUT')));
  assert.equal(callbacks, 1); assert.equal(event(f, 'bad'), null);
  const a = select(control, 'A'), valid = { ...a, statement:'SYNTHETIC approved', validTo:NOW + 1_000 };
  f.onWall(() => { valid.validTo = -1; valid.statement = ''; });
  const receipt = control.approveInference(valid), memory = f.store.read(f.scope, receipt)!;
  assert.equal(memory.statement, 'SYNTHETIC approved'); assert.equal(memory.validTo, NOW + 1_000);
});

for (const failure of ['stale-run','close','clock'] as const)
test(`the original ${failure} failure precedes a captured invalid-input error`, t => {
  const f = fixture(t), control = f.mount(), source = select(control, 'A');
  if (failure === 'stale-run') f.store.revoke(f.scope, source.sourceRef);
  if (failure === 'close') f.onWall(() => control.close());
  if (failure === 'clock') f.onWall(() => { throw new Error('SYNTHETIC_CLOCK_FAILURE'); });
  noWrite(f, () => assert.throws(() => control.admitSelected({} as Parameters<Control['admitSelected']>[0]),
    denied(failure === 'close' ? 'CLOSED' : 'OPERATION_REFUSED')));
  assert.throws(() => control.admitSelected({ nativeId:'never', exactText:'SYNTHETIC' }), denied('CLOSED'));
});

test('private inbox symbols and ordinary source domains remain distinct during capture', t => {
  const f = fixture(t), authority = Symbol('synthetic-private-inbox'), config = f.config(), control = f.mount(config, authority);
  const selected = { nativeId:'same-key', exactText:'SYNTHETIC identical text' };
  const ordinary = control.admitSelected(selected), inbox = control.admitSelected(selected, authority);
  assert.notEqual(ordinary.id, inbox.id);
  const input = { ...selected, sourceRef:asRef(ordinary) };
  f.onWall(() => { Object.assign(input.sourceRef, inbox); });
  const ordinaryReceipt = control.approveQuote(input);
  assert.deepEqual(f.store.read(f.scope, { id:ordinaryReceipt.id, revision:1 })!.sourceRefs, [ordinary]);
  const inboxInput = { ...selected, sourceRef:asRef(inbox) };
  f.onWall(() => { Object.assign(inboxInput.sourceRef, ordinary); });
  const inboxReceipt = control.approveQuote(inboxInput, authority);
  assert.deepEqual(f.store.read(f.scope, { id:inboxReceipt.id, revision:1 })!.sourceRefs, [inbox]);
  noWrite(f, () => assert.throws(() => control.revokeSource({ nativeId:selected.nativeId, sourceRef:inbox }, Symbol('forged')), denied('NOT_ALLOWED')));
  noWrite(f, () => assert.throws(() => control.revokeSource({ nativeId:selected.nativeId, sourceRef:inbox }), denied('SOURCE_CHANGED')));
});
