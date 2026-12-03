// Manual execution only. Use a fresh external TEMP/TMP directory; retain all printed fixture roots.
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
import type { AnchoredFault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { AnchoredSelectedTextControlError, createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { MemoryStore } from '../src/store.ts';
import type { Epoch, Proposal, SourceRef } from '../src/contracts.ts';
import { CoreError } from '../src/validation.ts';

type Control = ReturnType<typeof createAnchoredSelectedTextControl>;
type Config = Parameters<typeof createAnchoredSelectedTextControl>[0];
const WHO = { tenantId:'synthetic-withdrawal', subjectId:'subject', personaId:'persona', relationshipId:'private' };
const SOURCE = { namespace:'synthetic-selected', speakerId:'synthetic-observer',
  speakerRole:'third_party' as const, mode:'quotation' as const };
const OLD_PERMISSIONS = { admit:true, publishQuote:true, recall:true, correct:true, revoke:true,
  publishInference:true, publishReinterpretation:true };
const ALLOWED = { ...OLD_PERMISSIONS, revokeInference:true };
const NOW = 100_000;
const asRef = ({ id, revision }:SourceRef):SourceRef => ({ id, revision });
const denied = (expected:string) => (error:unknown) => error instanceof AnchoredSelectedTextControlError
  && error.code === expected && error.message === expected;
const coreDenied = (expected:string) => (error:unknown) => error instanceof CoreError && error.code === expected;
const belief = (statement:string, validTo = NOW + 10_000):Proposal =>
  ({ kind:'belief', basis:'inference', statement, validFrom:null, validTo });

function fixture(t:TestContext, schemaVersion:1|2 = 1) {
  const parent = realpathSync(tmpdir());
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'ISOLATED_TEMP_REQUIRED');
  const withinSource = relative(realpathSync(fileURLToPath(new URL('../', import.meta.url))), parent);
  assert(withinSource === '..' || withinSource.startsWith('..' + sep) || isAbsolute(withinSource), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  const root = mkdtempSync(join(parent, 'inference-withdrawal-control-'));
  if (process.platform !== 'win32') chmodSync(root, 0o700);
  t.diagnostic('SYNTHETIC_WITHDRAWAL_TEMP_RETAINED: ' + root);
  const keys = generateKeySet(), controls:Control[] = [];
  const authorityConfig = { directory:join(root, 'authority'), authorityId:'synthetic-authority', custodyDomain:'synthetic-custody' };
  const storage = { directory:join(root, 'vault'), vaultId:'synthetic-vault', identity:'synthetic-instance',
    storageDomain:'synthetic-payload', schemaVersion };
  let now = NOW, wallHook:(() => void)|undefined, faultHook:((point:AnchoredFault) => void)|undefined;
  let authority:LocalSqliteAuthority|undefined, vault:AnchoredVault|undefined;
  const options = { clock:{ wall:() => { wallHook?.(); return now; }, monotonic:() => 1_000 },
    fault:(point:AnchoredFault) => faultHook?.(point) };
  const close = () => {
    for (const control of controls) control.close();
    const ownedVault = vault, ownedAuthority = authority; vault = undefined; authority = undefined;
    try { ownedVault?.close(); } finally { ownedAuthority?.close(); }
  };
  t.after(() => { try { close(); } finally { keys.storageDEK.fill(0); keys.ingressKey.fill(0); } });
  authority = LocalSqliteAuthority.create(authorityConfig);
  vault = AnchoredVault.create({ ...storage, authority, keys }, 4, options);
  const scopeId = vault.store.ensureScope(WHO).id;
  const config = (permissions:Config['permissions'] = ALLOWED):Config => ({ vault:vault!,
    run:vault!.store.beginRun(vault!.store.scope(scopeId)), identity:WHO, sourceBinding:SOURCE, permissions });
  const mount = (value = config()):Control => {
    const control = createAnchoredSelectedTextControl(value); controls.push(control); return control;
  };
  return { config, mount, close, scopeId,
    get vault() { return vault!; }, get store() { return vault!.store; },
    get scope() { return vault!.store.scope(scopeId); },
    authorityRow() { return authority!.inspect(storage.vaultId)!; },
    advance(value:number) { assert(value >= now); now = value; },
    onWall(hook:(() => void)|undefined) { wallHook = hook; },
    onFault(hook:((point:AnchoredFault) => void)|undefined) { faultHook = hook; },
    reopen() {
      wallHook = undefined; faultHook = undefined; close();
      authority = LocalSqliteAuthority.open(authorityConfig);
      vault = AnchoredVault.open({ ...storage, authority, keys }, 4, options);
    },
  };
}
type Fixture = ReturnType<typeof fixture>;
function select(control:Control, nativeId:string) {
  const exactText = `SYNTHETIC observation ${nativeId}`;
  return { nativeId, exactText, sourceRef:control.admitSelected({ nativeId, exactText }) };
}
function approved(control:Control, nativeId = 'E', validTo = NOW + 10_000) {
  const selected = select(control, nativeId), input = { ...selected, statement:`SYNTHETIC inference ${nativeId}`, validTo };
  return { selected, input, ref:asRef(control.approveInference(input)) };
}
function ordinary(store:MemoryStore, scope:Epoch, refs:SourceRef[], proposal = belief('SYNTHETIC independent B')):SourceRef {
  // An ordinary native job is a distinct existing branch, not a second selected-v1 extraction for E.
  const job = store.beginJob(scope, refs), lease = store.claimLease(scope, job.id);
  store.propose(scope, job.id, lease.token, proposal);
  return { id:store.publish(scope, job.id, lease.token).id, revision:1 };
}
function rows(store:MemoryStore) {
  const image = store.snapshot(), db = new DatabaseSync(':memory:');
  try {
    db.deserialize(image);
    return {
      nodes:db.prepare('SELECT id,revision,status,body,search_text,projection_visible FROM nodes ORDER BY id').all(),
      fts:db.prepare('SELECT node_id FROM memory_fts ORDER BY node_id').all(),
      jobs:db.prepare('SELECT id,refs,result_id FROM jobs ORDER BY id').all(),
    };
  } finally { db.close(); image.fill(0); }
}
function noWrite(f:Fixture, action:() => void):void {
  const image = f.store.snapshot(), head = f.vault.head;
  action();
  assert.deepEqual(f.store.snapshot(), image); assert.deepEqual(f.vault.head, head);
}

test('withdrawal persists only down the dependency graph and fences old runs and fanout handles', t => {
  const f = fixture(t, 2), config = f.config(), control = f.mount(config), a = approved(control);
  const b = ordinary(f.store, f.scope, [a.selected.sourceRef]);
  const next = select(control, 'F'), childInput = { ...next, priorInferenceRef:a.ref,
    statement:'SYNTHETIC child C', validTo:NOW + 20_000 };
  const c = asRef(control.approveReinterpretation(childInput));
  const handle = f.store.registerConsumer('synthetic-retrieval', f.scope, 'retrieval-refs-v1');
  f.store.applyConsumers([handle]);
  assert.deepEqual(new Set(f.store.readConsumer(handle).refs.map(ref => ref.id)), new Set([a.ref.id, b.id, c.id]));
  const before = rows(f.store), epoch = f.scope.runtimeEpoch, water = f.store.revocationHighWater();
  assert.equal(control.revokeInference({ inferenceRef:a.ref }), undefined);
  assert.equal(f.scope.runtimeEpoch, epoch + 1); assert.equal(f.store.revocationHighWater(), water + 1);
  assert.throws(() => control.revokeInference({ inferenceRef:a.ref }), denied('CLOSED'));
  assert.throws(() => f.store.retrievalSnapshotForRun(config.run, [b]), coreDenied('STALE_RUN'));
  assert.throws(() => f.store.readConsumer(handle), coreDenied('FANOUT_STALE_HANDLE'));
  const after = rows(f.store);
  assert.deepEqual(after.jobs, before.jobs, 'original once refs and result IDs remain unchanged');
  for (const ref of [a.ref, c]) {
    const row = after.nodes.find(row => row.id === ref.id)!;
    assert.equal(row.status, 'revoked'); assert.equal(row.revision, ref.revision);
    assert.equal(row.body, null); assert.equal(row.search_text, ''); assert.equal(row.projection_visible, 0);
    assert(!after.fts.some(row => row.node_id === ref.id)); assert.equal(f.store.read(f.scope, ref), null);
  }
  for (const ref of [a.selected.sourceRef, next.sourceRef, b])
    assert.deepEqual(after.nodes.find(row => row.id === ref.id), before.nodes.find(row => row.id === ref.id));
  const current = f.config();
  assert.equal(f.store.selectedEventForRun(current.run, { source:SOURCE.namespace, eventKey:'E' })!.evidence.selectedText, a.selected.exactText);
  assert.equal(f.store.selectedEventForRun(current.run, { source:SOURCE.namespace, eventKey:'F' })!.evidence.selectedText, next.exactText);
  assert.deepEqual(f.store.search(f.scope, 'SYNTHETIC', 20).map(record => record.id), [b.id]);
  assert.equal(f.store.retrievalSnapshotForRun(current.run, [b]).selected[0]!.memory.id, b.id);
  const rebound = f.store.bindConsumer(handle.id, f.scope); f.store.applyConsumers([rebound]);
  assert.deepEqual(f.store.readConsumer(rebound).refs.map(ref => ref.id), [b.id]);
  noWrite(f, () => assert.throws(() => f.mount().revokeInference({ inferenceRef:a.ref }), denied('OPERATION_REFUSED')));
  noWrite(f, () => assert.throws(() => f.mount().approveQuote(a.selected), denied('APPROVAL_MISMATCH')));
  noWrite(f, () => assert.throws(() => f.mount().approveInference({ ...a.input, statement:'SYNTHETIC changed', validTo:NOW + 30_000 }), denied('OPERATION_REFUSED')));
  noWrite(f, () => assert.throws(() => f.mount().approveReinterpretation(childInput), denied('OPERATION_REFUSED')));
  noWrite(f, () => assert.throws(() => f.mount().approveReinterpretation({ ...childInput, priorInferenceRef:b }), denied('IDEMPOTENCY_CONFLICT')));
  f.reopen();
  assert.equal(f.store.read(f.scope, a.ref), null); assert.equal(f.store.read(f.scope, c), null);
  assert.equal(f.store.read(f.scope, b)!.statement, 'SYNTHETIC independent B');
  assert.deepEqual(f.store.beginSelectedExtraction(f.scope, a.selected.sourceRef), { receipt:{ id:a.ref.id, currentStatus:'revoked' } });
  noWrite(f, () => assert.throws(() => f.mount().approveInference(a.input), denied('OPERATION_REFUSED')));
  noWrite(f, () => assert.throws(() => f.mount().revokeInference({ inferenceRef:a.ref }), denied('OPERATION_REFUSED')));
});

test('withdrawing only the reinterpretation preserves its prior and cannot renew the consumed slot', t => {
  const f = fixture(t), control = f.mount(), a = approved(control), selected = select(control, 'F');
  const input = { ...selected, priorInferenceRef:a.ref, statement:'SYNTHETIC child only', validTo:NOW + 9_000 };
  const child = asRef(control.approveReinterpretation(input));
  control.revokeInference({ inferenceRef:child });
  assert.equal(f.store.read(f.scope, a.ref)!.statement, a.input.statement);
  const run = f.config().run;
  noWrite(f, () => assert.deepEqual(f.store.beginSelectedReinterpretation(run, selected.sourceRef, a.ref),
    { receipt:{ id:child.id, currentStatus:'revoked' } }));
  noWrite(f, () => assert.throws(() => f.mount().approveReinterpretation({ ...input, validTo:NOW + 30_000 }), denied('OPERATION_REFUSED')));
  noWrite(f, () => assert.throws(() => f.mount().approveQuote(selected), denied('APPROVAL_MISMATCH')));
  noWrite(f, () => assert.throws(() => f.mount().approveInference({ ...selected, statement:'SYNTHETIC alternate', validTo:NOW + 30_000 }), denied('OPERATION_REFUSED')));
});

test('the new permission is independent and scope management does not claim original control authorship', t => {
  const f = fixture(t), publisher = f.mount(), a = approved(publisher);
  let traps = 0;
  const hostile = new Proxy({}, { ownKeys() { traps++; throw new Error('unreachable'); } });
  for (const permissions of [OLD_PERMISSIONS, { ...ALLOWED, revokeInference:false }]) {
    const control = f.mount(f.config(permissions));
    noWrite(f, () => assert.throws(() => Reflect.apply(control.revokeInference, control, [hostile]), denied('NOT_ALLOWED')));
  }
  assert.equal(traps, 0);
  const onlyWithdraw = { admit:false, publishQuote:false, recall:false, correct:false, revoke:false,
    publishInference:false, publishReinterpretation:false, revokeInference:true };
  f.mount(f.config(onlyWithdraw)).revokeInference({ inferenceRef:a.ref });
  assert.equal(f.store.read(f.scope, a.ref), null);
  assert.throws(() => publisher.revokeInference({ inferenceRef:a.ref }), denied('OPERATION_REFUSED'));
});

test('strict configuration rejects malformed flags without evaluating accessors or proxies', t => {
  const f = fixture(t), config = f.config(); let reads = 0;
  const bad:unknown[] = [undefined, null, 0, 'true'];
  for (const value of bad) noWrite(f, () => assert.throws(() => createAnchoredSelectedTextControl({ ...config,
    permissions:{ ...OLD_PERMISSIONS, revokeInference:value } } as unknown as Config), denied('INVALID_CONFIG')));
  for (const permissions of [
    { ...OLD_PERMISSIONS, get revokeInference() { reads++; return true; } },
    new Proxy(ALLOWED, { ownKeys() { reads++; return []; } }),
    { ...ALLOWED, arbitrary:true },
  ]) noWrite(f, () => assert.throws(() => createAnchoredSelectedTextControl({ ...config, permissions }), denied('INVALID_CONFIG')));
  assert.equal(reads, 0);
});

test('strict withdrawal input rejects guessed shapes and getters without consuming a publication', t => {
  const f = fixture(t), control = f.mount(), a = approved(control); let reads = 0;
  const bad:unknown[] = [null, {}, a.ref, { inferenceRef:{ ...a.ref, currentStatus:'active' } },
    { inferenceRef:a.ref, nativeId:'E' }, { inferenceRef:a.ref, statement:'replacement' },
    { inferenceRef:{ ...a.ref, revision:0 } }, { inferenceRef:{ ...a.ref, revision:1.5 } },
    { inferenceRef:{ id:'', revision:1 } }, { inferenceRef:{ id:'missing', revision:Number.NaN } },
    { get inferenceRef() { reads++; return a.ref; } },
    { inferenceRef:{ id:a.ref.id, get revision() { reads++; return 1; } } },
    new Proxy({}, { ownKeys() { reads++; return []; } }),
    { inferenceRef:new Proxy(a.ref, { ownKeys() { reads++; return []; } }) },
  ];
  for (const input of bad) noWrite(f, () => assert.throws(() => Reflect.apply(control.revokeInference, control, [input]), denied('INVALID_INPUT')));
  assert.equal(reads, 0); assert.equal(f.store.read(f.scope, a.ref)!.statement, a.input.statement);
  control.revokeInference({ inferenceRef:a.ref });
});

test('only a current same-scope belief inference can be withdrawn', t => {
  const f = fixture(t), control = f.mount(), a = approved(control);
  const quote = ordinary(f.store, f.scope, [a.selected.sourceRef], { kind:'episode', basis:'quotation',
    statement:'SYNTHETIC quote', validFrom:null, validTo:null });
  const observed = f.store.acceptEvent(f.scope, { source:'synthetic-observations', eventKey:'fact', evidence:{
    speakerId:'synthetic-sensor', speakerRole:'sensor', mode:'observation', selectedText:'SYNTHETIC sensor reading', occurredAt:NOW } });
  const fact = ordinary(f.store, f.scope, [asRef(observed)], { kind:'claim', basis:'observation',
    statement:'SYNTHETIC observed fact', validFrom:null, validTo:null });
  const foreign = f.store.ensureScope({ ...WHO, subjectId:'foreign-subject' });
  const foreignEvent = f.store.acceptEvent(foreign, { source:SOURCE.namespace, eventKey:'foreign', evidence:{
    speakerId:SOURCE.speakerId, speakerRole:'third_party', mode:'quotation', selectedText:'SYNTHETIC foreign', occurredAt:null } });
  const other = ordinary(f.store, foreign, [asRef(foreignEvent)]);
  for (const ref of [quote, fact])
    noWrite(f, () => assert.throws(() => f.mount().revokeInference({ inferenceRef:ref }), denied('APPROVAL_MISMATCH')));
  for (const ref of [a.selected.sourceRef, other, { ...a.ref, revision:2 }, { id:'missing', revision:1 }])
    noWrite(f, () => assert.throws(() => f.mount().revokeInference({ inferenceRef:ref }), denied('OPERATION_REFUSED')));
  assert.equal(f.store.read(f.scope, a.ref)!.statement, a.input.statement);
  assert.equal(f.store.read(foreign, other)!.kind, 'belief');
});

for (const target of ['self', 'ancestor'] as const)
test(`expiry of the ${target} refuses withdrawal without claiming that unreadability is revocation`, t => {
  const f = fixture(t), control = f.mount(), a = approved(control, 'E', NOW + 1);
  const ref = target === 'self' ? a.ref : asRef(control.approveReinterpretation({ ...select(control, 'F'),
    priorInferenceRef:a.ref, statement:'SYNTHETIC later child', validTo:NOW + 10_000 }));
  f.advance(NOW + 1);
  noWrite(f, () => assert.throws(() => control.revokeInference({ inferenceRef:ref }), denied('OPERATION_REFUSED')));
  assert.equal(f.store.read(f.scope, ref), null);
  assert.equal(rows(f.store).nodes.find(row => row.id === ref.id)!.status, 'active');
  assert.throws(() => control.revokeInference({ inferenceRef:ref }), denied('CLOSED'));
});

for (const schema of [1, 2] as const)
test(`schema ${schema} native wall reentry is busy and caller mutation cannot redirect withdrawal`, t => {
  const f = fixture(t, schema), control = f.mount(), a = approved(control), b = ordinary(f.store, f.scope, [a.selected.sourceRef]);
  const input = { inferenceRef:asRef(a.ref) }; let entered = 0;
  f.onWall(() => {
    f.onWall(undefined); entered++;
    assert.throws(() => control.revokeInference({ inferenceRef:b }), denied('BUSY'));
    input.inferenceRef.id = b.id; input.inferenceRef.revision = b.revision;
  });
  control.revokeInference(input);
  assert.equal(entered, 1); assert.equal(f.store.read(f.scope, a.ref), null);
  assert.equal(f.store.read(f.scope, b)!.statement, 'SYNTHETIC independent B');
});

test('close during the native validation read wins before any revocation', t => {
  const f = fixture(t), control = f.mount(), a = approved(control);
  f.onWall(() => { f.onWall(undefined); control.close(); });
  noWrite(f, () => assert.throws(() => control.revokeInference({ inferenceRef:a.ref }), denied('CLOSED')));
  assert.equal(f.store.read(f.scope, a.ref)!.statement, a.input.statement);
});

for (const drift of ['runtime', 'consent'] as const)
test(`a native ${drift} change after the snapshot fences the withdrawal before its mutation`, t => {
  const f = fixture(t), control = f.mount(), a = approved(control), b = ordinary(f.store, f.scope, [a.selected.sourceRef]);
  const native = MemoryStore.prototype.retrievalSnapshotForRun;
  let changed = false;
  const wrapped = t.mock.method(MemoryStore.prototype, 'retrievalSnapshotForRun', function(this:MemoryStore,
    ...args:Parameters<MemoryStore['retrievalSnapshotForRun']>) {
    const snapshot = native.apply(this, args);
    if (!changed) {
      changed = true;
      if (drift === 'runtime') this.revoke(f.scope, b); else this.setLearningConsent(f.scope, true);
    }
    return snapshot;
  });
  try { assert.throws(() => control.revokeInference({ inferenceRef:a.ref }), denied('OPERATION_REFUSED')); }
  finally { wrapped.mock.restore(); }
  assert.equal(rows(f.store).nodes.find(row => row.id === a.ref.id)!.status, 'active');
  assert.throws(() => control.revokeInference({ inferenceRef:a.ref }), denied('CLOSED'));
});

for (const point of ['stage-written', 'checkpoint-published', 'finalized'] as const)
test(`a ${point} fault closes once and preserves the actual native durable state`, t => {
  const f = fixture(t), control = f.mount(), a = approved(control), before = f.vault.head; let faults = 0;
  f.onFault(actual => { if (actual === point) { faults++; throw new Error('SYNTHETIC_CHECKPOINT_FAULT'); } });
  assert.throws(() => control.revokeInference({ inferenceRef:a.ref }), denied('OPERATION_REFUSED'));
  assert.throws(() => control.revokeInference({ inferenceRef:a.ref }), denied('CLOSED'));
  assert.equal(faults, 1, 'no automatic retry after an uncertain mutation');
  const row = f.authorityRow();
  if (point === 'checkpoint-published') {
    assert.equal(row.status, 'PREPARED');
    t.diagnostic('PREPARED withdrawal retained; no automatic reconciliation or replay.');
    return;
  }
  assert.equal(row.status, 'ACTIVE');
  assert.equal(row.head!.sequence, before.sequence + (point === 'finalized' ? 1 : 0));
  f.reopen();
  const persisted = rows(f.store).nodes.find(row => row.id === a.ref.id)!;
  assert.equal(persisted.status, point === 'finalized' ? 'revoked' : 'active');
  if (point === 'finalized') {
    assert.equal(persisted.body, null);
    noWrite(f, () => assert.deepEqual(f.store.beginSelectedExtraction(f.scope, a.selected.sourceRef),
      { receipt:{ id:a.ref.id, currentStatus:'revoked' } }));
  }
  // Even a recoverable pre-publication fault is not automatically retried here.
});
