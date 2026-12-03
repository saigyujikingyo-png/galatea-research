import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredSelectedTextControlError, createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { createPrivateWorkingStateForRun } from '../src/private-working-state.ts';
import { wireProposal } from '../src/wire.ts';
import { CoreError, proposal } from '../src/validation.ts';

const identity = { tenantId: 'synthetic', subjectId: 'subject', personaId: 'synthetic', relationshipId: 'synthetic' };
const sourceBinding = { namespace: 'selected-test', speakerId: 'outside-speaker', speakerRole: 'third_party' as const, mode: 'quotation' as const };
const permissions = { admit: true, publishQuote: true, recall: true, correct: true, revoke: true };
const A = 'SYNTHETIC_QUOTE_VIOLET';
const B = 'SYNTHETIC_QUOTE_AMBER';
function fixture(t: TestContext) {
  let wallHook:(()=>void)|undefined;
  const root = mkdtempSync(join(tmpdir(), 'companion-selected-control-'));
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'separate-anchor' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic', storageDomain: 'vault-storage', authority, keys: generateKeySet() }, 8,
    { clock: { wall: () => { wallHook?.(); return Date.now(); }, monotonic: () => performance.now() } });
  const store = vault.store, scope = store.ensureScope(identity);
  t.after(() => { vault.close(); authority.close(); });
  const config = () => ({ vault, run: store.beginRun(store.scope(scope.id)), identity, sourceBinding, permissions });
  const fresh = () => createAnchoredSelectedTextControl(config());
  return { store, vault, scope, config, fresh, onWall: (hook:(()=>void)|undefined) => { wallHook=hook; } };
}
const code = (expected: string) => (error: unknown): boolean => {
  assert.equal((error as { code?: string }).code, expected); return true;
};

test('separate approval saves one literal external quotation and duplicate keeps its receipt', t => {
  const f = fixture(t), control = f.fresh(), before = f.vault.reserved;
  const ref = control.admitSelected({ nativeId: 'native-1', exactText: A });
  assert.deepEqual(control.recall({ query: 'SYNTHETIC', limit: 20 }), []);
  const receipt = control.approveQuote({ nativeId: 'native-1', sourceRef: ref, exactText: A });
  assert.deepEqual(control.approveQuote({ nativeId: 'native-1', sourceRef: ref, exactText: A }), receipt);
  const records = control.recall({ query: 'VIOLET', limit: 20 });
  assert.equal(records.length, 1);
  assert.equal(records[0]!.statement, A);
  assert.equal(records[0]!.kind, 'episode');
  assert.equal(records[0]!.basis, 'quotation');
  assert.deepEqual(records[0]!.sourceRefs, [ref]);
  assert.ok(Object.isFrozen(records) && Object.isFrozen(records[0]) && Object.isFrozen(records[0]!.sourceRefs));
  const event = f.store.selectedEventForRun(f.config().run, { source: sourceBinding.namespace, eventKey: 'native-1' });
  assert.equal(event!.evidence.speakerRole, 'third_party');
  assert.equal(event!.evidence.mode, 'quotation');
  assert.equal(f.vault.reserved, before);
});

test('native namespace and event key must match the supplied exact reference', t => {
  const f = fixture(t), control = f.fresh();
  const a = control.admitSelected({ nativeId: 'a', exactText: A });
  const b = control.admitSelected({ nativeId: 'b', exactText: A });
  assert.throws(() => control.approveQuote({ nativeId: 'a', sourceRef: b, exactText: A }), code('SOURCE_CHANGED'));
  const other = createAnchoredSelectedTextControl({ ...f.config(), sourceBinding: { ...sourceBinding, namespace: 'another-namespace' } });
  assert.throws(() => other.approveQuote({ nativeId: 'a', sourceRef: a, exactText: A }), code('SOURCE_CHANGED'));
  assert.throws(() => control.approveQuote({ nativeId: 'a', sourceRef: a, exactText: B }), code('APPROVAL_MISMATCH'));
  assert.deepEqual(control.recall({ query: 'SYNTHETIC', limit: 20 }), []);
  assert.equal(control.approveQuote({ nativeId: 'a', sourceRef: a, exactText: A }).currentStatus, 'active');
});

test('correction returns its actual committed revision then closes; old ingress cannot republish old text', t => {
  const f = fixture(t), config = f.config(), control = createAnchoredSelectedTextControl(config);
  const ref = control.admitSelected({ nativeId: 'native', exactText: A });
  const receipt = control.approveQuote({ nativeId: 'native', sourceRef: ref, exactText: A });
  const working = createPrivateWorkingStateForRun({ store: f.store, run: config.run, identity, validateCurrent: () => true });
  const selected = working.select({ goal: { id: receipt.id, revision: 1 }, adoptedConclusion: null, openQuestion: null, nextStep: null });
  assert.equal(working.read(selected).slots.goal!.memory.statement, A);
  assert.equal(working.read(selected).slots.goal!.memory.basis, 'quotation');
  const revised = control.correctSource({ nativeId: 'native', sourceRef: ref, replacementText: B });
  assert.deepEqual(revised, { id: ref.id, revision: 2 });
  assert.throws(() => control.recall({ query: 'SYNTHETIC', limit: 20 }), code('CLOSED'));
  assert.throws(() => working.read(selected));
  const next = f.fresh();
  assert.deepEqual(next.recall({ query: 'VIOLET', limit: 20 }), []);
  assert.deepEqual(next.recall({ query: 'AMBER', limit: 20 }), []);
  assert.throws(() => next.admitSelected({ nativeId: 'native', exactText: A }), code('SOURCE_CHANGED'));
  assert.throws(() => next.approveQuote({ nativeId: 'native', sourceRef: revised, exactText: A }), code('APPROVAL_MISMATCH'));
  next.approveQuote({ nativeId: 'native', sourceRef: revised, exactText: B });
  assert.equal(next.recall({ query: 'AMBER', limit: 20 })[0]!.statement, B);
  next.revokeSource({ nativeId: 'native', sourceRef: revised });
  assert.throws(() => next.recall({ query: 'AMBER', limit: 20 }), code('CLOSED'));
  assert.deepEqual(f.fresh().recall({ query: 'SYNTHETIC', limit: 20 }), []);
});

test('permission denial precedes hostile input inspection and storage access', t => {
  const f = fixture(t), control = createAnchoredSelectedTextControl({ ...f.config(), permissions: { admit: false, publishQuote: false, recall: false, correct: false, revoke: false } });
  let hooks = 0;
  const hostile = new Proxy({}, { ownKeys() { hooks++; throw new Error('not invoked'); } });
  const head = f.vault.head;
  for (const method of ['admitSelected', 'approveQuote', 'recall', 'correctSource', 'revokeSource'] as const) {
    assert.throws(() => Reflect.apply(control[method], control, [hostile]), code('NOT_ALLOWED'));
  }
  assert.equal(hooks, 0); assert.deepEqual(f.vault.head, head);
});

test('malformed data invokes no getters and does not consume the selected operation', t => {
  const f = fixture(t), control = f.fresh(); let reads = 0;
  assert.throws(() => control.admitSelected({ nativeId: 'x', get exactText() { reads++; return A; } }), code('INVALID_INPUT'));
  for (const exactText of ['', '\0', '\ud800', 'x'.repeat(4097)]) {
    assert.throws(() => control.admitSelected({ nativeId: 'x', exactText }), code('INVALID_INPUT'));
  }
  assert.equal(reads, 0);
  const ref = control.admitSelected({ nativeId: 'x', exactText: A });
  assert.throws(() => control.admitSelected({ nativeId: 'x', exactText: B }), code('IDEMPOTENCY_CONFLICT'));
  assert.equal(control.approveQuote({ nativeId: 'x', sourceRef: ref, exactText: A }).currentStatus, 'active');
});

test('frozen configuration cannot be relabelled and close retains borrowed vault', t => {
  const f = fixture(t), config = f.config();
  const mutable = { ...config, sourceBinding: { ...sourceBinding }, permissions: { ...permissions }, identity: { ...identity }, run: { ...config.run } };
  const control = createAnchoredSelectedTextControl(mutable);
  mutable.sourceBinding.speakerId = 'changed'; mutable.permissions.admit = false; mutable.identity.subjectId = 'changed';
  const ref = control.admitSelected({ nativeId: 'x', exactText: A });
  assert.equal(f.store.selectedEventForRun(config.run, { source: sourceBinding.namespace, eventKey: 'x' })!.evidence.speakerId, sourceBinding.speakerId);
  control.close(); control.close();
  assert.throws(() => control.approveQuote({ nativeId: 'x', sourceRef: ref, exactText: A }), code('CLOSED'));
  assert.equal(f.store.scope(f.scope.id).subjectId, identity.subjectId);
});

test('lookup and recall are read-only and no missing native key creates a source', t => {
  const f = fixture(t), config = f.config(), control = createAnchoredSelectedTextControl(config);
  const ref = control.admitSelected({ nativeId: 'x', exactText: A });
  control.approveQuote({ nativeId: 'x', sourceRef: ref, exactText: A });
  const head = f.vault.head;
  assert.equal(f.store.selectedEventForRun(config.run, { source: sourceBinding.namespace, eventKey: 'missing' }), null);
  const event = f.store.selectedEventForRun(config.run, { source: sourceBinding.namespace, eventKey: 'x' });
  assert.ok(Object.isFrozen(event) && Object.isFrozen(event!.ref) && Object.isFrozen(event!.evidence));
  assert.equal(control.recall({ query: 'SYNTHETIC', limit: 1 }).length, 1);
  assert.deepEqual(f.vault.head, head);
});

test('an already pending extraction is not reclaimed or replayed', t => {
  const f = fixture(t), control = f.fresh();
  const ref = control.admitSelected({ nativeId: 'x', exactText: A });
  f.store.beginSelectedExtraction(f.scope, ref);
  assert.throws(() => control.approveQuote({ nativeId: 'x', sourceRef: ref, exactText: A }), code('EXTRACTION_IN_PROGRESS'));
  assert.deepEqual(control.recall({ query: 'SYNTHETIC', limit: 20 }), []);
});

test('close during native lookup prevents even beginning a selected job', t => {
  const f=fixture(t), control=f.fresh();
  const sourceRef=control.admitSelected({ nativeId:'close-boundary',exactText:A });
  f.onWall(()=>{ f.onWall(undefined); control.close(); });
  assert.throws(()=>control.approveQuote({ nativeId:'close-boundary',sourceRef,exactText:A }),code('CLOSED'));
  assert.ok('job' in f.store.beginSelectedExtraction(f.scope,sourceRef));
});

test('local quotation category does not expand provider v1 or certify quoted facts', t => {
  const f=fixture(t), control=f.fresh(), source=control.admitSelected({nativeId:'quotation',exactText:A});
  const quote={kind:'episode' as const,basis:'quotation' as const,statement:A,validFrom:null,validTo:null};
  assert.deepEqual(proposal(quote),quote);
  assert.throws(()=>wireProposal(quote));
  assert.throws(()=>proposal({...quote,kind:'claim'}));
  for (const basis of ['observation','self_report'] as const) {
    const job=f.store.beginJob(f.scope,[source]), lease=f.store.claimLease(f.scope,job.id);
    assert.throws(()=>f.store.propose(f.scope,job.id,lease.token,{...quote,basis}));
  }
  const observed=f.store.acceptEvent(f.scope,{source:'observation',eventKey:'other',evidence:{speakerId:'observer',speakerRole:'third_party',mode:'observation',selectedText:B,occurredAt:null}});
  const mixed=f.store.beginJob(f.scope,[source,observed]), lease=f.store.claimLease(f.scope,mixed.id);
  assert.throws(()=>f.store.propose(f.scope,mixed.id,lease.token,quote));
  assert.equal(control.approveQuote({nativeId:'quotation',sourceRef:source,exactText:A}).currentStatus,'active');
});

test('maximum admitted quotation remains verbatim without a text prefix', t => {
  const f=fixture(t), control=f.fresh(), exactText='边界'+'界'.repeat(4094);
  const sourceRef=control.admitSelected({nativeId:'maximum',exactText});
  control.approveQuote({nativeId:'maximum',sourceRef,exactText});
  assert.equal(control.recall({query:'边界',limit:1})[0]!.statement,exactText);
});

test('a callback-created control error is replaced by a fixed refusal', t => {
  const f=fixture(t), control=f.fresh(), forged=new AnchoredSelectedTextControlError('OPERATION_REFUSED');
  forged.message='SYNTHETIC_CALLBACK_DETAIL';
  f.onWall(()=>{ f.onWall(undefined); throw forged; });
  assert.throws(()=>control.admitSelected({nativeId:'callback-error',exactText:A}),error=>{
    assert.notEqual(error,forged);
    assert.equal((error as Error).message,'OPERATION_REFUSED');
    return code('OPERATION_REFUSED')(error);
  });
  assert.throws(()=>control.recall({query:'SYNTHETIC',limit:1}),code('CLOSED'));
});

test('a callback CoreError code accessor is never invoked', t => {
  const f=fixture(t), control=f.fresh(), forged=new CoreError('IDEMPOTENCY_CONFLICT'); let reads=0;
  Object.defineProperty(forged,'code',{get(){ reads++; throw new Error('SYNTHETIC_CALLBACK_DETAIL'); }});
  f.onWall(()=>{ f.onWall(undefined); throw forged; });
  assert.throws(()=>control.admitSelected({nativeId:'callback-error',exactText:A}),error=>{
    assert.equal((error as Error).message,'OPERATION_REFUSED');
    return code('OPERATION_REFUSED')(error);
  });
  assert.equal(reads,0);
});

test('a caught and mutated internal error cannot carry callback details out', t => {
  const f=fixture(t), control=f.fresh(); let caught:Error|undefined;
  try { control.admitSelected({nativeId:'bad',exactText:''}); } catch(error) { caught=error as Error; }
  assert.ok(caught);
  caught.message='SYNTHETIC_CALLBACK_DETAIL';
  Object.defineProperty(caught,'code',{get(){ throw new Error('SYNTHETIC_CODE_DETAIL'); }});
  f.onWall(()=>{ f.onWall(undefined); throw caught; });
  assert.throws(()=>control.admitSelected({nativeId:'callback-error',exactText:A}),error=>{
    assert.notEqual(error,caught);
    assert.equal((error as Error).message,'INVALID_INPUT');
    return code('INVALID_INPUT')(error);
  });
});
