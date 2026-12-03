import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash, randomUUID } from 'node:crypto';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredSelectedTextControl, AnchoredSelectedTextControlError } from '../src/anchored-selected-text-control.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { Epoch, Evidence, Proposal, SourceRef } from '../src/contracts.ts';
import { copyHybridProposal, decodeHybridReply } from '../src/hybrid-wire.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPrivateWorkingStateForRun } from '../src/private-working-state.ts';
import { createPublishedMemoryLiveChoiceHost } from '../src/published-memory-live-choice-host.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import { MemoryStore } from '../src/store.ts';
import { CoreError, proposal as validateLocalProposal } from '../src/validation.ts';
import { proposalResponse, wireProposal } from '../src/wire.ts';

function fixtureText(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected a text-only fixture message.');
  return value;
}

// Independently authored before reading implementation/author tests, against accepted base 99f897ed
// and frozen contract 47D429A66090FD96F449EAB71C4551A9CA5DEF2A4E3AB9447A7B7C559563AD3B.
// Addendum01: 2BEA9ED9F52B197F744FC74B0AB3F98274E47FF77D2457D8F8B539397F11E839.
// The original impossible observation expectation is preserved in commit d7671d4, never amended.
// Synthetic data, real temporary encrypted disk and native child reopens. No network, model or training.
// Temporary evidence is retained. Existing storage algorithms are reused, not exhaustively retested here.
type Control = ReturnType<typeof createAnchoredSelectedTextControl>;
type Config = Parameters<typeof createAnchoredSelectedTextControl>[0];
const WHO = { tenantId: 'synthetic-selected-control', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const SOURCE = { namespace: 'synthetic-trusted-quotation', speakerId: 'synthetic-external-speaker',
  speakerRole: 'third_party' as const, mode: 'quotation' as const };
const ALL = { admit: true, publishQuote: true, recall: true, correct: true, revoke: true };
const A = 'SYNTHETIC_PRIVATE_QUOTATION_ALPHA';
const B = 'SYNTHETIC_PRIVATE_QUOTATION_BETA';
const ERROR_BODY = 'SYNTHETIC_PRIVATE_EXCEPTION_MUST_NOT_ESCAPE';
const CODES = new Set(['INVALID_CONFIG', 'INVALID_INPUT', 'NOT_ALLOWED', 'BUSY', 'CLOSED', 'SOURCE_CHANGED',
  'APPROVAL_MISMATCH', 'IDEMPOTENCY_CONFLICT', 'EXTRACTION_IN_PROGRESS', 'EXTRACTION_TERMINATED', 'OPERATION_REFUSED']);
function code(expected?: string) {
  return (error: unknown) => error instanceof AnchoredSelectedTextControlError && CODES.has(error.code)
    && error.code === error.message && (expected === undefined || error.code === expected)
    && ![A, B, ERROR_BODY, WHO.subjectId].some(privateText => String(error).includes(privateText));
}
function frozen(value: unknown): void {
  if (value === null || typeof value !== 'object') return;
  assert(Object.isFrozen(value));
  for (const descriptor of Object.values(Object.getOwnPropertyDescriptors(value))) {
    assert(Object.hasOwn(descriptor, 'value')); frozen(descriptor.value);
  }
}
function fixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'anchored-selected-independent-'));
  assert(!root.toLowerCase().includes('onedrive'));
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-independent-authority', custodyDomain: 'synthetic-separate-custody' };
  const authority = LocalSqliteAuthority.create(authorityConfig), keys = generateKeySet();
  const config = { directory: join(root, 'vault'), vaultId: 'synthetic-selected-vault', identity: 'synthetic-instance',
    storageDomain: 'synthetic-data-domain', authority, keys };
  const hooks: { wall?: () => void } = {};
  const vault = AnchoredVault.create(config, 4, { clock: { wall: () => { hooks.wall?.(); return 100_000; }, monotonic: () => 1000 } });
  const store = vault.store, scope = store.ensureScope(WHO), controls: Control[] = [];
  vault.claim('synthetic-existing-consumed', 'synthetic-fixed-fingerprint');
  vault.reserve('synthetic-existing-consumed'); vault.terminal('synthetic-existing-consumed', 'unknown');
  const safety = () => ({ reserved: vault.reserved, unknown: vault.status.unknownRequests,
    ingress: vault.status.ingressCount, lastSource: vault.status.lastSourceRef, lastAck: vault.status.lastAcknowledgedDeliveryId });
  const originalSafety = safety();
  const options = (patch: Partial<Config> = {}): Config => ({ vault, run: store.beginRun(store.scope(scope.id)),
    identity: { ...WHO }, sourceBinding: { ...SOURCE }, permissions: { ...ALL }, ...patch });
  const mount = (input = options()) => { const control = createAnchoredSelectedTextControl(input); controls.push(control); return control; };
  const seed = (nativeId: string, text = A, namespace = SOURCE.namespace, actor = SOURCE.speakerId): SourceRef => {
    const result = store.acceptEvent(store.scope(scope.id), { source: namespace, eventKey: nativeId,
      evidence: { speakerId: actor, speakerRole: 'third_party', mode: 'quotation', selectedText: text, occurredAt: null } });
    return { id: result.id, revision: result.revision };
  };
  t.after(() => { delete hooks.wall; for (const control of controls) control.close(); vault.close(); authority.close(); });
  return { root, authority, keys, config, vault, store, scope, hooks, safety, originalSafety, options, mount, seed };
}
const pointer = (ref: SourceRef): SourceRef => ({ id: ref.id, revision: ref.revision });
const quotation = (statement = A): Proposal => ({ kind: 'episode', basis: 'quotation', statement, validFrom: null, validTo: null });
function publish(store: MemoryStore, epoch: Epoch, refs: SourceRef[], value: Proposal): SourceRef {
  const job = store.beginJob(epoch, refs), lease = store.claimLease(epoch, job.id);
  store.propose(epoch, job.id, lease.token, value);
  return { id: store.publish(epoch, job.id, lease.token).id, revision: 1 };
}

test('admission is separate from exact verbatim approval; replay returns the same published record and leaves Safety untouched', t => {
  const f = fixture(t), control = f.mount(), text = '  ' + A + '\nquoted external words  ';
  const ref = control.admitSelected({ nativeId: 'native-A', exactText: text });
  assert.deepEqual(control.recall({ query: A, limit: 20 }), []);
  const actual = f.store.selectedEventForRun(f.store.beginRun(f.scope), { source: SOURCE.namespace, eventKey: 'native-A' });
  assert.deepEqual(actual, { ref, evidence: { speakerId: SOURCE.speakerId, speakerRole: 'third_party', mode: 'quotation',
    selectedText: text, occurredAt: null } }); frozen(actual);
  const receipt = control.approveQuote({ nativeId: 'native-A', sourceRef: ref, exactText: text });
  const result = control.recall({ query: A, limit: 20 }); frozen(result); assert.equal(result.length, 1);
  assert.deepEqual({ kind: result[0]!.kind, basis: result[0]!.basis, statement: result[0]!.statement,
    validFrom: result[0]!.validFrom, validTo: result[0]!.validTo, sourceRefs: result[0]!.sourceRefs },
  { kind: 'episode', basis: 'quotation', statement: text, validFrom: null, validTo: null, sourceRefs: [ref] });
  assert.equal(receipt.id, result[0]!.id); assert.equal(receipt.currentStatus, 'active');
  assert.equal(f.store.read(f.scope, pointer(result[0]!))!.basis, 'quotation');
  const before = f.vault.head;
  assert.deepEqual(control.admitSelected({ nativeId: 'native-A', exactText: text }), ref);
  assert.deepEqual(control.approveQuote({ nativeId: 'native-A', sourceRef: ref, exactText: text }), receipt);
  assert.equal(control.recall({ query: A, limit: 20 }).length, 1); assert.deepEqual(f.vault.head, before);
  assert.deepEqual(f.safety(), f.originalSafety);
});

test('construction binds actual vault, original run, fixed external actor and closed configuration', async t => {
  const changes: Array<[string, (config: Config) => unknown]> = [
    ['identity', c => ({ ...c, identity: { ...c.identity, relationshipId: 'foreign' } })],
    ['scope', c => ({ ...c, run: { ...c.run, id: 'missing' } })],
    ['runtime', c => ({ ...c, run: { ...c.run, runtimeEpoch: c.run.runtimeEpoch + 1 } })],
    ['artifact', c => ({ ...c, run: { ...c.run, artifactId: 'not-null' } })],
    ['self actor', c => ({ ...c, sourceBinding: { ...c.sourceBinding, speakerId: WHO.subjectId } })],
    ['self-report', c => ({ ...c, sourceBinding: { ...c.sourceBinding, mode: 'self_report' } })],
    ['subject role', c => ({ ...c, sourceBinding: { ...c.sourceBinding, speakerRole: 'subject' } })],
    ['nonliteral permission', c => ({ ...c, permissions: { ...c.permissions, admit: 1 } })],
    ['missing permission', c => ({ ...c, permissions: { admit: true } })],
    ['extra', c => ({ ...c, arbitraryGrant: true })],
    ['forged vault', c => ({ ...c, vault: Object.create(AnchoredVault.prototype) })],
  ];
  for (const [name, change] of changes) await t.test(name, child => {
    const f = fixture(child), original = f.options(), before = f.store.snapshot();
    assert.throws(() => f.mount(change(original) as Config), code('INVALID_CONFIG'));
    assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.safety(), f.originalSafety);
  });
});

test('caller mutation cannot alter captured identity, run, namespace, actor or permissions', t => {
  const f = fixture(t), config = f.options(), originalRun = { ...config.run }, control = f.mount(config);
  (config.identity as { subjectId: string }).subjectId = 'forged-later';
  (config.run as { runtimeEpoch: number }).runtimeEpoch++;
  (config.sourceBinding as { namespace: string; speakerId: string }).namespace = 'other-namespace';
  (config.sourceBinding as { speakerId: string }).speakerId = 'other-actor';
  (config.permissions as { admit: boolean }).admit = false;
  const ref = control.admitSelected({ nativeId: 'fixed', exactText: A });
  assert.equal(f.store.selectedEventForRun(originalRun, { source: SOURCE.namespace, eventKey: 'fixed' })!.ref.id, ref.id);
  assert.equal(f.store.selectedEventForRun(originalRun, { source: 'other-namespace', eventKey: 'fixed' }), null);
  control.approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A });
});

test('denied operations consult no Store even when the borrowed vault has become unavailable', t => {
  const f = fixture(t), ref = f.seed('fixed'), control = f.mount(f.options({ permissions: {
    admit: false, publishQuote: false, recall: false, correct: false, revoke: false } }));
  f.vault.close();
  const attempts = [() => control.admitSelected({ nativeId: 'new', exactText: A }),
    () => control.approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A }),
    () => control.recall({ query: A, limit: 1 }),
    () => control.correctSource({ nativeId: 'fixed', sourceRef: ref, replacementText: B }),
    () => control.revokeSource({ nativeId: 'fixed', sourceRef: ref })];
  for (const attempt of attempts) assert.throws(attempt, code('NOT_ALLOWED'));
});

test('publish permission can perform its own source check without granting external recall', t => {
  const f = fixture(t), ref = f.seed('fixed'), control = f.mount(f.options({ permissions: { ...ALL, recall: false } }));
  assert.equal(control.approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A }).currentStatus, 'active');
  assert.throws(() => control.recall({ query: A, limit: 1 }), code('NOT_ALLOWED'));
});

test('hostile configuration and input records are rejected without executing foreign hooks', t => {
  const f = fixture(t), base = f.options(); let hooks = 0;
  const fail = () => { hooks++; throw new Error(ERROR_BODY); };
  const bad = { ...base }; Object.defineProperty(bad, 'vault', { enumerable: true, get: fail });
  const proxy = new Proxy(base.sourceBinding, { get: fail, ownKeys: fail, getPrototypeOf: fail });
  for (const config of [bad, { ...base, sourceBinding: proxy }, { ...base, [Symbol('extra')]: true }])
    assert.throws(() => f.mount(config), code('INVALID_CONFIG'));
  const control = f.mount(), ref = control.admitSelected({ nativeId: 'fixed', exactText: A });
  const input = { nativeId: 'getter', exactText: A }; Object.defineProperty(input, 'exactText', { enumerable: true, get: fail });
  const badRef = new Proxy(ref, { get: fail, ownKeys: fail, getPrototypeOf: fail });
  const before = f.store.snapshot();
  assert.throws(() => control.admitSelected(input), code('INVALID_INPUT'));
  assert.throws(() => control.approveQuote({ nativeId: 'fixed', sourceRef: badRef, exactText: A }), code('INVALID_INPUT'));
  assert.throws(() => control.recall({ query: A, limit: 1, asOf: 0 } as Parameters<Control['recall']>[0]), code('INVALID_INPUT'));
  assert.equal(hooks, 0); assert.deepEqual(f.store.snapshot(), before);
  assert.equal(control.approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A }).currentStatus, 'active');
});

test('text/native/query bounds and malformed Unicode refuse without coercion or truncation', t => {
  const f = fixture(t), control = f.mount(), nativeId = 'n'.repeat(256), text = '界'.repeat(4096);
  const ref = control.admitSelected({ nativeId, exactText: text });
  control.approveQuote({ nativeId, sourceRef: ref, exactText: text });
  const remembered = control.recall({ query: '界', limit: 1 })[0]!;
  assert.equal(remembered.statement, text); assert.equal(remembered.basis, 'quotation');
  for (const value of ['', 'x'.repeat(4097), '\uD800', 'bad\0text'])
    assert.throws(() => control.admitSelected({ nativeId: 'bad', exactText: value }), code('INVALID_INPUT'));
  for (const value of ['', ' ', 'n'.repeat(257), '\uDC00'])
    assert.throws(() => control.admitSelected({ nativeId: value, exactText: A }), code('INVALID_INPUT'));
  for (const [query, limit] of [['', 1], ['x'.repeat(257), 1], [A, 0], [A, 21], [A, 1.5]] as const)
    assert.throws(() => control.recall({ query, limit }), code('INVALID_INPUT'));
});

test('namespace, native ID, actor and exact revision are resolved from Store before jobs or mutations', async t => {
  for (const mismatch of ['namespace', 'nativeId', 'actor', 'revision'] as const) await t.test(mismatch, child => {
    const f = fixture(child);
    const ref = mismatch === 'namespace' ? f.seed('fixed', A, 'foreign-namespace')
      : mismatch === 'actor' ? f.seed('fixed', A, SOURCE.namespace, 'foreign-actor') : f.seed('fixed');
    if (mismatch === 'nativeId') f.seed('other', A);
    const nativeId = mismatch === 'nativeId' ? 'other' : 'fixed';
    const sourceRef = mismatch === 'revision' ? { ...ref, revision: ref.revision + 1 } : ref;
    for (const operation of ['approve', 'correct', 'revoke'] as const) {
      const control = f.mount(), before = f.store.snapshot();
      assert.throws(() => operation === 'approve' ? control.approveQuote({ nativeId, sourceRef, exactText: A })
        : operation === 'correct' ? control.correctSource({ nativeId, sourceRef, replacementText: B })
          : control.revokeSource({ nativeId, sourceRef }), code('SOURCE_CHANGED'));
      assert.deepEqual(f.store.snapshot(), before, 'refusal before any job or source edit');
    }
  });
});

test('conflicting ingress and mismatched approval never create a selected job', t => {
  const f = fixture(t), control = f.mount(), ref = control.admitSelected({ nativeId: 'fixed', exactText: A });
  const before = f.store.snapshot();
  assert.throws(() => control.admitSelected({ nativeId: 'fixed', exactText: B }), code('IDEMPOTENCY_CONFLICT'));
  assert.deepEqual(f.store.snapshot(), before);
  const next = f.mount(); assert.throws(() => next.approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: B }), code('APPROVAL_MISMATCH'));
  assert.deepEqual(f.store.snapshot(), before);
  assert.equal(f.mount().approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A }).currentStatus, 'active');
});

test('an existing publication with different semantics is never relabeled as approved quotation', t => {
  const f = fixture(t), ref = f.seed('fixed'), begun = f.store.beginSelectedExtraction(f.scope, ref); assert('job' in begun);
  const lease = f.store.claimLease(f.scope, begun.job.id);
  // Valid legacy inference fixture; v1's claim/inference/null-TTL setup was itself invalid.
  f.store.propose(f.scope, begun.job.id, lease.token, { kind: 'belief', basis: 'inference', statement: A, validFrom: null, validTo: 200_000 });
  f.store.publish(f.scope, begun.job.id, lease.token);
  const before = f.store.snapshot();
  assert.throws(() => f.mount().approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A }), code('APPROVAL_MISMATCH'));
  assert.deepEqual(f.store.snapshot(), before);
});

test('pending and terminal selected jobs are not reclaimed or abandoned by a later approval', async t => {
  for (const state of ['pending', 'terminal'] as const) await t.test(state, child => {
    const f = fixture(child), ref = f.seed('fixed'), begun = f.store.beginSelectedExtraction(f.scope, ref); assert('job' in begun);
    if (state === 'terminal') f.store.abandonJob(begun.job);
    const before = f.store.snapshot();
    assert.throws(() => f.mount().approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A }),
      code(state === 'pending' ? 'EXTRACTION_IN_PROGRESS' : 'EXTRACTION_TERMINATED'));
    assert.deepEqual(f.store.snapshot(), before);
  });
});

test('correction returns its committed new revision, closes the old owner and never republishes old replay text', t => {
  const f = fixture(t), control = f.mount(), run = f.store.beginRun(f.scope);
  const ref = control.admitSelected({ nativeId: 'fixed', exactText: A });
  const receipt = control.approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A });
  const pws = createPrivateWorkingStateForRun({ store: f.store, run, identity: WHO, validateCurrent: () => true });
  t.after(() => pws.close()); const handle = pws.select({ goal: { id: receipt.id, revision: 1 }, adoptedConclusion: null, openQuestion: null, nextStep: null });
  assert.equal(pws.read(handle).slots.goal!.memory.basis, 'quotation');
  const corrected = control.correctSource({ nativeId: 'fixed', sourceRef: ref, replacementText: B });
  assert.deepEqual(corrected, { id: ref.id, revision: 2 });
  assert.throws(() => control.recall({ query: A, limit: 1 }), code('CLOSED')); assert.throws(() => f.store.validateRun(run));
  assert.throws(() => pws.read(handle));
  const next = f.mount(); assert.deepEqual(next.recall({ query: A, limit: 20 }), []);
  assert.deepEqual(next.recall({ query: B, limit: 20 }), [], 'correction does not approve or publish automatically');
  assert.throws(() => next.admitSelected({ nativeId: 'fixed', exactText: A }), code('SOURCE_CHANGED'));
  const before = f.store.snapshot();
  assert.throws(() => f.mount().approveQuote({ nativeId: 'fixed', sourceRef: corrected, exactText: A }), code('APPROVAL_MISMATCH'));
  assert.deepEqual(f.store.snapshot(), before);
  const fresh = f.mount(), newReceipt = fresh.approveQuote({ nativeId: 'fixed', sourceRef: corrected, exactText: B });
  assert.notEqual(newReceipt.id, receipt.id); assert.equal(fresh.recall({ query: B, limit: 20 }).length, 1);
  fresh.revokeSource({ nativeId: 'fixed', sourceRef: corrected });
  assert.throws(() => fresh.recall({ query: B, limit: 1 }), code('CLOSED'));
  assert.deepEqual(f.mount().recall({ query: B, limit: 20 }), []); assert.deepEqual(f.safety(), f.originalSafety);
});

test('recall intentionally reads the granted whole scope, not only this source namespace', t => {
  const f = fixture(t), other = f.mount(f.options({ sourceBinding: { ...SOURCE, namespace: 'other-approved-namespace' } }));
  const ref = other.admitSelected({ nativeId: 'other', exactText: A }); other.approveQuote({ nativeId: 'other', sourceRef: ref, exactText: A });
  const control = f.mount(), before = f.store.snapshot();
  const records = control.recall({ query: A, limit: 20 }); assert.equal(records.length, 1); frozen(records);
  assert.deepEqual(f.store.snapshot(), before);
  assert.throws(() => control.revokeSource({ nativeId: 'other', sourceRef: ref }), code('SOURCE_CHANGED'));
});

test('synchronous reentry refuses BUSY and closing retains the caller-owned vault', t => {
  const f = fixture(t), control = f.mount(); let nested: unknown;
  f.hooks.wall = () => {
    delete f.hooks.wall;
    try { control.recall({ query: A, limit: 1 }); } catch (error) { nested = error; }
  };
  control.admitSelected({ nativeId: 'fixed', exactText: A }); assert(code('BUSY')(nested));
  control.close(); control.close(); assert.throws(() => control.recall({ query: A, limit: 1 }), code('CLOSED'));
  assert.equal(f.store.scope(f.scope.id).subjectId, WHO.subjectId); assert.equal(f.authority.inspect(f.config.vaultId)!.status, 'ACTIVE');
});

test('closing during an entered source authority read refuses before consuming a selected job', t => {
  const f = fixture(t), ref = f.seed('close-during-read'), control = f.mount();
  const before = f.store.snapshot(), head = f.vault.head; let closedByClock = false;
  // The schema-1 null-artifact baseline run check reads no wall time. Arm only after setup;
  // the entered source lookup's asOf callback closes the owner without changing the Store.
  f.hooks.wall = () => { delete f.hooks.wall; closedByClock = true; control.close(); };
  assert.throws(() => control.approveQuote({ nativeId: 'close-during-read', sourceRef: ref, exactText: A }), code('CLOSED'));
  assert.equal(closedByClock, true); assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  assert.throws(() => control.approveQuote({ nativeId: 'close-during-read', sourceRef: ref, exactText: A }), code('CLOSED'));
  const begun = f.store.beginSelectedExtraction(f.scope, ref);
  assert('job' in begun, 'closure must leave the original selected operation unused, not pending or terminal');
  assert.deepEqual(f.safety(), f.originalSafety);
});

test('local quotation is episode-only and complete ancestry cannot promote mixed or inferred evidence', t => {
  const store = new MemoryStore(':memory:', { clock: { wall: () => 100_000, monotonic: () => 0 } });
  t.after(() => store.close()); const scope = store.ensureScope(WHO);
  const event = (key: string, mode: Evidence['mode']): SourceRef => pointer(store.acceptEvent(scope, {
    source: SOURCE.namespace, eventKey: key, evidence: { speakerId: mode === 'self_report' ? WHO.subjectId : SOURCE.speakerId,
      speakerRole: mode === 'self_report' ? 'subject' : 'third_party', mode, selectedText: A, occurredAt: null } }));
  const root = event('quotation-root', 'quotation');
  assert.deepEqual(validateLocalProposal(quotation()), quotation());
  const parent = publish(store, scope, [root], quotation()), descendant = publish(store, scope, [parent], quotation());
  assert.equal(store.read(scope, descendant)!.basis, 'quotation');
  assert.equal(store.retrievalSnapshotForRun(store.beginRun(scope), [descendant]).selected[0]!.memory.basis, 'quotation');
  for (const kind of ['claim', 'status', 'belief', 'commitment'] as const)
    assert.throws(() => validateLocalProposal({ ...quotation(), kind, validTo: 200_000 }), CoreError);
  const refuse = (refs: SourceRef[], value: Proposal, expectedCode?: string) => {
    const job = store.beginJob(scope, refs), lease = store.claimLease(scope, job.id), before = store.snapshot();
    assert.throws(() => store.propose(scope, job.id, lease.token, value),
      (error: unknown) => error instanceof CoreError && (expectedCode === undefined || error.code === expectedCode));
    assert.deepEqual(store.snapshot(), before, 'refused provenance must not install a draft');
  };
  refuse([root], { ...quotation(), basis: 'observation' }, 'EVIDENCE_MISMATCH');
  refuse([root], { ...quotation(), basis: 'self_report' }, 'SPEAKER_MISMATCH');
  for (const mode of ['observation', 'self_report', 'inference'] as const) {
    const other = event(`nonquotation-${mode}`, mode);
    refuse([other], quotation()); refuse([root, other], quotation());
  }
  const inferred = publish(store, scope, [parent], { kind: 'belief', basis: 'inference', statement: A, validFrom: null, validTo: 200_000 });
  refuse([inferred], quotation());
  refuse([root, inferred], quotation());
});

test('quotation remains local while provider v1 and Hybrid reply grammars keep the original three bases', () => {
  const legacy: Proposal[] = [
    { kind: 'claim', basis: 'self_report', statement: A, validFrom: null, validTo: null },
    { kind: 'episode', basis: 'observation', statement: A, validFrom: null, validTo: null },
    { kind: 'belief', basis: 'inference', statement: A, validFrom: null, validTo: 200_000 },
  ];
  const expected = { requestId: 'synthetic-provider-v1', profileDigest: 'a'.repeat(64), lease: {
    controllerId: 'synthetic-controller', leaseId: 'synthetic-lease', epoch: 0,
    profileDigest: 'a'.repeat(64), bindingDigest: 'b'.repeat(64) } };
  const reply = (value: Proposal) => ({ contentType: 'application/json', body: new TextEncoder().encode(JSON.stringify({
    version: 1, kind: 'final-proposal', ...expected, proposal: value })) });
  for (const value of legacy) {
    assert.deepEqual(validateLocalProposal(value), value); assert.deepEqual(wireProposal(value), value);
    assert.deepEqual(proposalResponse(JSON.stringify({ version: 1, proposal: value })), value);
    assert.deepEqual(copyHybridProposal(value), value); assert.deepEqual(decodeHybridReply(reply(value), expected), value);
  }
  const quoted = quotation(); assert.deepEqual(validateLocalProposal(quoted), quoted);
  assert.throws(() => wireProposal(quoted), CoreError);
  assert.throws(() => proposalResponse(JSON.stringify({ version: 1, proposal: quoted })), CoreError);
  assert.throws(() => copyHybridProposal(quoted), CoreError);
  assert.throws(() => decodeHybridReply(reply(quoted), expected), CoreError);
});

test('existing self-report, observation and inference records remain readable through recall and PWS', t => {
  const f = fixture(t), prefix = 'SYNTHETIC_LEGACY_COMPATIBLE';
  const event = (mode: Evidence['mode']) => pointer(f.store.acceptEvent(f.scope, { source: 'legacy-accepted-source', eventKey: mode,
    evidence: { speakerId: mode === 'self_report' ? WHO.subjectId : SOURCE.speakerId,
      speakerRole: mode === 'self_report' ? 'subject' : 'third_party', mode, selectedText: prefix, occurredAt: null } }));
  const self = publish(f.store, f.scope, [event('self_report')], {
    kind: 'claim', basis: 'self_report', statement: prefix + ' self', validFrom: null, validTo: null });
  const observed = publish(f.store, f.scope, [event('observation')], {
    kind: 'episode', basis: 'observation', statement: prefix + ' observation', validFrom: null, validTo: null });
  const inferred = publish(f.store, f.scope, [event('quotation')], {
    kind: 'belief', basis: 'inference', statement: prefix + ' inference', validFrom: null, validTo: 200_000 });
  const control = f.mount(), before = f.store.snapshot();
  assert.deepEqual(control.recall({ query: prefix, limit: 20 }).map(value => value.basis).sort(), ['inference', 'observation', 'self_report']);
  const pws = createPrivateWorkingStateForRun({ store: f.store, run: f.store.beginRun(f.scope), identity: WHO, validateCurrent: () => true });
  t.after(() => pws.close());
  const selected = pws.select({ goal: self, adoptedConclusion: observed, openQuestion: inferred, nextStep: null }), view = pws.read(selected);
  assert.equal(view.slots.goal!.memory.basis, 'self_report'); assert.equal(view.slots.adoptedConclusion!.memory.basis, 'observation');
  assert.equal(view.slots.openQuestion!.memory.basis, 'inference'); assert.deepEqual(f.store.snapshot(), before);
});

test('a callback-constructed public error cannot smuggle private text or impersonate a source refusal', t => {
  const f = fixture(t), control = f.mount(), before = f.store.snapshot();
  const foreign = new AnchoredSelectedTextControlError('SOURCE_CHANGED');
  Reflect.set(foreign, 'message', ERROR_BODY);
  f.hooks.wall = () => { delete f.hooks.wall; throw foreign; };
  assert.throws(() => control.admitSelected({ nativeId: 'foreign-error', exactText: A }), code('OPERATION_REFUSED'));
  assert.deepEqual(f.store.snapshot(), before);
  assert.throws(() => control.recall({ query: A, limit: 1 }), code('CLOSED'));
});

test('callback CoreError code getters are never executed by source or outer error mapping', async t => {
  for (const operation of ['admit', 'approve'] as const) await t.test(operation, child => {
    const f = fixture(child), ref = f.seed('error-source'), control = f.mount(), before = f.store.snapshot();
    const foreign = new CoreError('IDEMPOTENCY_CONFLICT'); let getterCalls = 0;
    Object.defineProperty(foreign, 'code', { get() { getterCalls++; throw new Error(ERROR_BODY); } });
    f.hooks.wall = () => { delete f.hooks.wall; throw foreign; };
    assert.throws(() => operation === 'admit' ? control.admitSelected({ nativeId: 'new-source', exactText: A })
      : control.approveQuote({ nativeId: 'error-source', sourceRef: ref, exactText: A }), code('OPERATION_REFUSED'));
    assert.equal(getterCalls, 0); assert.deepEqual(f.store.snapshot(), before);
    assert.throws(() => control.recall({ query: A, limit: 1 }), code('CLOSED'));
  });
});

test('a caught endogenous BUSY error keeps its fixed code after callback mutation and rethrow', t => {
  const f = fixture(t), ref = f.seed('rethrow-source'), control = f.mount(), before = f.store.snapshot();
  let captured: unknown, getterCalls = 0;
  f.hooks.wall = () => {
    delete f.hooks.wall;
    try { control.recall({ query: A, limit: 1 }); } catch (error) { captured = error; }
    if (captured instanceof AnchoredSelectedTextControlError) {
      // Either immutable errors or an original internal code must survive this attempt.
      Reflect.set(captured, 'message', ERROR_BODY);
      Reflect.defineProperty(captured, 'code', { get() { getterCalls++; throw new Error(ERROR_BODY); } });
    }
    throw captured;
  };
  assert.throws(() => control.approveQuote({ nativeId: 'rethrow-source', sourceRef: ref, exactText: A }), code('BUSY'));
  assert(captured instanceof AnchoredSelectedTextControlError); assert.equal(getterCalls, 0);
  assert.deepEqual(f.store.snapshot(), before);
  assert.equal(control.approveQuote({ nativeId: 'rethrow-source', sourceRef: ref, exactText: A }).currentStatus, 'active');
});

test('the new Store lookup is a read-only frozen exact ingress mapping, including original run rejection', t => {
  let mutations = 0, writes = 0, wallReads = 0;
  let writer: ((expected: string | null, next: string) => void) | undefined;
  const store = new MemoryStore(':memory:', { schemaVersion: 2, clock: { wall: () => { wallReads++; return 100_000; }, monotonic: () => 0 },
    persist: () => { writes++; }, bindEndogenousWriter: value => { writer = value; },
    endogenousMutation: encoded => { mutations++; return `${encoded}.mutation`; } });
  t.after(() => store.close()); const scope = store.ensureScope(WHO);
  const evidence: Evidence = { speakerId: SOURCE.speakerId, speakerRole: 'third_party', mode: 'quotation', selectedText: A, occurredAt: null };
  const accepted = store.acceptEvent(scope, { source: SOURCE.namespace, eventKey: 'fixed', evidence }), run = store.beginRun(scope);
  assert(writer); writer(null, 'SYNTHETIC_EXISTING_CONTROL');
  const before = store.snapshot(), control = store.endogenousControl(), oldWrites = writes, oldMutations = mutations;
  const result = store.selectedEventForRun(run, { source: SOURCE.namespace, eventKey: 'fixed' });
  assert.deepEqual(result, { ref: pointer(accepted), evidence }); frozen(result);
  assert.equal(store.selectedEventForRun(run, { source: 'foreign', eventKey: 'fixed' }), null);
  assert.throws(() => store.selectedEventForRun({ ...run, runtimeEpoch: run.runtimeEpoch + 1 }, { source: SOURCE.namespace, eventKey: 'fixed' }));
  assert.equal(writes, oldWrites); assert.equal(mutations, oldMutations); assert.equal(store.endogenousControl(), control);
  assert.deepEqual(store.snapshot(), before); assert(wallReads > 0);
});

test('Store ingress lookup shares one asOf with the entire active artifact source closure', t => {
  let now = 100_000, reads = 0, ticking = false;
  const store = new MemoryStore(':memory:', { clock: { wall: () => { reads++; return ticking ? now++ : now; }, monotonic: () => 0 } });
  t.after(() => store.close()); const scope = store.setLearningConsent(store.ensureScope(WHO), true);
  const event = (key: string) => pointer(store.acceptEvent(scope, { source: SOURCE.namespace, eventKey: key,
    evidence: { speakerId: SOURCE.speakerId, speakerRole: 'third_party', mode: 'observation', selectedText: key, occurredAt: null } }));
  const memory = (ref: SourceRef, validTo: number | null) => {
    const job = store.beginJob(scope, [ref]), lease = store.claimLease(scope, job.id);
    store.propose(scope, job.id, lease.token, { kind: 'episode', basis: 'observation', statement: 'synthetic artifact dependency', validFrom: null, validTo });
    return { id: store.publish(scope, job.id, lease.token).id, revision: 1 };
  };
  const parent = memory(event('short-lived-parent'), 100_010), descendant = memory(parent, null), chosen = event('selected-independent-event');
  // Metadata registration only: no trainer, model, real weights or device is invoked.
  const job = store.beginJob(scope, [descendant], 'training'), lease = store.claimLease(scope, job.id);
  const artifact = store.registerArtifact(scope, job.id, lease.token, { sha256: 'c'.repeat(64), implementation: 'synthetic-metadata-only' });
  const run = store.activateArtifact(scope, artifact.id);
  now = 100_009; reads = 0; ticking = true;
  assert.deepEqual(store.selectedEventForRun(run, { source: SOURCE.namespace, eventKey: 'selected-independent-event' })!.ref, chosen);
  assert.equal(reads, 1, 'run, artifact ancestry and current event must use the same single timestamp');
  ticking = false; now = 100_010;
  const before = store.snapshot();
  assert.throws(() => store.selectedEventForRun(run, { source: SOURCE.namespace, eventKey: 'selected-independent-event' }));
  assert.throws(() => store.selectedEventForRun(run, { source: SOURCE.namespace, eventKey: 'missing' }));
  assert.deepEqual(store.snapshot(), before, 'expired artifact refuses even when the selected event itself remains current');
});

test('accepted recall feeds the actual PR74 path; source revoke defeats the old run and keeps held raw occupancy', async t => {
  const f = fixture(t), control = f.mount(), ref = control.admitSelected({ nativeId: 'fixed', exactText: A });
  control.approveQuote({ nativeId: 'fixed', sourceRef: ref, exactText: A });
  const remembered = control.recall({ query: A, limit: 1 })[0]!;
  const service = createChatHttpService({ publicOrigin: 'https://synthetic-selected.invalid',
    sender: { id: SOURCE.speakerId, displayName: 'Synthetic' }, channel: { id: 'synthetic-route', displayName: 'Synthetic' } });
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => 1000, readMeminfo: () => 'MemTotal: 8192 kB\nMemAvailable: 4096 kB\n' });
  const resources = new InteractionResources(new RequestBudget({ total: 4, hourly: 4, daily: 4 }, () => 1000));
  let release!: (text: string) => void, called = 0, gate: unknown, messages: readonly RawTextMessage[] = [];
  const rawResult = new Promise<string>(resolve => { release = resolve; });
  const host = createPublishedMemoryLiveChoiceHost({ vault: f.vault, run: f.store.beginRun(f.scope), identity: WHO, service,
    route: { lease: 'synthetic-original', senderId: SOURCE.speakerId, channelId: 'synthetic-route', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [pointer(remembered)], read: true, choiceUse: true },
    raw: { generate(input) { called++; messages = input.messages; gate = input.validateBeforeSend();
      return called === 1 ? Promise.resolve('{"version":1,"choice":"REST"}') : rawResult; } },
    resources, memory, timeoutMs: 1000, clock: () => 1000 });
  t.after(() => { release('{"version":1,"choice":"REST"}'); host.close(); service.owner.close(); memory.close(); });
  const selection = host.select({ goal: pointer(remembered), adoptedConclusion: null, openQuestion: null, nextStep: null });
  assert.equal((await host.consider(selection)).kind, 'DECIDED'); assert.equal(gate, true);
  for (let n = 0; n < 100 && resources.calls.active; n++) await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(resources.calls.active, false);
  const result = host.consider(selection);
  for (let n = 0; n < 100 && called < 2; n++) await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(called, 2); assert.equal(gate, true); assert.equal(resources.calls.active, true);
  assert(messages.some(message => message.role === 'user' && fixtureText(message.content).includes(A)));
  const payload = JSON.parse(fixtureText(messages.find(message => message.role === 'user' && fixtureText(message.content).includes(A))!.content)) as {
    slots: { goal: { basis: string; statement: string } } };
  assert.equal(payload.slots.goal.basis, 'quotation'); assert.equal(payload.slots.goal.statement, A);
  control.revokeSource({ nativeId: 'fixed', sourceRef: ref }); host.close();
  assert.equal((await result).kind, 'UNKNOWN'); assert.equal(resources.calls.active, true);
  release('{"version":1,"choice":"REST"}');
  for (let n = 0; n < 100 && resources.calls.active; n++) await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(resources.calls.active, false); assert.equal(called, 2); assert.deepEqual(f.safety(), f.originalSafety);
});

type ChildResult = { status: string; phase: string; scopeId?: string; runtimeEpoch?: number; sourceRevision?: number | null;
  calls?: number; unknown?: number; networkAttempts?: number };
const childPath = fileURLToPath(new URL('./fixtures/anchored-selected-text-control-child.ts', import.meta.url));
const digest = (text: string) => createHash('sha256').update(text).digest('hex');
function childChain() {
  const root = mkdtempSync(join(tmpdir(), 'selected-control-native-children-')); assert(!root.toLowerCase().includes('onedrive'));
  const keys = generateKeySet(), nativeId = randomUUID();
  const wire = { authority: { directory: join(root, 'authority'), authorityId: 'synthetic-child-authority', custodyDomain: 'synthetic-child-separate' },
    vault: { directory: join(root, 'vault'), vaultId: 'synthetic-child-vault', identity: 'synthetic-child-instance', storageDomain: 'synthetic-child-domain' },
    keys: { version: 2, keyEpoch: keys.keyEpoch, storageDEK: Buffer.from(keys.storageDEK).toString('base64'), ingressKey: Buffer.from(keys.ingressKey).toString('base64') }, nativeId };
  let scopeId: string | undefined;
  function run(phase: string, extra: { text?: string; expectedDigest?: string } = {}, expectedExit = 0): ChildResult {
    const result = spawnSync(process.execPath, [childPath], { cwd: fileURLToPath(new URL('../', import.meta.url)),
      input: JSON.stringify({ ...wire, phase, ...(scopeId === undefined ? {} : { scopeId }), ...extra }),
      encoding: 'utf8', timeout: 20_000, maxBuffer: 65_536, windowsHide: true });
    assert.equal(result.error, undefined, 'native child launch/timeout failure');
    assert.equal(result.signal, null); assert.equal(result.status, expectedExit, `independent child ${phase} exit`);
    const lines = result.stdout.trim().split(/\r?\n/); assert.equal(lines.length, 1, 'one body-free child result');
    for (const secret of [wire.keys.storageDEK, wire.keys.ingressKey, extra.text, extra.expectedDigest])
      if (secret !== undefined) { assert(!result.stdout.includes(secret)); assert(!result.stderr.includes(secret)); }
    const value = JSON.parse(lines[0]!) as ChildResult;
    assert.equal(value.phase, phase); assert.notEqual(value.status, 'FAIL'); assert.equal(typeof value.scopeId, 'string');
    if (scopeId !== undefined) assert.equal(value.scopeId, scopeId); scopeId = value.scopeId;
    if (expectedExit === 0 && phase !== 'T') {
      assert.equal(value.status, 'PASS'); assert.equal(value.calls, 1); assert.equal(value.unknown, 1); assert.equal(value.networkAttempts, 0);
    }
    return value;
  }
  return { run };
}

test('fresh native children A-B-C-D-E preserve approved quote, correction and revocation through real disk', { timeout: 120_000 }, () => {
  const chain = childChain(), a = 'SYNTHETIC_QUOTATION_ROUNDTRIP alpha ' + randomUUID(), b = 'SYNTHETIC_QUOTATION_ROUNDTRIP beta ' + randomUUID();
  const first = chain.run('A', { text: a });
  const reopened = chain.run('B', { expectedDigest: digest(a) }); assert(reopened.runtimeEpoch! > first.runtimeEpoch!);
  const corrected = chain.run('C', { text: b, expectedDigest: digest(b) }); assert.equal(corrected.sourceRevision, 2);
  chain.run('D', { expectedDigest: digest(b) }); chain.run('E');
});

test('real process interruption with a pending selected job cannot restart publication', { timeout: 60_000 }, () => {
  const chain = childChain(); chain.run('P', { text: 'SYNTHETIC_QUOTATION_ROUNDTRIP pending ' + randomUUID() }, 41); chain.run('Q');
});

test('lost publication return reopens to the exact existing receipt without another publication', { timeout: 60_000 }, () => {
  const chain = childChain(), text = 'SYNTHETIC_QUOTATION_ROUNDTRIP lost-return ' + randomUUID();
  chain.run('R', { text }, 42); chain.run('S', { expectedDigest: digest(text) });
});

test('PREPARED publication-path interruption permits only reconciliation, never business replay', { timeout: 60_000 }, () => {
  const chain = childChain(); chain.run('T', { text: 'SYNTHETIC_QUOTATION_ROUNDTRIP prepared ' + randomUUID() }); chain.run('U');
});
