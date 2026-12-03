import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { chmodSync, mkdtempSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredSelectedTextControlError, createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { MemoryRecord, Receipt, SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import { CoreError } from '../src/validation.ts';

// Independent expectations for the frozen selected-reinterpretation contract.
// Source only until the real Store/control APIs are integrated; no substitute or skip.
// Manual execution uses native encrypted synthetic files and retains all TEMP evidence.
type Control = ReturnType<typeof createAnchoredSelectedTextControl>;
type Config = Parameters<typeof createAnchoredSelectedTextControl>[0];
type Request = Parameters<Control['approveReinterpretation']>[0];
type Selected = Pick<Request, 'nativeId' | 'sourceRef' | 'exactText'>;
const WHO = { tenantId: 'synthetic-reinterpretation', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const SOURCE = { namespace: 'synthetic-selected-text', speakerId: 'synthetic-observer',
  speakerRole: 'third_party' as const, mode: 'quotation' as const };
const ALLOWED = { admit: true, publishQuote: true, publishInference: true, publishReinterpretation: true,
  recall: true, correct: true, revoke: true };
const NOW = 100_000, MAX_CALLS = 4;
const ROOT_TEXT = 'SYNTHETIC original observation: a violet lamp was lit.';
const NEW_TEXT = 'SYNTHETIC later observation: the lamp was controlled by a timer.';
const STATEMENT = 'SYNTHETIC tentative reinterpretation: a timer may explain the light.';
const ref = ({ id, revision }: SourceRef): SourceRef => ({ id, revision });
const refs = (items: readonly SourceRef[]) => items.map(ref).sort((a, b) => a.id.localeCompare(b.id));
const refused = (code: string) => (error: unknown) => error instanceof AnchoredSelectedTextControlError
  && error.code === code && error.message === code;
const coreRefused = (code: string) => (error: unknown) => error instanceof CoreError && error.code === code;
const input = (selected: Selected, prior: SourceRef, validTo = NOW + 10_000): Request => ({ ...selected,
  sourceRef: ref(selected.sourceRef), priorInferenceRef: ref(prior), statement: STATEMENT, validTo });

function fixture(t: TestContext) {
  const parent = realpathSync(tmpdir());
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'ISOLATED_TEMP_REQUIRED');
  const withinSource = relative(realpathSync(fileURLToPath(new URL('../', import.meta.url))), parent);
  assert(withinSource === '..' || withinSource.startsWith('..' + sep) || isAbsolute(withinSource), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  const root = mkdtempSync(join(parent, 'selected-reinterpretation-boundaries-'));
  if (process.platform !== 'win32') chmodSync(root, 0o700);
  t.diagnostic('SYNTHETIC_REINTERPRETATION_TEMP_RETAINED: ' + root);
  const keys = generateKeySet(), controls: Control[] = [];
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-reinterpretation-authority', custodyDomain: 'synthetic-custody' };
  const storage = { directory: join(root, 'vault'), vaultId: 'synthetic-reinterpretation-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-payload' };
  let now = NOW, authority: LocalSqliteAuthority | undefined, vault: AnchoredVault | undefined, fetches = 0;
  const close = () => {
    for (const control of controls) control.close();
    const ownedVault = vault, ownedAuthority = authority; vault = undefined; authority = undefined;
    try { ownedVault?.close(); } finally { ownedAuthority?.close(); }
  };
  t.after(() => { try { close(); } finally { keys.storageDEK.fill(0); keys.ingressKey.fill(0); }
    assert.equal(fetches, 0); });
  t.mock.method(globalThis, 'fetch', () => { fetches++; throw new Error('SYNTHETIC_NETWORK_FORBIDDEN'); });
  authority = LocalSqliteAuthority.create(authorityConfig);
  vault = AnchoredVault.create({ ...storage, authority, keys }, MAX_CALLS,
    { clock: { wall: () => now, monotonic: () => 1000 } });
  const nativeVault = vault, store = vault.store, scope = store.ensureScope(WHO);
  nativeVault.claim('synthetic-already-unknown', 'synthetic-fixed-fingerprint');
  nativeVault.reserve('synthetic-already-unknown'); nativeVault.terminal('synthetic-already-unknown', 'unknown');
  const run = () => store.beginRun(store.scope(scope.id));
  const config = (): Config => ({ vault: nativeVault, run: run(), identity: WHO, sourceBinding: SOURCE, permissions: ALLOWED });
  const mount = (value = config()) => {
    const control = createAnchoredSelectedTextControl(value); controls.push(control); return control;
  };
  const select = (control: Control, nativeId: string, exactText = NEW_TEXT): Selected => ({ nativeId, exactText,
    sourceRef: control.admitSelected({ nativeId, exactText }) });
  const seed = (control: Control, nativeId: string, validTo = NOW + 1000) => {
    const selected = select(control, nativeId, ROOT_TEXT);
    const receipt = control.approveInference({ ...selected, statement: 'SYNTHETIC prior inference: someone may have been nearby.', validTo });
    return { selected, ref: ref(receipt) };
  };
  const safety = () => ({ reserved: nativeVault.reserved, unknown: nativeVault.status.unknownRequests,
    ingress: nativeVault.status.ingressCount, source: nativeVault.status.lastSourceRef, ack: nativeVault.status.lastAcknowledgedDeliveryId });
  const originalSafety = safety();
  return { root, keys, authorityConfig, storage, vault: nativeVault, store, scope, run, config, mount, select, seed,
    safety, originalSafety, close, get now() { return now; }, advance(value: number) { assert(value >= now); now = value; } };
}

// Observe real methods; any attempted lease, random fallback job or publication is a failure.
function noNewWork(t: TestContext, f: ReturnType<typeof fixture>, action: () => void) {
  const before = f.store.snapshot(), head = f.vault.head;
  const nativeClaim = MemoryStore.prototype.claimLease, nativePublish = MemoryStore.prototype.publish,
    nativeBegin = MemoryStore.prototype.beginJob;
  let claims = 0, publications = 0, fallbackJobs = 0;
  const claim = t.mock.method(MemoryStore.prototype, 'claimLease', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['claimLease']>) { claims++; return nativeClaim.apply(this, args); });
  const publish = t.mock.method(MemoryStore.prototype, 'publish', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['publish']>) { publications++; return nativePublish.apply(this, args); });
  const begin = t.mock.method(MemoryStore.prototype, 'beginJob', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['beginJob']>) { fallbackJobs++; return nativeBegin.apply(this, args); });
  try { action(); } finally { begin.mock.restore(); publish.mock.restore(); claim.mock.restore(); }
  assert.deepEqual({ claims, publications, fallbackJobs }, { claims: 0, publications: 0, fallbackJobs: 0 });
  assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  assert.deepEqual(f.safety(), f.originalSafety);
}

type ColdExpected = { code: string | null; visible: SourceRef[]; committed?: Receipt & SourceRef };
// This child is authored for the user's manual run. It opens the original native files,
// receives only generated synthetic keys on stdin and emits bounded metadata, never bodies.
const COLD_READ = `
import assert from 'node:assert/strict';
import { AnchoredVault } from ${JSON.stringify(new URL('../src/anchored-vault.ts', import.meta.url).href)};
import { LocalSqliteAuthority } from ${JSON.stringify(new URL('../src/local-sqlite-authority.ts', import.meta.url).href)};
import { MemoryStore } from ${JSON.stringify(new URL('../src/store.ts', import.meta.url).href)};
import { createAnchoredSelectedTextControl, AnchoredSelectedTextControlError } from ${JSON.stringify(new URL('../src/anchored-selected-text-control.ts', import.meta.url).href)};
const refs = items => items.map(({ id, revision }) => ({ id, revision })).sort((a, b) => a.id.localeCompare(b.id));
const refused = code => error => error instanceof AnchoredSelectedTextControlError && error.code === code && error.message === code;
const originals = { publish: MemoryStore.prototype.publish, claimLease: MemoryStore.prototype.claimLease, beginJob: MemoryStore.prototype.beginJob };
let vault, authority, control, keys, answer, failed = false, publications = 0, claims = 0, fallbackJobs = 0, fetches = 0;
globalThis.fetch = () => { fetches++; throw new Error('SYNTHETIC_NETWORK_FORBIDDEN'); };
try {
  const chunks = []; let size = 0;
  for await (const chunk of process.stdin) { const bytes = Buffer.from(chunk); size += bytes.length; assert(size <= 65536); chunks.push(bytes); }
  const value = JSON.parse(Buffer.concat(chunks).toString('utf8')), expected = value.expected, request = value.request;
  keys = { version: 2, keyEpoch: value.keys.keyEpoch, storageDEK: Buffer.from(value.keys.storageDEK, 'base64'), ingressKey: Buffer.from(value.keys.ingressKey, 'base64') };
  authority = LocalSqliteAuthority.open(value.authorityConfig);
  vault = AnchoredVault.open({ ...value.storage, authority, keys }, value.maxCalls,
    { clock: { wall: () => value.now, monotonic: () => 1000 } });
  const store = vault.store, scope = store.scope(value.scopeId);
  assert(scope.runtimeEpoch > value.runtimeEpoch);
  control = createAnchoredSelectedTextControl({ vault, run: store.beginRun(scope), identity: value.identity,
    sourceBinding: value.sourceBinding, permissions: value.permissions });
  const before = store.snapshot(), head = vault.head;
  MemoryStore.prototype.publish = function (...args) { publications++; return originals.publish.apply(this, args); };
  MemoryStore.prototype.claimLease = function (...args) { claims++; return originals.claimLease.apply(this, args); };
  MemoryStore.prototype.beginJob = function (...args) { fallbackJobs++; return originals.beginJob.apply(this, args); };
  if (expected.code !== null) {
    assert.throws(() => control.approveReinterpretation(request), refused(expected.code));
    if (expected.code === 'OPERATION_REFUSED')
      assert.throws(() => control.approveReinterpretation(request), refused('CLOSED'));
    if (['EXTRACTION_IN_PROGRESS', 'EXTRACTION_TERMINATED'].includes(expected.code)) {
      const selected = { nativeId: request.nativeId, sourceRef: request.sourceRef, exactText: request.exactText };
      assert.throws(() => control.approveQuote(selected), refused(expected.code));
      assert.throws(() => control.approveInference({ ...selected, statement: request.statement, validTo: request.validTo }), refused(expected.code));
    }
  } else {
    const actual = control.approveReinterpretation(request);
    assert.deepEqual(actual, { id: expected.committed.id, revision: expected.committed.revision, currentStatus: 'active' });
    const record = store.read(scope, actual); assert(record);
    assert.equal(record.kind, 'belief'); assert.equal(record.basis, 'inference'); assert.equal(record.validFrom, null);
    assert.equal(record.statement, request.statement); assert.equal(record.validTo, request.validTo);
    assert.deepEqual(refs(record.sourceRefs), refs([request.sourceRef, request.priorInferenceRef]));
  }
  if (expected.committed) {
    const slot = store.beginSelectedExtraction(scope, request.sourceRef); assert('receipt' in slot);
    assert.deepEqual(slot.receipt, { id: expected.committed.id, currentStatus: expected.committed.currentStatus });
  }
  const found = store.search(scope, 'SYNTHETIC', 20);
  assert.deepEqual(refs(found), refs(expected.visible));
  assert.deepEqual(store.snapshot(), before); assert.deepEqual(vault.head, head);
  assert.equal(publications, 0); assert.equal(claims, 0); assert.equal(fallbackJobs, 0); assert.equal(fetches, 0);
  assert.equal(vault.reserved, 1); assert.equal(vault.status.unknownRequests, 1); assert.equal(vault.status.ingressCount, 1);
  answer = { status: 'INSPECTED', code: expected.code, records: found.length, publications, claims, fallbackJobs, fetches };
} catch { failed = true; }
finally {
  for (const [name, original] of Object.entries(originals)) MemoryStore.prototype[name] = original;
  try { control?.close(); vault?.close(); } catch { failed = true; }
  try { authority?.close(); } catch { failed = true; }
  keys?.storageDEK.fill(0); keys?.ingressKey.fill(0);
}
process.stdout.write(JSON.stringify(failed ? { status: 'FAILED' } : answer));
if (failed) process.exitCode = 1;
`;

function coldReopen(f: ReturnType<typeof fixture>, request: Request, expected: ColdExpected) {
  const runtimeEpoch = f.store.scope(f.scope.id).runtimeEpoch;
  const projected = { code: expected.code, visible: refs(expected.visible),
    ...(expected.committed ? { committed: { ...ref(expected.committed), currentStatus: expected.committed.currentStatus } } : {}) };
  f.close();
  const result = spawnSync(process.execPath, ['--input-type=module', '--eval', COLD_READ], {
    cwd: f.root, windowsHide: true, encoding: 'utf8', timeout: 30_000, maxBuffer: 65_536,
    input: JSON.stringify({ authorityConfig: f.authorityConfig, storage: f.storage, scopeId: f.scope.id, runtimeEpoch,
      now: f.now, maxCalls: MAX_CALLS, identity: WHO, sourceBinding: SOURCE, permissions: ALLOWED, request, expected: projected,
      keys: { keyEpoch: f.keys.keyEpoch, storageDEK: Buffer.from(f.keys.storageDEK).toString('base64'), ingressKey: Buffer.from(f.keys.ingressKey).toString('base64') } }),
  });
  assert.equal(result.error, undefined, 'NATIVE_COLD_CHILD_FAILED');
  assert.equal(result.signal, null); assert.equal(result.status, 0, 'NATIVE_COLD_CHILD_ASSERTION_FAILED');
  assert.deepEqual(JSON.parse(result.stdout), { status: 'INSPECTED', code: expected.code, records: expected.visible.length,
    publications: 0, claims: 0, fallbackJobs: 0, fetches: 0 });
}

test('wrong, foreign, stale and ancestor parents cannot consume a fresh selected event', t => {
  const f = fixture(t), control = f.mount(), parent = f.seed(control, 'parent');
  const bridge = f.select(control, 'bridge'), middle = control.approveReinterpretation(input(bridge, parent.ref));
  const quoted = f.select(control, 'quotation', 'SYNTHETIC quoted context without an inference.');
  const quotation = control.approveQuote(quoted);
  const quoteRecord = f.store.search(f.scope, 'SYNTHETIC', 20).find(record => record.id === quotation.id); assert(quoteRecord);
  const foreignIdentity = { ...WHO, relationshipId: 'synthetic-other-relationship' };
  const foreignScope = f.store.ensureScope(foreignIdentity);
  const foreignControl = f.mount({ ...f.config(), run: f.store.beginRun(foreignScope), identity: foreignIdentity });
  const foreign = f.seed(foreignControl, 'foreign-parent');
  const selected = f.select(control, 'unused-after-refusals'), request = input(selected, parent.ref);
  noNewWork(t, f, () => {
    assert.throws(() => control.approveReinterpretation(input(selected, quoteRecord)), refused('APPROVAL_MISMATCH'));
    // The original event is an indirect ancestor of middle, not its direct parent.
    assert.throws(() => control.approveReinterpretation(input(parent.selected, middle)), refused('APPROVAL_MISMATCH'));
    for (const invalid of [foreign.ref, { ...parent.ref, revision: parent.ref.revision + 1 }]) {
      const fresh = f.mount();
      assert.throws(() => fresh.approveReinterpretation(input(selected, invalid)), refused('OPERATION_REFUSED'));
      assert.throws(() => fresh.approveReinterpretation(request), refused('CLOSED'));
    }
  });
  assert.equal(control.approveReinterpretation(request).currentStatus, 'active', 'prewrite refusals must not consume this event');
  assert.deepEqual(f.safety(), f.originalSafety);
});

test('only the exact current selected event proves new text, including a positive revised event', t => {
  const f = fixture(t), first = f.mount(), parent = f.seed(first, 'original-parent');
  const originalParent = f.store.read(f.scope, parent.ref); assert(originalParent);
  const selected = f.select(first, 'corrected-before-selection');
  const correctedText = 'SYNTHETIC corrected later observation: the timer switched the lamp on.';
  const corrected = first.correctSource({ nativeId: selected.nativeId, sourceRef: selected.sourceRef, replacementText: correctedText });
  assert(corrected.revision > 1);
  const control = f.mount(), request = input({ ...selected, sourceRef: corrected, exactText: correctedText }, parent.ref);
  noNewWork(t, f, () => {
    assert.throws(() => control.approveReinterpretation(input(selected, parent.ref)), refused('SOURCE_CHANGED'));
    assert.throws(() => control.approveReinterpretation({ ...request, sourceRef: parent.selected.sourceRef }), refused('SOURCE_CHANGED'));
    assert.throws(() => control.approveReinterpretation({ ...request, exactText: ROOT_TEXT }), refused('APPROVAL_MISMATCH'));
  });
  const receipt = control.approveReinterpretation(request), record = f.store.read(f.scope, receipt); assert(record);
  assert.deepEqual(receipt, { ...ref(record), currentStatus: 'active' });
  assert.equal(record.statement, STATEMENT); assert.equal(record.validFrom, null); assert.equal(record.validTo, request.validTo);
  assert.deepEqual(refs(record.sourceRefs), refs([corrected, parent.ref]));
  const snapshot = f.store.retrievalSnapshotForRun(f.run(), [ref(receipt)]);
  assert.deepEqual(refs(snapshot.selected[0]!.rootEventRefs), refs([corrected, parent.selected.sourceRef]));
  assert.deepEqual(f.store.read(f.scope, parent.ref), originalParent);
  assert.deepEqual(f.safety(), f.originalSafety);
});

test('a committed event rejects another parent but preserves exact source and content conflict semantics', t => {
  const f = fixture(t), control = f.mount(), first = f.seed(control, 'first-parent'), second = f.seed(control, 'second-parent');
  const selected = f.select(control, 'one-new-event'), request = input(selected, first.ref);
  const receipt = control.approveReinterpretation(request), original = f.store.read(f.scope, receipt); assert(original);
  const changedParent = input(selected, second.ref);
  noNewWork(t, f, () => {
    assert.deepEqual(control.approveReinterpretation(request), receipt);
    assert.throws(() => control.approveReinterpretation(changedParent), refused('IDEMPOTENCY_CONFLICT'));
    for (const changed of [{ ...request, statement: STATEMENT + ' Changed.' },
      { ...request, validTo: request.validTo + 1 }, { ...request, validTo: request.validTo - 1 }])
      assert.throws(() => control.approveReinterpretation(changed), refused('APPROVAL_MISMATCH'));
    assert.throws(() => control.approveQuote(selected), refused('APPROVAL_MISMATCH'));
    assert.throws(() => control.approveInference({ ...selected, statement: request.statement, validTo: request.validTo }), refused('APPROVAL_MISMATCH'));
  });
  assert.deepEqual(f.store.read(f.scope, receipt), original);
  assert.deepEqual(refs(original.sourceRefs), refs([selected.sourceRef, first.ref]));
  coldReopen(f, changedParent, { code: 'IDEMPOTENCY_CONFLICT', visible: [first.ref, second.ref, ref(receipt)], committed: receipt });
});

for (const firstKind of ['quotation', 'inference'] as const)
test('an old ' + firstKind + ' publication occupies the same event slot after cold reopen', t => {
  const f = fixture(t), control = f.mount(), parent = f.seed(control, 'prior'), selected = f.select(control, 'old-entry-event');
  const first = firstKind === 'quotation' ? control.approveQuote(selected)
    : control.approveInference({ ...selected, statement: 'SYNTHETIC earlier one-source inference.', validTo: NOW + 1000 });
  const oldRecord = f.store.search(f.scope, 'SYNTHETIC', 20).find(record => record.id === first.id); assert(oldRecord);
  const request = input(selected, parent.ref);
  noNewWork(t, f, () => {
    assert.throws(() => control.approveReinterpretation(request), refused('IDEMPOTENCY_CONFLICT'));
    assert.deepEqual(f.store.read(f.scope, ref(oldRecord)), oldRecord);
  });
  coldReopen(f, request, { code: 'IDEMPOTENCY_CONFLICT', visible: [parent.ref, ref(oldRecord)],
    committed: { ...ref(oldRecord), currentStatus: 'active' } });
});

for (const state of ['pending', 'terminal'] as const)
test('an original ' + state + ' slot survives intent changes, old entries and a cold reopen', t => {
  const f = fixture(t), control = f.mount(), parent = f.seed(control, 'first-prior'), other = f.seed(control, 'alternate-prior');
  const selected = f.select(control, 'consumed-event');
  // One old-entry pending case and one new-entry terminal case; the native key matrix is separate.
  const slot = state === 'pending' ? f.store.beginSelectedExtraction(f.scope, selected.sourceRef)
    : f.store.beginSelectedReinterpretation(f.run(), selected.sourceRef, parent.ref);
  assert('job' in slot);
  if (state === 'terminal') assert.equal(f.store.abandonJob(slot.job), true);
  const expected = state === 'pending' ? 'EXTRACTION_IN_PROGRESS' : 'EXTRACTION_TERMINATED';
  const changed = input(selected, other.ref, NOW + 20_000);
  noNewWork(t, f, () => {
    assert.throws(() => control.approveReinterpretation(changed), refused(expected));
    assert.throws(() => control.approveQuote(selected), refused(expected));
    assert.throws(() => control.approveInference({ ...selected, statement: STATEMENT, validTo: NOW + 30_000 }), refused(expected));
  });
  coldReopen(f, changed, { code: expected, visible: [parent.ref, other.ref] });
});

for (const expired of ['parent', 'ancestor'] as const)
test('a longer child TTL cannot outlive its ' + expired + ' or be renewed after cold reopen', t => {
  const f = fixture(t), control = f.mount(), original = f.seed(control, 'short-root', NOW + 1);
  const prior = expired === 'parent' ? original.ref
    : ref(control.approveReinterpretation(input(f.select(control, 'middle-event'), original.ref, NOW + 100)));
  const selected = f.select(control, 'long-lived-child'), request = input(selected, prior, NOW + 10_000);
  const receipt = control.approveReinterpretation(request), record = f.store.read(f.scope, receipt); assert(record);
  assert.equal(record.validTo, request.validTo, 'requested TTL is stored exactly; effective validity still ANDs ancestors');
  f.advance(NOW + 1);
  assert.equal(f.store.read(f.scope, prior), null); assert.equal(f.store.read(f.scope, receipt), null);
  const renewed = { ...request, validTo: NOW + 20_000 };
  noNewWork(t, f, () => {
    assert.throws(() => f.store.beginSelectedReinterpretation(f.run(), selected.sourceRef, prior), coreRefused('STALE_SOURCE'));
    assert.throws(() => control.approveReinterpretation(request), refused('OPERATION_REFUSED'));
    assert.throws(() => control.approveReinterpretation(renewed), refused('CLOSED'));
    const fresh = f.mount();
    assert.throws(() => fresh.approveReinterpretation(renewed), refused('OPERATION_REFUSED'));
    assert.throws(() => fresh.approveReinterpretation(request), refused('CLOSED'));
    const slot = f.store.beginSelectedExtraction(f.scope, selected.sourceRef); assert('receipt' in slot);
    assert.deepEqual(slot.receipt, { id: receipt.id, currentStatus: 'active' });
  });
  coldReopen(f, renewed, { code: 'OPERATION_REFUSED', visible: [], committed: receipt });
});

for (const change of ['parent-revocation', 'ancestor-correction', 'ancestor-revocation', 'selected-correction'] as const)
test(change + ' invalidates the joint record and fences the original run', t => {
  const f = fixture(t), control = f.mount(), original = f.seed(control, 'original-root');
  const parent = control.approveReinterpretation(input(f.select(control, 'intermediate-event'), original.ref));
  const selected = f.select(control, 'latest-event'), request = input(selected, parent);
  const receipt = control.approveReinterpretation(request); assert(f.store.read(f.scope, receipt));
  let visible: SourceRef[], expected = 'OPERATION_REFUSED';
  if (change === 'parent-revocation') {
    f.store.revoke(f.scope, ref(parent)); visible = [original.ref];
  } else if (change === 'ancestor-revocation') {
    f.store.revoke(f.scope, original.selected.sourceRef); visible = [];
  } else {
    const target = change === 'ancestor-correction' ? original.selected.sourceRef : selected.sourceRef;
    const revised = f.store.reviseEvent(f.scope, target, { speakerId: SOURCE.speakerId, speakerRole: 'third_party',
      mode: 'quotation', selectedText: 'SYNTHETIC correction: the earlier observation was inaccurate.', occurredAt: null });
    assert.equal(revised.id, target.id); assert.equal(revised.revision, target.revision + 1);
    visible = change === 'ancestor-correction' ? [] : [original.ref, ref(parent)];
    if (change === 'selected-correction') expected = 'SOURCE_CHANGED';
  }
  const current = f.store.scope(f.scope.id);
  noNewWork(t, f, () => {
    assert.equal(f.store.read(current, receipt), null);
    assert.throws(() => control.approveReinterpretation(request), refused('OPERATION_REFUSED'));
    assert.throws(() => control.approveReinterpretation(request), refused('CLOSED'));
    const fresh = f.mount();
    assert.throws(() => fresh.approveReinterpretation(request), refused(expected));
    if (expected === 'OPERATION_REFUSED')
      assert.throws(() => fresh.approveReinterpretation(request), refused('CLOSED'));
    assert.deepEqual(refs(f.store.search(current, 'SYNTHETIC', 20)), refs(visible));
  });
  const cold: ColdExpected = { code: expected, visible };
  // Correcting the selected event makes its old ref unusable even for a slot lookup.
  if (change !== 'selected-correction') cold.committed = { ...ref(receipt), currentStatus: 'revoked' };
  coldReopen(f, request, cold);
});

test('an otherwise visible parent cannot bypass the bounded native provenance proof', t => {
  const f = fixture(t), control = f.mount();
  const publish = (sources: SourceRef[], label: string): SourceRef => {
    const job = f.store.beginJob(f.scope, sources), lease = f.store.claimLease(f.scope, job.id);
    f.store.propose(f.scope, job.id, lease.token, { kind: 'belief', basis: 'inference',
      statement: 'SYNTHETIC bounded-proof fixture ' + label, validFrom: null, validTo: NOW + 1000 });
    const receipt = f.store.publish(f.scope, job.id, lease.token);
    const record = f.store.read(f.scope, { id: receipt.id, revision: 1 }); assert(record); return ref(record);
  };
  // Build native legacy data efficiently: 123 events + 4 group memories + 1 parent = 128 nodes.
  // One further memory exceeds the frozen collector bound, although ordinary read remains possible.
  const groups: SourceRef[] = [];
  for (const [group, count] of [31, 31, 31, 30].entries()) {
    const sources: SourceRef[] = [];
    for (let index = 0; index < count; index++)
      sources.push(f.select(control, 'bounded-' + group + '-' + index, 'SYNTHETIC bounded root.').sourceRef);
    groups.push(publish(sources, 'group-' + group));
  }
  const atLimit = publish(groups, 'at-limit');
  assert.equal(f.store.retrievalSnapshotForRun(f.run(), [atLimit]).counts.nodes, 128);
  const overflow = publish([atLimit], 'over-limit'); assert(f.store.read(f.scope, overflow));
  const selected = f.select(control, 'outside-large-parent'), request = input(selected, overflow);
  noNewWork(t, f, () => {
    assert.throws(() => f.store.retrievalSnapshotForRun(f.run(), [overflow]), coreRefused('RETRIEVAL_LIMIT'));
    assert.throws(() => f.store.beginSelectedReinterpretation(f.run(), selected.sourceRef, overflow), coreRefused('RETRIEVAL_LIMIT'));
    assert.throws(() => control.approveReinterpretation(request), refused('OPERATION_REFUSED'));
    assert.throws(() => control.approveReinterpretation(request), refused('CLOSED'));
  });
});

for (const failure of ['lost-return', 'parent-expiry', 'run-invalidated'] as const)
test('native commit followed by ' + failure + ' retains its durable slot without a second publication', t => {
  const f = fixture(t), control = f.mount(), parent = f.seed(control, 'prior', failure === 'parent-expiry' ? NOW + 1 : NOW + 1000);
  const selected = f.select(control, 'committing-event'), request = input(selected, parent.ref);
  const unrelated = f.select(control, 'unrelated-run-fence');
  const nativePublish = MemoryStore.prototype.publish, nativeAbandon = MemoryStore.prototype.abandonJob;
  let committed: Receipt | undefined, published: MemoryRecord | null | undefined, commits = 0, faults = 0, abandons = 0;
  const abandon = t.mock.method(MemoryStore.prototype, 'abandonJob', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['abandonJob']>) { abandons++; return nativeAbandon.apply(this, args); });
  const publish = t.mock.method(MemoryStore.prototype, 'publish', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['publish']>) {
    committed = nativePublish.apply(this, args); commits++;
    published = this.read(f.scope, { id: committed.id, revision: 1 });
    if (failure === 'parent-expiry') f.advance(NOW + 1);
    if (failure === 'run-invalidated') this.revoke(f.scope, unrelated.sourceRef);
    faults++;
    if (failure === 'lost-return') throw new Error('SYNTHETIC_AFTER_REAL_COMMIT');
    return committed;
  });
  try { assert.throws(() => control.approveReinterpretation(request), refused('OPERATION_REFUSED')); }
  finally { publish.mock.restore(); abandon.mock.restore(); }
  // Fault and durable-body assertions are outside the injected method and cannot be swallowed.
  assert.equal(commits, 1); assert.equal(faults, 1); assert(committed); assert(published);
  assert.equal(committed.currentStatus, 'active'); assert.equal(published.id, committed.id);
  assert.equal(published.kind, 'belief'); assert.equal(published.basis, 'inference'); assert.equal(published.validFrom, null);
  assert.equal(published.statement, request.statement); assert.equal(published.validTo, request.validTo);
  assert.deepEqual(refs(published.sourceRefs), refs([selected.sourceRef, parent.ref]));
  if (failure !== 'lost-return') assert.equal(abandons, 0, 'final confirmation is outside pending-job cleanup');
  assert.throws(() => control.approveReinterpretation(request), refused('CLOSED'));
  const current = f.store.scope(f.scope.id), slot = f.store.beginSelectedExtraction(current, selected.sourceRef);
  assert('receipt' in slot); assert.deepEqual(slot.receipt, { id: committed.id, currentStatus: 'active' });
  const actual = ref(published), receipt = { ...actual, currentStatus: 'active' as const };
  assert.deepEqual(f.safety(), f.originalSafety);
  if (failure === 'parent-expiry') {
    assert.equal(f.store.read(current, actual), null);
    coldReopen(f, { ...request, validTo: NOW + 20_000 }, { code: 'OPERATION_REFUSED', visible: [], committed: receipt });
  } else {
    const found = f.store.search(current, 'SYNTHETIC', 20);
    assert.deepEqual(refs(found), refs([parent.ref, actual]));
    const durable = found.find(record => record.id === actual.id); assert(durable);
    assert.deepEqual(durable, published);
    coldReopen(f, request, { code: null, visible: [parent.ref, actual], committed: receipt });
  }
});
