import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { chmodSync, existsSync, mkdtempSync, realpathSync, readdirSync } from 'node:fs';
import { createServer } from 'node:net';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredSelectedTextControlError, createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { Receipt, SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MemoryStore } from '../src/store.ts';
import { TextInstanceError } from '../src/text-instance-launcher.ts';
import type { TextInstanceConfig } from '../src/text-instance-launcher.ts';
import { CoreError } from '../src/validation.ts';
import { admission, configFor, freePort, launcher, scriptedRaw } from './fixtures/text-instance-launcher-child.ts';

// Independent expectations against Root's 2026-11-05 selected-inference contract.
// Source only: the future approveInference API must be integrated before manual execution.
// Real encrypted native Store/authority; no substitute implementation or skipped cases.
// All synthetic TEMP evidence is retained, including failures. No original data or key files.
type Control = ReturnType<typeof createAnchoredSelectedTextControl>;
type Config = Parameters<typeof createAnchoredSelectedTextControl>[0];
type Request = Parameters<Control['approveInference']>[0];
const WHO = { tenantId: 'synthetic-inference-boundary', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const SOURCE = { namespace: 'synthetic-selected-text', speakerId: 'synthetic-third-party',
  speakerRole: 'third_party' as const, mode: 'quotation' as const };
const LEGACY = { admit: true, publishQuote: true, recall: true, correct: true, revoke: true };
const ALLOWED = { ...LEGACY, publishInference: true };
const NOW = 100_000;
const EXACT = 'SYNTHETIC original observation: the violet lamp was lit.';
const STATEMENT = 'SYNTHETIC tentative inference: someone may have been nearby.';
const MAX_CALLS = 4;

const refused = (expected: string) => (error: unknown) => error instanceof AnchoredSelectedTextControlError
  && error.code === expected && error.message === expected;
const coreRefused = (expected: string) => (error: unknown) => error instanceof CoreError && error.code === expected;

function retainedTemp(t: TestContext): string {
  const parent = realpathSync(tmpdir());
  assert(!parent.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part)), 'ISOLATED_TEMP_REQUIRED');
  const withinSource = relative(realpathSync(fileURLToPath(new URL('../', import.meta.url))), parent);
  assert(withinSource === '..' || withinSource.startsWith(`..${sep}`) || isAbsolute(withinSource), 'TEMP_MUST_BE_OUTSIDE_SOURCE');
  const root = mkdtempSync(join(parent, 'selected-inference-boundaries-'));
  if (process.platform !== 'win32') chmodSync(root, 0o700);
  t.diagnostic(`SYNTHETIC_INFERENCE_TEMP_RETAINED: ${root}`);
  return root;
}

function fixture(t: TestContext) {
  const root = retainedTemp(t), keys = generateKeySet(), controls: Control[] = [];
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-inference-authority', custodyDomain: 'synthetic-custody' };
  const storage = { directory: join(root, 'vault'), vaultId: 'synthetic-inference-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-payload' };
  let now = NOW, authority: LocalSqliteAuthority | undefined, vault: AnchoredVault | undefined;
  const close = () => {
    for (const control of controls) control.close();
    const ownedVault = vault, ownedAuthority = authority; vault = undefined; authority = undefined;
    try { ownedVault?.close(); } finally { ownedAuthority?.close(); }
  };
  t.after(() => { try { close(); } finally { keys.storageDEK.fill(0); keys.ingressKey.fill(0); } });
  authority = LocalSqliteAuthority.create(authorityConfig);
  vault = AnchoredVault.create({ ...storage, authority, keys }, MAX_CALLS,
    { clock: { wall: () => now, monotonic: () => 1000 } });
  const nativeVault = vault, store = vault.store, scope = store.ensureScope(WHO);
  nativeVault.claim('synthetic-already-unknown', 'synthetic-fixed-fingerprint');
  nativeVault.reserve('synthetic-already-unknown'); nativeVault.terminal('synthetic-already-unknown', 'unknown');
  const config = (permissions: Config['permissions'] = ALLOWED): Config => ({ vault: nativeVault,
    run: store.beginRun(store.scope(scope.id)), identity: WHO, sourceBinding: SOURCE, permissions });
  const mount = (value = config(), inboxAuthority?: symbol) => {
    const control = createAnchoredSelectedTextControl(value, inboxAuthority); controls.push(control); return control;
  };
  const safety = () => ({ reserved: nativeVault.reserved, unknown: nativeVault.status.unknownRequests,
    ingress: nativeVault.status.ingressCount, source: nativeVault.status.lastSourceRef, ack: nativeVault.status.lastAcknowledgedDeliveryId });
  const originalSafety = safety();
  const select = (control: Control, nativeId = 'synthetic-original', exactText = EXACT): Request => ({ nativeId,
    sourceRef: control.admitSelected({ nativeId, exactText }), exactText, statement: STATEMENT, validTo: NOW + 10_000 });
  return { root, keys, storage, authorityConfig, vault: nativeVault, store, scope, config, mount, select, safety,
    originalSafety, close, get now() { return now; }, advance(value: number) { assert(value >= now); now = value; } };
}

// A fresh process opens the existing native files. Only synthetic keys travel through stdin;
// none are persisted, logged, or included in argv. The child reports bounded metadata only.
const COLD_READ = `
import assert from 'node:assert/strict';
import { AnchoredVault } from ${JSON.stringify(new URL('../src/anchored-vault.ts', import.meta.url).href)};
import { LocalSqliteAuthority } from ${JSON.stringify(new URL('../src/local-sqlite-authority.ts', import.meta.url).href)};
import { MemoryStore } from ${JSON.stringify(new URL('../src/store.ts', import.meta.url).href)};
import { createAnchoredSelectedTextControl, AnchoredSelectedTextControlError } from ${JSON.stringify(new URL('../src/anchored-selected-text-control.ts', import.meta.url).href)};
let authority, vault, control, keys, answer, failed = false, fetches = 0, publications = 0;
const nativePublish = MemoryStore.prototype.publish;
globalThis.fetch = () => { fetches++; throw new Error('SYNTHETIC_NETWORK_FORBIDDEN'); };
try {
  const chunks = []; let size = 0;
  for await (const chunk of process.stdin) { const bytes = Buffer.from(chunk); size += bytes.length; assert(size <= 65536); chunks.push(bytes); }
  const input = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  keys = { version: 2, keyEpoch: input.keys.keyEpoch, storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
  authority = LocalSqliteAuthority.open(input.authorityConfig);
  vault = AnchoredVault.open({ ...input.storage, authority, keys }, input.maxCalls,
    { clock: { wall: () => input.now, monotonic: () => 1000 } });
  const store = vault.store, scope = store.scope(input.scopeId);
  assert(scope.runtimeEpoch > input.runtimeEpoch);
  control = createAnchoredSelectedTextControl({ vault, run: store.beginRun(scope), identity: input.identity,
    sourceBinding: input.sourceBinding, permissions: input.permissions });
  const before = store.snapshot(), head = vault.head;
  MemoryStore.prototype.publish = function (...args) { publications++; return nativePublish.apply(this, args); };
  if (input.expectedCode !== null) {
    assert.throws(() => control.approveInference(input.request), error => error instanceof AnchoredSelectedTextControlError && error.code === input.expectedCode);
    if (input.expectedCode === 'OPERATION_REFUSED')
      assert.throws(() => control.approveInference(input.request), error => error instanceof AnchoredSelectedTextControlError && error.code === 'CLOSED');
  } else {
    const actual = control.approveInference(input.request);
    assert.deepEqual(actual, { id: input.expectedRef.id, revision: input.expectedRef.revision, currentStatus: 'active' });
    const record = store.read(scope, actual);
    assert(record); assert.equal(record.kind, 'belief'); assert.equal(record.basis, 'inference');
    assert.equal(record.statement, input.request.statement); assert.equal(record.validTo, input.request.validTo);
    assert.deepEqual(record.sourceRefs, [input.request.sourceRef]);
  }
  assert.equal(publications, 0); assert.equal(fetches, 0);
  assert.deepEqual(store.snapshot(), before); assert.deepEqual(vault.head, head);
  assert.equal(vault.reserved, 1); assert.equal(vault.status.unknownRequests, 1); assert.equal(vault.status.ingressCount, 1);
  const found = store.search(scope, 'SYNTHETIC', 20);
  assert.equal(found.length, input.expectedRef === null ? 0 : 1);
  if (input.expectedRef !== null) assert.deepEqual(found.map(({ id, revision }) => ({ id, revision })),
    [{ id: input.expectedRef.id, revision: input.expectedRef.revision }]);
  answer = { status: 'INSPECTED', expectedCode: input.expectedCode, publications, fetches, records: found.length };
} catch { failed = true; }
finally {
  MemoryStore.prototype.publish = nativePublish;
  try { control?.close(); vault?.close(); } catch { failed = true; }
  try { authority?.close(); } catch { failed = true; }
  keys?.storageDEK.fill(0); keys?.ingressKey.fill(0);
}
process.stdout.write(JSON.stringify(failed ? { status: 'FAILED' } : answer));
if (failed) process.exitCode = 1;
`;

function coldRead(f: ReturnType<typeof fixture>, request: Request, expectedCode: string | null, expectedRef: SourceRef | null = null) {
  const runtimeEpoch = f.store.scope(f.scope.id).runtimeEpoch;
  f.close();
  const result = spawnSync(process.execPath, ['--input-type=module', '--eval', COLD_READ], {
    cwd: f.root, windowsHide: true, encoding: 'utf8', timeout: 30_000, maxBuffer: 65_536,
    input: JSON.stringify({ authorityConfig: f.authorityConfig, storage: f.storage, scopeId: f.scope.id, runtimeEpoch,
      now: f.now, maxCalls: MAX_CALLS, identity: WHO, sourceBinding: SOURCE, permissions: ALLOWED, request, expectedCode,
      expectedRef: expectedRef === null ? null : { id: expectedRef.id, revision: expectedRef.revision },
      keys: { keyEpoch: f.keys.keyEpoch, storageDEK: Buffer.from(f.keys.storageDEK).toString('base64'), ingressKey: Buffer.from(f.keys.ingressKey).toString('base64') } }),
  });
  assert.equal(result.error, undefined, 'NATIVE_COLD_CHILD_FAILED');
  assert.equal(result.signal, null); assert.equal(result.status, 0, 'NATIVE_COLD_CHILD_ASSERTION_FAILED');
  assert.deepEqual(JSON.parse(result.stdout), { status: 'INSPECTED', expectedCode, publications: 0, fetches: 0,
    records: expectedRef === null ? 0 : 1 });
}

test('legacy and explicitly false inference permissions never inherit quote publication', t => {
  const f = fixture(t);
  let traps = 0;
  const trap = () => { traps++; throw new Error('SYNTHETIC_UNREACHABLE_INPUT'); };
  const hostile = new Proxy({}, { get: trap, ownKeys: trap, getPrototypeOf: trap }) as Request;
  for (const permissions of [LEGACY, { ...LEGACY, publishInference: false }]) {
    const control = f.mount(f.config(permissions)), request = f.select(control, `legacy-${'publishInference' in permissions}`);
    const before = f.store.snapshot(), head = f.vault.head;
    assert.throws(() => control.approveInference(request), refused('NOT_ALLOWED'));
    assert.throws(() => control.approveInference(hostile), refused('NOT_ALLOWED'));
    assert.equal(traps, 0); assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
    const receipt = control.approveQuote({ nativeId: request.nativeId, sourceRef: request.sourceRef, exactText: request.exactText });
    assert.equal(receipt.currentStatus, 'active', 'the original five-permission configuration still works');
  }
  assert.deepEqual(f.safety(), f.originalSafety);
});

function invalidPermissions(trap: () => never): unknown[] {
  const accessor = { ...LEGACY };
  Object.defineProperty(accessor, 'publishInference', { enumerable: true, get: trap });
  return [
    { ...LEGACY, publishInference: undefined }, { ...LEGACY, publishInference: null },
    { ...LEGACY, publishInference: 1 }, { ...ALLOWED, extra: true }, accessor,
    new Proxy({ ...ALLOWED }, { get: trap, ownKeys: trap, getPrototypeOf: trap }),
  ];
}

test('inference permission is optional own boolean data, captured once without executing accessors', t => {
  const f = fixture(t), config = f.config(); let traps = 0;
  const before = f.store.snapshot(), head = f.vault.head;
  for (const permissions of invalidPermissions(() => { traps++; throw new Error('SYNTHETIC_PERMISSION_TRAP'); }))
    assert.throws(() => f.mount({ ...config, permissions } as Config), refused('INVALID_CONFIG'));
  assert.equal(traps, 0); assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  const mutable = { ...ALLOWED, publishInference: false }, denied = f.mount(f.config(mutable));
  mutable.publishInference = true;
  assert.throws(() => denied.approveInference(f.select(denied)), refused('NOT_ALLOWED'));
});

test('inference approval grants neither quotation nor recall and performs no scope search', t => {
  const f = fixture(t), control = f.mount(f.config({ ...ALLOWED, publishQuote: false, recall: false }));
  const request = f.select(control), nativeSearch = MemoryStore.prototype.search;
  let searches = 0;
  const search = t.mock.method(MemoryStore.prototype, 'search', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['search']>) { searches++; return nativeSearch.apply(this, args); });
  let receipt: ReturnType<Control['approveInference']>;
  try { receipt = control.approveInference(request); }
  finally { search.mock.restore(); }
  assert.equal(searches, 0);
  assert.throws(() => control.recall({ query: 'SYNTHETIC', limit: 1 }), refused('NOT_ALLOWED'));
  assert.throws(() => control.approveQuote({ nativeId: request.nativeId, sourceRef: request.sourceRef,
    exactText: request.exactText }), refused('NOT_ALLOWED'));
  assert.equal(f.store.read(f.scope, receipt)!.statement, STATEMENT);
  assert.deepEqual(f.safety(), f.originalSafety);
});

test('launcher checks inference permission shape before listening or opening custody; old keys stay valid', async t => {
  const root = retainedTemp(t), keys = generateKeySet(), memory = admission(), raw = scriptedRaw(), launch = launcher(t);
  const blocker = createServer(), port = await freePort();
  t.after(async () => {
    try { if (blocker.listening) await new Promise<void>((resolve, reject) => blocker.close(error => error ? reject(error) : resolve())); }
    finally { memory.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); }
  });
  await new Promise<void>((resolve, reject) => { blocker.once('error', reject); blocker.listen(port, '127.0.0.1', resolve); });
  const original = configFor({ root, keys, memory, raw: raw.raw, port, mode: 'create', scopeId: null });
  let traps = 0;
  const variant = (permissions: unknown) => ({ ...original, quotation: { ...original.quotation, permissions } }) as TextInstanceConfig;
  for (const permissions of invalidPermissions(() => { traps++; throw new Error('SYNTHETIC_LAUNCHER_TRAP'); })) {
    await assert.rejects(launch(variant(permissions)), error => error instanceof TextInstanceError
      && error.code === 'INVALID_CONFIG' && error.scopeId === null);
  }
  assert.equal(traps, 0);
  // These valid shapes must reach the occupied port, proving the pre-listen trap is live.
  for (const permissions of [LEGACY, { ...LEGACY, publishInference: false }, ALLOWED])
    await assert.rejects(launch(variant(permissions)), error => error instanceof TextInstanceError
      && error.code === 'LISTEN_FAILED' && error.reason === 'EADDRINUSE' && error.scopeId === null);
  assert.deepEqual(raw.calls, []); assert.equal(existsSync(join(root, 'authority')), false);
  assert.equal(existsSync(join(root, 'vault')), false); assert.deepEqual(readdirSync(root), []);
});

test('invalid inference fields and hostile records cannot consume the selected extraction', t => {
  const f = fixture(t), control = f.mount(), request = f.select(control);
  let traps = 0;
  const trap = () => { traps++; throw new Error('SYNTHETIC_REQUEST_TRAP'); };
  const getter = { ...request }; Object.defineProperty(getter, 'statement', { enumerable: true, get: trap });
  const bad: unknown[] = [getter, new Proxy(request, { get: trap, ownKeys: trap, getPrototypeOf: trap }),
    { ...request, sourceRef: new Proxy(request.sourceRef, { get: trap, ownKeys: trap, getPrototypeOf: trap }) },
    { ...request, authority: Symbol('not-an-inbox-grant') }, { ...request, validFrom: null },
    ...['', ' \n\t', 'bad\0text', '\ud800', '\udc00', 'x'.repeat(4097), null].map(statement => ({ ...request, statement })),
    ...[undefined, null, -1, 1.5, NaN, Infinity, Number.MAX_SAFE_INTEGER + 1, '110000'].map(validTo => ({ ...request, validTo }))];
  const before = f.store.snapshot(), head = f.vault.head;
  for (const invalid of bad) assert.throws(() => control.approveInference(invalid as Request), refused('INVALID_INPUT'));
  assert.equal(traps, 0); assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  const receipt = control.approveInference(request);
  assert.deepEqual(Object.keys(receipt).sort(), ['currentStatus', 'id', 'revision']); assert(Object.isFrozen(receipt));
  const record = f.store.read(f.scope, receipt); assert(record);
  assert.equal(record.basis, 'inference'); assert.equal(record.kind, 'belief');
  assert.equal(record.validFrom, null); assert.equal(record.validTo, request.validTo);
  assert.deepEqual(record.sourceRefs, [request.sourceRef]); assert.deepEqual(f.safety(), f.originalSafety);
});

for (const firstKind of ['quotation', 'inference'] as const)
test(`one selected event revision cannot change its ${firstKind} publication, statement or TTL`, t => {
  const f = fixture(t), control = f.mount(), request = f.select(control);
  const first = firstKind === 'quotation'
    ? control.approveQuote({ nativeId: request.nativeId, sourceRef: request.sourceRef, exactText: request.exactText })
    : control.approveInference(request);
  const before = f.store.snapshot(), head = f.vault.head;
  if (firstKind === 'quotation') assert.throws(() => control.approveInference(request), refused('APPROVAL_MISMATCH'));
  else {
    assert.deepEqual(control.approveInference(request), first);
    for (const changed of [{ ...request, statement: STATEMENT + ' Revised.' },
      { ...request, validTo: request.validTo + 1 }, { ...request, validTo: request.validTo - 1 }])
      assert.throws(() => control.approveInference(changed), refused('APPROVAL_MISMATCH'));
    assert.throws(() => control.approveQuote({ nativeId: request.nativeId, sourceRef: request.sourceRef,
      exactText: request.exactText }), refused('APPROVAL_MISMATCH'));
  }
  assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  const refs = f.store.search(f.scope, 'SYNTHETIC', 20); assert.equal(refs.length, 1);
  assert.equal(refs[0]!.id, first.id);
  const record = f.store.read(f.scope, refs[0]!); assert(record);
  assert.equal(record.basis, firstKind === 'quotation' ? 'quotation' : 'inference');
  assert.equal(record.statement, firstKind === 'quotation' ? EXACT : STATEMENT);
  assert.equal(record.validTo, firstKind === 'quotation' ? null : request.validTo);
  assert.deepEqual(f.safety(), f.originalSafety);
});

for (const state of ['pending', 'terminal'] as const)
test(`an existing ${state} extraction is never leased again, including in a fresh process`, t => {
  const f = fixture(t), control = f.mount(), request = f.select(control);
  const selected = f.store.beginSelectedExtraction(f.scope, request.sourceRef); assert('job' in selected);
  if (state === 'terminal') assert.equal(f.store.abandonJob(selected.job), true);
  const expected = state === 'pending' ? 'EXTRACTION_IN_PROGRESS' : 'EXTRACTION_TERMINATED';
  const before = f.store.snapshot(), head = f.vault.head, nativeClaim = MemoryStore.prototype.claimLease;
  let claims = 0;
  const claim = t.mock.method(MemoryStore.prototype, 'claimLease', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['claimLease']>) { claims++; return nativeClaim.apply(this, args); });
  try { assert.throws(() => control.approveInference(request), refused(expected)); }
  finally { claim.mock.restore(); }
  assert.equal(claims, 0); assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  assert.deepEqual(f.safety(), f.originalSafety);
  coldRead(f, request, expected);
});

test('an expired proposal consumes the native once slot and cannot be retried with a renewed TTL', t => {
  const f = fixture(t), control = f.mount(), request = { ...f.select(control), validTo: NOW };
  const nativePublish = MemoryStore.prototype.publish;
  let attempted = 0;
  const publish = t.mock.method(MemoryStore.prototype, 'publish', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['publish']>) { attempted++; return nativePublish.apply(this, args); });
  try { assert.throws(() => control.approveInference(request), refused('OPERATION_REFUSED')); }
  finally { publish.mock.restore(); }
  assert.equal(attempted, 1, 'expiry is decided by the native Store clock and publication validation');
  assert.throws(() => f.store.beginSelectedExtraction(f.scope, request.sourceRef), coreRefused('EXTRACTION_TERMINATED'));
  assert.deepEqual(f.store.search(f.scope, 'SYNTHETIC', 20), []);
  const renewed = { ...request, validTo: NOW + 10_000 }, fresh = f.mount(), before = f.store.snapshot();
  assert.throws(() => fresh.approveInference(renewed), refused('EXTRACTION_TERMINATED'));
  assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.safety(), f.originalSafety);
  coldRead(f, renewed, 'EXTRACTION_TERMINATED');
});

test('the original inference expires at its absolute boundary and receipt replay cannot extend it', t => {
  const f = fixture(t), control = f.mount(), request = { ...f.select(control), validTo: NOW + 1 };
  const receipt = control.approveInference(request);
  assert(f.store.read(f.scope, receipt));
  f.advance(request.validTo);
  assert.equal(f.store.read(f.scope, receipt), null);
  const before = f.store.snapshot(), head = f.vault.head;
  // The current native retrieval snapshot rejects the expired record with STALE_SOURCE;
  // invoke maps that refusal to OPERATION_REFUSED and closes this control.
  assert.throws(() => control.approveInference(request), refused('OPERATION_REFUSED'));
  const renewed = { ...request, validTo: NOW + 10_000 };
  assert.throws(() => control.approveInference(renewed), refused('CLOSED'));
  const fresh = f.mount();
  assert.throws(() => fresh.approveInference(renewed), refused('OPERATION_REFUSED'));
  assert.throws(() => fresh.approveInference(request), refused('CLOSED'));
  const selected = f.store.beginSelectedExtraction(f.scope, request.sourceRef); assert('receipt' in selected);
  assert.equal(selected.receipt.id, receipt.id);
  assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  assert.deepEqual(f.safety(), f.originalSafety);
  coldRead(f, renewed, 'OPERATION_REFUSED');
});

test('source identity, exact text and ingress domain cannot be replaced by an apparent locator', t => {
  const f = fixture(t), control = f.mount(), request = f.select(control);
  const sibling = f.select(control, 'synthetic-sibling');
  const before = f.store.snapshot(), head = f.vault.head;
  for (const candidate of [{ ...request, nativeId: 'https://synthetic.invalid/document' },
    { ...request, nativeId: 'missing-local-document.txt' }, { ...request, sourceRef: sibling.sourceRef },
    { ...request, sourceRef: { ...request.sourceRef, revision: request.sourceRef.revision + 1 } }])
    assert.throws(() => control.approveInference(candidate), refused('SOURCE_CHANGED'));
  assert.throws(() => control.approveInference({ ...request, exactText: EXACT + ' changed' }), refused('APPROVAL_MISMATCH'));
  assert.deepEqual(f.store.snapshot(), before); assert.deepEqual(f.vault.head, head);
  const inboxAuthority = Symbol('synthetic-existing-inbox-domain'), inboxControl = f.mount(f.config(), inboxAuthority);
  const inboxRef = inboxControl.admitSelected({ nativeId: 'inbox-only', exactText: EXACT }, inboxAuthority);
  const domainBefore = f.store.snapshot();
  assert.throws(() => inboxControl.approveInference({ ...request, nativeId: 'inbox-only', sourceRef: inboxRef }), refused('SOURCE_CHANGED'));
  assert.deepEqual(f.store.snapshot(), domainBefore);
  // Refusals must leave the real manual-domain event's original extraction available.
  assert.equal(control.approveInference(request).currentStatus, 'active');
  assert.deepEqual(f.safety(), f.originalSafety);
});

for (const change of ['correction', 'revocation'] as const)
test(`source ${change} defeats the old inference and cannot be undone by a cold reopen`, t => {
  const f = fixture(t), control = f.mount(), request = f.select(control), publication = control.approveInference(request);
  if (change === 'correction') {
    const updated = control.correctSource({ nativeId: request.nativeId, sourceRef: request.sourceRef,
      replacementText: 'SYNTHETIC corrected observation: no lamp was lit.' });
    assert.equal(updated.id, request.sourceRef.id); assert(updated.revision > request.sourceRef.revision);
  } else control.revokeSource({ nativeId: request.nativeId, sourceRef: request.sourceRef });
  assert.throws(() => control.approveInference(request), refused('CLOSED'));
  const fresh = f.mount(), current = f.store.scope(f.scope.id), before = f.store.snapshot();
  assert.equal(f.store.read(current, publication), null);
  assert.throws(() => fresh.approveInference(request), refused('SOURCE_CHANGED'));
  assert.deepEqual(f.store.search(current, 'SYNTHETIC', 20), []); assert.deepEqual(f.store.snapshot(), before);
  assert.deepEqual(f.safety(), f.originalSafety);
  coldRead(f, request, 'SOURCE_CHANGED');
});

for (const failure of ['lost-return', 'close-after-commit'] as const)
test(`a ${failure} after native publication preserves durable facts without republishing on reopen`, t => {
  const f = fixture(t), control = f.mount(), request = f.select(control), nativePublish = MemoryStore.prototype.publish;
  let entered = 0, committed: Receipt | undefined;
  const publish = t.mock.method(MemoryStore.prototype, 'publish', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['publish']>) {
    const actual = nativePublish.apply(this, args);
    committed = actual; entered++;
    if (failure === 'lost-return') throw new Error('SYNTHETIC_AFTER_REAL_PUBLICATION_COMMIT');
    control.close(); return actual;
  });
  try { assert.throws(() => control.approveInference(request), refused(failure === 'lost-return' ? 'OPERATION_REFUSED' : 'CLOSED')); }
  finally { publish.mock.restore(); }
  // These checks stay outside the injected method: a swallowed assertion cannot satisfy the test.
  assert.equal(entered, 1); assert(committed); assert.equal(committed.currentStatus, 'active');
  const found = f.store.search(f.scope, 'SYNTHETIC', 20); assert.equal(found.length, 1);
  const actual = { id: found[0]!.id, revision: found[0]!.revision }; assert.equal(actual.id, committed.id);
  const record = f.store.read(f.scope, actual); assert(record);
  assert.equal(record.kind, 'belief'); assert.equal(record.basis, 'inference'); assert.equal(record.statement, STATEMENT);
  assert.equal(record.validTo, request.validTo); assert.deepEqual(record.sourceRefs, [request.sourceRef]);
  assert.deepEqual(f.safety(), f.originalSafety);
  // An explicit fresh-process read may return the exact committed receipt; no second publish is allowed.
  coldRead(f, request, null, actual);
});

test('expiry reached after the real commit refuses success while retaining the committed receipt', t => {
  const f = fixture(t), control = f.mount(), request = { ...f.select(control), validTo: NOW + 1 };
  const nativePublish = MemoryStore.prototype.publish;
  let committed: Receipt | undefined, advanced = 0;
  const publish = t.mock.method(MemoryStore.prototype, 'publish', function(this: MemoryStore,
    ...args: Parameters<MemoryStore['publish']>) {
    committed = nativePublish.apply(this, args);
    f.advance(request.validTo); advanced++;
    return committed;
  });
  try {
    assert.throws(() => control.approveInference(request), refused('OPERATION_REFUSED'));
  } finally { publish.mock.restore(); }
  assert.equal(advanced, 1); assert(committed); assert.equal(committed.currentStatus, 'active');
  assert.throws(() => control.approveInference(request), refused('CLOSED'));
  const selected = f.store.beginSelectedExtraction(f.scope, request.sourceRef); assert('receipt' in selected);
  assert.equal(selected.receipt.id, committed.id, 'a failed post-commit check cannot refund or erase publication');
  assert.deepEqual(f.store.search(f.scope, 'SYNTHETIC', 20), []);
  assert.deepEqual(f.safety(), f.originalSafety);
  coldRead(f, { ...request, validTo: NOW + 10_000 }, 'OPERATION_REFUSED');
});
