import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, lstatSync, mkdtempSync, readFileSync, readdirSync, realpathSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, join, resolve } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import type { KeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredConfig } from '../src/anchored-vault.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { RunTicket, ScopeIdentity, SourceRef } from '../src/contracts.ts';
import { InteractionResources, RequestBudget } from '../src/interaction.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPrivateWorkingStateForRun } from '../src/private-working-state.ts';
import type { WorkingStateSelection, WorkingStateSlots } from '../src/private-working-state.ts';
import { createPublishedMemoryLiveChoiceHost } from '../src/published-memory-live-choice-host.ts';
import { MemoryStore } from '../src/store.ts';
import { inspectWorkingStateContinuation, retainWorkingStateContinuation } from '../src/working-state-continuation.ts';
import type { WorkingStateContinuationConfig, WorkingStateContinuationInspection, WorkingStateContinuationIssue } from '../src/working-state-continuation.ts';
import { publish } from './retrieval-fixtures.ts';

// Independent vertical scenarios designed from the controller's frozen continuation contract,
// against main 9f07cf74b797cc3ee85d51e077123e6241ed9bcc, before reading B's implementation/tests.
// Native children open actual encrypted vault files; no model, communication, corpus or deployment.
// Public entry types were then read from frozen B ffb9d37368bba597a1cdf907f0aa5ec617aa7bf7; author tests were not read.
const WHO: ScopeIdentity = { tenantId: 'synthetic-cold-continuation', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const ROLES = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const;
const BODIES = ROLES.map(role => `SYNTHETIC_CONTINUATION_PRIVATE_${role.toUpperCase()}`);
const PREFIX = 'working-state-continuation-cold-independent-';
const META_KEY = 'working-state-continuation:v1';
const CHILD_FLAG = '--cold-continuation-child';
const WALL = 100_000;
const MAX_CALLS = 2;
const ownFile = fileURLToPath(import.meta.url);
const repoRoot = fileURLToPath(new URL('../', import.meta.url));
const pointer = (ref: SourceRef): SourceRef => ({ id: ref.id, revision: ref.revision });
const digest = (bytes: string | Buffer) => createHash('sha256').update(bytes).digest('hex');
const blankSlots = (): WorkingStateSlots => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
const grant = (refs: readonly SourceRef[]) => ({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const,
  refs: refs.map(pointer), read: true as const, choiceUse: true as const });
type WireKeys = { version: 2; keyEpoch: number; storageDEK: string; ingressKey: string };
type AuthorityConfig = Parameters<typeof LocalSqliteAuthority.create>[0];
type DiskConfig = Omit<AnchoredConfig, 'authority' | 'keys'>;
type ChildInput = { protocol: 1; phase: 'reopen' | 'change' | 'changed' | 'restored';
  authority: AuthorityConfig; vault: DiskConfig; keys: WireKeys; parentPid: number;
  scopeId: string; oldRun: RunTicket; copiedSelection: WorkingStateSelection; slots: WorkingStateSlots;
  rootRefs: SourceRef[]; memoryRefs: SourceRef[]; cell: string };
type ChildReport = { phase: ChildInput['phase']; pid: number; parentPid: number; runtimeEpoch: number;
  ownerEpoch: number; cellSha256: string; tmpRoot: string; selectedRoles?: number; incompleteKind?: string;
  completeKind?: string; changedKind?: string; state?: string; rawCalls?: number };

function cell(store: MemoryStore): string {
  const bytes = store.snapshot(), db = new DatabaseSync(':memory:');
  try {
    db.deserialize(bytes);
    const rows = db.prepare('SELECT value FROM meta WHERE key=?').all(META_KEY);
    assert.equal(rows.length, 1, 'exactly one retained continuation cell');
    assert.equal(typeof rows[0]!.value, 'string');
    const value = rows[0]!.value as string;
    assert(Buffer.byteLength(value, 'utf8') <= 8192);
    return value;
  } finally { db.close(); bytes.fill(0); }
}
function checkCell(store: MemoryStore, scopeId: string, expectedSlots: WorkingStateSlots): string {
  const encoded = cell(store), parsed = JSON.parse(encoded), scope = store.scope(scopeId);
  assert.deepEqual(parsed, { version: 1, scope: { id: scope.id, ...WHO,
    generation: scope.generation, consentRevision: scope.consentRevision }, slots: expectedSlots });
  for (const body of BODIES) assert(!encoded.includes(body));
  for (const field of ['runtimeEpoch', 'artifactId', 'grant', 'capability', 'statement', 'pendingAction'])
    assert(!Object.hasOwn(parsed, field) && !Object.hasOwn(parsed.scope, field));
  return encoded;
}
function noContinuationPlaintext(directory: string): void {
  for (const name of readdirSync(directory)) {
    const file = join(directory, name), stat = lstatSync(file);
    assert(stat.isFile() && !stat.isSymbolicLink(), 'vault contains only its own regular files');
    const bytes = readFileSync(file);
    for (const text of [...BODIES, META_KEY]) assert(!bytes.includes(Buffer.from(text)), 'encrypted disk contains no raw continuation/body');
  }
}
function fixture(t: TestContext) {
  const parent = realpathSync(process.env.GALATEA_SYNTHETIC_TEST_ROOT ?? tmpdir());
  assert(!parent.toLowerCase().includes('onedrive'), 'synthetic runtime data stays outside OneDrive');
  const root = mkdtempSync(join(parent, PREFIX));
  t.diagnostic(`synthetic fixture: ${root}`);
  const keys = generateKeySet();
  const closers: Array<() => void> = [], failures: string[] = [];
  let passed = false, childSequence = 0;
  function close(): void {
    const errors: unknown[] = [];
    for (const closer of [...closers].reverse()) { try { closer(); } catch (error) { errors.push(error); } }
    if (errors.length) throw new AggregateError(errors, 'SYNTHETIC_HANDLES_NOT_CLOSED');
  }
  t.after(() => {
    let closeError: unknown;
    try { close(); } catch (error) { closeError = error; }
    keys.storageDEK.fill(0); keys.ingressKey.fill(0);
    if (passed && closeError === undefined) {
      // Only this successfully closed factory's direct child may be removed.
      const actual = realpathSync(root);
      assert.equal(dirname(actual), parent);
      assert.equal(resolve(actual), resolve(root));
      assert(basename(actual).startsWith(PREFIX) && !lstatSync(root).isSymbolicLink());
      rmSync(actual, { recursive: true });
    } else {
      writeFileSync(join(root, 'failure-index.json'), JSON.stringify({ test: t.name, root,
        disposition: 'PRESERVED_NOT_ACCEPTED', childLogs: failures, closed: closeError === undefined }, null, 2));
      t.diagnostic(`preserved failure evidence: ${join(root, 'failure-index.json')}`);
    }
    if (closeError !== undefined) throw closeError;
  });
  const authorityConfig: AuthorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-cold-authority',
    custodyDomain: 'synthetic-independent-custody' };
  const authority = LocalSqliteAuthority.create(authorityConfig);
  closers.push(() => authority.close());
  const disk: DiskConfig = { directory: join(root, 'vault'), vaultId: 'synthetic-cold-vault',
    identity: 'synthetic-cold-owner', storageDomain: 'synthetic-encrypted-storage' };
  const vault = AnchoredVault.create({ ...disk, authority, keys }, MAX_CALLS,
    { clock: { wall: () => WALL, monotonic: () => 1000 } });
  closers.push(() => vault.close());
  const store = vault.store, scope = store.ensureScope(WHO), rootRefs: SourceRef[] = [], memoryRefs: SourceRef[] = [];
  const slots = { ...blankSlots() };
  for (const [i, role] of ROLES.entries()) {
    const accepted = store.acceptEvent(store.scope(scope.id), { source: 'synthetic-cold-source', eventKey: role,
      evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report',
        selectedText: `SYNTHETIC_ANCESTOR_${role}`, occurredAt: null } });
    const rootRef = pointer(accepted), memoryRef = publish(store, store.scope(scope.id), [rootRef],
      { kind: 'claim', basis: 'self_report', statement: BODIES[i]!, validFrom: null, validTo: null });
    rootRefs.push(rootRef); memoryRefs.push(memoryRef); slots[role] = pointer(memoryRef);
  }
  const run = store.beginRun(store.scope(scope.id));
  function child(input: Omit<ChildInput, 'protocol' | 'authority' | 'vault' | 'keys' | 'parentPid'>,
    diskOverride: DiskConfig = disk, executable = process.execPath): ChildReport {
    const wireKeys: WireKeys = { version: 2, keyEpoch: keys.keyEpoch,
      storageDEK: Buffer.from(keys.storageDEK).toString('base64'), ingressKey: Buffer.from(keys.ingressKey).toString('base64') };
    const result = spawnSync(executable, [ownFile, CHILD_FLAG], { cwd: repoRoot, input: JSON.stringify({ protocol: 1,
      authority: authorityConfig, vault: diskOverride, keys: wireKeys, parentPid: process.pid, ...input }),
      encoding: 'utf8', timeout: 20_000, maxBuffer: 65_536, windowsHide: true,
      env: { ...process.env, TEMP: parent, TMP: parent, GALATEA_SYNTHETIC_TEST_ROOT: parent } });
    // Native launch failure can return undefined/null outputs despite the utf8 overload.
    // Keep all available text unchanged and record missingness before failure assertions.
    const stdout = result.stdout ?? '', stderr = result.stderr ?? '';
    const sequence = ++childSequence, stem = `${basename(root)}-child-${sequence}-${input.phase}`;
    const redact = (value: string) => value.replaceAll(wireKeys.storageDEK, '[SYNTHETIC_KEY_REDACTED]')
      .replaceAll(wireKeys.ingressKey, '[SYNTHETIC_KEY_REDACTED]');
    const stdoutPath = join(parent, `${stem}.stdout.txt`), stderrPath = join(parent, `${stem}.stderr.txt`);
    writeFileSync(stdoutPath, redact(stdout)); writeFileSync(stderrPath, redact(stderr));
    const exitPath = join(parent, `${stem}.exit.json`);
    writeFileSync(exitPath, JSON.stringify({ phase: input.phase, pid: result.pid, status: result.status,
      signal: result.signal, error: result.error === undefined ? null : { ...result.error,
        name: result.error.name, message: result.error.message, stack: result.error.stack ?? null }, stdoutPath, stderrPath,
      stdoutAvailable: result.stdout != null, stderrAvailable: result.stderr != null, outputWasNull: result.output === null,
      requestedTempRoot: parent, redacted: redact(stdout) !== stdout || redact(stderr) !== stderr }, null, 2));
    failures.push(exitPath);
    for (const key of [wireKeys.storageDEK, wireKeys.ingressKey]) {
      assert(!stdout.includes(key)); assert(!stderr.includes(key));
    }
    assert.equal(result.error, undefined, 'native child must launch and settle');
    assert.equal(result.signal, null);
    assert.equal(result.status, 0, `native child ${input.phase} failed: ${stderr}`);
    const report = JSON.parse(stdout) as ChildReport;
    assert.equal(report.phase, input.phase); assert(Number.isInteger(report.pid));
    assert.notEqual(report.pid, process.pid); assert.equal(report.parentPid, process.pid);
    assert.equal(realpathSync(report.tmpRoot), parent);
    return report;
  }
  return { root, authorityConfig, authority, disk, keys, vault, store, scope, slots, rootRefs, memoryRefs, run,
    close, child, childLogPaths: () => [...failures], track: (closer: () => void) => closers.push(closer), passed: () => { passed = true; } };
}
async function explicitlyReselect(vault: AnchoredVault, run: RunTicket, currentGrant: ReturnType<typeof grant>,
  slots: WorkingStateSlots, copiedSelection: WorkingStateSelection, inspection: unknown) {
  const pws = createPrivateWorkingStateForRun({ store: vault.store, run, identity: WHO, validateCurrent: context =>
    context.slots === null || ROLES.every(role => {
      const ref = context.slots![role];
      return ref === null || currentGrant.refs.some(allowed => allowed.id === ref.id && allowed.revision === ref.revision);
    }) });
  const service = createChatHttpService({ publicOrigin: 'https://synthetic-cold-continuation.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
    channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: () => WALL, monotonic: () => 1000 } });
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => 1000,
    readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const resources = new InteractionResources(new RequestBudget({ total: 2, hourly: 2, daily: 2 }, () => 1000));
  let rawCalls = 0;
  let host: ReturnType<typeof createPublishedMemoryLiveChoiceHost> | undefined;
  try {
    assert.throws(() => pws.read(copiedSelection), /WORKING_STATE_SELECTION_INVALID/);
    assert.throws(() => pws.read(inspection as WorkingStateSelection), /WORKING_STATE_SELECTION_INVALID/);
    const handle = pws.select(slots), view = pws.read(handle);
    for (const [i, role] of ROLES.entries()) {
      assert.deepEqual(pointer(view.slots[role]!.memory), slots[role]);
      assert.equal(view.slots[role]!.memory.statement, BODIES[i]);
    }
    host = createPublishedMemoryLiveChoiceHost({ vault, run, identity: WHO, service,
      route: { lease: 'synthetic-cold-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
        decide: true, takeInput: true, express: true }, contextGrant: currentGrant,
      raw: { generate() { rawCalls++; throw new Error('UNEXPECTED_AUTOMATIC_MODEL_CALL'); } },
      resources, memory, timeoutMs: 1000, clock: () => 1000 });
    const before = host.snapshot();
    assert.equal(before.state, 'AWAY');
    assert.equal(before.callsConsumed, 0); assert.equal(before.lastCycle, null);
    host.select(slots);
    await new Promise<void>(resolve => setImmediate(resolve));
    assert.deepEqual(host.snapshot(), before, 'explicit selection alone never starts a live choice');
    assert.equal(rawCalls, 0); assert.equal(resources.calls.active, false);
    assert.equal(vault.reserved, 0); assert.equal(vault.status.unknownRequests, 0);
    return { selectedRoles: ROLES.length, state: before.state, rawCalls };
  } finally { host?.close(); pws.close(); service.owner.close(); memory.close(); }
}

async function readChildInput(): Promise<ChildInput> {
  const chunks: Buffer[] = []; let length = 0;
  for await (const part of process.stdin) {
    const bytes = Buffer.isBuffer(part) ? part : Buffer.from(part);
    length += bytes.length; assert(length <= 32_768, 'bounded synthetic child input'); chunks.push(bytes);
  }
  const input = JSON.parse(Buffer.concat(chunks).toString('utf8')) as ChildInput;
  assert.equal(input.protocol, 1); assert.equal(input.parentPid, process.ppid);
  return input;
}
function needsReselect(result: WorkingStateContinuationInspection, expected: WorkingStateContinuationIssue[]): void {
  assert.equal(result.status, 'NEEDS_RESELECT');
  if (result.status !== 'NEEDS_RESELECT') assert.fail('expected incomplete data-only result');
  assert.deepEqual(Object.keys(result).sort(), ['asOf', 'roles', 'status']);
  const ordered = (roles: readonly WorkingStateContinuationIssue[]) => [...roles].sort((a, b) => a.role.localeCompare(b.role));
  assert.deepEqual(ordered(result.roles), ordered(expected));
  for (const role of result.roles) assert.deepEqual(Object.keys(role).sort(), ['reason', 'role']);
}
function ownerSelection(f: ReturnType<typeof fixture>) {
  const make = () => createPrivateWorkingStateForRun({ store: f.store, run: f.run, identity: WHO,
    validateCurrent: context => context.slots === null || ROLES.every(role => {
      const ref = context.slots![role];
      return ref === null || f.memoryRefs.some(allowed => allowed.id === ref.id && allowed.revision === ref.revision);
    }) });
  const original = make(), foreign = make(); f.track(() => original.close()); f.track(() => foreign.close());
  const handle = original.select(f.slots);
  assert.equal(original.read(handle).slots.goal!.memory.statement, BODIES[0]);
  // This is the actual live opaque object, in a different owner in the SAME process.
  assert.throws(() => foreign.read(handle), /WORKING_STATE_SELECTION_INVALID/);
  return { original, handle };
}
function retain(f: ReturnType<typeof fixture>): string {
  const config = { vault: f.vault, run: f.run, identity: WHO, contextGrant: grant(f.memoryRefs) };
  assert.equal(inspectWorkingStateContinuation(config).status, 'ABSENT');
  assert.equal(retainWorkingStateContinuation({ ...config, slots: f.slots }).status, 'RETAINED');
  assert.equal(retainWorkingStateContinuation({ ...config, slots: f.slots }).status, 'UNCHANGED');
  const sameEpochRun = f.store.beginRun(f.store.scope(f.scope.id));
  assert.equal(sameEpochRun.runtimeEpoch, f.run.runtimeEpoch, 'beginRun never simulates cold boot');
  f.store.validateRun(f.run);
  return checkCell(f.store, f.scope.id, f.slots);
}
function childRequest(f: ReturnType<typeof fixture>, retainedCell: string, handle: WorkingStateSelection,
  phase: ChildInput['phase']): Omit<ChildInput, 'protocol' | 'authority' | 'vault' | 'keys' | 'parentPid'> {
  // JSON carries only this representation; it cannot carry the parent's opaque object identity.
  return { phase, scopeId: f.scope.id, oldRun: { ...f.run }, copiedSelection: structuredClone(handle),
    slots: f.slots, rootRefs: f.rootRefs, memoryRefs: f.memoryRefs, cell: retainedCell };
}
async function runColdChild(): Promise<ChildReport> {
  const input = await readChildInput();
  const keys: KeySet = { version: 2, keyEpoch: input.keys.keyEpoch,
    storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
  const authority = LocalSqliteAuthority.open(input.authority);
  let vault: AnchoredVault | undefined;
  try {
    vault = AnchoredVault.open({ ...input.vault, authority, keys }, MAX_CALLS,
      { clock: { wall: () => WALL, monotonic: () => 1000 } });
    const store = vault.store, scope = store.scope(input.scopeId), runtimeEpoch = scope.runtimeEpoch;
    if (input.phase === 'changed') assert(runtimeEpoch > input.oldRun.runtimeEpoch + 1);
    else assert.equal(runtimeEpoch, input.oldRun.runtimeEpoch + 1, 'actual cold boot advances the scope epoch once');
    assert.throws(() => store.validateRun(input.oldRun), /STALE_RUN/);
    const run = store.beginRun(scope);
    assert.equal(run.runtimeEpoch, runtimeEpoch); assert.equal(store.scope(scope.id).runtimeEpoch, runtimeEpoch);
    assert.equal(checkCell(store, scope.id, input.slots), input.cell, 'cold open preserves exact retained cell bytes');
    const contextGrant = grant(input.memoryRefs), config = { vault, run, identity: WHO, contextGrant };
    assert.throws(() => inspectWorkingStateContinuation({ vault, run, identity: WHO } as WorkingStateContinuationConfig), /INVALID_INPUT/);
    assert.deepEqual(inspectWorkingStateContinuation({ ...config, run: input.oldRun }),
      { status: 'REFUSED', asOf: WALL, reason: 'RUN_UNAVAILABLE' });
    const none = inspectWorkingStateContinuation({ ...config, contextGrant: grant([]) });
    needsReselect(none, ROLES.map(role => ({ role, reason: 'NOT_GRANTED' })));
    const report: ChildReport = { phase: input.phase, pid: process.pid, parentPid: process.ppid,
      runtimeEpoch, ownerEpoch: vault.head.ownerEpoch, cellSha256: digest(input.cell), tmpRoot: tmpdir() };
    if (input.phase === 'changed') {
      const changed = inspectWorkingStateContinuation(config);
      needsReselect(changed, [{ role: 'goal', reason: 'SOURCE_UNAVAILABLE' },
        { role: 'adoptedConclusion', reason: 'SOURCE_UNAVAILABLE' }]);
      report.changedKind = changed.status;
    } else {
      const partial = inspectWorkingStateContinuation({ ...config, contextGrant: grant(input.memoryRefs.slice(1)) });
      needsReselect(partial, [{ role: 'goal', reason: 'NOT_GRANTED' }]); report.incompleteKind = partial.status;
      const complete = inspectWorkingStateContinuation(config);
      assert.equal(complete.status, 'RESELECTABLE');
      if (complete.status !== 'RESELECTABLE') assert.fail('fresh complete grant must expose all retained roles');
      assert.deepEqual(Object.keys(complete).sort(), ['asOf', 'slots', 'status']);
      assert.deepEqual(complete.slots, input.slots); report.completeKind = complete.status;
      Object.assign(report, await explicitlyReselect(vault, run, contextGrant, complete.slots, input.copiedSelection, complete));
      if (input.phase === 'change') {
        const corrected = store.reviseEvent(store.scope(scope.id), input.rootRefs[0]!, {
          speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report',
          selectedText: 'SYNTHETIC_CORRECTED_ANCESTOR', occurredAt: null });
        const replacement = publish(store, store.scope(scope.id), [corrected], { kind: 'claim', basis: 'self_report',
          statement: 'SYNTHETIC_REPLACEMENT_REQUIRES_NEW_EXPLICIT_INTENT', validFrom: null, validTo: null });
        store.revoke(store.scope(scope.id), input.rootRefs[1]!);
        const current = store.beginRun(store.scope(scope.id));
        const changed = inspectWorkingStateContinuation({ ...config, run: current });
        needsReselect(changed, [{ role: 'goal', reason: 'SOURCE_UNAVAILABLE' },
          { role: 'adoptedConclusion', reason: 'SOURCE_UNAVAILABLE' }]);
        const replacementGrant = grant([replacement, ...input.memoryRefs.slice(1)]);
        // The complete grant gate precedes source reads. With this missing old goal,
        // only NOT_GRANTED is reported; the full-grant check above proves both unavailable sources.
        needsReselect(inspectWorkingStateContinuation({ ...config, run: current, contextGrant: replacementGrant }),
          [{ role: 'goal', reason: 'NOT_GRANTED' }]);
        report.changedKind = changed.status;
      }
    }
    assert.equal(checkCell(store, scope.id, input.slots), input.cell, 'inspection/correction/revocation never rewrite intent');
    assert.equal(vault.reserved, 0); assert.equal(vault.status.unknownRequests, 0);
    return report;
  } finally { vault?.close(); authority.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0); }
}

if (process.argv[2] === CHILD_FLAG) {
  try { process.stdout.write(JSON.stringify(await runColdChild()) + '\n'); }
  catch (error) { process.stderr.write(String(error instanceof Error ? error.stack : error) + '\n'); process.exitCode = 1; }
} else {
  test('native ENOENT launch preserves its error and output index before the child assertion', t => {
    const f = fixture(t), missingExecutable = join(f.root, 'synthetic-executable-does-not-exist.exe');
    assert.equal(existsSync(missingExecutable), false);
    const input = childRequest(f, '', { version: 1 }, 'reopen');
    assert.throws(() => f.child(input, f.disk, missingExecutable), (error: unknown) =>
      error instanceof Error && error.name === 'AssertionError' && error.message.includes('native child must launch and settle'));
    const paths = f.childLogPaths();
    assert.equal(paths.length, 1, 'one native attempt, indexed before refusal; no automatic retry');
    const recorded = JSON.parse(readFileSync(paths[0]!, 'utf8'));
    assert.equal(recorded.error.code, 'ENOENT'); assert.equal(recorded.error.path, missingExecutable);
    assert.match(recorded.error.message, /ENOENT/); assert.equal(recorded.status, null); assert.equal(recorded.signal, null);
    assert.equal(recorded.stdoutAvailable, false); assert.equal(recorded.stderrAvailable, false);
    assert.equal(recorded.outputWasNull, true); assert.equal(recorded.redacted, false);
    assert.equal(readFileSync(recorded.stdoutPath).length, 0); assert.equal(readFileSync(recorded.stderrPath).length, 0);
    f.close();
    // Deliberately retain the expected native failure fixture/index, even though this regression passes.
    t.diagnostic(`expected native ENOENT preserved: ${paths[0]}`);
  });

  test('encrypted continuation crosses a native cold process only as intent; current grant and new explicit selection are required', t => {
    const f = fixture(t), { original, handle } = ownerSelection(f), retainedCell = retain(f);
    const input = childRequest(f, retainedCell, handle, 'reopen');
    f.close();
    assert.throws(() => original.read(handle), /WORKING_STATE_CLOSED/, 'the real old owner and its original handle stay closed');
    noContinuationPlaintext(f.disk.directory);
    const reopened = f.child(input);
    assert.equal(reopened.runtimeEpoch, f.run.runtimeEpoch + 1);
    assert.equal(reopened.cellSha256, digest(retainedCell)); assert.equal(reopened.completeKind, 'RESELECTABLE');
    assert.equal(reopened.incompleteKind, 'NEEDS_RESELECT'); assert.equal(reopened.selectedRoles, 4);
    assert.equal(reopened.state, 'AWAY'); assert.equal(reopened.rawCalls, 0);
    f.passed();
  });

  test('one persisted intention survives limited grant, source correction and revocation without partial slots or automatic replacement', t => {
    const f = fixture(t), { handle } = ownerSelection(f), retainedCell = retain(f);
    const changeInput = childRequest(f, retainedCell, handle, 'change');
    const changedInput = childRequest(f, retainedCell, handle, 'changed');
    f.close();
    const change = f.child(changeInput);
    assert.equal(change.incompleteKind, 'NEEDS_RESELECT'); assert.equal(change.completeKind, 'RESELECTABLE');
    assert.equal(change.changedKind, 'NEEDS_RESELECT');
    const changed = f.child(changedInput);
    assert.equal(changed.changedKind, 'NEEDS_RESELECT'); assert.equal(changed.cellSha256, digest(retainedCell));
    assert(changed.runtimeEpoch > change.runtimeEpoch);
    f.passed();
  });

  test('existing anchored backup restores the continuation into a new owner while fencing its old source', t => {
    const f = fixture(t), { handle } = ownerSelection(f), retainedCell = retain(f);
    const backupDirectory = join(f.root, 'backup'), targetDirectory = join(f.root, 'restored');
    const backup = f.vault.exportBackup(backupDirectory);
    const receipt = AnchoredVault.restoreBackup({ backupDirectory, targetDirectory, storageDomain: f.disk.storageDomain,
      authority: f.authority, keys: f.keys, maxCalls: MAX_CALLS, operationId: 'synthetic-continuation-restore-once' });
    assert.deepEqual(receipt.oldHead, backup.head); assert.equal(receipt.newHead.ownerEpoch, backup.head.ownerEpoch + 1);
    assert.throws(() => f.store.validateRun(f.run), /ANCHOR_FENCED/);
    const input = childRequest(f, retainedCell, handle, 'restored');
    f.close();
    const authority = LocalSqliteAuthority.open(f.authorityConfig);
    try { assert.throws(() => AnchoredVault.open({ ...f.disk, authority, keys: f.keys }, MAX_CALLS), /ANCHOR_FENCED/); }
    finally { authority.close(); }
    noContinuationPlaintext(targetDirectory);
    const restored = f.child(input, { ...f.disk, directory: targetDirectory });
    assert.equal(restored.ownerEpoch, receipt.newHead.ownerEpoch); assert.equal(restored.cellSha256, digest(retainedCell));
    assert.equal(restored.completeKind, 'RESELECTABLE'); assert.equal(restored.state, 'AWAY'); assert.equal(restored.rawCalls, 0);
    f.passed();
  });
}