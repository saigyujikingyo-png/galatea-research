import assert from 'node:assert/strict';
import { execFile } from 'node:child_process';
import { mkdirSync, mkdtempSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { AuxiliarySevenInputError, runAuxiliarySevenOnce } from '../research/synthetic-cap-feasibility/auxiliary-driver.ts';
import type { AuxiliarySevenInput } from '../research/synthetic-cap-feasibility/auxiliary-driver.ts';
import { createSyntheticAuxiliaryFixture } from '../scripts/synthetic-auxiliary-seven.ts';
import { readNativeConsiderObservation, readNativeSevenOpportunityObservation } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';

const script = fileURLToPath(new URL('../scripts/synthetic-auxiliary-seven.ts', import.meta.url));
const enter = JSON.stringify({ version: 1, choice: 'ENTER' });
const seven = JSON.stringify({ version: 1, option: 'SPEAK', text: 'New driver test response.' });
function cli(args: string[], root: string) {
  return new Promise<{ code: number | string | null | undefined; signal: string | undefined; stdout: string; stderr: string }>(done => {
    execFile(process.execPath, [script, ...args], { windowsHide: true, timeout: 20_000, maxBuffer: 1_048_576,
      env: { ...(process.env.SystemRoot ? { SystemRoot: process.env.SystemRoot } : {}), TEMP: root, TMP: root, TMPDIR: root } },
    (error, stdout, stderr) => done({ code: error === null ? 0 : error.code, signal: error?.signal ?? undefined, stdout, stderr }));
  });
}
async function fixture(t: TestContext) {
  const f = await createSyntheticAuxiliaryFixture(256);
  t.diagnostic('SYNTHETIC_ROOT=' + f.directory);
  t.after(async () => {
    const cleanup = await f.cleanup();
    assert.equal(cleanup.closeCode, null);
    assert.equal(cleanup.physicalPendingAfterCleanup, false);
    assert.equal(cleanup.ownedClientRequestsAfterCleanup, 0);
  });
  return f;
}
type EntryOverrides = Partial<Pick<TextInstance, 'select' | 'considerObserved' | 'considerSevenObserved'>>;
function view(instance: TextInstance, overrides: EntryOverrides): TextInstance {
  const wrapped: TextInstance = { ...instance,
    snapshot: () => instance.snapshot(), select: slots => instance.select(slots),
    considerObserved: request => instance.considerObserved(request),
    considerSevenObserved: (request, intent, selected) => instance.considerSevenObserved(request, intent, selected),
    ...overrides,
  };
  return Object.freeze(wrapped);
}

test('independent CLI runs one pair, shares cap, emits reader copies and preserves missing usage', { timeout: 30_000 }, async t => {
  const root = mkdtempSync(join(tmpdir(), 'auxiliary-driver-cli-')); t.diagnostic('CLI_TEMP=' + root);
  const run = await cli(['--run', '--cap', '512'], root);
  t.diagnostic(JSON.stringify({ code: run.code ?? null, signal: run.signal ?? null, stdout: run.stdout, stderr: run.stderr }));
  assert.equal(run.code, 0, run.stdout + '\n' + run.stderr); assert.equal(run.signal, undefined);
  assert(Buffer.byteLength(run.stdout) <= 524_288);
  const output = JSON.parse(run.stdout);
  assert.equal(output.code, 'PAIR_OBSERVED'); assert.equal(output.opportunityCountN0, 1);
  assert.equal(output.phasesAreSeparateSamples, false); assert.equal(output.capApplication, 'SAME_FIXED_CAP_BOTH_PHASES');
  assert.equal(output.causalClaim, 'NOT_EVALUATED'); assert.equal(output.fetchInvocations, 2);
  assert.equal(output.pair.eligible, true); assert.equal(output.pair.eligibility, 'ELIGIBLE');
  const auxiliary = output.pair.auxiliary, target = output.pair.target;
  assert.equal(auxiliary.representation, 'ORIGINAL_READER_SNAPSHOT_COPY');
  assert.equal(target.representation, 'ORIGINAL_READER_SNAPSHOT_COPY');
  assert.equal(auxiliary.snapshot.nativeResult.choice, 'ENTER');
  assert.equal(target.snapshot.nativeResult.kind, 'SELECTED');
  assert.equal(auxiliary.snapshot.raw.actualMaxTokens, 512); assert.equal(target.snapshot.raw.actualMaxTokens, 512);
  assert.equal(auxiliary.snapshot.nativeRequestId, output.input.auxiliaryRequestId);
  assert.equal(target.snapshot.intent.nativeRequestId, output.input.targetIntent.nativeRequestId);
  assert.notEqual(output.input.auxiliaryRequestId, output.input.targetIntent.nativeRequestId);
  assert.equal(auxiliary.snapshot.source.instanceId, target.snapshot.source.instanceId);
  assert.deepEqual(output.pair.usage.promptTokens, { knownSubtotal: 22, coverage: { knownStages: 2, invokedStages: 2 } });
  for (const field of ['completionTokens', 'totalTokens'])
    assert.deepEqual(output.pair.usage[field], { knownSubtotal: null, coverage: { knownStages: 0, invokedStages: 2 } });
  assert.equal(output.cleanup.physicalPendingAfterCleanup, false);
  assert.equal(output.cleanup.ownedClientRequestsAfterCleanup, 0);
  assert.equal(readNativeConsiderObservation(auxiliary.snapshot), null);
  assert.equal(readNativeSevenOpportunityObservation(target.snapshot), null);
  assert.equal(readdirSync(root).length, 1); // Retained native fixture, not an extra opportunity ledger.
});

test('CLI maxCalls=1 still reaches the native target gate and preserves its UNKNOWN', { timeout: 30_000 }, async t => {
  const root = mkdtempSync(join(tmpdir(), 'auxiliary-driver-budget-')); t.diagnostic('CLI_TEMP=' + root);
  const run = await cli(['--run', '--cap', '256', '--max-calls', '1'], root);
  t.diagnostic(JSON.stringify({ code: run.code ?? null, signal: run.signal ?? null, stdout: run.stdout, stderr: run.stderr }));
  assert.equal(run.code, 0, run.stdout + '\n' + run.stderr);
  const output = JSON.parse(run.stdout), target = output.pair.target;
  assert.equal(output.pair.eligible, true); assert.equal(target.invoked, true);
  assert.equal(output.fetchInvocations, 1); assert.equal(target.snapshot.rawBinding, 'BOUND');
  assert.equal(target.snapshot.raw.sendGate, 'REJECTED'); assert.equal(target.snapshot.raw.postInvocationCount, 0);
  assert.equal(target.snapshot.nativeResult.kind, 'UNKNOWN');
  assert.equal(target.snapshot.durableReservedForRequest, 'UNKNOWN');
  assert.equal(target.snapshot.callsConsumedBefore, 1); assert.equal(target.snapshot.callsConsumedAfter, 1);
});

test('CLI rejects parameters before creating a runtime fixture or invoking a native entry', { timeout: 30_000 }, async t => {
  const root = mkdtempSync(join(tmpdir(), 'auxiliary-driver-args-'));
  for (const args of [['--cap', '256'], ['--run', '--cap', '255'], ['--run', '--cap', '256', '--max-calls', '3'],
    ['--run', '--cap', '256', '--endpoint', 'http://127.0.0.1:9/'], ['--child']]) {
    const run = await cli(args, root);
    t.diagnostic(JSON.stringify({ code: run.code ?? null, signal: run.signal ?? null, stdout: run.stdout, stderr: run.stderr }));
    assert.equal(run.code, 2, run.stdout + '\n' + run.stderr); assert.equal(JSON.parse(run.stdout).execution, 'NOT_RUN');
    assert.deepEqual(readdirSync(root), []);
  }
});

test('CLI runtime admission refusal retains the predeclared opportunity without creating a fixture', { timeout: 30_000 }, async t => {
  // The external tester supplies fresh TEMP/TMP. This is an owned empty lookalike, never a real OneDrive/source directory.
  const root = mkdtempSync(join(tmpdir(), 'auxiliary-driver-path-')), deniedTemp = join(root, 'OneDrive');
  mkdirSync(deniedTemp, { mode: 0o700 }); t.diagnostic('CLI_TEMP=' + deniedTemp);
  const run = await cli(['--run', '--cap', '256'], deniedTemp);
  t.diagnostic(JSON.stringify({ code: run.code ?? null, signal: run.signal ?? null, stdout: run.stdout, stderr: run.stderr }));
  assert.equal(run.code, 1, run.stdout + '\n' + run.stderr);
  const output = JSON.parse(run.stdout);
  assert.equal(output.code, 'RUNTIME_PATH_DENIED'); assert.equal(output.opportunityCountN0, 1);
  assert.equal(output.fixtureDirectory, null); assert.equal(output.fetchInvocations, null);
  assert.equal(output.pair, null); assert.equal(output.cleanup, null);
  assert.deepEqual(readdirSync(deniedTemp), []);
});

function declaredInput(): AuxiliarySevenInput {
  return { auxiliaryRequestId: 'new-aux', targetIntent: {
    planId: 'scap-' + '1'.repeat(64), protocolSha256: '2'.repeat(64), datasetSha256: '3'.repeat(64),
    opportunityId: 'op-' + '4'.repeat(64), promptId: 'new-driver-input', languageId: 'en', promptSha256: '5'.repeat(64),
    capId: 'cap256', maxTokens: 256, nativeRequestId: 'new-target',
  }, selectedInbox: { clientMessageId: 'message-new',
    scope: { tenantId: 'tenant', subjectId: 'subject', personaId: 'persona', relationshipId: 'relationship',
      scopeId: 'scope', generation: 1, consentRevision: 1 },
    source: { senderId: 'sender', channelId: 'channel', serverEpoch: 'epoch', sessionRef: 'session' },
  } };
}
test('closed own-data validation rejects getters and proxies with zero caller/native callbacks', async () => {
  let callbacks = 0;
  const trap = () => { callbacks++; throw new Error('MUST_NOT_RUN'); };
  const instance = new Proxy({} as TextInstance, { get: trap });
  const valid = declaredInput();
  const accessor = (value: object, key: string) => Object.defineProperty({ ...value }, key, { enumerable: true, get: trap });
  const proxy = (value: object) => new Proxy(value, { get: trap, ownKeys: trap, getPrototypeOf: trap });
  const bad: unknown[] = [proxy(valid), accessor(valid, 'auxiliaryRequestId'), { ...valid, extra: true },
    { ...valid, auxiliaryRequestId: valid.targetIntent.nativeRequestId },
    { ...valid, targetIntent: proxy(valid.targetIntent) }, { ...valid, targetIntent: accessor(valid.targetIntent, 'maxTokens') },
    { ...valid, targetIntent: { ...valid.targetIntent, maxTokens: new Number(256) } },
    { ...valid, selectedInbox: proxy(valid.selectedInbox) },
    { ...valid, selectedInbox: { ...valid.selectedInbox, scope: accessor(valid.selectedInbox.scope, 'generation') } },
    { ...valid, selectedInbox: { ...valid.selectedInbox, source: proxy(valid.selectedInbox.source) } },
    { ...valid, selectedInbox: accessor(valid.selectedInbox, 'clientMessageId') }];
  for (const input of bad) await assert.rejects(runAuxiliarySevenOnce(instance, input as AuxiliarySevenInput),
    error => error instanceof AuxiliarySevenInputError && error.code === 'AUXILIARY_SEVEN_INPUT');
  assert.equal(callbacks, 0);
});

test('auxiliary await cannot change the pre-callback copy of either ID, intent or nested inbox identity', async t => {
  const f = await fixture(t), held = f.model.hold(enter); f.model.answer(seven);
  const input = { auxiliaryRequestId: ` ${f.input.auxiliaryRequestId} ordinary ID `, targetIntent: { ...f.input.targetIntent },
    selectedInbox: { scope: { ...f.input.selectedInbox.scope }, source: { ...f.input.selectedInbox.source },
      clientMessageId: f.input.selectedInbox.clientMessageId } };
  const expected = JSON.parse(JSON.stringify(input)) as AuxiliarySevenInput;
  const running = runAuxiliarySevenOnce(f.instance, input);
  await held.entered;
  input.auxiliaryRequestId = 'mutated-aux';
  Object.assign(input.targetIntent, { planId: 'changed', protocolSha256: 'changed', datasetSha256: 'changed',
    opportunityId: 'changed', promptId: 'changed', languageId: 'ja', promptSha256: 'changed', capId: 'cap1024', maxTokens: 1024,
    nativeRequestId: 'mutated-target' });
  Object.assign(input.selectedInbox.scope, { tenantId: 'changed', subjectId: 'changed', personaId: 'changed', relationshipId: 'changed',
    scopeId: 'changed', generation: 99, consentRevision: 99 });
  Object.assign(input.selectedInbox.source, { senderId: 'changed', channelId: 'changed', serverEpoch: 'changed', sessionRef: 'changed' });
  input.selectedInbox.clientMessageId = 'changed';
  input.targetIntent = { ...expected.targetIntent, nativeRequestId: 'replacement-target' };
  input.selectedInbox = { scope: { ...expected.selectedInbox.scope }, source: { ...expected.selectedInbox.source }, clientMessageId: 'replacement' };
  assert.equal(Object.isFrozen(input), false); assert.equal(Object.isFrozen(input.targetIntent), false);
  held.release();
  const result = await running;
  assert.equal(result.auxiliarySnapshot?.nativeRequestId, expected.auxiliaryRequestId);
  assert.equal(result.eligible, true); assert.equal(result.targetInvoked, true); assert.equal(result.targetErrorPhase, null);
  const actualIntent = result.targetSnapshot?.intent; assert(actualIntent);
  assert.deepEqual({ ...actualIntent }, expected.targetIntent);
  assert.deepEqual(result.targetSnapshot?.source.selectedInbox, expected.selectedInbox);
  assert.equal(result.targetSnapshot?.association, 'BOUND'); assert.equal(f.model.fetchCount(), 2);
});

test('native auxiliary request mismatch stops without replacing the original observation', async t => {
  const f = await fixture(t); f.model.answer(enter);
  const result = await runAuxiliarySevenOnce(view(f.instance, {
    considerObserved: request => f.instance.considerObserved({ ...request, requestId: 'different-original-request' }),
  }), f.input);
  assert.equal(result.auxiliaryInvoked, true); assert.equal(result.auxiliaryErrorPhase, null);
  assert.equal(result.auxiliaryObservationIssue, 'REQUEST_ID_MISMATCH');
  assert.equal(result.auxiliarySnapshot?.nativeRequestId, 'different-original-request');
  assert.equal(readNativeConsiderObservation(result.auxiliaryObservation), result.auxiliarySnapshot);
  assert.equal(result.targetInvoked, false); assert.equal(result.eligibility, 'UNKNOWN');
  assert.equal(f.model.fetchCount(), 1);
});

test('target selection exception retains eligibility but never marks the target invoked', async t => {
  const f = await fixture(t), original = new Error('SYNTHETIC_TARGET_SELECTION'); f.model.answer(enter);
  let selections = 0;
  const result = await runAuxiliarySevenOnce(view(f.instance, { select(slots) {
    if (++selections === 2) throw original;
    return f.instance.select(slots);
  } }), f.input);
  assert.equal(result.eligible, true); assert.equal(result.eligibility, 'ELIGIBLE');
  assert.equal(result.targetInvoked, false); assert.equal(result.targetError, original);
  assert.equal(result.targetErrorPhase, 'SELECTION'); assert.equal(result.targetObservation, null);
  assert.equal(selections, 2); assert.equal(f.model.fetchCount(), 1);
});

test('an entered target interface that throws is invoked, without inventing a native observation', async t => {
  const f = await fixture(t), original = new Error('SYNTHETIC_TARGET_ENTRY'); f.model.answer(enter);
  let entries = 0;
  // This wrapper proves only orchestration/exception accounting. It does not mint a native handle.
  const result = await runAuxiliarySevenOnce(view(f.instance, { async considerSevenObserved() {
    entries++; throw original;
  } }), f.input);
  assert.equal(result.eligible, true); assert.equal(result.targetInvoked, true);
  assert.equal(result.targetError, original); assert.equal(result.targetErrorPhase, 'CALL');
  assert.equal(result.targetObservation, null); assert.equal(result.targetSnapshot, null);
  assert.equal(entries, 1); assert.equal(f.model.fetchCount(), 1);
});

test('close after original target entry preserves HOST_RETURN and late cleanup cannot issue a third call', { timeout: 15_000 }, async t => {
  const f = await fixture(t); f.model.answer(enter); const held = f.model.hold(seven);
  const running = runAuxiliarySevenOnce(f.instance, f.input);
  await held.entered;
  const closing = f.instance.close(); // Native close/fence comes before releasing the owned hold.
  const result = await running; await closing;
  assert.equal(result.eligible, true); assert.equal(result.targetInvoked, true); assert.equal(result.targetErrorPhase, null);
  const snapshot = result.targetSnapshot; assert(snapshot);
  assert.equal(snapshot.asOf, 'HOST_RETURN'); assert.equal(snapshot.nativeResult.kind, 'UNKNOWN');
  if (snapshot.nativeResult.kind === 'UNKNOWN') assert.equal(snapshot.nativeResult.code, 'CLOSED');
  assert.equal(snapshot.physicalPendingAtHostReturn, true);
  const captured = JSON.stringify(snapshot);
  const cleanup = await f.cleanup();
  assert.equal(cleanup.physicalPendingAfterCleanup, false);
  assert.equal(JSON.stringify(snapshot), captured);
  assert.equal(readNativeSevenOpportunityObservation(result.targetObservation), snapshot);
  assert.equal(f.model.fetchCount(), 2);
});
