import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { connect, createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { KeySet } from '../../src/anchored-codec.ts';
import type { SourceRef } from '../../src/contracts.ts';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import { PublishedMemoryLiveChoiceHostError } from '../../src/published-memory-live-choice-host.ts';
import type { RawTextPort } from '../../src/raw-text-http.ts';
import { launchTextInstance } from '../../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceConfig } from '../../src/text-instance-launcher.ts';
// Reuse only the public TEST-ONLY TLS material and small, stateless synthetic helpers.
import { admission, CERT, KEY, FINGERPRINT, decision, emptySlots, encodeKeys } from './text-instance-launcher-child.ts';
export { admission, CERT, FINGERPRINT, decision, emptySlots, encodeKeys };

export const V1 = 'SYNTHETIC_V1_AMBER_CIRRUS';
export const V2 = 'SYNTHETIC_V2_VIOLET_DELTA';
export const NATIVE_ID = 'independent-synthetic-quotation';
export const ENTER_ID = 'independent-enter';
export const PUBLIC_ID = 'independent-public-R';
export const V2_CHOICE_ID = 'independent-new-grant-v2';
const MAX_CALLS = 8;

export async function deadline<T>(work: Promise<T>, code: string, milliseconds = 5000): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([work, new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(code)), milliseconds);
    })]);
  } finally { clearTimeout(timer); }
}

export async function until(predicate: () => boolean, code: string): Promise<void> {
  const end = performance.now() + 5000;
  while (!predicate()) {
    assert(performance.now() < end, code);
    await new Promise<void>(resolve => setTimeout(resolve, 10));
  }
}

export function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), 'text-instance-independent-'));
  assert(!root.toLowerCase().includes('onedrive'), 'SYNTHETIC_RUNTIME_OUTSIDE_ONEDRIVE');
  return root;
}

const authorityConfig = (root: string) => ({ directory: join(root, 'authority'),
  authorityId: 'independent-synthetic-authority', custodyDomain: 'independent-synthetic-custody' });
// Only the independently provisioned custody anchor is made outside launchTextInstance.
export function provision(root: string): void { LocalSqliteAuthority.create(authorityConfig(root)).close(); }

export async function freePort(): Promise<number> {
  const server = createServer();
  try {
    await deadline(new Promise<void>((resolve, reject) => {
      server.once('error', reject); server.listen(0, '127.0.0.1', resolve);
    }), 'PORT_ALLOCATION_DEADLINE');
    return (server.address() as AddressInfo).port;
  } finally {
    await deadline(new Promise<void>((resolve, reject) => {
      server.close(error => error ? reject(error) : resolve());
    }), 'PORT_ALLOCATION_CLOSE_DEADLINE');
  }
}

export async function portClosed(port: number): Promise<void> {
  const socket = connect({ host: '127.0.0.1', port });
  const closed = new Promise<void>(resolve => socket.once('close', () => resolve()));
  try {
    const outcome = await deadline(new Promise<string>(resolve => {
      socket.once('connect', () => resolve('STILL_LISTENING'));
      socket.once('error', (error: NodeJS.ErrnoException) => resolve(error.code ?? 'UNKNOWN_SOCKET_ERROR'));
    }), 'PORT_CLOSURE_DEADLINE', 2000);
    assert.equal(outcome, 'ECONNREFUSED');
  } finally {
    socket.destroy();
    await deadline(closed, 'PROBE_CONNECTION_CLOSE_DEADLINE', 2000);
  }
}

export async function closeInstance(instance: TextInstance, port: number): Promise<void> {
  const report = await deadline(instance.close(), 'LAUNCHER_CLOSE_DEADLINE');
  assert.equal(report.physicalPendingAtClose, false);
  assert.equal(report.live.state, 'CLOSED');
  assert.equal(report.live.actualPending, false);
  assert.equal(instance.snapshot().state, 'CLOSED');
  await portClosed(port);
}

/** A native Promise settles on a later turn; both raw settlement and host permit release are observed. */
export function syntheticRaw(answers: readonly string[] = []) {
  type Request = Parameters<RawTextPort['generate']>[0];
  const calls: { requestId: string; prompt: string }[] = [], gates: boolean[] = [];
  let settled = 0;
  const raw: RawTextPort = Object.freeze({ generate(request: Request): Promise<string> {
    const answer = answers[calls.length];
    calls.push({ requestId: request.requestId, prompt: JSON.stringify(request.messages) });
    const allowed = request.validateBeforeSend() === true;
    gates.push(allowed);
    return Object.freeze(new Promise<string>((resolve, reject) => {
      setImmediate(() => {
        settled++;
        if (!allowed || answer === undefined) reject(new Error('UNEXPECTED_SYNTHETIC_RAW'));
        else resolve(answer);
      });
    }));
  } });
  return { raw, calls, gates, get settled() { return settled; } };
}

export function configFor(input: { mode: 'create' | 'open'; root: string; keys: KeySet; scopeId: string | null;
  port: number; raw: RawTextPort; memory: ReturnType<typeof admission>; refs?: SourceRef[] }): TextInstanceConfig {
  return {
    mode: input.mode, authority: authorityConfig(input.root),
    vault: { directory: join(input.root, 'vault'), vaultId: 'independent-synthetic-vault',
      identity: 'independent-synthetic-identity', storageDomain: 'independent-synthetic-storage', keys: input.keys, maxCalls: MAX_CALLS },
    scope: { scopeId: input.scopeId, identity: { tenantId: 'independent-synthetic-tenant', subjectId: 'independent-subject',
      personaId: 'independent-persona', relationshipId: 'independent-relationship' } },
    contact: { publicOrigin: `https://localhost:${input.port}`, sender: { id: 'independent-sender', displayName: 'Synthetic sender' },
      channel: { id: 'independent-channel', displayName: 'Synthetic channel' }, routeLease: 'independent-route', takeInput: false },
    tls: { key: KEY, cert: CERT, host: '127.0.0.1', port: input.port },
    quotation: { namespace: 'independent-synthetic-quotes', speakerId: 'independent-external-speaker',
      permissions: { admit: true, publishQuote: true, recall: true, correct: true, revoke: true } },
    choice: { refs: input.refs ?? [], disclosure: 'NONE', timeoutMs: 5000, hourly: MAX_CALLS, daily: MAX_CALLS },
    raw: input.raw, memory: input.memory,
  };
}

export function selectionRefused(action: () => unknown): void {
  assert.throws(action, (error: unknown) => error instanceof PublishedMemoryLiveChoiceHostError
    && error.code === 'SELECTION_REFUSED' && error.message === 'SELECTION_REFUSED');
}

/** Obtain the MEMORY ref from recall, verify its event provenance, and never use the event as the grant. */
export function publishedRef(instance: TextInstance, text: string, source: SourceRef, receiptId: string): SourceRef {
  const found = instance.recall({ query: text, limit: 4 });
  assert.equal(found.length, 1);
  const record = found[0]!;
  assert.equal(record.id, receiptId);
  assert.notEqual(record.id, source.id);
  assert.equal(record.statement, text);
  assert.equal(record.kind, 'episode');
  assert.equal(record.basis, 'quotation');
  assert.equal(record.revision, 1);
  assert.deepEqual(record.sourceRefs, [source]);
  return { id: record.id, revision: record.revision };
}

type CommonInput = { root: string; scopeId: string; keys: ReturnType<typeof encodeKeys> };
type CorrectedInput = { sourceV2: SourceRef; memoryV1: SourceRef };
export type ChildInput = CommonInput & (
  | { phase: 'HTTP_ACK_REOPEN'; deliveryId: string }
  | ({ phase: 'APPROVE_V2' } & CorrectedInput)
  | ({ phase: 'USE_V2_REVOKE' | 'AFTER_REVOKE'; memoryV2: SourceRef } & CorrectedInput)
);

function safeCode(error: unknown): string {
  const code = (error as { code?: unknown } | null)?.code;
  if (typeof code === 'string' && /^[A-Z][A-Z0-9_]{0,63}$/.test(code)) return code;
  const message = error instanceof Error ? error.message : '';
  return /^[A-Z][A-Z0-9_]{0,63}$/.test(message) ? message : 'UNCLASSIFIED_FAILURE';
}

async function childMain(): Promise<void> {
  let instance: TextInstance | undefined, port: number | undefined;
  let phase = 'UNREAD', step = 'READ_INPUT';
  let result: Record<string, unknown> = {}, failure: Record<string, unknown> | undefined;
  const memory = admission();
  try {
    const encoded = await deadline((async () => {
      const chunks: Buffer[] = []; let size = 0;
      for await (const chunk of process.stdin) {
        const part = Buffer.from(chunk); size += part.length;
        assert(size <= 8192, 'CHILD_INPUT_LIMIT'); chunks.push(part);
      }
      return Buffer.concat(chunks).toString('utf8');
    })(), 'CHILD_INPUT_DEADLINE');
    const input = JSON.parse(encoded) as ChildInput;
    phase = input.phase;
    assert(['HTTP_ACK_REOPEN', 'APPROVE_V2', 'USE_V2_REVOKE', 'AFTER_REVOKE'].includes(phase));
    const keys: KeySet = { version: 2, keyEpoch: input.keys.keyEpoch,
      storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
    const raw = syntheticRaw(input.phase === 'USE_V2_REVOKE' ? [decision('ENTER')] : []);
    const refs = input.phase === 'USE_V2_REVOKE' ? [input.memoryV2]
      : input.phase === 'AFTER_REVOKE' ? [input.memoryV2, input.memoryV1] : [];
    step = 'OPEN_SAME_IDENTITY_AND_SCOPE';
    port = await freePort();
    const config = configFor({ mode: 'open', root: input.root, keys, scopeId: input.scopeId, port, raw: raw.raw, memory, refs });
    instance = await deadline(launchTextInstance(config), 'CHILD_LAUNCH_DEADLINE');
    assert.deepEqual(instance.descriptor, { mode: 'open', scopeId: input.scopeId, origin: config.contact.publicOrigin });
    assert.equal(instance.snapshot().state, 'OPEN');
    assert.equal(instance.snapshot().live.state, 'AWAY');
    result = { status: 'PASS', phase, scopeId: input.scopeId };

    if (input.phase === 'HTTP_ACK_REOPEN') {
      step = 'COLD_RECEIPT_IS_UNKNOWN';
      // Only the fresh process queries this API. The old HTTP ACK is already gone; this must be UNCHANGED.
      const expected = { kind: 'UNCHANGED', receipt: { state: 'unknown', reserved: true, deliveryId: input.deliveryId } };
      const receipt = instance.reconcileReceipt(PUBLIC_ID);
      assert.deepEqual(receipt, expected);
      assert.equal(instance.snapshot().live.callsConsumed, 2);
      step = 'REFUSE_PREVIOUS_REQUEST_WITHOUT_RAW';
      const retry = await deadline(instance.consider({ requestId: PUBLIC_ID, selection: instance.select(emptySlots()) }), 'RETRY_DEADLINE');
      // New run/binding and AWAY mode differ from the old public choice's fingerprint.
      assert.deepEqual(retry, { kind: 'NOT_STARTED', code: 'INTERACTION_IDEMPOTENCY_CONFLICT' });
      assert.deepEqual(instance.reconcileReceipt(PUBLIC_ID), expected);
      assert.equal(instance.snapshot().live.callsConsumed, 2);
      result.receipt = receipt; result.retry = retry;
    } else if (input.phase === 'APPROVE_V2') {
      step = 'CORRECTION_REMOVED_OLD_MEMORY';
      assert.deepEqual(instance.recall({ query: V1, limit: 4 }), []);
      assert.deepEqual(instance.recall({ query: V2, limit: 4 }), []);
      step = 'EXPLICIT_APPROVAL_OF_V2';
      const approved = instance.approveQuote({ nativeId: NATIVE_ID, sourceRef: input.sourceV2, exactText: V2 });
      assert.equal(approved.currentStatus, 'active');
      const memoryV2 = publishedRef(instance, V2, input.sourceV2, approved.id);
      assert.notEqual(memoryV2.id, input.memoryV1.id);
      assert.deepEqual(instance.recall({ query: V1, limit: 4 }), []);
      result.sourceV2 = input.sourceV2; result.memoryV2 = memoryV2;
    } else if (input.phase === 'USE_V2_REVOKE') {
      step = 'NEW_RUN_EXPLICIT_V2_MEMORY_GRANT';
      assert.deepEqual(config.choice.refs, [input.memoryV2]);
      assert.deepEqual(instance.recall({ query: V1, limit: 4 }), []);
      assert.deepEqual(publishedRef(instance, V2, input.sourceV2, input.memoryV2.id), input.memoryV2);
      const selection = instance.select({ ...emptySlots(), goal: input.memoryV2 });
      assert.deepEqual(await deadline(instance.consider({ requestId: V2_CHOICE_ID, selection }), 'V2_CHOICE_DEADLINE'),
        { kind: 'DECIDED', cycleId: V2_CHOICE_ID, choice: 'ENTER', delivery: null });
      step = 'V2_RAW_PROMPT_AND_PHYSICAL_SETTLEMENT';
      await until(() => raw.settled === 1 && !instance!.snapshot().live.actualPending, 'V2_RAW_NOT_SETTLED');
      assert.deepEqual(raw.calls.map(call => call.requestId), [V2_CHOICE_ID]);
      assert.deepEqual(raw.gates, [true]);
      assert.equal(raw.calls.filter(call => call.prompt.includes(V2)).length, 1);
      assert.equal(raw.calls.filter(call => call.prompt.includes(V1)).length, 0);
      assert.equal(instance.snapshot().live.callsConsumed, 1);
      step = 'REVOKE_V2_ENDS_RUN';
      instance.revokeSource({ nativeId: NATIVE_ID, sourceRef: input.sourceV2 });
      assert.equal(instance.snapshot().state, 'RUN_ENDED');
      assert.equal(instance.snapshot().live.state, 'CLOSED');
      result.memoryV2 = input.memoryV2; result.choices = 1; result.v2Prompts = 1; result.v1Prompts = 0;
      result.runState = instance.snapshot().state;
    } else {
      step = 'REVOKED_MEMORY_STAYS_UNRECALLABLE';
      assert.deepEqual(instance.recall({ query: V1, limit: 4 }), []);
      assert.deepEqual(instance.recall({ query: V2, limit: 4 }), []);
      assert.deepEqual(config.choice.refs, [input.memoryV2, input.memoryV1]);
      step = 'EXPLICIT_REVOKED_V2_SELECTION_REFUSED';
      // This ref IS granted: refusal must come from current source validation, not a missing grant.
      selectionRefused(() => instance!.select({ ...emptySlots(), goal: input.memoryV2 }));
      selectionRefused(() => instance!.select(emptySlots()));
      assert.equal(instance.snapshot().state, 'OPEN');
      assert.equal(instance.snapshot().live.state, 'AWAY');
      assert.deepEqual(instance.recall({ query: V1, limit: 4 }), []);
      assert.deepEqual(instance.recall({ query: V2, limit: 4 }), []);
      assert.equal(instance.snapshot().live.callsConsumed, 1);
      result.refusal = 'SELECTION_REFUSED'; result.recalled = 0; result.memoryV2 = input.memoryV2;
    }
    const expectedCalls = input.phase === 'USE_V2_REVOKE' ? 1 : 0;
    assert.equal(raw.calls.length, expectedCalls);
    assert.equal(raw.settled, expectedCalls);
    result.rawCalls = raw.calls.length; result.settled = raw.settled;
    result.callsConsumed = instance.snapshot().live.callsConsumed;
  } catch (error) {
    failure = { status: 'FAIL', phase, step, code: safeCode(error) };
  } finally {
    // Emit PASS only AFTER cleanup; a rejected/timed-out close changes both the envelope and exit code.
    try { if (instance !== undefined && port !== undefined) await closeInstance(instance, port); }
    catch (error) { failure = { ...(failure ?? { status: 'FAIL', phase, step: 'CLOSE' }), cleanupCode: safeCode(error) }; }
    try { memory.close(); }
    catch (error) { failure = { ...(failure ?? { status: 'FAIL', phase, step: 'MEMORY_CLOSE' }), memoryCloseCode: safeCode(error) }; }
  }
  if (failure) { process.exitCode = 1; process.stdout.write(JSON.stringify(failure) + '\n'); }
  else process.stdout.write(JSON.stringify({ ...result, closed: true }) + '\n');
  // No process.exit: the parent also requires natural exit before its subprocess deadline.
}

if (process.argv[2] === '--independent-launcher-child') await childMain();
