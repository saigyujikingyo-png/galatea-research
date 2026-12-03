import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { createServer as createNetServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { TestContext } from 'node:test';
import type { KeySet } from '../../src/anchored-codec.ts';
import type { ScopeIdentity, SourceRef } from '../../src/contracts.ts';
import { createLinuxMemoryAdmission } from '../../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import type { WorkingStateSlots } from '../../src/private-working-state.ts';
import type { RawTextPort } from '../../src/raw-text-http.ts';
import { launchTextInstance, TextInstanceError } from '../../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceConfig } from '../../src/text-instance-launcher.ts';

// Synthetic launcher fixture. Fresh TEMP storage only; keys reach a child solely on stdin.
// stdout is a bounded envelope of codes, counts and identifiers: never keys, text, nonces or errors.
import { makeTestLeaf } from './ephemeral-tls.ts';
const loopbackLeaf = makeTestLeaf('localhost');
export const CERT = loopbackLeaf.certificate, KEY = loopbackLeaf.key;
export const FINGERPRINT = loopbackLeaf.fingerprint;
export const WHO = Object.freeze({ tenantId: 'synthetic-text-instance', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' });
export const AUTHORITY = Object.freeze({ authorityId: 'synthetic-text-authority', custodyDomain: 'synthetic-text-custody' });
export const VAULT_ID = 'synthetic-text-vault';
export const MAX_CALLS = 16;
export const emptySlots = (): WorkingStateSlots => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
export const decision = (choice: string, text?: string): string => JSON.stringify({ version: 1, choice, ...(text === undefined ? {} : { text }) });
export const tick = (): Promise<void> => new Promise(resolve => setImmediate(resolve));
export async function until(predicate: () => boolean, label = 'SYNTHETIC_CONDITION_NOT_OBSERVED'): Promise<void> {
  const stop = performance.now() + 5000;
  while (!predicate()) { assert(performance.now() < stop, label); await tick(); }
}
export function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), 'text-instance-launcher-'));
  assert(!root.toLowerCase().includes('onedrive'), 'RUNTIME_DATA_MUST_STAY_OUTSIDE_ONEDRIVE');
  return root;
}
export const authorityConfig = (root: string) => ({ directory: join(root, 'authority'), ...AUTHORITY });
/** Separate custody provisioning step; the launcher itself only ever opens this anchor. */
export function provision(root: string): void { LocalSqliteAuthority.create(authorityConfig(root)).close(); }
export async function freePort(): Promise<number> {
  const server = createNetServer();
  await new Promise<void>((resolve, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', resolve); });
  const port = (server.address() as AddressInfo).port;
  await new Promise<void>(resolve => server.close(() => resolve()));
  return port;
}
/** Synthetic Linux meminfo seam: the same admission code, never the host's real memory. */
export function admission() {
  return createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
}
/** In-process trusted raw port. Each step passes the original final gate synchronously, then returns a
 * native Promise; a held step ignores abort and settles only when the test releases it. */
export function scriptedRaw() {
  type Request = Parameters<RawTextPort['generate']>[0];
  const calls: { requestId: string; messages: string }[] = [], gates: boolean[] = [];
  const steps: Array<(request: Request) => Promise<string>> = [];
  const raw: RawTextPort = Object.freeze({ generate(request: Request): Promise<string> {
    calls.push({ requestId: request.requestId, messages: JSON.stringify(request.messages) });
    const step = steps.shift();
    if (step === undefined) return Object.freeze(Promise.reject(new Error('UNEXPECTED_SYNTHETIC_RAW')));
    return step(request);
  } });
  const gate = (request: Request): boolean => { const passed = request.validateBeforeSend() === true; gates.push(passed); return passed; };
  return { raw, calls, gates,
    answer(value: string): void {
      steps.push(request => gate(request) ? Object.freeze(Promise.resolve(value))
        : Object.freeze(Promise.reject(new Error('SYNTHETIC_SEND_REFUSED'))));
    },
    hold(value: string): { release(): void } {
      let release!: () => void;
      steps.push(request => {
        if (!gate(request)) return Object.freeze(Promise.reject(new Error('SYNTHETIC_SEND_REFUSED')));
        return Object.freeze(new Promise<string>(resolve => { release = () => resolve(value); }));
      });
      return { release: () => release() };
    },
  };
}
export type LaunchInput = { mode: 'create' | 'open'; root: string; keys: KeySet; scopeId: string | null; port: number;
  raw: RawTextPort; memory: ReturnType<typeof admission>; refs?: SourceRef[]; disclosure?: 'NONE' | 'BOUND_ROUTE';
  identity?: ScopeIdentity; maxCalls?: number };
export function configFor(input: LaunchInput): TextInstanceConfig {
  return {
    mode: input.mode,
    authority: authorityConfig(input.root),
    vault: { directory: join(input.root, 'vault'), vaultId: VAULT_ID, identity: 'synthetic-text-instance',
      storageDomain: 'synthetic-text-payload', keys: input.keys, maxCalls: input.maxCalls ?? MAX_CALLS },
    scope: { identity: { ...(input.identity ?? WHO) }, scopeId: input.scopeId },
    contact: { publicOrigin: 'https://localhost:' + input.port, sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' }, routeLease: 'synthetic-text-route', takeInput: true },
    tls: { key: KEY, cert: CERT, host: '127.0.0.1', port: input.port },
    quotation: { namespace: 'synthetic-quotation', speakerId: 'synthetic-external-speaker',
      permissions: { admit: true, publishQuote: true, recall: true, correct: true, revoke: true } },
    choice: { refs: input.refs ?? [], disclosure: input.disclosure ?? 'NONE', timeoutMs: 5000, hourly: MAX_CALLS, daily: MAX_CALLS },
    raw: input.raw, memory: input.memory,
  };
}
/** Every launch that actually succeeds is closed after the test, so an unexpected success fails fast
 * instead of leaking a listening socket that keeps the test process alive. */
export function launcher(t: TestContext) {
  const launched: TextInstance[] = [];
  t.after(async () => { for (const instance of launched) await instance.close(); });
  return async (config: TextInstanceConfig): Promise<TextInstance> => {
    const instance = await launchTextInstance(config); launched.push(instance); return instance;
  };
}
/** Every launch error is checked for its scopeId too: null unless create already made the scope durable. */
export function rejectsWith(code: string, reason?: string, scopeId: string | null = null) {
  return (error: unknown): boolean => error instanceof TextInstanceError && error.code === code && error.message === code
    && (reason === undefined || error.reason === reason) && error.scopeId === scopeId;
}
/** A duplicate is refused by the original durable claim itself, never by BUSY, memory or authority denial. */
export function assertDuplicateRefused(result: Readonly<{ kind: string; code?: string }>): void {
  assert.equal(result.kind, 'NOT_STARTED');
  assert(result.code === 'INTERACTION_TERMINATED' || result.code === 'INTERACTION_IDEMPOTENCY_CONFLICT', result.code);
}
export const encodeKeys = (keys: KeySet) => ({ keyEpoch: keys.keyEpoch,
  storageDEK: Buffer.from(keys.storageDEK).toString('base64'), ingressKey: Buffer.from(keys.ingressKey).toString('base64') });

export type QuoteFacts = { nativeId: string; text: string; ref: SourceRef; memory: SourceRef };
export type ChildInput = { phase: 'ACK_REOPEN' | 'RECALL_CORRECT' | 'APPROVE_REVOKE' | 'AFTER_REVOKE';
  root: string; scopeId: string; keys: ReturnType<typeof encodeKeys>;
  requestIds?: string[]; publicRequestId?: string; deliveryId?: string;
  quote?: QuoteFacts; replacement?: string; revised?: SourceRef };

async function childMain(): Promise<void> {
  let instance: TextInstance | undefined, phase = 'UNREAD', step = 'STDIN';
  const memory = admission();
  try {
    const chunks: Buffer[] = []; let size = 0;
    for await (const chunk of process.stdin) { const part = Buffer.from(chunk); size += part.length; assert(size <= 65_536); chunks.push(part); }
    const input = JSON.parse(Buffer.concat(chunks).toString('utf8')) as ChildInput; phase = input.phase;
    const keys: KeySet = { version: 2, keyEpoch: input.keys.keyEpoch,
      storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
    const raw = scriptedRaw(), port = await freePort();
    const quote = input.quote;
    step = 'OPEN';
    instance = await launchTextInstance(configFor({ mode: 'open', root: input.root, keys, scopeId: input.scopeId, port,
      raw: raw.raw, memory, ...(phase === 'RECALL_CORRECT' && quote ? { refs: [quote.memory] } : {}) }));
    assert.equal(instance.descriptor.scopeId, input.scopeId); assert.equal(instance.snapshot().live.state, 'AWAY');
    const result: Record<string, unknown> = { status: 'PASS', phase };
    if (phase === 'ACK_REOPEN') {
      step = 'DURABLE_ACK_READ_ONLY';
      assert.deepEqual(instance.reconcileReceipt(input.publicRequestId!), { kind: 'ACKNOWLEDGED',
        receipt: { state: 'acknowledged', reserved: true, deliveryId: input.deliveryId } });
      step = 'DUPLICATES_NOT_RESENT';
      let refused = 0;
      for (const requestId of input.requestIds!) {
        assertDuplicateRefused(await instance.consider({ requestId, selection: instance.select(emptySlots()) })); refused++;
      }
      result.refused = refused;
    } else if (phase === 'RECALL_CORRECT') {
      assert(quote && input.replacement);
      step = 'RECALL_IN_FRESH_PROCESS';
      const found = instance.recall({ query: quote.text, limit: 4 });
      assert.equal(found.length, 1); assert.equal(found[0]!.statement, quote.text);
      assert.equal(found[0]!.kind, 'episode'); assert.equal(found[0]!.basis, 'quotation');
      assert.equal(found[0]!.id, quote.memory.id);
      step = 'APPROVED_QUOTE_FEEDS_ONE_EXPLICIT_CHOICE';
      raw.answer(decision('ENTER'));
      const selection = instance.select({ ...emptySlots(), goal: quote.memory });
      assert.deepEqual(await instance.consider({ requestId: 'child-enter-with-quote', selection }),
        { kind: 'DECIDED', cycleId: 'child-enter-with-quote', choice: 'ENTER', delivery: null });
      assert.equal(raw.calls.length, 1); assert(raw.calls[0]!.messages.includes(quote.text));
      await until(() => !instance!.snapshot().live.actualPending);
      step = 'CORRECT_ENDS_RUN';
      const revised = instance.correctSource({ nativeId: quote.nativeId, sourceRef: quote.ref, replacementText: input.replacement });
      assert.deepEqual(revised, { id: quote.ref.id, revision: quote.ref.revision + 1 });
      assert.equal(instance.snapshot().state, 'RUN_ENDED'); assert.equal(instance.snapshot().live.state, 'CLOSED');
      assert.deepEqual(await instance.consider({ requestId: 'after-correction', selection: { version: 1 } }),
        { kind: 'NOT_STARTED', code: 'CLOSED' });
      assert.throws(() => instance!.recall({ query: quote.text, limit: 4 }), (error: unknown) =>
        (error as { code?: unknown }).code === 'CLOSED');
      // The ended run's service is closed too: no new pairing for an instance that cannot continue.
      assert.throws(() => instance!.issuePairingCode(), (error: unknown) => (error as { code?: unknown }).code === 'SERVICE_CLOSED');
      result.revised = revised; result.rawCalls = raw.calls.length;
    } else if (phase === 'APPROVE_REVOKE') {
      assert(quote && input.replacement && input.revised);
      step = 'OLD_TEXT_GONE';
      assert.equal(instance.recall({ query: quote.text, limit: 4 }).length, 0);
      step = 'OLD_TEXT_CANNOT_BORROW_NEW_REVISION';
      assert.throws(() => instance!.approveQuote({ nativeId: quote.nativeId, sourceRef: input.revised!, exactText: quote.text }),
        (error: unknown) => (error as { code?: unknown }).code === 'APPROVAL_MISMATCH');
      assert.equal(instance.snapshot().state, 'OPEN');
      step = 'APPROVE_CORRECTED_TEXT';
      const receipt = instance.approveQuote({ nativeId: quote.nativeId, sourceRef: input.revised, exactText: input.replacement });
      assert.equal(receipt.currentStatus, 'active');
      const found = instance.recall({ query: input.replacement, limit: 4 });
      assert.equal(found.length, 1); assert.equal(found[0]!.statement, input.replacement);
      step = 'REVOKE_ENDS_RUN';
      instance.revokeSource({ nativeId: quote.nativeId, sourceRef: input.revised });
      assert.equal(instance.snapshot().state, 'RUN_ENDED');
      result.approved = 1;
    } else {
      assert(quote && input.replacement);
      step = 'NOTHING_RECALLED_AFTER_REVOCATION';
      assert.equal(instance.recall({ query: input.replacement, limit: 4 }).length, 0);
      assert.equal(instance.recall({ query: quote.text, limit: 4 }).length, 0);
    }
    step = 'CLOSE';
    const report = await instance.close();
    assert.equal(report.physicalPendingAtClose, false); assert.equal(instance.snapshot().state, 'CLOSED');
    if (phase !== 'RECALL_CORRECT') assert.equal(raw.calls.length, 0);
    result.rawCalls = raw.calls.length;
    process.stdout.write(JSON.stringify(result) + '\n');
  } catch {
    process.stdout.write(JSON.stringify({ status: 'FAIL', phase, step }) + '\n'); process.exitCode = 1;
  } finally {
    try { await instance?.close(); } catch { process.exitCode = 1; }
    memory.close();
  }
}
// Distinct flag: importing these helpers from a test never starts a child.
if (process.argv[2] === '--text-instance-child') await childMain();
