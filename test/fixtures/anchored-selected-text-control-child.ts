import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { AnchoredVault } from '../../src/anchored-vault.ts';
import type { KeySet } from '../../src/anchored-codec.ts';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import type { SourceRef } from '../../src/contracts.ts';
import { createAnchoredSelectedTextControl, AnchoredSelectedTextControlError } from '../../src/anchored-selected-text-control.ts';

// Independent child for contract 47D429A66090FD96F449EAB71C4551A9CA5DEF2A4E3AB9447A7B7C559563AD3B.
// Fresh synthetic storage only. Keys arrive only on stdin; no environment/argv key or key file.
// stdout is a bounded result envelope. Never print input, quotations, keys, body hashes or caught errors.
const WHO = { tenantId: 'synthetic-selected-control', subjectId: 'synthetic-subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const SOURCE = { namespace: 'synthetic-trusted-quotation', speakerId: 'synthetic-external-speaker',
  speakerRole: 'third_party' as const, mode: 'quotation' as const };
const PERMISSIONS = { admit: true, publishQuote: true, recall: true, correct: true, revoke: true };
const QUERY = 'SYNTHETIC_QUOTATION_ROUNDTRIP';
const MAX_CALLS = 4;
type Control = ReturnType<typeof createAnchoredSelectedTextControl>;
type Input = {
  phase: 'A' | 'B' | 'C' | 'D' | 'E' | 'P' | 'Q' | 'R' | 'S' | 'T' | 'U';
  authority: Parameters<typeof LocalSqliteAuthority.create>[0];
  vault: { directory: string; vaultId: string; identity: string; storageDomain: string };
  keys: { version: 2; keyEpoch: number; storageDEK: string; ingressKey: string };
  nativeId: string; scopeId?: string; text?: string; expectedDigest?: string;
};
function errorCode(expected: string) {
  return (error: unknown) => error instanceof AnchoredSelectedTextControlError
    && error.code === expected && error.message === expected;
}
const hash = (text: string) => createHash('sha256').update(text).digest('hex');
const emit = (value: object) => process.stdout.write(JSON.stringify(value) + '\n');
async function interrupt(value: object, exitCode: number): Promise<never> {
  await new Promise<void>(resolve => process.stdout.write(JSON.stringify(value) + '\n', () => resolve()));
  process.exit(exitCode);
}
let authority: LocalSqliteAuthority | undefined, vault: AnchoredVault | undefined;
const controls: Control[] = [];
let phase = 'UNREAD', networkAttempts = 0;
globalThis.fetch = (() => { networkAttempts++; throw new Error('NETWORK_FORBIDDEN'); }) as typeof fetch;
try {
  const chunks: Buffer[] = []; let bytes = 0;
  for await (const chunk of process.stdin) {
    const data = Buffer.from(chunk); bytes += data.length; assert(bytes <= 65_536); chunks.push(data);
  }
  const input = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Input;
  phase = input.phase;
  const creating = ['A', 'P', 'R', 'T'].includes(phase);
  authority = creating ? LocalSqliteAuthority.create(input.authority) : LocalSqliteAuthority.open(input.authority);
  const keys: KeySet = { version: 2, keyEpoch: input.keys.keyEpoch,
    storageDEK: Buffer.from(input.keys.storageDEK, 'base64'), ingressKey: Buffer.from(input.keys.ingressKey, 'base64') };
  const config = { ...input.vault, authority, keys };
  let armed = false;
  if (phase === 'U') {
    const pending = authority.inspect(input.vault.vaultId)?.pending; assert(pending);
    assert.throws(() => AnchoredVault.open(config, MAX_CALLS), /ANCHOR_PENDING/);
    AnchoredVault.reconcile({ authority, vaultId: input.vault.vaultId,
      operationId: pending.operationId, keys, maxCalls: MAX_CALLS });
  }
  const options = { fault: (point: string) => {
    if (armed && point === 'prepared') throw new Error('SYNTHETIC_PRIVATE_FAULT_MUST_NOT_ESCAPE');
  } };
  vault = creating ? AnchoredVault.create(config, MAX_CALLS, options) : AnchoredVault.open(config, MAX_CALLS);
  const store = vault.store;
  const scope = creating ? store.ensureScope(WHO) : store.scope(input.scopeId!);
  for (const key of Object.keys(WHO) as Array<keyof typeof WHO>) assert.equal(scope[key], WHO[key]);
  if (creating) {
    vault.claim('synthetic-consumed-once', 'synthetic-budget-fingerprint');
    vault.reserve('synthetic-consumed-once'); vault.terminal('synthetic-consumed-once', 'unknown');
  }
  const safety = () => ({ calls: vault!.reserved, unknown: vault!.status.unknownRequests,
    ingress: vault!.status.ingressCount, lastSource: vault!.status.lastSourceRef, lastAck: vault!.status.lastAcknowledgedDeliveryId });
  const originalSafety = safety();
  assert.deepEqual(originalSafety, { calls: 1, unknown: 1, ingress: 1, lastSource: null, lastAck: null });
  const openControl = () => {
    const control = createAnchoredSelectedTextControl({ vault: vault!, run: store.beginRun(store.scope(scope.id)),
      identity: WHO, sourceBinding: SOURCE, permissions: PERMISSIONS });
    controls.push(control); return control;
  };
  const currentSource = () => {
    const selected = store.selectedEventForRun(store.beginRun(store.scope(scope.id)),
      { source: SOURCE.namespace, eventKey: input.nativeId });
    assert(selected); return selected;
  };
  const control = openControl();
  const recalled = () => {
    const records = control.recall({ query: QUERY, limit: 20 });
    for (const record of records) { assert.equal(record.kind, 'episode'); assert.equal(record.basis, 'quotation'); }
    return records;
  };
  let source: SourceRef | undefined;
  if (phase === 'A' || phase === 'R' || phase === 'P' || phase === 'T') {
    assert.equal(typeof input.text, 'string');
    source = control.admitSelected({ nativeId: input.nativeId, exactText: input.text! });
    assert.equal(recalled().length, 0);
    if (phase === 'P') {
      const begun = store.beginSelectedExtraction(scope, source); assert('job' in begun);
      // A real process exit leaves that durable job pending. This is not a simulated Promise cancellation.
      await interrupt({ status: 'INTERRUPTED_AFTER_JOB', phase, scopeId: scope.id }, 41);
    }
    if (phase === 'T') {
      armed = true;
      assert.throws(() => control.approveQuote({ nativeId: input.nativeId, sourceRef: source!, exactText: input.text! }),
        errorCode('OPERATION_REFUSED'));
      assert.throws(() => control.recall({ query: QUERY, limit: 1 }), errorCode('CLOSED'));
      assert.equal(authority.inspect(input.vault.vaultId)?.status, 'PREPARED');
      assert.equal(networkAttempts, 0);
      emit({ status: 'PREPARED_OBSERVED', phase, scopeId: scope.id });
    } else {
      const receipt = control.approveQuote({ nativeId: input.nativeId, sourceRef: source, exactText: input.text! });
      if (phase === 'R') {
        // The publication is committed, but its caller receives no publication receipt.
        await interrupt({ status: 'INTERRUPTED_AFTER_PUBLICATION', phase, scopeId: scope.id }, 42);
      }
      assert.deepEqual(control.approveQuote({ nativeId: input.nativeId, sourceRef: source, exactText: input.text! }), receipt);
      assert.equal(recalled().length, 1);
    }
  } else if (phase === 'B' || phase === 'D') {
    assert.equal(input.text, undefined, 'reopening reader receives no quotation body');
    const records = recalled(); assert.equal(records.length, 1); assert.equal(hash(records[0]!.statement), input.expectedDigest);
    const selected = currentSource(); source = selected.ref;
    assert.deepEqual(records[0]!.sourceRefs, [source]);
    if (phase === 'D') {
      control.revokeSource({ nativeId: input.nativeId, sourceRef: source });
      assert.throws(() => control.recall({ query: QUERY, limit: 1 }), errorCode('CLOSED'));
      assert.equal(openControl().recall({ query: QUERY, limit: 20 }).length, 0);
    }
  } else if (phase === 'C') {
    const original = currentSource();
    const replacement = control.correctSource({ nativeId: input.nativeId, sourceRef: original.ref, replacementText: input.text! });
    assert.equal(replacement.id, original.ref.id); assert.equal(replacement.revision, original.ref.revision + 1);
    assert.throws(() => control.recall({ query: QUERY, limit: 1 }), errorCode('CLOSED'));
    const next = openControl(); assert.equal(next.recall({ query: QUERY, limit: 20 }).length, 0);
    next.approveQuote({ nativeId: input.nativeId, sourceRef: replacement, exactText: input.text! });
    const records = next.recall({ query: QUERY, limit: 20 }); assert.equal(records.length, 1);
    assert.equal(hash(records[0]!.statement), input.expectedDigest);
    assert.equal(records[0]!.kind, 'episode'); assert.equal(records[0]!.basis, 'quotation'); source = replacement;
  } else if (phase === 'E') {
    assert.equal(input.text, undefined); assert.equal(recalled().length, 0);
    assert.throws(() => currentSource());
  } else if (phase === 'Q' || phase === 'U') {
    const selected = currentSource();
    const before = vault.head;
    assert.throws(() => control.approveQuote({ nativeId: input.nativeId, sourceRef: selected.ref,
      exactText: selected.evidence.selectedText }), errorCode('EXTRACTION_IN_PROGRESS'));
    assert.deepEqual(vault.head, before); assert.equal(openControl().recall({ query: QUERY, limit: 20 }).length, 0);
  } else if (phase === 'S') {
    const selected = currentSource(), records = recalled(); assert.equal(records.length, 1);
    assert.equal(hash(records[0]!.statement), input.expectedDigest);
    const before = vault.head;
    const receipt = control.approveQuote({ nativeId: input.nativeId, sourceRef: selected.ref, exactText: selected.evidence.selectedText });
    assert.equal(receipt.id, records[0]!.id); assert.equal(receipt.currentStatus, 'active');
    assert.deepEqual(vault.head, before); assert.equal(recalled().length, 1);
  } else assert.fail('UNKNOWN_CHILD_PHASE');
  if (phase !== 'T') {
    assert.deepEqual(safety(), originalSafety); assert.equal(networkAttempts, 0);
    emit({ status: 'PASS', phase, scopeId: scope.id, runtimeEpoch: store.scope(scope.id).runtimeEpoch,
      sourceRevision: source?.revision ?? null, calls: 1, unknown: 1, networkAttempts });
  }
} catch {
  emit({ status: 'FAIL', phase, code: 'INDEPENDENT_CHILD_FAILURE' }); process.exitCode = 1;
} finally {
  for (const control of controls) try { control.close(); } catch { process.exitCode = 1; }
  try { vault?.close(); } catch { process.exitCode = 1; }
  try { authority?.close(); } catch { process.exitCode = 1; }
}
