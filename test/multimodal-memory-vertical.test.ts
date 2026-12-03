import assert from 'node:assert/strict';
import { test, type TestContext } from 'node:test';
import { appendFileSync, lstatSync, mkdtempSync, realpathSync, rmSync } from 'node:fs';
import { basename, dirname, join } from 'node:path';
import { tmpdir } from 'node:os';
import { DatabaseSync } from 'node:sqlite';
import { isDeepStrictEqual } from 'node:util';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createAnchoredSelectedTextControl } from '../src/anchored-selected-text-control.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { CurationService } from '../src/curation.ts';
import type { CurationPolicy } from '../src/curation-rules.ts';
import { proposeMultimodalLearning, type MultimodalLearningProposal } from '../src/multimodal-learning-adapter.ts';
import { validateMultimodalObservation, type MultimodalObservationDeclaration } from '../src/multimodal-observation.ts';
import { inspectWorkingStateContinuation } from '../src/working-state-continuation.ts';
import type { Epoch, Proposal, SourceRef } from '../src/contracts.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';
import { admission, decision, emptySlots, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

// Independent composition slice: one synthetic model-claim family crosses the real
// memory grant, working-state, continuation and learning-quarantine boundaries.
// No listener is started. Scripted raw output replaces only the external model.
const policy: CurationPolicy = { version: 1, curationVersion: 'synthetic-vertical-1', annotationVersion: 'synthetic-vertical-1',
  selectionVersion: 'synthetic-vertical-1', cutoff: 2_000 };
const grant = (refs: readonly SourceRef[] = []) => ({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const,
  refs, read: true as const, choiceUse: true as const, disclosure: 'NONE' as const });
const code = (expected: string) => (error: unknown) => error instanceof Error && 'code' in error && error.code === expected;
const body = (statement: string): Proposal => ({ kind: 'belief', basis: 'inference', statement, validFrom: null, validTo: 10_000 });
const CLAIM = 'amber SYNTHETIC model claims the impossible violet sun is square';
const SIBLING = 'amber SYNTHETIC sibling body outside the explicit host grant';
const QUOTATION = 'SYNTHETIC quoted model output; literal text is not established truth';

function fixture(t: TestContext, learning: boolean) {
  const parent = realpathSync(process.env.GALATEA_SYNTHETIC_TEST_ROOT ?? tmpdir());
  assert(!parent.toLowerCase().includes('onedrive'));
  const root = mkdtempSync(join(parent, 'multimodal-memory-vertical-')), owned = realpathSync(root), inode = lstatSync(root);
  if (process.env.GALATEA_SYNTHETIC_TEST_ROOT) appendFileSync(join(parent, 'created-roots.jsonl'), JSON.stringify({ root: owned }) + '\n');
  const keys = generateKeySet(), clock = createManualLiveChoiceClock(1_000), memory = admission(), script = scriptedRaw();
  const proposals: MultimodalLearningProposal[] = [], owners: Array<{ close(): Promise<void> }> = [];
  let completed = false, scopeId: string | null = null;
  t.after(async () => {
    try {
      for (const proposal of proposals) proposal.close();
      for (const owner of owners) await owner.close();
      memory.close(); keys.storageDEK.fill(0); keys.ingressKey.fill(0);
      if (!completed || t.signal.aborted) { t.diagnostic(`MULTIMODAL_MEMORY_TEMP_RETAINED: ${owned}`); return; }
      assert.equal(realpathSync(root), owned); assert.equal(dirname(owned), parent);
      assert.match(basename(owned), /^multimodal-memory-vertical-[A-Za-z0-9]+$/u);
      const current = lstatSync(root);
      assert(current.isDirectory() && !current.isSymbolicLink());
      assert.equal(current.dev, inode.dev); assert.equal(current.ino, inode.ino);
      rmSync(owned, { recursive: true });
    } catch (error) { t.diagnostic(`MULTIMODAL_MEMORY_TEMP_RETAINED: ${owned}`); throw error; }
  });
  function open() {
    const creating = scopeId === null;
    const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-vertical', custodyDomain: 'synthetic-vertical-authority' };
    const authority = creating ? LocalSqliteAuthority.create(authorityConfig) : LocalSqliteAuthority.open(authorityConfig);
    const config = { directory: join(root, 'vault'), vaultId: 'synthetic-vertical', identity: 'synthetic-vertical',
      storageDomain: 'synthetic-vertical-storage', authority, keys };
    const options = { clock: { wall: clock.read, monotonic: clock.read } };
    const vault = creating ? AnchoredVault.create(config, 12, options) : AnchoredVault.open(config, 12, options);
    const store = vault.store;
    const scope = creating ? store.setLearningConsent(store.ensureScope(WHO), learning) : store.scope(scopeId!);
    scopeId = scope.id;
    const run = store.beginRun(scope), service = createChatHttpService({ publicOrigin: 'https://localhost:7777',
      sender: { id: 'sender', displayName: 'Synthetic sender' }, channel: { id: 'channel', displayName: 'Synthetic channel' } });
    const control = createAnchoredSelectedTextControl({ vault, run, identity: WHO,
      sourceBinding: { namespace: 'synthetic-vertical', speakerId: 'external', speakerRole: 'third_party', mode: 'quotation' },
      permissions: { admit: false, publishQuote: false, recall: true, correct: false, revoke: false } });
    const worker = createAnchoredLiveChoiceWorker({ vault, raw: script.raw, memory, limits: { total: 12, hourly: 12, daily: 12 } });
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
      route: { lease: 'synthetic-vertical-route', senderId: 'sender', channelId: 'channel', decide: true, takeInput: false, express: true },
      contextGrant: grant(), timeoutMs: 5_000 }, control);
    let closed = false;
    const owner = { vault, store, scope, run, host,
      async close() {
        if (closed) return;
        host.close(); control.close(); service.owner.close();
        await until(() => !host.snapshot().actualPending);
        vault.close(); authority.close(); closed = true;
      },
      async enter(id: string, selection: WorkingStateSelection = host.select(emptySlots())) {
        script.answer(decision('ENTER'));
        const result = await host.consider({ requestId: id, selection });
        await until(() => !host.snapshot().actualPending); assert.equal(result.kind, 'DECIDED');
      },
      async recall(id: string, selection: WorkingStateSelection = host.select(emptySlots())) {
        script.answer(JSON.stringify({ version: 1, option: 'RECALL' }));
        const result = await host.considerSeven({ requestId: id, selection, recall: { query: 'amber', limit: 1 } });
        await until(() => !host.snapshot().actualPending);
        assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'RECALL');
        return result.candidates;
      },
      prepare(ref: SourceRef, declaration: MultimodalObservationDeclaration, parents: MultimodalObservationDeclaration[] = []) {
        const proposal = proposeMultimodalLearning(store, { epoch: scope, publishedRef: ref, policy }, JSON.stringify(declaration), parents.map(p => JSON.stringify(p)));
        proposals.push(proposal); return proposal;
      },
    };
    owners.push(owner); return owner;
  }
  const owner = open();
  const evidence = { speakerId: 'synthetic-model', speakerRole: 'assistant' as const, mode: 'quotation' as const,
    selectedText: QUOTATION, occurredAt: 100 };
  const receipt = owner.store.acceptEvent(owner.scope, { source: 'synthetic-vertical', eventKey: 'model-output', evidence });
  const source = { id: receipt.id, revision: receipt.revision };
  function publish(statement: string) {
    const job = owner.store.beginJob(owner.scope, [source]), lease = owner.store.claimLease(owner.scope, job.id);
    owner.store.propose(owner.scope, job.id, lease.token, body(statement));
    return { id: owner.store.publish(owner.scope, job.id, lease.token).id, revision: 1 };
  }
  // The ungranted sibling is intentionally older than the selected memory.
  const sibling = publish(SIBLING);
  clock.advanceTo(1_001);
  const ref = publish(CLAIM);
  function declaration(epoch: Epoch = owner.scope): MultimodalObservationDeclaration {
    return { version: 1, kind: 'multimodal_observation', id: 'synthetic-qa',
      epoch: { id: epoch.id, generation: epoch.generation, consentRevision: epoch.consentRevision }, sourceRefs: [source],
      media: { sha256: 'a'.repeat(64), modality: 'image', acquisition: 'synthetic', sourceRef: source, capturedAt: 100, acquiredAt: 101 },
      observedAt: 102, validUntil: 5_000, consent: { status: 'DECLARED_GRANTED', purposes: ['observe', 'learning', 'export'], receiptHash: 'b'.repeat(64) },
      retention: { mode: 'none' }, provenance: { kind: 'derived', parents: [] },
      evidence: { kind: 'model_claim', task: 'directed_qa', model: { id: 'synthetic-model', version: 'synthetic-v1' },
        question: 'What impossible claim does this synthetic model make?', literalText: CLAIM, normalization: null } };
  }
  return { owner, open, script, source, sibling, ref, evidence, declaration, complete: () => { completed = true; } };
}

/** Observe complete synthetic body JSON at SQLite's native row-return boundary.
 * All real operations still run; this makes no claim about SQLite page/cache reads. */
async function observeBodies<T>(bodies: readonly string[], operation: () => Promise<T> | T) {
  const prepare = DatabaseSync.prototype.prepare, returned: string[] = [];
  const expected: unknown[] = bodies.map(body => JSON.parse(body));
  const inspect = <R>(row: R): R => {
    if (row !== null && typeof row === 'object') for (const value of Object.values(row))
      if (typeof value === 'string') {
        // Native proposal validation can reorder keys; compare the entire body,
        // not serialization order, substrings, SQL spelling or a mocked result.
        let parsed: unknown;
        try { parsed = JSON.parse(value); } catch { continue; }
        const index = expected.findIndex(body => isDeepStrictEqual(body, parsed));
        if (index >= 0) returned.push(bodies[index]!);
      }
    return row;
  };
  try {
    DatabaseSync.prototype.prepare = function (sql) {
      const statement = prepare.call(this, sql), get = statement.get.bind(statement), all = statement.all.bind(statement), iterate = statement.iterate.bind(statement);
      Object.defineProperties(statement, {
        get: { value: (...args: Parameters<typeof get>) => inspect(get(...args)), configurable: true },
        all: { value: (...args: Parameters<typeof all>) => all(...args).map(inspect), configurable: true },
        iterate: { value: function* (...args: Parameters<typeof iterate>) { for (const row of iterate(...args)) yield inspect(row); }, configurable: true },
      });
      return statement;
    };
    return { result: await operation(), returned };
  } finally { DatabaseSync.prototype.prepare = prepare; }
}

test('multimodal model-claim memory can be explicitly recalled while learning consent remains false', async t => {
  const f = fixture(t, false), o = f.owner, declaration = f.declaration();
  assert.equal(o.scope.learningAllowed, false);
  const checked = validateMultimodalObservation(JSON.stringify(declaration), 1_000);
  assert.equal(checked.ok, true); assert.equal(checked.factAdmission, 'NOT_ESTABLISHED');
  assert.equal(checked.authorization, 'NOT_GRANTED');
  o.host.replaceContextGrant(grant([f.ref]));
  await o.enter('learning-off-enter');
  const candidates = await o.recall('learning-off-recall');
  assert.deepEqual(o.host.readRecallCandidates(candidates), [f.ref]);
  assert.throws(() => o.prepare(f.ref, declaration), code('LEARNING_NOT_ALLOWED'));
  const selection = o.host.select({ ...emptySlots(), adoptedConclusion: f.ref });
  f.script.answer(JSON.stringify({ version: 1, option: 'SILENT' }));
  assert.equal((await o.host.considerSeven({ requestId: 'explicit-claim-use', selection })).kind, 'SELECTED');
  await until(() => !o.host.snapshot().actualPending);
  assert(f.script.calls[2]!.messages.includes(CLAIM));
  assert.equal(o.store.read(o.scope, f.ref)?.kind, 'belief');
  assert.equal(o.store.scope(o.scope.id).learningAllowed, false); f.complete();
});

test('a current quarantined multimodal proposal cannot expand an empty or one-ref native recall grant', async t => {
  const f = fixture(t, true), o = f.owner, proposal = o.prepare(f.ref, f.declaration()), view = proposal.read();
  assert.equal(view.status, 'QUARANTINED'); assert.equal(view.execution, 'NOT_AUTHORIZED');
  assert.equal(view.trainingReady, false); assert.equal(view.curation.report.counts.admitted, 0);
  assert.equal(view.curation.manifest.rows[0]!.text, CLAIM);
  assert(o.store.read(o.scope, f.sibling)!.recordedAt < o.store.read(o.scope, f.ref)!.recordedAt);
  const protectedBodies = [JSON.stringify(body(CLAIM)), JSON.stringify(body(SIBLING)), JSON.stringify(f.evidence)];
  const control = await observeBodies(protectedBodies, () => o.store.read(o.scope, f.sibling));
  assert.equal(control.result?.id, f.sibling.id); assert(control.returned.includes(protectedBodies[1]!));
  await o.enter('quarantine-empty-enter');
  const empty = await observeBodies(protectedBodies, async () => o.host.readRecallCandidates(await o.recall('quarantine-empty-recall')));
  assert.deepEqual(empty.result, []); assert.deepEqual(empty.returned, []);
  assert(f.script.calls.every(call => !call.messages.includes(CLAIM) && !call.messages.includes(SIBLING)));
  o.host.replaceContextGrant(grant([f.ref]));
  const bounded = await observeBodies(protectedBodies, async () => o.host.readRecallCandidates(await o.recall('quarantine-one-ref')));
  assert.deepEqual(bounded.result, [f.ref]); assert(bounded.returned.includes(protectedBodies[0]!));
  assert(!bounded.returned.includes(protectedBodies[1]!));
  assert.equal(proposal.read().observation.factAdmission, 'NOT_ESTABLISHED');
  assert.equal(proposal.read().curation.report.counts.admitted, 0); f.complete();
});

test('cold multimodal family needs fresh capabilities and shared-root revocation invalidates host, continuation and sidecar', async t => {
  const f = fixture(t, true), old = f.owner, parent = f.declaration();
  parent.id = 'synthetic-caption'; parent.evidence.task = 'caption';
  const validated = validateMultimodalObservation(JSON.stringify(parent), 1_000); assert.equal(validated.ok, true);
  const declaration = f.declaration(); declaration.id = 'synthetic-reconstruction'; declaration.evidence.task = 'reconstruction';
  declaration.provenance = { kind: 'reconstructed', parents: [{ id: parent.id, sha256: validated.sha256 }] };
  const sidecar = old.prepare(f.ref, declaration, [parent]), exported = JSON.parse(sidecar.exportJson());
  old.host.replaceContextGrant(grant([f.ref]));
  const slots = { ...emptySlots(), adoptedConclusion: f.ref }, oldSelection = old.host.select(slots);
  assert.equal(old.host.retainWorkingStateContinuation(slots).status, 'RETAINED');
  await old.enter('cold-old-enter', oldSelection);
  const oldCandidates = await old.recall('cold-old-recall', oldSelection);
  await old.close();
  const fresh = f.open(), before = fresh.host.snapshot();
  assert.equal(before.state, 'AWAY'); assert.equal(before.lastCycle, null);
  const missing = fresh.host.inspectWorkingStateContinuation();
  assert.equal(missing.status, 'NEEDS_RESELECT'); assert.deepEqual(missing.roles, [{ role: 'adoptedConclusion', reason: 'NOT_GRANTED' }]);
  assert.equal(f.script.calls.length, 2); assert.deepEqual(fresh.host.snapshot(), before);
  assert.throws(() => fresh.host.readRecallCandidates(oldCandidates), code('CANDIDATE_REFUSED'));
  assert.throws(() => fresh.host.readRecallCandidates(JSON.parse(JSON.stringify(oldCandidates))), code('CANDIDATE_REFUSED'));
  assert.throws(() => sidecar.read());
  const curation = new CurationService(fresh.store, policy), binding = curation.bind({ epoch: fresh.scope, publishedRefs: [f.ref] });
  try { assert.throws(() => curation.revalidate(binding, exported), code('UNAUTHENTICATED')); }
  finally { curation.unbind(binding); }
  const nextProposal = fresh.prepare(f.ref, declaration, [parent]);
  assert.equal(nextProposal.read().observation.declaration.provenance.kind, 'reconstructed');
  assert.equal(nextProposal.read().observation.authorization, 'NOT_GRANTED');
  assert.equal(fresh.host.inspectWorkingStateContinuation().status, 'NEEDS_RESELECT');
  fresh.host.replaceContextGrant(grant([f.ref]));
  const inspected = fresh.host.inspectWorkingStateContinuation(); assert.equal(inspected.status, 'RESELECTABLE');
  for (const selection of [oldSelection, JSON.parse(JSON.stringify(oldSelection))])
    assert.deepEqual(await fresh.host.consider({ requestId: 'cold-foreign-selection', selection }), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.script.calls.length, 2); assert.equal(fresh.host.snapshot().state, 'AWAY');
  const selection = fresh.host.select(inspected.slots);
  await fresh.enter('cold-fresh-enter', selection);
  const candidates = await fresh.recall('cold-fresh-recall', selection);
  assert.deepEqual(fresh.host.readRecallCandidates(candidates), [f.ref]);
  assert(f.script.calls[2]!.messages.includes(CLAIM));
  fresh.store.revoke(fresh.scope, f.source);
  assert.throws(() => nextProposal.read(), code('STALE_SOURCE'));
  assert.throws(() => fresh.host.readRecallCandidates(candidates), code('CANDIDATE_REFUSED'));
  assert.deepEqual(await fresh.host.consider({ requestId: 'revoked-selection', selection }), { kind: 'NOT_STARTED', code: 'CLOSED' });
  const current = fresh.store.scope(fresh.scope.id), run = fresh.store.beginRun(current);
  const unavailable = inspectWorkingStateContinuation({ vault: fresh.vault, run, identity: WHO,
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [f.ref], read: true, choiceUse: true } });
  assert.equal(unavailable.status, 'NEEDS_RESELECT'); assert.deepEqual(unavailable.roles, [{ role: 'adoptedConclusion', reason: 'SOURCE_UNAVAILABLE' }]);
  const off = fresh.store.setLearningConsent(current, false), restored = fresh.store.setLearningConsent(off, true);
  const afterConsent = inspectWorkingStateContinuation({ vault: fresh.vault, run: fresh.store.beginRun(restored), identity: WHO,
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [f.ref], read: true, choiceUse: true } });
  assert.equal(afterConsent.status, 'REFUSED'); assert.equal(afterConsent.reason, 'RETAINED_AUTHORITY_CHANGED');
  assert.throws(() => nextProposal.exportJson(), code('STALE_CONSENT'));
  assert.equal(fresh.store.read(restored, f.ref), null);
  assert.equal(f.script.calls.length, 4); f.complete();
});
