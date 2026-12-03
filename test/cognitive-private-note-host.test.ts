import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredFault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredLiveChoiceReceiptContext,
  createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import type { ChatHttpService } from '../src/chat-http-service.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';
import { PRIVATE_NOTE_PROTOCOL } from '../src/cognitive-private-note-codec.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import type { PrivateNoteChoiceRequest, PrivateThinkNote } from '../src/live-choice-host.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import type { WorkingStateSelection } from '../src/private-working-state.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { publish } from './retrieval-fixtures.ts';
import { MemoryStore } from '../src/store.ts';
import type { HostVoiceCollection } from '../src/voice-asset-contract.ts';
import { memoryFlowFixture, login, tlsClient } from './fixtures/text-instance-memory-flow.ts';
import { receive } from './fixtures/text-instance-inbox-wiring.ts';
import { emptySlots, until } from './fixtures/text-instance-launcher-child.ts';

function fixtureText(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected a text-only fixture message.');
  return value;
}

// Manual synthetic execution only. Real original vault/once/worker/permit paths,
// independent registered wall and monotonic clocks, no provider or external network.
// Every new temporary directory is retained; no original or failed evidence is overwritten.
const identity = { tenantId: 'synthetic-private-note', subjectId: 'subject',
  personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
const wire = (option: string, text?: string) => JSON.stringify({ version: 2, option,
  ...(text === undefined ? {} : { text }) });
const grant = (refs: readonly SourceRef[]) => ({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const,
  refs, read: true as const, choiceUse: true as const, disclosure: 'BOUND_ROUTE' as const });
const completed = { state: 'completed_no_output', reserved: true, deliveryId: null };

function fixture(t: TestContext) {
  const root = mkdtempSync(join(tmpdir(), 'private-note-host-'));
  assert(!root.toLowerCase().includes('onedrive'));
  t.diagnostic('SYNTHETIC_EVIDENCE_RETAINED: ' + root);
  t.mock.method(globalThis, 'fetch', () => { throw new Error('PRIVATE_NOTE_NETWORK_FORBIDDEN'); });
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000);
  let fault: ((point: AnchoredFault) => void) | undefined;
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'),
    authorityId: 'synthetic-note-authority', custodyDomain: 'synthetic-note-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-note-vault',
    identity: 'synthetic-note-instance', storageDomain: 'synthetic-note-payload', authority, keys: generateKeySet() },
  16, { clock: { wall: wall.read, monotonic: mono.read }, fault: point => fault?.(point) });
  const store = vault.store, scope = store.ensureScope(identity);
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  type Request = Parameters<RawTextPort['generate']>[0];
  const calls: Request[] = [], steps: Array<(request: Request) => Promise<string>> = [], releases: Array<() => void> = [];
  const stats = { dispatches: 0 };
  const raw: RawTextPort = Object.freeze({ generate(request: Request) {
    calls.push(request);
    const step = steps.shift();
    return step ? step(request) : Object.freeze(Promise.reject(new Error('UNPLANNED_NOTE_RAW')));
  } });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  const hosts: Array<ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>> = [], services: ChatHttpService[] = [];
  const mount = (refs: SourceRef[] = [], run?: RunTicket, hostVoiceCollection?: HostVoiceCollection) => {
    const actual = createChatHttpService({ publicOrigin: 'https://private-note.synthetic.invalid',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
      clock: { wall: wall.read, monotonic: mono.read } });
    services.push(actual);
    const service = actual; // Preserve the original service/port attestation and receipt episode.
    const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run: run ?? store.beginRun(store.scope(scope.id)),
      identity, service, route: { lease: 'synthetic-note-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
        decide: true, takeInput: true, express: true }, contextGrant: grant(refs), timeoutMs: 1000, clock: mono.read,
      ...(hostVoiceCollection === undefined ? {} : { hostVoiceCollection }) });
    hosts.push(host); return host;
  };
  const answer = (value: string, beforeGate?: () => void) => steps.push(request => {
    beforeGate?.();
    if (request.validateBeforeSend() !== true) return Object.freeze(Promise.reject(new Error('NOTE_GATE_DENIED')));
    stats.dispatches++; return Object.freeze(Promise.resolve(value));
  });
  const hold = (value: string) => {
    let release!: () => void;
    const promise = Object.freeze(new Promise<string>(resolve => { release = () => resolve(value); }));
    releases.push(release);
    steps.push(request => {
      if (request.validateBeforeSend() !== true) return Object.freeze(Promise.reject(new Error('NOTE_GATE_DENIED')));
      stats.dispatches++; return promise;
    });
    return release;
  };
  const idle = () => until(() => hosts.every(host => !host.snapshot().actualPending));
  const enter = async (host: ReturnType<typeof mount>, selection: WorkingStateSelection, requestId = 'enter') => {
    answer(JSON.stringify({ version: 1, choice: 'ENTER' }));
    assert.equal((await host.consider({ requestId, selection })).kind, 'DECIDED'); await idle();
  };
  const issue = async (host: ReturnType<typeof mount>, selection: WorkingStateSelection, requestId: string,
    text: string, previousNote?: PrivateThinkNote): Promise<PrivateThinkNote> => {
    answer(wire('THINK', text));
    const result = await host.considerSevenWithPrivateNote({ requestId, selection, maxNoteBytes: 128,
      ...(previousNote === undefined ? {} : { previousNote }) });
    await idle();
    if (result.kind !== 'SELECTED' || result.option !== 'THINK') assert.fail('Native note not issued: ' + JSON.stringify(result));
    return result.note;
  };
  const seed = (key: string, validTo: number | null = null) => {
    const source = store.acceptEvent(store.scope(scope.id), { source: 'synthetic-private-note', eventKey: key,
      evidence: { speakerId: identity.subjectId, speakerRole: 'subject', mode: 'self_report',
        selectedText: 'Synthetic note source ' + key, occurredAt: null } });
    const ref = publish(store, store.scope(scope.id), [source], { kind: 'claim', basis: 'self_report',
      statement: 'Synthetic selected memory ' + key, validFrom: null, validTo });
    return { source, ref };
  };
  t.after(async () => {
    fault = undefined;
    for (const release of releases) release();
    for (const host of hosts) host.close();
    await idle();
    for (const service of services) service.owner.close();
    memory.close(); vault.close(); authority.close();
  });
  return { root, wall, mono, vault, store, scope, mount, calls, stats, answer, hold, idle, enter, issue, seed,
    fault(hook: (point: AnchoredFault) => void) { fault = hook; } };
}

test('private THINK is explicit, from one raw final, no input, metadata-only and durably completed before issuance', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()), receipts = createAnchoredLiveChoiceReceiptContext(host);
  const request = { requestId: 'note', selection, maxNoteBytes: 128 };
  assert.deepEqual(await host.considerSevenWithPrivateNote(request), { kind: 'NOT_STARTED', code: 'NOT_PARTICIPATING' });
  assert.equal(f.calls.length, 0); await f.enter(host, selection);
  const text = 'SYNTHETIC_PRIVATE_NOTE_SENTINEL', note = await f.issue(host, selection, 'note', text);
  assert(Object.isFrozen(note)); assert.equal(Object.getPrototypeOf(note), null); assert.deepEqual(Reflect.ownKeys(note), []);
  assert.equal(JSON.stringify(note), '{}'); assert.deepEqual(f.vault.requestReceipt('note'), completed);
  assert.equal(f.calls.length, 2); assert.equal(host.snapshot().lastCycle?.inputTaken, false);
  assert.deepEqual(host.snapshot().lastCycle?.result, { kind: 'SELECTED', cycleId: 'note', option: 'THINK',
    delivery: null, protocol: PRIVATE_NOTE_PROTOCOL });
  const view = receipts.read(); assert.equal(view.kind, 'AVAILABLE'); assert.equal(view.entries[0]?.option, 'THINK');
  assert.equal(view.entries[0]?.durableState, 'completed_no_output'); assert(!JSON.stringify(view).includes(text));
  f.answer(wire('SILENT'));
  const result = await host.considerSevenWithPrivateNote({ requestId: 'consume', selection, maxNoteBytes: 1, previousNote: note });
  assert.deepEqual(result, { kind: 'SELECTED', cycleId: 'consume', option: 'SILENT', delivery: null }); await f.idle();
  const messages = f.calls.at(-1)!.messages;
  assert(messages.some(message => message.role === 'user' && fixtureText(message.content).includes(text)));
  assert(messages.filter(message => message.role === 'system').every(message => !fixtureText(message.content).includes(text)));
  assert.equal(f.calls.length, 3); assert.equal(host.snapshot().lastCycle?.inputTaken, false);
  assert.equal(host.snapshot().callsConsumed, f.vault.reserved);
  assert(!JSON.stringify(host.snapshot()).includes(text)); assert(!JSON.stringify(receipts.read()).includes(text));
});

test('duplicate ID wins before forged handles or PWS reads; refusal does not consume the pending native note', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  const note = await f.issue(host, selection, 'original', 'Synthetic duplicate note');
  let touched = 0;
  const foreign = new Proxy({}, { get() { touched++; throw new Error('FOREIGN_READ'); },
    getPrototypeOf() { touched++; throw new Error('FOREIGN_PROTO'); } });
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'original',
    selection: foreign as WorkingStateSelection, previousNote: foreign as PrivateThinkNote, maxNoteBytes: 128 }),
  { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.equal(touched, 0);
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'foreign', selection,
    previousNote: foreign as PrivateThinkNote, maxNoteBytes: 128 }), { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(touched, 0); assert.equal(f.calls.length, 2);
  f.answer(wire('SILENT'));
  assert.equal((await host.considerSevenWithPrivateNote({ requestId: 'consume-original', selection, previousNote: note, maxNoteBytes: 128 })).kind, 'SELECTED');
  await f.idle();
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'reuse', selection, previousNote: note, maxNoteBytes: 128 }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.calls.length, 3);
});

test('a consuming note cannot offer even with original BOUND_ROUTE disclosure; UNKNOWN is not refunded', async t => {
  const f = fixture(t), item = f.seed('disclosure'), host = f.mount([item.ref]);
  const selection = host.select({ ...emptySlots(), goal: item.ref }); await f.enter(host, selection);
  const note = await f.issue(host, selection, 'private', 'Synthetic nonpublic working note');
  f.answer(wire('SPEAK', 'Synthetic must not be offered'));
  const result = await host.considerSevenWithPrivateNote({ requestId: 'deny-public', selection, maxNoteBytes: 128, previousNote: note });
  assert.deepEqual(result, { kind: 'UNKNOWN', cycleId: 'deny-public', code: 'OUTPUT_DISABLED' }); await f.idle();
  assert.deepEqual(f.vault.requestReceipt('deny-public'), { state: 'unknown', reserved: true, deliveryId: null });
  assert.equal(host.snapshot().lastCycle?.inputTaken, false); assert.equal(f.vault.reserved, 3);
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'deny-public', selection, maxNoteBytes: 128, previousNote: note }),
    { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'no-refund', selection, maxNoteBytes: 128, previousNote: note }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.calls.length, 3);
});

test('a successor inherits the original 60000 ms deadline independently of the Store wall domain', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  const first = await f.issue(host, selection, 'first', 'Synthetic first deadline note');
  f.mono.advanceTo(60_000); // Original note was issued at 1000: only 1000 ms remain.
  const second = await f.issue(host, selection, 'second', 'Synthetic successor note', first);
  assert.equal(f.wall.read(), 100_000, 'Store wall is not the note clock');
  f.mono.advanceTo(61_000);
  const before = f.vault.head;
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'expired', selection, maxNoteBytes: 128, previousNote: second }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.calls.length, 3); assert.deepEqual(f.vault.head, before);
  assert.equal(f.vault.requestReceipt('expired'), null);
});

test('original selected-source expiry inside the final raw gate denies dispatch after consuming the note', async t => {
  const f = fixture(t), item = f.seed('short', 100_050), host = f.mount([item.ref]);
  const selection = host.select({ ...emptySlots(), goal: item.ref }); await f.enter(host, selection);
  const note = await f.issue(host, selection, 'source-note', 'Synthetic source-bound note');
  f.answer(wire('THINK', 'Must never issue'), () => f.wall.advanceTo(100_050));
  const result = await host.considerSevenWithPrivateNote({ requestId: 'expire-before-send', selection, maxNoteBytes: 128, previousNote: note });
  assert.equal(result.kind, 'UNKNOWN'); assert(!('note' in result)); await f.idle();
  assert.equal(f.stats.dispatches, 2); assert.equal(f.vault.reserved, 2);
  assert.equal(f.calls.length, 3, 'raw entry is distinct from admitted dispatch');
  assert.equal(f.mono.read(), 1000);
});

test('an artifact ancestor remains a dependency even with an empty selected-memory set', async t => {
  const f = fixture(t), scope = f.store.setLearningConsent(f.store.scope(f.scope.id), true);
  const item = f.seed('artifact-ancestor', 100_020);
  const job = f.store.beginJob(scope, [item.ref], 'training'), lease = f.store.claimLease(scope, job.id);
  const artifact = f.store.registerArtifact(scope, job.id, lease.token, { sha256: 'a'.repeat(64), implementation: 'synthetic-only' });
  const run = f.store.activateArtifact(scope, artifact.id), host = f.mount([], run), selection = host.select(emptySlots());
  await f.enter(host, selection);
  const note = await f.issue(host, selection, 'artifact-note', 'Synthetic artifact-bound note');
  f.wall.advanceTo(100_020);
  const result = await host.considerSevenWithPrivateNote({ requestId: 'expired-artifact', selection, maxNoteBytes: 128, previousNote: note });
  assert.equal(result.kind, 'NOT_STARTED'); assert.equal(f.calls.length, 2);
  assert.equal(f.vault.requestReceipt('expired-artifact'), null);
});

for (const change of ['select', 'grant', 'pause', 'other-choice'] as const) {
  test('the next-note slot is retired by ' + change + ' and cannot revive', async t => {
    const f = fixture(t), host = f.mount(); let selection = host.select(emptySlots());
    await f.enter(host, selection);
    const note = await f.issue(host, selection, 'retire-note', 'Synthetic retire note');
    if (change === 'select') selection = host.select(emptySlots());
    if (change === 'grant') { host.replaceContextGrant(grant([])); selection = host.select(emptySlots()); }
    if (change === 'pause') {
      host.pause(); host.resume(); selection = host.select(emptySlots()); await f.enter(host, selection, 'reenter');
    }
    if (change === 'other-choice') {
      f.answer(JSON.stringify({ version: 1, option: 'SILENT' }));
      assert.equal((await host.considerSeven({ requestId: 'other', selection })).kind, 'SELECTED'); await f.idle();
    }
    const before = f.calls.length;
    assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'retired', selection, maxNoteBytes: 128, previousNote: note }),
      { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
    assert.equal(f.calls.length, before); assert.equal(f.vault.requestReceipt('retired'), null);
  });
}

test('private consumption preserves UNKNOWN, original spend and an ignored-abort physical hold', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  const note = await f.issue(host, selection, 'held-note', 'Synthetic held note');
  const release = f.hold(wire('THINK', 'Late note cannot issue'));
  const pending = host.considerSevenWithPrivateNote({ requestId: 'held-consumer', selection, maxNoteBytes: 128, previousNote: note });
  await until(() => f.stats.dispatches === 3);
  host.pause();
  assert.deepEqual(await pending, { kind: 'UNKNOWN', cycleId: 'held-consumer', code: 'PAUSED' });
  host.resume(); assert.equal(host.snapshot().actualPending, true);
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'while-held', selection, maxNoteBytes: 128, previousNote: note }),
    { kind: 'NOT_STARTED', code: 'BUSY' });
  assert.deepEqual(f.vault.requestReceipt('held-consumer'), { state: 'unknown', reserved: true, deliveryId: null });
  assert.equal(f.vault.reserved, 3); release(); await f.idle();
  const nextSelection = host.select(emptySlots()); await f.enter(host, nextSelection, 'reenter');
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'no-late-revival', selection: nextSelection, maxNoteBytes: 128, previousNote: note }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.calls.length, 4);
});

test('a failed original no-output commit issues no private handle and keeps failure evidence', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  let commits = 0, fired = false;
  f.fault(point => {
    if (point === 'stage-written' && ++commits === 3) { fired = true; throw new Error('SYNTHETIC_COMPLETE_FAILURE'); }
  });
  f.answer(wire('THINK', 'Uncommitted note'));
  const result = await host.considerSevenWithPrivateNote({ requestId: 'completion-fault', selection, maxNoteBytes: 128 });
  assert(fired); assert.equal(result.kind, 'UNKNOWN'); assert(!('note' in result)); await f.idle();
  assert(!JSON.stringify(host.snapshot()).includes('Uncommitted note'));
  assert.equal(f.stats.dispatches, 2);
});

test('source proof retention is bounded at eight cycles without retaining an old body chain', async t => {
  const f = fixture(t), host = f.mount(), selection = host.select(emptySlots()); await f.enter(host, selection);
  let note: PrivateThinkNote | undefined;
  for (let index = 0; index < 8; index++) {
    note = await f.issue(host, selection, 'bounded-' + index, 'SYNTHETIC_NOTE_STEP_' + index, note);
    if (index > 1) {
      const text = JSON.stringify(f.calls.at(-1)!.messages);
      assert(text.includes('SYNTHETIC_NOTE_STEP_' + (index - 1)));
      assert(!text.includes('SYNTHETIC_NOTE_STEP_' + (index - 2)));
    }
  }
  assert(note);
  const before = f.vault.head;
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'proof-overflow', selection, maxNoteBytes: 128, previousNote: note }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.calls.length, 9); assert.deepEqual(f.vault.head, before); assert.equal(f.vault.requestReceipt('proof-overflow'), null);
  f.answer(JSON.stringify({ version: 1, option: 'SILENT' }));
  assert.equal((await host.considerSeven({ requestId: 'stop-chain', selection })).kind, 'SELECTED'); await f.idle();
});

test('a handle cannot cross owners or enter V1 and caller bodies, grants, receipts and inboxes are refused', async t => {
  const f = fixture(t), first = f.mount(), selection = first.select(emptySlots()); await f.enter(first, selection);
  const note = await f.issue(first, selection, 'owner-note', 'Synthetic owner-bound note');
  const second = f.mount(), secondSelection = second.select(emptySlots()); await f.enter(second, secondSelection, 'second-enter');
  assert.deepEqual(await second.considerSevenWithPrivateNote({ requestId: 'cross-owner', selection: secondSelection, maxNoteBytes: 128, previousNote: note }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.deepEqual(await first.considerSeven({ requestId: 'v1-note', selection, previousNote: note } as never),
    { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
  for (const key of ['text', 'sourceRefs', 'grant', 'receiptContext', 'inbox', 'body', 'hostVoice']) {
    const request = { requestId: 'extra-' + key, selection, maxNoteBytes: 128, [key]: {} } as unknown as PrivateNoteChoiceRequest;
    assert.deepEqual(await first.considerSevenWithPrivateNote(request), { kind: 'NOT_STARTED', code: 'INVALID_REQUEST' });
  }
  assert.equal(f.calls.length, 3);
  f.answer(wire('SILENT'));
  assert.equal((await first.considerSevenWithPrivateNote({ requestId: 'owner-still-valid', selection, maxNoteBytes: 128, previousNote: note })).kind, 'SELECTED');
  await f.idle();
});

test('a valid constructor hostVoice declaration is refused for the private-note slice', async t => {
  const f = fixture(t);
  const voice: HostVoiceCollection = { version: 'HostVoiceCollection/0.1',
    identity: { tenantId: identity.tenantId, subjectId: identity.subjectId, personaId: identity.personaId },
    generation: 1, entries: [], current: { state: 'UNSELECTED' } };
  const host = f.mount([], undefined, voice), selection = host.select(emptySlots()); await f.enter(host, selection);
  assert.deepEqual(await host.considerSevenWithPrivateNote({ requestId: 'voice-combination', selection, maxNoteBytes: 128 }),
    { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.calls.length, 1); assert.equal(f.vault.requestReceipt('voice-combination'), null);
});

test('the real TextInstance facade binds an optional query without searching and cannot restore a note on reopen', async t => {
  const f = await memoryFlowFixture(t, 'scripted'), instance = await f.launch(await f.config());
  const receipts = instance.openReceiptContext(); // Native history must be attached before the first cycle.
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  const selection = instance.select(emptySlots());
  f.raw.answer(JSON.stringify({ version: 1, choice: 'ENTER' }));
  assert.equal((await instance.consider({ requestId: 'launcher-enter', selection })).kind, 'DECIDED'); await idle();
  const search = t.mock.method(MemoryStore.prototype, 'searchPublishedRefsForRun', () => {
    assert.fail('THINK must not execute a recall search to manufacture source proof');
  });
  const query = 'SYNTHETIC_DECLARED_QUERY', text = 'Synthetic final note from the original raw result';
  f.raw.answer(wire('THINK', text));
  const result = await instance.considerSevenWithPrivateNote({ requestId: 'launcher-note', selection,
    maxNoteBytes: 128, recall: { query, limit: 1 } });
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.option, 'THINK'); await idle();
  assert.equal(search.mock.calls.length, 0); assert(f.raw.calls.at(-1)!.messages.includes(query));
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, false);
  const note = result.note;
  assert(!JSON.stringify(receipts.read()).includes(text));
  f.raw.answer(wire('SILENT'));
  assert.equal((await instance.considerSevenWithPrivateNote({ requestId: 'launcher-consume', selection,
    maxNoteBytes: 128, previousNote: note })).kind, 'SELECTED'); await idle();
  assert(f.raw.calls.at(-1)!.messages.includes(text)); assert.equal(search.mock.calls.length, 0);
  f.raw.answer(wire('THINK', 'Synthetic note lost on close'));
  const pending = await instance.considerSevenWithPrivateNote({ requestId: 'launcher-before-close', selection, maxNoteBytes: 128 });
  assert.equal(pending.kind, 'SELECTED'); assert.equal(pending.option, 'THINK'); await idle();
  search.mock.restore();
  const scopeId = instance.descriptor.scopeId;
  await instance.close();
  const reopened = await f.launch(await f.config(scopeId)), nextSelection = reopened.select(emptySlots());
  f.raw.answer(JSON.stringify({ version: 1, choice: 'ENTER' }));
  assert.equal((await reopened.consider({ requestId: 'launcher-reenter', selection: nextSelection })).kind, 'DECIDED');
  await until(() => !reopened.snapshot().live.actualPending);
  const calls = f.raw.calls.length;
  assert.deepEqual(await reopened.considerSevenWithPrivateNote({ requestId: 'launcher-before-close',
    selection: nextSelection, maxNoteBytes: 128, previousNote: pending.note }),
  { kind: 'NOT_STARTED', code: 'INTERACTION_TERMINATED' });
  assert.deepEqual(await reopened.considerSevenWithPrivateNote({ requestId: 'launcher-after-open',
    selection: nextSelection, maxNoteBytes: 128, previousNote: pending.note }),
  { kind: 'NOT_STARTED', code: 'AUTHORITY_DENIED' });
  assert.equal(f.raw.calls.length, calls); f.complete();
});

test('native TLS facts show private cycles leave queued input untouched and cannot offer a consuming note', async t => {
  const f = await memoryFlowFixture(t, 'scripted'), config = await f.config(), instance = await f.launch(config);
  const receipts = instance.openReceiptContext(), selection = instance.select(emptySlots());
  const client = tlsClient(t, config.tls.port), session = await login(client, () => instance.issuePairingCode());
  const stream = await client.events(session), ready = await stream.next('READY');
  const queued = 'SYNTHETIC_LIVE_INPUT_REMAINS_QUEUED', privateText = 'SYNTHETIC_NOTE_STAYS_PRIVATE';
  await receive(client, session, queued, 'live', ready); assert.equal(f.raw.calls.length, 0);
  const idle = () => until(() => !instance.snapshot().live.actualPending);
  f.raw.answer(JSON.stringify({ version: 1, choice: 'ENTER' }));
  assert.equal((await instance.consider({ requestId: 'tls-enter', selection })).kind, 'DECIDED'); await idle();
  f.raw.answer(wire('THINK', privateText));
  const note = await instance.considerSevenWithPrivateNote({ requestId: 'tls-note', selection, maxNoteBytes: 128 });
  assert.equal(note.kind, 'SELECTED'); assert.equal(note.option, 'THINK'); await idle();
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, false);
  assert(!f.raw.calls.at(-1)!.messages.includes(queued));
  f.raw.answer(wire('ASK', 'SYNTHETIC_CONSUMER_MUST_NOT_SEND'));
  assert.deepEqual(await instance.considerSevenWithPrivateNote({ requestId: 'tls-denied', selection,
    maxNoteBytes: 128, previousNote: note.note }), { kind: 'UNKNOWN', cycleId: 'tls-denied', code: 'OUTPUT_DISABLED' }); await idle();
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, false);
  assert(!f.raw.calls.at(-1)!.messages.includes(queued)); assert(f.raw.calls.at(-1)!.messages.includes(privateText));
  const view = receipts.read(); assert.equal(view.kind, 'AVAILABLE');
  assert.equal(view.entries[0]?.durableState, 'unknown'); assert.equal(view.entries[0]?.offer, 'NOT_OBSERVED');
  f.raw.answer(JSON.stringify({ version: 1, choice: 'SILENT' }));
  assert.equal((await instance.consider({ requestId: 'tls-explicit-input', selection })).kind, 'DECIDED'); await idle();
  assert.equal(instance.snapshot().live.lastCycle?.inputTaken, true);
  assert(f.raw.calls.at(-1)!.messages.includes(queued), 'only the later explicit original cycle takes the queued input');
  const publicText = 'SYNTHETIC_FRESH_PUBLIC_CHOICE';
  f.raw.answer(wire('SPEAK', publicText));
  const spoken = await instance.considerSevenWithPrivateNote({ requestId: 'tls-fresh-public', selection, maxNoteBytes: 128 });
  assert.equal(spoken.kind, 'SELECTED'); assert.equal(spoken.option, 'SPEAK'); await idle();
  const frame = await stream.next('PUBLIC_TEXT'); assert.equal(frame.text, publicText);
  stream.expectEnd(); await instance.close(); await until(() => stream.ended());
  assert.deepEqual(stream.frames.filter(value => value.kind === 'PUBLIC_TEXT').map(value => value.text), [publicText]);
  assert.equal(f.raw.calls.length, 5); f.complete();
});
