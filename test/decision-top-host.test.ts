import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord } from '../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';

// Actual Core Host/ingress/journal, fresh synthetic storage and scripted Raw.
// The resource sample and message counter are doubles, not device/tokenizer/model evidence.
const BODY = 'decision-top-body', SESSION = 'decision-top-session', CLOCK = 'decision-top-clock';
const identity = { tenantId: 'top-test-tenant', subjectId: 'top-test-subject',
  personaId: 'top-test-persona', relationshipId: 'top-test-relationship' };
const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const all = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
const slots = () => ({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
const answerText = 'A synthetic spoken answer.';
function decision(tie: boolean): DecisionV5 {
  return { version: 5,
    z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === 'SPEAK' || (tie && option === 'THINK') ? 4 : 0])) as DecisionV5['z'],
    payloads: { SPEAK: { mode: 'SAY', say: answerText }, THINK: { note: 'Synthetic private note.' } } };
}
function heard(): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq: 2,
    artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic-labels', calib: { asr: 'synthetic-calibration' },
    t_start: 99, t_end: 100, clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: 2,
    content: 'A synthetic question addressed to her.', confidence: .9, alternatives: [], lang: 'en',
    affect_other: null, events: [], track_id: null, speaker_hyp: null,
    addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null };
}
async function until(predicate: () => boolean) {
  const deadline = performance.now() + 5000;
  while (!predicate()) {
    assert(performance.now() < deadline, 'SYNTHETIC_SETTLEMENT_TIMEOUT');
    await new Promise<void>(resolve => setImmediate(resolve));
  }
}
function fixture(t: TestContext, wire: DecisionV5) {
  const directory = mkdtempSync(join(tmpdir(), 'decision-top-host-'));
  assert(!directory.toLowerCase().includes('onedrive'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const cleanup: Array<() => void> = [];
  t.after(() => { for (const close of cleanup.reverse()) close(); });
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000);
  const eyeWall = createManualLiveChoiceClock(1000), eyeMono = createManualLiveChoiceClock(1000);
  const sent: EffectorCommand[] = [];
  const perceptionDirectory = join(directory, 'perception');
  mkdirSync(perceptionDirectory);
  const owner = createPerceptualCycle({ instanceDirectory: perceptionDirectory, journalId: 'top-test-journal',
    body: { body_id: BODY, label: 'Synthetic body' }, clock: eyeWall.sample, monotonic: eyeMono.sample,
    observationVersion: 'V2', send(command) { sent.push(command); return 'handed_over'; } });
  cleanup.push(() => owner.close());
  assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 1,
    nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } }).outcome, 'ADMITTED');
  assert.deepEqual(owner.receive(heard()), { outcome: 'ADMITTED', code: null, salient: 'heard',
    trigger: { kind: 'heard', ref: { body_id: BODY, session: SESSION, seq: 2 } } });
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'top-test-authority', custodyDomain: 'top-test-custody' });
  cleanup.push(() => authority.close());
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'top-test-vault', identity: 'top-test-instance',
    storageDomain: 'top-test-storage', authority, keys: generateKeySet() }, 2, { clock: { wall: wall.read, monotonic: mono.read } });
  cleanup.push(() => vault.close());
  const scope = vault.store.ensureScope(identity), run = vault.store.beginRun(vault.store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  cleanup.push(() => memory.close());
  const calls: Parameters<RawTextPort['generate']>[0][] = [];
  const raw: RawTextPort = Object.freeze({ generate(request: Parameters<RawTextPort['generate']>[0]) {
    calls.push(request); assert.equal(request.validateBeforeSend(), true);
    return Promise.resolve(JSON.stringify(wire));
  } });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory,
    limits: { total: 2, hourly: 2, daily: 2 }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://decision-top.synthetic.invalid',
    sender: { id: 'top-test-sender', displayName: 'Synthetic' }, channel: { id: 'top-test-channel', displayName: 'Synthetic' },
    clock: { wall: wall.read, monotonic: mono.read } });
  cleanup.push(() => service.owner.close());
  const self = createSubjectSelfModelCore({ identity: { coreId: 'top-test-self', scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity, service,
    route: { lease: 'top-test-route', senderId: 'top-test-sender', channelId: 'top-test-channel', decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 5000, clock: mono.read,
    cognitiveCycle: { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-message-counter-not-tokenizer', countMessages: messages => messages.length },
      self: () => self.context({ kind: 'identity' }), perception: owner.port,
      diagnostics: { version: 'V2', maxBytes: 131072 },
      decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 11,
        read: () => ({ modulation, initiative: false }) } } });
  cleanup.push(() => host.close());
  // The native seed includes the fresh run. Find a request id using only the
  // unchanged SAMPLE draw, before calling the Host; do not ask TOP for its answer.
  function idFor(index: 0 | 1) {
    for (let n = 0; n < 1024; n++) {
      const requestId = `top-tie-${index}-${n}`;
      const seed = createHash('sha256').update(JSON.stringify([11, run, requestId])).digest().readUInt32BE(0);
      const reference = selectDecision({ decision: projectDecisionV5(wire), mask: all, modulation, initiative: false,
        seed, parameters: MODEL_ONLY_DECISION_POLICY });
      assert(reference.status === 'SELECTED' && reference.selection !== 'TOP');
      if (Math.floor(reference.draw * 2) === index) return { requestId, seed, draw: reference.draw };
    }
    throw new Error('SYNTHETIC_TIE_SEED_NOT_FOUND');
  }
  return { owner, host, vault, sent, calls, idFor };
}

test('B12: actual heard-input Host dispatches one SAY for a unique TOP SPEAK', { timeout: 15000 }, async t => {
  const f = fixture(t, decision(false));
  const requestId = 'top-host-unique';
  const result = await f.host.considerCognitive({ requestId, selection: f.host.select(slots()) });
  await until(() => !f.host.snapshot().actualPending);
  assert.equal(result.kind, 'SELECTED'); assert.equal(result.kind === 'SELECTED' && result.option, 'SPEAK');
  const selected = result.observation?.diagnostic?.decision?.selection;
  assert(selected?.selection === 'TOP');
  assert.deepEqual(selected.tied, ['SPEAK']); assert.equal(selected.draw, null);
  assert.equal(f.calls.length, 1); assert.equal(f.vault.reserved, 1);
  assert.equal(f.sent.length, 1); assert.equal(f.sent[0]!.kind, 'say');
  assert(f.sent[0]!.kind === 'say'); assert.equal(f.sent[0]!.text, answerText);
  assert(readNativePerceptualCommit(f.owner.port, requestId));
});

test('B13: actual Host tie execution follows the recorded uniform draw, for THINK and SPEAK', { timeout: 15000 }, async t => {
  for (const index of [0, 1] as const) {
    const f = fixture(t, decision(true)), expected = f.idFor(index);
    const result = await f.host.considerCognitive({ requestId: expected.requestId, selection: f.host.select(slots()) });
    await until(() => !f.host.snapshot().actualPending);
    const trace = result.observation?.diagnostic?.decision, selected = trace?.selection;
    assert(selected?.selection === 'TOP'); assert.equal(selected.status, 'SELECTED');
    assert.deepEqual(selected.tied, ['THINK', 'SPEAK']); assert.equal(trace!.seed, expected.seed);
    assert.equal(selected.draw, expected.draw); assert(selected.draw !== null);
    const chosen = selected.tied[Math.floor(selected.draw * 2)];
    assert.equal(chosen, index === 0 ? 'THINK' : 'SPEAK');
    assert.equal(result.kind, 'SELECTED'); assert.equal(result.kind === 'SELECTED' && result.option, chosen);
    assert.equal(selected.selected?.option, chosen);
    assert.equal(f.calls.length, 1); assert.equal(f.vault.reserved, 1);
    assert.equal(f.sent.length, chosen === 'SPEAK' ? 1 : 0);
    if (chosen === 'SPEAK') { assert.equal(f.sent[0]!.kind, 'say'); assert(f.sent[0]!.kind === 'say'); assert.equal(f.sent[0]!.text, answerText); }
    assert(readNativePerceptualCommit(f.owner.port, expected.requestId));
  }
});
