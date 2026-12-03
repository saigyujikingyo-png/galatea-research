import { syntheticTraceReference } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { MEMORY_EMBEDDING_SIZE, MEMORY_HYBRID_SIGNAL_FEATURE_SCHEMA } from '../src/memory-hybrid-retrieval.ts';
import { traceProposalFields, traceTextDigest } from '../src/memory-trace.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readPerceptualDaySources, readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import { createPerceptualDayMemory } from '../src/perceptual-day-memory.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { WHO, emptySlots } from './fixtures/anchored-live-choice-durable-child.ts';

const DAY = '2024-06-06', START = Date.UTC(2024, 5, 10), CUT = START + 4000;
const CUE = 'cobalt parcel latch';
const OLD = 'The cobalt parcel latch has the original amber stripe.';
const NEUTRAL = 'The garden watering schedule marks Tuesday.';
const RECEIVED_LATE = 'The cobalt parcel latch has the newly reported copper stripe.';
const APPROVED_LATE = 'The cobalt parcel latch has the newly approved brass stripe.';
const FIELD_SHA = 'ca5e1ebac36a0d5cf06afa284776899d8b3bae17ce1320ec1f29635e648097c8';

function rankConfig() {
  // Supply the externally pinned field artifact to exercise its actual fitted coefficients.
  const path = process.env.GALATEA_CUE_TIME_FIELD_POLICY;
  if (path) {
    const bytes = readFileSync(path);
    assert.equal(createHash('sha256').update(bytes).digest('hex'), FIELD_SHA);
    const artifact = JSON.parse(bytes);
    return { policy: artifact.result.policy, concept: artifact.binding.concept };
  }
  // Portable, deterministic rank fixture. Both profiles require a positive gap for a hit.
  const featureCount = 19; // The V2 schema has nine document features and five (signal, available) pairs.
  const threshold = { status: 'QUALIFIED', minimumTopScore: 0.1, minimumGap: 0.1 };
  return { policy: { version: 2, poolKind: 'native-4', featureSchema: MEMORY_HYBRID_SIGNAL_FEATURE_SCHEMA,
    coefficients: [0, 1, 1, ...Array(featureCount - 2).fill(0)], centers: Array(featureCount).fill(0), scales: Array(featureCount).fill(1),
    calibration: { lexical: threshold, dense: threshold, hybrid: threshold } },
  concept: { namespace: 'cue-time-regression', calibration: null, forgetHalfLifeMs: 86_400_000,
    steps: 3, damping: 0.6, associationWeight: 0.5 } };
}

function vector(index) {
  return Array.from({ length: MEMORY_EMBEDDING_SIZE }, (_, i) => Number(i === index));
}

function decision(option, query) {
  return JSON.stringify({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])),
    payloads: query === undefined ? {} : { RECALL: { query } } });
}

function publish(store, run, original, statement) {
  const record = original.record, recipe = traceTextDigest('cue fixture approves one item');
  const formation = traceTextDigest(statement);
  const trace = { version: 1, kind: 'memory_trace', referenceDigest: syntheticTraceReference, qualification: 'MODEL_CLAIMS_NOT_VERIFIED', language: 'en',
    statement, semanticKind: 'fact', semantics: { subject: { kind: 'named', text: statement === NEUTRAL ? 'garden schedule' : 'parcel latch' },
      relation: 'reports', value: null, polarity: 'positive', modality: 'asserted' },
    validFromDay: DAY, validToDay: null, source: record, formationSha256: formation, extractionRecipeSha256: recipe,
    contributors: [{ itemId: 0, op: 'assert', targets: [], spans: [
      { start: 0, end: original.content.length, quoteSha256: traceTextDigest(original.content) }] }] };
  const receipt = store.publishApprovedPerceptualMemories(run, {
    source: { version: 1, kind: 'perceptual_memory_source', referenceDigest: syntheticTraceReference, record, formationSha256: formation, extractionRecipeSha256: recipe,
      topology: [{ id: 0, op: 'assert', targets: [] }], rejected: [], suppressedItemIds: [], approvedItemIds: [0], invalidations: [] },
    items: [{ itemId: 0, proposal: { ...traceProposalFields(trace), trace } }],
  });
  assert.equal(receipt.currentStatus, 'active');
  return receipt.results[0].ref;
}

test('a backdated publication cannot change an earlier cue recall or its next counted prompt', async t => {
  const root = mkdtempSync(join(tmpdir(), 'cue-time-recall-'));
  const wall = createManualLiveChoiceClock(START);
  const monotonic = createManualLiveChoiceClock(1000);
  const seconds = createManualLiveChoiceClock(START / 1000);
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'), authorityId: 'cue-time',
    custodyDomain: 'synthetic-cue-authority' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'cue-time', identity: 'cue-time-instance',
    storageDomain: 'synthetic-cue-vault', keys: generateKeySet(), authority, schemaVersion: 3 }, 20,
  { clock: { wall: wall.read, monotonic: monotonic.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(scope);
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const service = createChatHttpService({ publicOrigin: 'https://cue-time.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: monotonic.read } });
  const journal = join(root, 'journal');
  mkdirSync(journal);
  const body = 'cue-body', session = 'cue-session', edgeClock = 'cue-clock';
  const cycle = createPerceptualCycle({ instanceDirectory: journal, journalId: 'cue-journal',
    body: { body_id: body, label: 'synthetic' }, clock: seconds.read, monotonic: seconds.read, send: () => 'not_sent' });
  let host;
  t.after(() => { host?.close(); cycle.close(); service.owner.close(); memory.close(); vault.close(); authority.close(); });

  let seq = 0;
  const frame = () => ({ iface: EDGE_IFACE, body_id: body, session, seq: ++seq });
  assert.equal(cycle.receive({ ...frame(), kind: 'link_echo', nonce: cycle.probe().nonce, clocks: { [edgeClock]: 100 } }).outcome, 'ADMITTED');
  function advance(offset) {
    wall.advanceTo(START + offset);
    seconds.advanceTo((START + offset) / 1000);
  }
  function hear(received, observed, raw) {
    advance(received);
    const tEnd = 100 + observed / 1000;
    const admitted = cycle.receive({ ...frame(), kind: 'observed', sense: 'mic', artifact: { asr: 'fixture' }, label_ns: 'cue-labels',
      calib: { asr: 'fixture' }, t_start: tEnd - .05, t_end: tEnd, clock: edgeClock, clock_unc: 0, valid_until: null,
      stage: 'final', segment: seq, content: raw, confidence: .9, alternatives: [], lang: 'en', affect_other: null, events: [],
      track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null });
    assert.equal(admitted.outcome, 'ADMITTED', JSON.stringify(admitted));
    const page = readPerceptualDaySources(cycle, { fromMs: START, untilMs: wall.read() + 10, throughSequence: null, afterSequence: 0, limit: 8 });
    const selected = page.rows.map(row => readPerceptualMemoryInput(cycle, row.historyIndex)).find(r => r?.content === raw);
    assert.ok(selected, 'native journal must contain the synthetic source');
    return selected;
  }
  const old = publish(store, run, hear(1000, 950, 'The station log described the first paint band.'), OLD);
  const other = publish(store, run, hear(2000, 1950, 'The watering log mentioned its weekday.'), NEUTRAL);
  const waiting = hear(3000, 2950, 'The pending desk log described a separate paint band.');
  const delayed = hear(5000, 3950, 'The delayed desk log described a second paint band.');
  assert.ok(waiting.record.receivedAtMs < CUT && delayed.record.receivedAtMs > CUT);
  assert.ok(delayed.record.observedAtMs !== null && delayed.record.observedAtMs < CUT);
  const lateSource = publish(store, run, delayed, RECEIVED_LATE);
  advance(6000);
  const lateApproval = publish(store, run, waiting, APPROVED_LATE);
  advance(7000);
  assert.ok(store.read(run, other).recordedAt < CUT);
  for (const ref of [lateApproval, lateSource]) {
    const value = store.read(run, ref);
    assert.ok(value.recordedAt > CUT && value.trace.validFromDay === DAY);
  }

  const sent = [], counted = [], encodes = [], replies = [];
  let originalChecks = 0;
  createPerceptualDayMemory({ cycle, store, currentRun: () => run, currentChoice: () => undefined,
    bind() { assert.fail('recall must not bind a new grant'); }, claimLookupBudget: 1,
    authorizeOriginal() { originalChecks++; return false; } });
  const worker = createAnchoredLiveChoiceWorker({ vault, memory, clock: monotonic.read, limits: { total: 20, hourly: 20, daily: 20 },
    raw: { generate(request) {
      assert.equal(request.validateBeforeSend(), true);
      sent.push(JSON.stringify(request.messages));
      assert.ok(replies.length);
      return Promise.resolve(replies.shift());
    } } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'cue-subject', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const grant = refs => ({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE',
    refs, read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' });
  host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service, clock: monotonic.read, timeoutMs: 5000,
    route: { lease: 'cue-time-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
    contextGrant: grant([old, other]), cognitiveCycle: { self: () => self.context({ kind: 'identity' }), perception: cycle.port,
      context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768, tokenizerId: 'cue-test-counter',
        countMessages(messages) { counted.push(JSON.stringify(messages)); return messages.length; } },
      decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 11,
        read: () => ({ initiative: false, modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } }) },
      recall: { strategy: 'concept-q-v2', scope: 'native-4', modelId: 'synthetic-cue-vectors-v1', limit: 1, ...rankConfig(),
        encode(input) {
          assert.equal(input.validateBeforeSend(), true);
          encodes.push({ cue: input.query, candidates: input.candidates.map(item => ({ ref: item.ref, text: item.text })) });
          return Promise.resolve({ query: vector(0), candidates: input.candidates.map(item => ({
            ref: item.ref, embedding: vector(item.text === NEUTRAL ? 1 : 0) })) });
        } },
    } });
  async function observe(name, refs, knownByMs = CUT) {
    host.replaceContextGrant(grant(refs));
    const query = JSON.stringify({ dayClaim: 2, cue: CUE, day: DAY, knownByMs, basis: 'note' });
    const call = async (suffix, expected, reply) => {
      const before = sent.length, firstCount = counted.length;
      replies.push(reply);
      const result = await host.considerCognitive({ requestId: name + '-' + suffix, selection: host.select(emptySlots()) });
      assert.ok(result.kind === 'SELECTED' && result.option === expected, JSON.stringify(result));
      assert.equal(sent.length, before + 1);
      assert.ok(counted.slice(firstCount).includes(sent.at(-1)), 'exact outbound request was counted');
      return result;
    };
    const before = encodes.length;
    const result = await call('ask', 'RECALL', decision('RECALL', query));
    assert.equal(encodes.length, before + 1, 'one physical encode per question');
    const hits = host.readRecallCandidates(result.candidates);
    const snapshot = host.inspectRecallCandidates(result.candidates);
    assert.deepEqual(snapshot.candidates.map(item => ({ id: item.memory.id, revision: item.memory.revision })), hits);
    await call('read', 'SILENT', decision('SILENT'));
    const data = JSON.parse(sent.at(-1)).flatMap(message => {
      if (typeof message.content !== 'string' || !message.content.startsWith('{')) return [];
      try { return [JSON.parse(message.content)]; } catch { return []; }
    });
    const context = data.find(item => item.purpose === 'bounded-cognitive-cycle-context');
    const reported = data.find(item => item.purpose === 'native-day-claim');
    assert.ok(context && reported, 'next counted request contains memory context and claim result');
    assert.equal(reported.requestId, result.cycleId);
    return { encode: encodes.at(-1), hits, claim: { outcome: result.dayClaim.outcome, reason: result.dayClaim.reason,
      statement: result.dayClaim.statement, witness: result.dayClaim.witness?.ref ?? null, lookup: result.dayClaim.lookup,
      episode: result.dayClaim.episode },
      next: { outcome: reported.outcome, memory: context.memory, cited: reported.citedMemoryId,
        knownByMs: reported.knownByMs, navigation: reported.navigation, timeline: reported.timeline, links: reported.links } };
  }

  const oldPool = [old, other];
  const base = await observe('past', oldPool);
  const afterReceipt = await observe('past-late-receipt', [...oldPool, lateSource]);
  const afterApproval = await observe('past-late-approval', [...oldPool, lateApproval]);
  const single = await observe('one', [old]);
  const singlePlus = await observe('one-late-approval', [old, lateApproval]);
  const missing = await observe('unrelated', [other]);
  const missingPlus = await observe('unrelated-late-approval', [other, lateApproval]);
  const later = await observe('known-later', [...oldPool, lateSource, lateApproval], wall.read());
  if (process.env.GALATEA_CUE_TIME_REPORT === '1') t.diagnostic(JSON.stringify(
    [base, afterReceipt, afterApproval, single, singlePlus, missing, missingPlus, later].map(x => ({
      cue: x.encode.cue, sent: x.encode.candidates.map(y => y.text), hits: x.hits.length,
      claim: x.claim.outcome, reason: x.claim.reason, navigation: x.next.navigation,
      next: x.next.memory.map(y => ({ text: y.text, score: y.rank.score })) }))));

  assert.equal(base.encode.cue, CUE);
  assert.deepEqual(base.encode.candidates, [{ ref: old, text: OLD }, { ref: other, text: NEUTRAL }]);
  assert.deepEqual(base.hits, [old]);
  assert.equal(base.claim.outcome, 'ATTRIBUTED_NOTE');
  assert.equal(base.claim.statement, OLD);
  assert.deepEqual(base.claim.witness, old);
  assert.deepEqual(base.claim.lookup, { budget: 1, attempts: 0, completedReads: 0 });
  assert.equal(base.next.outcome, 'ATTRIBUTED_NOTE');
  assert.deepEqual(base.next.memory.map(item => item.text), [OLD]);
  assert.equal(base.next.cited, base.next.memory[0].id);
  assert.deepEqual(base.next.navigation, { route: 'SITUATION_CUE', ordinaryReason: 'accepted' });
  assert.deepEqual(base.claim.episode.candidateRefs, [old]);
  assert.equal(base.claim.episode.knownByMs, CUT);
  assert.deepEqual(base.next.timeline.map(entry => [entry.position, entry.memoryId]), [['AT', base.next.cited]]);
  assert.deepEqual(afterReceipt, base);
  assert.deepEqual(afterApproval, base);
  assert.equal(single.encode.cue, CUE);
  assert.deepEqual(single.encode.candidates, [{ ref: old, text: OLD }]);
  assert.deepEqual(single.hits, [old]);
  assert.equal(single.claim.outcome, 'ATTRIBUTED_NOTE');
  assert.equal(single.claim.statement, OLD);
  assert.deepEqual(single.next.memory.map(item => item.text), [OLD]);
  assert.deepEqual(single.next.navigation, { route: 'SITUATION_CUE', ordinaryReason: 'below-threshold' });
  assert.deepEqual(singlePlus, single);
  assert.equal(missing.encode.cue, CUE);
  assert.deepEqual(missing.encode.candidates, [{ ref: other, text: NEUTRAL }]);
  assert.deepEqual(missing.hits, []);
  assert.equal(missing.claim.outcome, 'UNKNOWN');
  assert.equal(missing.claim.statement, null);
  assert.deepEqual(missing.next, { outcome: 'UNKNOWN', memory: [], cited: null, knownByMs: CUT,
    navigation: { route: 'NO_LEAD', ordinaryReason: 'below-threshold' }, timeline: [], links: [] });
  assert.deepEqual(missingPlus, missing);
  assert.equal(later.encode.cue, CUE);
  assert.deepEqual(later.encode.candidates.map(item => item.text), [OLD, NEUTRAL, RECEIVED_LATE, APPROVED_LATE]);
  assert.equal(later.claim.reason, 'AMBIGUOUS');
  assert.equal(later.claim.statement, null);
  assert.deepEqual(later.next.memory, []);
  assert.equal(later.next.cited, null);
  assert.equal(originalChecks, 0);
});
