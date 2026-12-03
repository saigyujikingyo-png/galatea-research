import assert from 'node:assert/strict';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { denseEventForN2 } from '../src/affect-feature-input.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, consumeNativePerceptualAffect, readNativePerceptualAffectSession } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import type { AffectFeatureJournalEntry } from '../src/percept-history.ts';
import { PerceptualJournal, PerceptualJournalError } from '../src/perceptual-journal.ts';

const BODY = 'record-feature-body', SESSION = 'record-feature-session', CLOCK = 'record-feature-clock';
const ref = (seq: number) => ({ body_id: BODY, session: SESSION, seq });
const heard = (seq: number) => ({ ...ref(seq), iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic',
  artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: {}, t_start: 99, t_end: 100, clock: CLOCK,
  clock_unc: 0, valid_until: null, stage: 'final', segment: seq, content: 'PRIVATE_SYNTHETIC_WORDS', confidence: .8,
  alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
  addressed: { value: 'to_her', confidence: 1 }, retain: 'text', self_output: false, raw_ref: null });
function features(seq: number, source: number | null = 2, group: 'B12' | 'D6' = 'B12') {
  const n = group === 'B12' ? 12 : 6;
  return { ...ref(seq), iface: 'edge-perception/0.5', kind: 'affect_features',
    t_start: 99, t_end: 100, clock: CLOCK, sourceRef: source === null ? null : ref(source),
    groups: { [group]: { values: Array<number>(n).fill(.1), mask: Array<boolean>(n).fill(true), sourceVersion: 'synthetic-' + group } } };
}
function connect(owner: PerceptualCycle, seq = 1) {
  return owner.receive({ ...ref(seq), iface: 'edge-perception/0.3', kind: 'link_echo', nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } });
}
function fixture(t: TestContext, afterRecord?: () => void) {
  const directory = mkdtempSync(join(tmpdir(), 'affect-feature-recording-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const clock = createManualLiveChoiceClock(1000);
  const entries: AffectFeatureJournalEntry[] = [], batches: (readonly AffectFeatureJournalEntry[])[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'record-feature-journal',
    body: { body_id: BODY, label: 'Synthetic' }, observationVersion: 'V2', clock: clock.sample, monotonic: clock.sample,
    send() { throw new Error('MUST_NOT_SEND'); },
    affectFeatureSink(batch) { batches.push(batch); entries.push(...batch); afterRecord?.(); } };
  const owner = createPerceptualCycle(options);
  t.after(() => owner.close());
  return { directory, options, owner, clock, entries, batches };
}

test('record-only admits B/D into the original journal and observer without a network queue', t => {
  const f = fixture(t); assert.equal(connect(f.owner).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(heard(2)).outcome, 'ADMITTED');
  const before = f.owner.port.capture(), input = features(3);
  input.groups.B12!.mask[1] = false; input.groups.B12!.values[1] = 9;
  const result = f.owner.receive(input);
  assert.equal(result.outcome, 'ADMITTED'); assert.equal(result.salient, null); assert.equal(result.trigger, undefined);
  const after = f.owner.port.capture(); assert.equal(before.text, after.text);
  assert.notEqual(before.digest, after.digest); // Original eventCut includes the newly committed record.
  assert.equal(consumeNativePerceptualAffect(f.owner.port, after), null);
  assert.deepEqual(readNativePerceptualAffectSession(f.owner.port), { startMs: 1000000, timeBasis: 'CORE_MONOTONIC_MS' });
  assert.equal(f.entries.length, 1); assert.equal(f.batches.length, 1); assert(Object.isFrozen(f.batches[0]));
  const entry = f.entries[0]!;
  assert.equal(entry.event, 'affect_features'); assert.deepEqual(entry.ref, ref(3));
  assert.deepEqual(entry.record.sourceRef, ref(2)); assert.equal(entry.arrivalMs, 1000000); assert.equal(entry.ageMs, 0);
  assert.equal(entry.record.groups.B12!.values[0], Math.fround(.1)); assert.equal(entry.record.groups.B12!.values[1], 0);
  input.groups.B12!.values[0] = 99; assert.equal(entry.record.groups.B12!.values[0], Math.fround(.1));
  f.clock.advanceTo(1002);
  assert.equal(f.owner.receive({ ...features(4, null, 'D6'), clock: 'unmapped' }).outcome, 'ADMITTED');
  assert.equal(f.entries[1]!.arrivalMs, 1002000); assert.equal(f.entries[1]!.ageMs, null);
  assert.equal(denseEventForN2(f.entries[1]!.record, f.entries[1]!.arrivalMs, f.entries[1]!.ageMs).groups.D6!.ageMs, null);
  f.owner.close();
  const journal = PerceptualJournal.open({ instanceDirectory: f.directory, journalId: f.options.journalId, bodyId: BODY });
  try { assert.deepEqual(journal.stream<AffectFeatureJournalEntry>('events').all().filter(e => e.event === 'affect_features'), f.entries); }
  finally { journal.close(); }
});

test('record-only retains conservative mapped age and the producer version without rewriting edge time', t => {
  const f = fixture(t); connect(f.owner); f.owner.receive(heard(2)); f.clock.advanceTo(1002);
  assert.equal(f.owner.receive(features(3)).outcome, 'ADMITTED');
  const entry = f.entries[0]!;
  assert.equal(entry.arrivalMs, 1002000); assert.equal(entry.ageMs, 2000);
  assert.equal(entry.record.t_start, 99); assert.equal(entry.record.t_end, 100); assert.equal(entry.record.clock, CLOCK);
  assert.equal(entry.record.groups.B12!.sourceVersion, 'synthetic-B12');
  assert.equal(denseEventForN2(entry.record, entry.arrivalMs, entry.ageMs).externalStimulus, false);
});

test('duplicates, rejected sources and malformed feature records never publish numeric observations', t => {
  const f = fixture(t); connect(f.owner);
  assert.equal(f.owner.receive({ ...heard(2), confidence: 2 }).outcome, 'REFUSED');
  assert.equal(f.owner.receive(features(3)).code, 'AFFECT_FEATURE_SOURCE'); assert.equal(f.entries.length, 0);
  assert.equal(f.owner.receive(heard(4)).outcome, 'ADMITTED');
  const input = features(5, 4); assert.equal(f.owner.receive(input).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(input).outcome, 'DUPLICATE'); assert.equal(f.entries.length, 1);
  assert.equal(f.owner.receive({ ...features(6, 4), session: 'other-session', sourceRef: null, groups: features(6, null, 'D6').groups }).code, 'AFFECT_FEATURE_SESSION');
  assert.equal(f.owner.receive({ ...features(7, 4), groups: { B12: { values: [1], mask: [true], sourceVersion: 'synthetic' } } }).outcome, 'REFUSED');
  assert.equal(f.entries.length, 1);
});

test('a cold owner does not replay observations and keeps original duplicate/source admission', t => {
  const f = fixture(t); connect(f.owner); f.owner.receive(heard(2)); assert.equal(f.owner.receive(features(3)).outcome, 'ADMITTED');
  f.owner.close(); const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.equal(f.entries.length, 1); assert.equal(cold.receive(features(3)).outcome, 'DUPLICATE'); assert.equal(f.entries.length, 1);
  assert.equal(connect(cold, 10).outcome, 'ADMITTED'); assert.equal(cold.receive(features(11)).outcome, 'ADMITTED');
  assert.equal(f.entries.length, 2); assert.equal(consumeNativePerceptualAffect(cold.port, cold.port.capture()), null);
});

test('failed and COMMIT_UNKNOWN transactions never publish numeric observations, including recovery', t => {
  for (const afterCommit of [false, true]) {
    const f = fixture(t); connect(f.owner); f.owner.receive(heard(2));
    const original = PerceptualJournal.prototype.transaction;
    const patched = t.mock.method(PerceptualJournal.prototype, 'transaction', function<T>(this: PerceptualJournal, apply: () => T): T {
      if (afterCommit) original.call(this, apply);
      throw new PerceptualJournalError(afterCommit ? 'COMMIT_UNKNOWN' : 'IO_FAILED');
    });
    try { assert.equal(f.owner.receive(features(3)).code, afterCommit ? 'COMMIT_UNKNOWN' : 'IO_FAILED'); assert.equal(f.entries.length, 0); }
    finally { patched.mock.restore(); f.owner.close(); }
    const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
    assert.equal(f.entries.length, 0);
    if (afterCommit) assert.equal(cold.receive(features(3)).outcome, 'DUPLICATE');
    assert.equal(f.entries.length, 0);
  }
});

test('record observer failure cannot reverse admission or fence subsequent business operations', t => {
  const f = fixture(t, () => { throw new Error('SYNTHETIC_OBSERVER_FAILURE'); }); connect(f.owner); f.owner.receive(heard(2));
  assert.equal(f.owner.receive(features(3)).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(features(4, null, 'D6')).outcome, 'ADMITTED');
  assert.equal(f.entries.length, 2); assert.doesNotThrow(() => f.owner.port.capture());
});

test('numeric record observer requires V2 and a function before opening a journal', t => {
  const f = fixture(t); f.owner.close();
  const withoutVersion = { ...f.options };
  delete withoutVersion.observationVersion;
  assert.throws(() => createPerceptualCycle(withoutVersion), /PERCEPTUAL_OBSERVATION_VERSION/);
  assert.throws(() => createPerceptualCycle({ ...f.options, affectFeatureSink: null } as unknown as PerceptualCycleOptions), /PERCEPTUAL_OBSERVATION_VERSION/);
});

function cp1(t: TestContext, record: boolean) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-feature-recording-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const config: Cp1LocalBindingsConfig = { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 2 },
    identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route', sender: { id: 'synthetic-sender', displayName: 'Synthetic' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
    perception: { journalId: 'cp1-feature-journal', body: { body_id: BODY, label: 'Synthetic' }, ...(record ? { affectEvents: { mode: 'record' as const } } : {}) },
    disclosure: 'BOUND_ROUTE', expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted', maxRequestBytes: 32768, maxTokens: 256,
      requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(root, 'MUST_NOT_EXECUTE'), assetRoot: join(root, 'MUST_NOT_READ'), runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 2, hourly: 2, daily: 2 }, timeoutMs: 5000, maxInputTokens: 8192,
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 1, initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } }, observationVersion: 'V2' };
  const bindings = createCp1LocalBindings(config, { send() { throw new Error('MUST_NOT_SEND'); } }); t.after(() => bindings.close());
  const path = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-'))!);
  return { bindings, config, rows: () => readFileSync(path, 'utf8').trim().split('\n').map(line => JSON.parse(line)) };
}

test('CP1 record-only writes a separate numeric phase with the original process/time/source binding', t => {
  for (const record of [false, true]) {
    const f = cp1(t, record); assert.equal(connect(f.bindings.perception).outcome, 'ADMITTED');
    assert.equal(f.bindings.perception.receive(heard(2)).outcome, 'ADMITTED');
    const received = f.bindings.perception.receive(features(3));
    assert.equal(received.outcome, record ? 'ADMITTED' : 'REFUSED');
    if (!record) assert.equal(received.code, 'AFFECT_FEATURES_NOT_CONFIGURED');
    assert.equal(consumeNativePerceptualAffect(f.bindings.perception.port, f.bindings.perception.port.capture()), null);
    f.bindings.close(); const rows = f.rows(), numeric = rows.filter(row => row.phase === 'AFFECT_FEATURE');
    assert.equal(numeric.length, record ? 1 : 0); assert.equal(rows[0].affect, undefined); assert.equal(f.config.decision.affect, undefined);
    const native = rows.filter(row => row.phase === 'AFFECT_EVENT'); assert.equal(native.length, record ? 1 : 0);
    if (record) {
      assert.equal(numeric[0].processId, rows[0].processId); assert.equal(numeric[0].requestId, null);
      assert.equal(native[0].affect.fact.kind, 'heard');
      const entry = numeric[0].feature as AffectFeatureJournalEntry;
      assert.equal(entry.event, 'affect_features'); assert.deepEqual(entry.record.sourceRef, ref(2));
      assert.equal(entry.record.groups.B12!.sourceVersion, 'synthetic-B12'); assert(entry.arrivalMs >= rows[0].affectSession.startMs);
      assert(entry.arrivalMs <= numeric[0].monotonicMs); assert.equal(denseEventForN2(entry.record, entry.arrivalMs, entry.ageMs).externalStimulus, false);
    }
    assert.deepEqual(rows.filter(row => !['AFFECT_EVENT', 'AFFECT_FEATURE'].includes(row.phase)).map(row => row.phase), ['START', 'CLOSE']);
    assert(!JSON.stringify(rows).includes('PRIVATE_SYNTHETIC_WORDS'));
  }
});