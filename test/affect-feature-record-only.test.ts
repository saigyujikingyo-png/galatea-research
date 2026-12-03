import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { decodeAffectFeatures, nativeEventForN2 } from '../src/affect-feature-input.ts';
import { liveNetworkN2TensorLayout, loadLiveNetworkN2, readLiveNetworkN2, startLiveNetworkN2 } from '../src/affect-live-network-n2.ts';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { bindNativePerceptualAffectContinuous, consumeNativePerceptualAffect, createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { NativePerceptualAffect, PerceptualCycle, PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { AffectFeatureJournalEntry, EventEntry } from '../src/percept-history.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';

type Mode = 'record' | 'perception';
const BODY = 'feature-record-body', SESSION = 'feature-record-session', CLOCK = 'synthetic-edge-clock';
const ref = (seq: number) => ({ body_id: BODY, session: SESSION, seq });
const hash = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
function heard(seq: number) {
  return { iface: 'edge-perception/0.3', kind: 'observed', sense: 'mic', ...ref(seq),
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: {}, t_start: 99, t_end: 100,
    clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq,
    content: 'Synthetic current speech remains available.', confidence: .8, alternatives: [], lang: 'en',
    affect_other: null, events: [], track_id: null, speaker_hyp: null, addressed: { value: 'to_her', confidence: 1 },
    retain: 'text', self_output: false, raw_ref: null,
    turn: { endProbability: .7, event: 'ended', backchannel: false } };
}
function feature(seq: number, group: 'B12' | 'D6' | 'E64' = 'D6', sampleSeq = seq) {
  const dimension = { B12: 12, D6: 6, E64: 64 }[group];
  return { iface: 'edge-perception/0.5', kind: 'affect_features', ...ref(seq), clock: CLOCK, t_start: 99, t_end: 100,
    sourceRef: group === 'B12' ? ref(2) : null, groups: { [group]: {
      values: Array<number>(dimension).fill(.25), mask: Array<boolean>(dimension).fill(true), sourceVersion: 'synthetic-' + group,
      ...(group === 'E64' ? {} : { measurement: { sourceEpoch: 'synthetic-producer', sampleSeq } }) } } };
}
function connect(owner: PerceptualCycle, seq = 1) {
  return owner.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', ...ref(seq),
    nonce: owner.probe().nonce, clocks: { [CLOCK]: 100 } });
}
function fixture(t: TestContext, mode?: { mode: Mode }, onSample?: () => void) {
  const directory = mkdtempSync(join(tmpdir(), 'affect-feature-record-only-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  let samples = 0;
  const clock = createManualLiveChoiceClock(1000, () => { samples++; onSample?.(); });
  const entries: AffectFeatureJournalEntry[] = [];
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'feature-record-only',
    body: { body_id: BODY, label: 'Synthetic' }, observationVersion: 'V2', clock: clock.sample, monotonic: clock.sample,
    affectNetwork: 'n2', ...(mode === undefined ? {} : { affectFeatures: mode }),
    affectFeatureSink(rows) { entries.push(...rows); }, send() { throw new Error('UNEXPECTED_SEND'); } };
  const owner = createPerceptualCycle(options); t.after(() => owner.close());
  return { owner, options, clock, entries, samples: () => samples };
}
function take(owner: PerceptualCycle) {
  const input = consumeNativePerceptualAffect(owner.port, owner.port.capture(), 'source-sample-v1');
  assert(input !== null && input.n2Events !== undefined);
  return input;
}
function persisted(f: ReturnType<typeof fixture>) {
  f.owner.close();
  const journal = PerceptualJournal.open({ instanceDirectory: f.options.instanceDirectory,
    journalId: f.options.journalId, bodyId: BODY });
  try { return journal.stream<EventEntry>('events').all(); } finally { journal.close(); }
}
function featureRows(rows: readonly EventEntry[]) {
  return rows.filter((row): row is AffectFeatureJournalEntry => row.event === 'affect_features');
}
function artifact() {
  const shape = { hidden: 1, projection: 1, layers: 1 as const, gainMode: 'fixed' as const };
  const layout = liveNetworkN2TensorLayout(shape), bytes = Buffer.alloc(4 * layout.reduce((sum, item) => sum + item.length, 0));
  for (const item of layout) {
    if (item.name.endsWith('tauMs')) bytes.writeFloatLE(30000, item.offset * 4);
    if (item.name === 'layers.0.bias_ih') bytes.writeFloatLE(Math.atanh(.8), (item.offset + 2) * 4);
  }
  const weightsSha256 = hash(bytes), manifest = { format: 'affect-live-n2', ...shape, weightsSha256, e64Binding: null,
    measurementProfile: 'source-sample-v1', sourceVersions: { native19: 'core-native19/1',
      B12: 'disabled-B12', D6: 'disabled-D6', E64: 'disabled-E64' } };
  return { bytes, manifest, weightsSha256, weights: loadLiveNetworkN2(manifest, bytes, weightsSha256) };
}
function step(input: NativePerceptualAffect, a = artifact()) {
  return readLiveNetworkN2(a.weights, startLiveNetworkN2(a.weights, input.startMs), input.asOfMs,
    input.n2Events!.map(event => 'arrivalMs' in event ? event : nativeEventForN2(event)));
}

test('record keeps all feature records while the native network receives only original hearing and turn facts', t => {
  const f = fixture(t, { mode: 'record' }); assert.equal(connect(f.owner).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(heard(2)).outcome, 'ADMITTED');
  const originals = [feature(3, 'B12'), feature(4), feature(5, 'E64')];
  for (const wire of originals) assert.equal(f.owner.receive(wire).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(originals[0]).outcome, 'DUPLICATE');
  const input = take(f.owner);
  assert.deepEqual(input.events.map(event => event.kind), ['addressed']);
  assert.equal(input.events[0]!.values!.turnEnd, .7);
  assert.equal(input.n2Events!.filter(event => 'arrivalMs' in event).length, 0);
  assert.equal(input.overflow, false);
  assert.equal(step(input).session.mode, 'live');
  const withoutFeatures = { ...input, n2Events: input.events };
  assert.deepEqual(step(input).session.hidden, step(withoutFeatures).session.hidden);
  assert.match(f.owner.port.capture().text, /Synthetic current speech/);
  assert.equal(f.entries.length, 3);
  assert.deepEqual(f.entries.map(entry => entry.record), originals.map(decodeAffectFeatures));
  assert(f.entries.every(entry => entry.ageMs === 0 && entry.arrivalMs === 1000000));
  assert.deepEqual(featureRows(persisted(f)), f.entries);
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.equal(consumeNativePerceptualAffect(cold.port, cold.port.capture(), 'source-sample-v1'), null);
  assert.equal(connect(cold, 6).outcome, 'ADMITTED');
  assert.deepEqual(take(cold).n2Events, []);
  assert.equal(cold.receive(originals[0]).outcome, 'DUPLICATE');
  assert.equal(f.entries.length, 3);
});

test('record skips the original 256-entry queue capacity and leaves the next native stimulus usable', t => {
  const f = fixture(t, { mode: 'record' }); connect(f.owner);
  for (let seq = 2; seq < 260; seq++) assert.equal(f.owner.receive(feature(seq)).outcome, 'ADMITTED');
  assert.equal(f.owner.receive(heard(260)).outcome, 'ADMITTED');
  const input = take(f.owner);
  assert.equal(input.overflow, false); assert.equal(input.n2Events!.length, 1);
  assert.equal(step(input).session.mode, 'live'); assert.equal(f.entries.length, 258);
});

test('record skips the original continuous consumer but still advances it for native stimuli', t => {
  const f = fixture(t, { mode: 'record' }), inputs: NativePerceptualAffect[] = [];
  assert(bindNativePerceptualAffectContinuous(f.owner.port, { measurementProfile: 'source-sample-v1',
    consume(input) { inputs.push(input); }, capture() { return null; } }));
  connect(f.owner); assert.equal(f.owner.receive(feature(2)).outcome, 'ADMITTED');
  assert.equal(inputs.length, 0);
  assert.equal(f.owner.receive(heard(3)).outcome, 'ADMITTED');
  assert.equal(inputs.length, 1); assert.equal(step(inputs[0]!).session.mode, 'live');
  assert.deepEqual(inputs[0]!.events.map(event => event.kind), ['addressed']);
});

test('absent mode and explicit perception keep exact original clocks, prompt, neural input and journal', t => {
  const a = fixture(t), b = fixture(t, { mode: 'perception' });
  for (const f of [a, b]) { connect(f.owner); f.owner.receive(heard(2)); f.owner.receive(feature(3)); }
  const ia = take(a.owner), ib = take(b.owner);
  assert.deepEqual(ia, ib); assert.equal(ia.n2Events!.length, 2);
  assert.equal(a.owner.port.capture().text, b.owner.port.capture().text);
  assert.equal(a.samples(), b.samples()); assert.equal(step(ia).session.mode, 'fallback');
  assert.deepEqual(persisted(a), persisted(b));
});

test('mode is captured before clock callbacks and caller mutation cannot switch the live route', t => {
  for (const initial of ['record', 'perception'] as const) {
    const mode: { mode: Mode } = { mode: initial };
    const f = fixture(t, mode, () => { mode.mode = initial === 'record' ? 'perception' : 'record'; });
    connect(f.owner); assert.equal(f.owner.receive(feature(2)).outcome, 'ADMITTED');
    assert.equal(take(f.owner).n2Events!.length, initial === 'record' ? 0 : 1);
  }
});

test('record keeps original numeric, source-reference and measurement-session admission rules', t => {
  const f = fixture(t, { mode: 'record' }); connect(f.owner);
  assert.equal(f.owner.receive(feature(3, 'B12')).outcome, 'REFUSED');
  assert.equal(f.owner.receive({ ...feature(4), groups: { D6: { ...feature(4).groups.D6, values: [1] } } }).outcome, 'REFUSED');
  assert.equal(f.owner.receive(feature(5)).outcome, 'ADMITTED');
  const changed = feature(6); changed.groups.D6!.measurement!.sourceEpoch = 'different-producer';
  assert.equal(f.owner.receive(changed).code, 'AFFECT_MEASUREMENT_SESSION');
  assert.equal(f.entries.length, 1); assert.equal(take(f.owner).n2Events!.length, 0);
});

test('closed mode configuration rejects invalid shapes and accessors before any clock or journal work', t => {
  let invoked = 0;
  const getter = Object.defineProperty({}, 'mode', { enumerable: true, get() { invoked++; return 'record'; } });
  for (const value of [null, {}, { mode: undefined }, { mode: 'off' }, { mode: 'record', extra: true }, getter,
    new Proxy({ mode: 'record' }, { ownKeys() { invoked++; return ['mode']; } })]) {
    assert.throws(() => fixture(t, value as { mode: Mode }, () => { invoked++; }), /AFFECT_FEATURE_MODE/);
  }
  assert.equal(invoked, 0);
  const f = fixture(t);
  const { observationVersion: _version, affectNetwork: _network, affectFeatureSink: _sink, ...legacy } = f.options;
  assert.throws(() => createPerceptualCycle({ ...legacy, affectFeatures: { mode: 'record' } }), /PERCEPTUAL_OBSERVATION_VERSION/);
});

for (const committed of [false, true]) test('record preserves ' + (committed ? 'lost COMMIT acknowledgement' : 'failed COMMIT') + ' without publication or cold replay', t => {
  const f = fixture(t, { mode: 'record' }); connect(f.owner);
  const inputs: NativePerceptualAffect[] = [];
  assert(bindNativePerceptualAffectContinuous(f.owner.port, { consume(input) { inputs.push(input); }, capture() { return null; } }));
  const exec = DatabaseSync.prototype.exec, prepare = DatabaseSync.prototype.prepare, targeted = new WeakSet<DatabaseSync>();
  const prepareMock = t.mock.method(DatabaseSync.prototype, 'prepare', function (this: DatabaseSync, sql: string) {
    if (sql.startsWith('INSERT INTO perceptual_events ')) targeted.add(this);
    return prepare.call(this, sql);
  });
  let fired = false;
  const execMock = t.mock.method(DatabaseSync.prototype, 'exec', function (this: DatabaseSync, sql: string) {
    if (!fired && sql === 'COMMIT' && targeted.has(this)) {
      fired = true; if (committed) exec.call(this, sql); throw new Error('SYNTHETIC_COMMIT_LOSS');
    }
    return exec.call(this, sql);
  });
  try {
    assert.equal(f.owner.receive(feature(2)).code, 'COMMIT_UNKNOWN'); assert(fired);
    assert.equal(f.entries.length, 0); assert.equal(inputs.length, 0);
    assert.throws(() => f.owner.port.capture(), /PERCEPTUAL_CLOSED/);
  } finally { execMock.mock.restore(); prepareMock.mock.restore(); }
  assert.equal(featureRows(persisted(f)).length, committed ? 1 : 0);
  const cold = createPerceptualCycle(f.options); t.after(() => cold.close());
  assert.equal(consumeNativePerceptualAffect(cold.port, cold.port.capture(), 'source-sample-v1'), null);
  assert.equal(connect(cold, 3).outcome, 'ADMITTED');
  assert.deepEqual(take(cold).n2Events, []); assert.equal(f.entries.length, 0);
  if (committed) assert.equal(cold.receive(feature(2)).outcome, 'DUPLICATE');
});

for (const mode of ['record', 'perception', undefined] as const) test('actual CP1 factory forwards ' + (mode ?? 'absent') + ' mode, keeping AFFECT_FEATURE evidence and no model calls', async t => {
  const root = mkdtempSync(join(tmpdir(), 'cp1-feature-record-only-')), runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const { body: _body, ...base } = cp1BodyFixtureConfig(root, runDirectory), a = artifact();
  const manifestPath = join(root, 'n2.json'), weightsPath = join(root, 'n2.f32');
  writeFileSync(manifestPath, JSON.stringify(a.manifest)); writeFileSync(weightsPath, a.bytes);
  const mutable = mode === undefined ? undefined : { mode };
  const config: Cp1LocalBindingsConfig = { ...base,
    perception: { journalId: base.perception.journalId, body: { body_id: BODY, label: 'Synthetic' },
      affectEvents: { mode: 'record' }, ...(mutable === undefined ? {} : { affectFeatures: mutable }) },
    decision: { ...base.decision, affect: { mode: 'network-n2', manifestPath, weightsPath, weightsSha256: a.weightsSha256,
      usePredictedModulation: false } } };
  // An earlier trusted assembly callback must not change the already captured feature mode.
  const keys = config.vault.keys;
  Object.defineProperty(config.vault, 'keys', { enumerable: true, get() {
    if (mutable !== undefined) mutable.mode = mode === 'record' ? 'perception' : 'record';
    return keys;
  } });
  const bindings = createCp1LocalBindings(config, { send() { throw new Error('UNEXPECTED_SEND'); } });
  t.after(async () => { bindings.perception.close(); await bindings.close(); });
  connect(bindings.perception);
  assert.equal(bindings.perception.receive(feature(2)).outcome, 'ADMITTED');
  const input = take(bindings.perception);
  assert.equal(input.n2Events!.length, mode === 'record' ? 0 : 1);
  assert.equal(step(input, a).session.mode, mode === 'record' ? 'live' : 'fallback');
  const path = join(runDirectory, readdirSync(runDirectory).find(name => name.startsWith('cp1-observations-'))!);
  const rows = readFileSync(path, 'utf8').trim().split('\n').map(line => JSON.parse(line));
  assert.equal(rows.filter(row => row.phase === 'AFFECT_FEATURE').length, 1);
  assert.deepEqual(rows.find(row => row.phase === 'AFFECT_FEATURE').feature.record, decodeAffectFeatures(feature(2)));
  assert.equal(rows.filter(row => row.phase === 'HOST_RETURN').length, 0);
  assert.equal(bindings.host.snapshot().callsConsumed, 0);
});
