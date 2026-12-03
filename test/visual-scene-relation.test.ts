import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readPerceptualDialogue, readPerceptualMemoryInput } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';
import type { EventEntry } from '../src/percept-history.ts';
import { captureVisualSceneConfig, decodeVisualSceneRecord, visualSceneRelationBound } from '../src/visual-scene-contract.ts';
import type { VisualSceneObserved, VisualObjectSourceRef } from '../src/visual-scene-contract.ts';

const B = 'synthetic-body', C = 'synthetic-camera';
const detector = { classSet: 'synthetic-objects/1', modelSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64) };
const relationBinding = { method: 'hand-object-geometric/1' as const, modelSha256: 'c'.repeat(64),
  recipeSha256: 'd'.repeat(64), runtimeVersion: 'synthetic-only' };
const legacyConfig = { version: 'visual-scene/2' as const, maxAgeMs: 5000,
  detector: { ...detector, classLabels: ['cup'] }, objectMaxAgeMs: { category: 2000, position: 2000 } };
const config = { ...legacyConfig, handRelation: { binding: relationBinding, maxAgeMs: 1000 } };
const semanticBinding = { modelManifestSha256: 'e'.repeat(64), preprocessSha256: 'f'.repeat(64), promptSha256: '0'.repeat(64) };
type Scene = Extract<VisualSceneObserved, { iface: 'visual-scene/2' }>;
type Relation = NonNullable<NonNullable<Scene['objects']>['items'][number]['relation']>;
type Estimate = { category_estimate: string | null; category_status: string; category_age_ms: number | null;
  position: { x: number; y: number; width: number; height: number } | null; position_status: string;
  position_age_ms: number | null; visibility: string; anonymous_track_hint: string;
  relation_estimate?: string; relation_status?: string; relation_age_ms?: number | null };
type View = { now: { visual_scene: { status: string; meaning: string;
  detections: { estimates: Estimate[] } | null } } };
function fixture(t: TestContext, enabled = true, extra: Partial<PerceptualCycleOptions> = {}) {
  const directory = mkdtempSync(join(tmpdir(), 'scene-relation-')), clock = createManualLiveChoiceClock(100);
  writeFileSync(join(directory, 'INDEX.md'), 'Synthetic hand-object relation to original scene journal; no model, device or N.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'relation-journal',
    body: { body_id: B, label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample, observationVersion: 'V2',
    eyes: { clock: C, motion_threshold: { value: .15, source: 'synthetic' } },
    visualScene: enabled ? config : legacyConfig, send() { throw Error('UNEXPECTED_EFFECT'); }, ...extra };
  let cycle = createPerceptualCycle(options), session = 'session-1', seq = 0;
  t.after(() => cycle.close());
  const send = (record: object) => cycle.receive({ ...record, body_id: B, session, seq: ++seq });
  const echo = () => send({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: cycle.probe().nonce,
    clocks: { [C]: clock.sample() } });
  const status = (state = 'open') => send({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state,
    frame_ready: true, action: null, nonce: null, why: null, t: clock.sample(), clock: C });
  function scene(sampleSeq = 1, relation: Relation | null = { state: 'held', sourceRef: { sampleSeq, t: clock.sample() } },
                 epoch = 'epoch-1'): Scene {
    const frame = { source: 'synthetic' as const, sourceEpoch: epoch, sampleSeq, t: clock.sample(), clock: C, width: 640, height: 480 };
    return { iface: 'visual-scene/2', kind: 'scene_snapshot', body_id: B, session, seq: 0,
      status: 'observed', why: null, t: clock.sample(), clock: C, frame, features: null, lightReference: null,
      objects: { binding: detector, relationBinding, truncated: false, items: [{ trackId: 'g1:track-1', visibility: 'observed',
        category: { classIndex: 0, score: .8, sourceRef: { sampleSeq, t: frame.t } },
        position: { box: { x: .1, y: .1, width: .2, height: .2 }, sourceRef: { sampleSeq, t: frame.t } }, relation }] } };
  }
  const f = { get cycle() { return cycle; }, clock, directory, send, echo, status, scene,
    view: () => JSON.parse(cycle.port.capture().text) as View,
    cold() { cycle.close(); cycle = createPerceptualCycle(options); seq += 20; echo(); status(); },
    nextSession() { session = 'session-2'; seq = 0; echo(); status(); },
    rows() { cycle.close(); const journal = PerceptualJournal.open({ instanceDirectory: directory, journalId: 'relation-journal', bodyId: B });
      try { return journal.recover().records.flatMap(r => r.stream === 'events' ? [r.value as EventEntry] : []); }
      finally { journal.close(); } },
  };
  assert.equal(echo().outcome, 'ADMITTED'); assert.equal(status().outcome, 'ADMITTED'); return f;
}
function withoutRelation(r: Scene): Scene {
  const objects = r.objects!;
  return { ...r, objects: { binding: objects.binding, truncated: objects.truncated,
    items: objects.items.map(({ relation: _ignored, ...item }) => item) } };
}
const first = (f: ReturnType<typeof fixture>) => f.view().now.visual_scene.detections!.estimates[0]!;
const near = (actual: number | null | undefined, expected: number) => {
  assert.equal(typeof actual, 'number'); assert(Math.abs(actual! - expected) < .01, `${actual} != ${expected}`);
};
const held = (sampleSeq: number, t: number): Relation => ({ state: 'held', sourceRef: { sampleSeq, t } });

// The 1 s ceiling is the producer's existing evidence lifetime, not the scene's 5 s window.
test('relation config is explicit /2 and cannot extend the producer 1000 ms lifetime', () => {
  assert.deepEqual(captureVisualSceneConfig(config), config);
  assert.equal(JSON.stringify(captureVisualSceneConfig(legacyConfig)), JSON.stringify(legacyConfig));
  const one = { version: 'visual-scene/1', maxAgeMs: 5000, detector: legacyConfig.detector };
  assert.equal(JSON.stringify(captureVisualSceneConfig(one)), JSON.stringify(one));
  for (const maxAgeMs of [0, 1001, 5000, Infinity])
    assert.throws(() => captureVisualSceneConfig({ ...config, handRelation: { ...config.handRelation, maxAgeMs } }));
  assert.throws(() => captureVisualSceneConfig({ ...one, handRelation: config.handRelation }));
  assert.throws(() => captureVisualSceneConfig({ ...config, detector: null }));
});

test('binding belongs to objects and each item relation is paired and nullable', t => {
  const f = fixture(t), r = f.scene(), item = r.objects!.items[0]!;
  assert.equal(visualSceneRelationBound(decodeVisualSceneRecord(r), captureVisualSceneConfig(config)), true);
  assert.doesNotThrow(() => decodeVisualSceneRecord(f.scene(1, null)));
  assert.throws(() => decodeVisualSceneRecord({ ...withoutRelation(r), relationBinding }));
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, relationBinding: undefined } }));
  assert.throws(() => decodeVisualSceneRecord({ ...withoutRelation(r), objects: { ...withoutRelation(r).objects, items: [item] } }));
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, items: withoutRelation(r).objects!.items } }));
});

test('relation source rejects future, conflicting same-sequence time and foreign domain fields', t => {
  const f = fixture(t), r = f.scene(), item = r.objects!.items[0]!;
  for (const sourceRef of [{ sampleSeq: 2, t: 100 }, { sampleSeq: 0, t: 101 }, { sampleSeq: 1, t: 99 },
    { sampleSeq: 0, t: 99, sourceEpoch: 'other' }, { sampleSeq: 0, t: 99, clock: 'other' }])
    assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects,
      items: [{ ...item, relation: { state: 'held', sourceRef } }] } }));
  for (const state of ['owned', '', null]) assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects,
    items: [{ ...item, relation: { state, sourceRef: { sampleSeq: 1, t: 100 } } }] } }));
});

test('legacy /2 normalized bytes and disabled rendered fields retain their old shape', t => {
  const f = fixture(t, false), r = withoutRelation(f.scene()), item = r.objects!.items[0]!;
  const canonical = { iface: r.iface, kind: r.kind, body_id: r.body_id, session: r.session, seq: r.seq, t: r.t, clock: r.clock,
    status: r.status, why: r.why, frame: r.frame, features: r.features, lightReference: r.lightReference,
    objects: { binding: detector, items: [{ trackId: item.trackId, visibility: item.visibility,
      position: item.position, category: item.category }], truncated: false } };
  assert.equal(JSON.stringify(decodeVisualSceneRecord(r)), JSON.stringify(canonical));
  assert.equal(f.send(r).outcome, 'ADMITTED');
  assert.equal(Object.keys(first(f)).some(k => k.startsWith('relation_')), false);
  assert.match(f.view().now.visual_scene.meaning, /not identity, ownership or held relations/);
});

test('first delayed relation A uses original parent B proof and all three ages stay separate', t => {
  const f = fixture(t); f.clock.advanceTo(100.5);
  const r = f.scene(2, held(1, 100.1)), item = r.objects!.items[0]!;
  assert.equal(f.send({ ...r, objects: { ...r.objects, items: [{ ...item,
    category: { ...item.category!, sourceRef: { sampleSeq: 0, t: 100.05 } } }] } }).outcome, 'ADMITTED');
  const value = first(f);
  // Original anchor drift is .5 ms at t=100.5; each offset starts at capture, not completion.
  near(value.position_age_ms, .5); near(value.relation_age_ms, 400.5); near(value.category_age_ms, 450.5);
  assert.equal(value.relation_estimate, 'held'); assert.equal(value.relation_status, 'current');
});

test('relation expires at its own 1 s while category and position can remain current', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED');
  f.clock.advanceTo(101); assert.equal(first(f).relation_estimate, 'held');
  f.clock.advanceTo(101.001); const value = first(f);
  assert.equal(value.relation_estimate, 'unknown'); assert.equal(value.relation_status, 'stale');
  near(value.relation_age_ms, 1001); assert.equal(value.category_status, 'current'); assert.equal(value.position_status, 'current');
});

test('new positions and scene heartbeats cannot renew old relation time', t => {
  const f = fixture(t); f.clock.advanceTo(100.5); assert.equal(f.send(f.scene(2, held(1, 100.1))).outcome, 'ADMITTED');
  f.clock.advanceTo(101.3); assert.equal(f.send(f.scene(3, held(1, 100.1))).outcome, 'ADMITTED');
  const value = first(f); near(value.relation_age_ms, 1200.5); near(value.position_age_ms, 1.3);
  assert.equal(value.relation_estimate, 'unknown'); assert.equal(value.position_status, 'current');
});

test('fresh relation does not refresh stale category or position or manufacture visibility', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED'); f.clock.advanceTo(102.2);
  const r = f.scene(2), item = r.objects!.items[0]!, old = { sampleSeq: 1, t: 100 };
  assert.equal(f.send({ ...r, objects: { ...r.objects, items: [{ ...item, visibility: 'unknown',
    category: { ...item.category!, sourceRef: old }, position: { ...item.position!, sourceRef: old } }] } }).outcome, 'ADMITTED');
  const value = first(f); assert.equal(value.relation_status, 'current'); near(value.relation_age_ms, 2.2);
  near(value.category_age_ms, 2200); near(value.position_age_ms, 2200);
  assert.equal(value.category_status, 'stale'); assert.equal(value.position_status, 'stale'); assert.equal(value.visibility, 'unknown');
});

test('put down changes only the relation; the object remains observed', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED'); const before = first(f);
  f.clock.advanceTo(100.5); assert.equal(f.send(f.scene(2, { state: 'not_held', sourceRef: { sampleSeq: 2, t: 100.5 } })).outcome, 'ADMITTED');
  const after = first(f); assert.equal(after.relation_estimate, 'not_held'); assert.equal(after.visibility, 'observed');
  assert.equal(after.category_estimate, 'cup'); assert.deepEqual(after.position, before.position);
  assert.equal(after.anonymous_track_hint, before.anonymous_track_hint);
});

test('explicit uncertain observation, null evidence and legacy item cannot imply release', t => {
  const f = fixture(t);
  for (const [i, relation] of [[1, { state: 'unknown', sourceRef: { sampleSeq: 1, t: 100 } }], [2, null]] as const) {
    f.clock.advanceTo(100 + (i - 1) * .1); assert.equal(f.send(f.scene(i, relation)).outcome, 'ADMITTED');
    assert.equal(first(f).relation_estimate, 'unknown');
  }
  f.clock.advanceTo(100.2); assert.equal(f.send(withoutRelation(f.scene(3))).outcome, 'ADMITTED');
  assert.equal(first(f).relation_estimate, 'unknown'); assert.equal(first(f).relation_age_ms, null);
});

for (const field of ['modelSha256', 'recipeSha256', 'runtimeVersion'] as const)
  test(`unmatched ${field} masks only relation and preserves the original scene`, t => {
    const f = fixture(t), r = f.scene();
    const bad = { ...relationBinding, [field]: field === 'runtimeVersion' ? 'different' : '9'.repeat(64) };
    assert.equal(f.send({ ...r, objects: { ...r.objects, relationBinding: bad } }).outcome, 'ADMITTED');
    const value = first(f); assert.equal(value.category_estimate, 'cup'); assert.equal(value.visibility, 'observed');
    assert.equal(value.relation_estimate, 'unknown'); assert.equal(value.relation_age_ms, null);
  });

test('disabled optional consumer exposes no relation even for a structurally valid new packet', t => {
  const f = fixture(t, false); assert.equal(f.send(f.scene()).outcome, 'ADMITTED');
  assert.equal(Object.hasOwn(first(f), 'relation_estimate'), false);
});

test('unbound old reference creates no proof that can conflict with a first bound reference', t => {
  const f = fixture(t); f.clock.advanceTo(100.5); const r = f.scene(2, held(1, 100.1));
  assert.equal(f.send({ ...r, objects: { ...r.objects, relationBinding: { ...relationBinding, runtimeVersion: 'unbound' } } }).outcome, 'ADMITTED');
  f.clock.advanceTo(100.6); assert.equal(f.send(f.scene(3, held(1, 100.2))).outcome, 'ADMITTED');
  assert.equal(first(f).relation_estimate, 'held'); near(first(f).relation_age_ms, 400.6);
});

test('bound reference cannot later change the time of the same capture key', t => {
  const f = fixture(t); f.clock.advanceTo(100.5); assert.equal(f.send(f.scene(2, held(1, 100.1))).outcome, 'ADMITTED');
  f.clock.advanceTo(100.6); assert.equal(f.send(f.scene(3, held(1, 100.2))).code, 'VISUAL_CAPTURE_CONFLICT');
});

test('cold journal evidence cannot become live again through a fresh heartbeat', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED'); f.clock.advanceTo(100.5); f.cold();
  assert.equal(f.view().now.visual_scene.status, 'unknown');
  assert.equal(f.send(f.scene(2, held(1, 100))).outcome, 'ADMITTED');
  assert.equal(first(f).relation_estimate, 'unknown'); assert.equal(first(f).relation_age_ms, null);
});

test('close and reopen revoke relation proof without erasing later object visibility', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED');
  f.clock.advanceTo(100.2); f.status('closed'); f.clock.advanceTo(100.3); f.status();
  f.clock.advanceTo(100.5); assert.equal(f.send(f.scene(2, held(1, 100))).outcome, 'ADMITTED');
  assert.equal(first(f).relation_estimate, 'unknown'); assert.equal(first(f).visibility, 'observed');
});

test('first old relation before the actual closed-eye boundary cannot gain a new proof', t => {
  const f = fixture(t); f.clock.advanceTo(100.2); f.status('closed'); f.clock.advanceTo(100.3); f.status();
  f.clock.advanceTo(100.5); assert.equal(f.send(f.scene(2, held(1, 100.1))).outcome, 'ADMITTED');
  assert.equal(first(f).relation_estimate, 'unknown'); assert.equal(first(f).relation_age_ms, null);
});

test('new session and epoch do not reuse the prior anonymous object relation', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED'); const oldHint = first(f).anonymous_track_hint;
  f.clock.advanceTo(100.5); f.nextSession(); assert.equal(f.view().now.visual_scene.status, 'unknown');
  assert.equal(f.send(f.scene(0, null, 'epoch-2')).outcome, 'ADMITTED');
  assert.equal(first(f).relation_estimate, 'unknown'); assert.notEqual(first(f).anonymous_track_hint, oldHint);
});

test('evicted relation source stays unknown despite its nominal age still being under 1 s', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED');
  for (let n = 2; n <= 260; n++) { f.clock.advanceTo(100 + n * .001); assert.equal(f.send({ ...withoutRelation(f.scene(n)), objects: null }).outcome, 'ADMITTED'); }
  f.clock.advanceTo(100.5); assert.equal(f.send(f.scene(261, held(1, 100))).outcome, 'ADMITTED');
  assert.equal(first(f).relation_estimate, 'unknown'); assert.equal(first(f).relation_age_ms, null);
});

for (const afterCommit of [false, true]) test(`COMMIT ${afterCommit ? 'then throw' : 'failure'} never publishes live relation proof`, t => {
  const f = fixture(t), original = DatabaseSync.prototype.exec;
  const mock = t.mock.method(DatabaseSync.prototype, 'exec', function(this: DatabaseSync, sql: string) {
    if (sql === 'COMMIT' && !afterCommit) throw Error('synthetic-before-commit');
    const result = original.call(this, sql); if (sql === 'COMMIT') throw Error('synthetic-after-commit'); return result;
  });
  try { const result = f.send(f.scene()); assert.equal(result.code, 'COMMIT_UNKNOWN'); assert.throws(() => f.cycle.port.capture(), /PERCEPTUAL_CLOSED/); }
  finally { mock.mock.restore(); }
  f.cold(); assert.equal(f.view().now.visual_scene.status, 'unknown');
  assert.equal(f.rows().filter(r => r.event === 'visual_scene').length, afterCommit ? 1 : 0);
});

test('relation time-only reference does not certify an image for semantic inference', t => {
  const f = fixture(t, true, { visualSemantic: { version: 'visual-semantic/1', maxAgeMs: 5000, binding: semanticBinding } });
  f.clock.advanceTo(100.5); const scene = f.scene(2, held(1, 100.1)); assert.equal(f.send(scene).outcome, 'ADMITTED');
  const result = f.send({ iface: 'visual-semantic/1', kind: 'visual_semantic', frame: { ...scene.frame, sampleSeq: 1, t: 100.1 },
    t: 100.5, clock: C, binding: semanticBinding, status: 'described', description: 'synthetic invalid image claim', why: null });
  assert.equal(result.outcome, 'REFUSED');
});

test('same capture cannot be patched with a changed relation after its first commit', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED');
  assert.equal(f.send(f.scene(1, { state: 'not_held', sourceRef: { sampleSeq: 1, t: 100 } })).code, 'VISUAL_SCENE_CAPTURE_CONFLICT');
  const rows = f.rows().filter(r => r.event === 'visual_scene');
  assert.equal(rows.length, 1); const original = rows[0]!;
  assert(original.event === 'visual_scene' && original.record.iface === 'visual-scene/2');
  assert.equal(original.record.objects?.items[0]?.relation?.state, 'held');
});

test('relation metadata stays passive and creates no N opportunity, dialogue or memory', async t => {
  const f = fixture(t); let calls = 0;
  const driver = createPerceptualDriver({ perception: f.cycle, observationVersion: 'V2',
    host: { async considerCognitive() { calls++; throw Error('UNEXPECTED_N'); } }, select() { throw Error('UNEXPECTED_SELECTION'); }, close() {} });
  t.after(() => driver.close());
  for (let i = 1; i <= 3; i++) { f.clock.advanceTo(100 + i * .1); const result = driver.receive({ ...f.scene(i), seq: 100 + i });
    assert.equal(result.outcome, 'ADMITTED'); assert.equal(result.salient, null); }
  await driver.idle(); assert.equal(calls, 0);
  assert.equal(first(f).relation_estimate, 'held'); assert.equal(readPerceptualMemoryInput(f.cycle, 0), null);
  assert.equal(readPerceptualDialogue(f.cycle, { fromHistoryIndex: 0, untilHistoryIndex: null }).turns.length, 0);
});
