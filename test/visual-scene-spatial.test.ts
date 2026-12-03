import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createHash } from 'node:crypto';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycleOptions } from '../src/perceptual-cycle.ts';
import { captureVisualSceneConfig, decodeVisualSceneRecord, visualSceneSpatialBound } from '../src/visual-scene-contract.ts';
import type { VisualSceneObserved, VisualSpatialBinding } from '../src/visual-scene-contract.ts';

const detector = { classSet: 'synthetic-cup/1', modelSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64) };
const binding: VisualSpatialBinding = { method: 'azure-kinect-surface/1', calibrationSha256: 'c'.repeat(64),
  recipeSha256: 'd'.repeat(64), coordinateFrame: 'color-camera-mm' };
const legacy = { version: 'visual-scene/2' as const, maxAgeMs: 5000,
  detector: { ...detector, classLabels: ['cup'] }, objectMaxAgeMs: { category: 2000, position: 2000 } };
const config = { ...legacy, spatial: { binding, maxAgeMs: 1000 } };
type Scene = Extract<VisualSceneObserved, { iface: 'visual-scene/2' }>;
type Estimate = { category_status: string; category_age_ms: number | null; category_estimate: string | null;
  position_status: string; position_age_ms: number | null; visibility: string; position: object | null;
  surface_position_status?: string; surface_position_age_ms?: number | null; surface_position_mm?: { x: number; y: number; z: number } | null };
type View = { now: { visual_scene: { status: string; depth_coordinate_frame?: string; depth_meaning?: string;
  detections: { estimates: Estimate[] } | null } } };
function fixture(t: TestContext, chosen = config, clockName = 'synthetic-camera') {
  const directory = mkdtempSync(join(tmpdir(), 'scene-depth-')), clock = createManualLiveChoiceClock(10);
  writeFileSync(join(directory, 'INDEX.md'), 'Synthetic calibrated depth through original scene journal; no device/model/N.\n');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const options: PerceptualCycleOptions = { instanceDirectory: directory, journalId: 'depth-journal',
    body: { body_id: 'synthetic-body', label: 'Synthetic' }, clock: clock.sample, monotonic: clock.sample,
    observationVersion: 'V2', eyes: { clock: clockName, motion_threshold: { value: .15, source: 'synthetic' } },
    visualScene: chosen, send() { throw Error('UNEXPECTED_EFFECT'); } };
  let cycle = createPerceptualCycle(options), seq = 0, session = 'synthetic-depth-session';
  t.after(() => cycle.close());
  const send = (record: object) => cycle.receive({ ...record, body_id: 'synthetic-body', session, seq: ++seq });
  const echo = () => send({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: cycle.probe().nonce, clocks: { [clockName]: clock.sample() } });
  const status = (state = 'open') => send({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state,
    frame_ready: true, action: null, nonce: null, why: null, t: clock.sample(), clock: clockName });
  function scene(sampleSeq = 1): Scene {
    const ref = { sampleSeq, t: clock.sample() };
    return { iface: 'visual-scene/2', kind: 'scene_snapshot', body_id: 'synthetic-body', session, seq: 0,
      t: clock.sample(), clock: clockName, status: 'observed', why: null, features: null, lightReference: null,
      frame: { source: 'synthetic', sourceEpoch: 'synthetic-depth-opening', ...ref, clock: clockName, width: 100, height: 100 },
      objects: { binding: detector, spatialBinding: chosen.spatial.binding, truncated: false,
        items: [{ trackId: 'g1:obj-1', visibility: 'observed', category: { classIndex: 0, score: .9, sourceRef: ref },
          position: { box: { x: .2, y: .2, width: .6, height: .6 }, sourceRef: ref },
          spatial: { point: { x: 50, y: 0, z: 1000 }, sourceRef: ref, colorTimestampUs: 1000000, depthTimestampUs: 1000000,
            support: { valid: 25, total: 25, spreadMm: 0 } } }] } };
  }
  const f = { get cycle() { return cycle; }, clock, send, echo, status, scene,
    view: () => JSON.parse(cycle.port.capture().text) as View,
    cold() { cycle.close(); cycle = createPerceptualCycle(options); seq += 20; echo(); status(); },
    nextSession() { session = 'new-synthetic-session'; seq = 0; echo(); status(); } };
  assert.equal(echo().outcome, 'ADMITTED'); assert.equal(status().outcome, 'ADMITTED'); return f;
}
const first = (f: ReturnType<typeof fixture>) => f.view().now.visual_scene.detections!.estimates[0]!;
function legacyRecord(r: Scene): Scene {
  return { ...r, objects: { binding: r.objects!.binding, truncated: r.objects!.truncated,
    items: r.objects!.items.map(({ spatial: _ignored, ...item }) => item) } };
}

test('spatial config is explicit /2, factory-pinned, and limited to the producer lifetime', () => {
  assert.deepEqual(captureVisualSceneConfig(config), config);
  assert.equal(JSON.stringify(captureVisualSceneConfig(legacy)), JSON.stringify(legacy));
  const one = { version: 'visual-scene/1', maxAgeMs: 5000, detector: legacy.detector };
  assert.equal(JSON.stringify(captureVisualSceneConfig(one)), JSON.stringify(one));
  for (const maxAgeMs of [0, 1001, 5000, Infinity])
    assert.throws(() => captureVisualSceneConfig({ ...config, spatial: { ...config.spatial, maxAgeMs } }));
  assert.throws(() => captureVisualSceneConfig({ ...one, spatial: config.spatial }));
  assert.throws(() => captureVisualSceneConfig({ ...config, detector: null }));
  assert.throws(() => captureVisualSceneConfig({ ...config, spatial: { ...config.spatial, binding: { ...binding, coordinateFrame: 'world' } } }));
});

test('optional wire stays paired, nullable and independent of old objects', t => {
  const f = fixture(t), r = f.scene(), item = r.objects!.items[0]!;
  assert(visualSceneSpatialBound(decodeVisualSceneRecord(r), captureVisualSceneConfig(config)));
  assert.deepEqual(decodeVisualSceneRecord(legacyRecord(r)), legacyRecord(r));
  assert.throws(() => decodeVisualSceneRecord({ ...r, spatialBinding: binding }));
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, spatialBinding: undefined } }));
  assert.throws(() => decodeVisualSceneRecord({ ...legacyRecord(r), objects: { ...legacyRecord(r).objects, items: [item] } }));
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, items: legacyRecord(r).objects!.items } }));
  const unknown = { ...r, objects: { ...r.objects, spatialBinding: null, items: [{ ...item, spatial: null }] } };
  assert.doesNotThrow(() => decodeVisualSceneRecord(unknown));
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, spatialBinding: null } }));
});

test('surface depth support matches the sample nearest the median, including an even split', t => {
  const f = fixture(t), r = f.scene(), item = r.objects!.items[0]!, p = item.spatial!;
  const record = (z: number, spreadMm: number) => ({ ...r, objects: { ...r.objects, items: [{
    ...item, spatial: { ...p, point: { ...p.point, z }, support: { valid: 18, total: 25, spreadMm } },
  }] } });
  // Nine samples at 960 and nine at 1040 have median 1000, spread 80 and representative 960.
  assert.doesNotThrow(() => decodeVisualSceneRecord(record(960, 80)));
  assert.doesNotThrow(() => decodeVisualSceneRecord(record(300, 40)));
  assert.throws(() => decodeVisualSceneRecord(record(960, 80.01)));
  assert.throws(() => decodeVisualSceneRecord(record(300, 4000)));
});

test('same frame, actual exposure timestamps, supported sample and camera units are checked', t => {
  const f = fixture(t), r = f.scene(), item = r.objects!.items[0]!, p = item.spatial!;
  for (const spatial of [
    { ...p, sourceRef: { sampleSeq: 0, t: 9.9 } }, { ...p, sourceRef: { sampleSeq: 1, t: 9.9 } },
    { ...p, sourceRef: { sampleSeq: 2, t: 10 } }, { ...p, depthTimestampUs: 1002001 },
    { ...p, point: { x: NaN, y: 0, z: 1000 } }, { ...p, point: { x: 0, y: 0, z: 0 } },
    { ...p, support: { valid: 17, total: 25, spreadMm: 0 } }, { ...p, coordinateFrame: 'world' },
  ]) assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, items: [{ ...item, spatial }] } }));
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, items: [{ ...item, visibility: 'unknown' }] } }));
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, items: [{ ...item,
    position: { ...item.position!, sourceRef: { sampleSeq: 0, t: 9.9 } } }] } }));
});

test('original COMMIT and capture expose calibrated surface without creating a command', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED');
  const v = first(f); assert.deepEqual(v.surface_position_mm, { x: 50, y: 0, z: 1000 });
  assert.equal(v.surface_position_status, 'current'); assert.equal(v.surface_position_age_ms, 0);
  assert.equal(v.category_estimate, 'cup'); assert.equal(v.visibility, 'observed');
  const s = f.view().now.visual_scene;
  assert.equal(s.depth_coordinate_frame, 'color-camera-mm'); assert.match(s.depth_meaning!, /not an object center, world position/);
});

test('depth expires independently and counts the older exposure conservatively', t => {
  const f = fixture(t), r = f.scene(), item = r.objects!.items[0]!;
  assert.equal(f.send({ ...r, objects: { ...r.objects, items: [{ ...item, spatial: { ...item.spatial!, depthTimestampUs: 999000 } }] } }).outcome, 'ADMITTED');
  assert.equal(first(f).surface_position_age_ms, 1);
  f.clock.advanceTo(11); const v = first(f);
  assert.equal(v.surface_position_status, 'stale'); assert.equal(v.surface_position_mm, null);
  assert.equal(v.surface_position_age_ms, 1001); assert.equal(v.category_status, 'current'); assert.equal(v.position_status, 'current');
});

test('new position with missing depth never carries an earlier surface forward', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED'); f.clock.advanceTo(10.5);
  const r = f.scene(2), item = r.objects!.items[0]!;
  assert.equal(f.send({ ...r, objects: { ...r.objects, items: [{ ...item, spatial: null,
    category: { ...item.category!, sourceRef: { sampleSeq: 1, t: 10 } } }] } }).outcome, 'ADMITTED');
  const v = first(f); assert.equal(v.surface_position_status, 'unknown'); assert.equal(v.surface_position_mm, null);
  assert(v.category_age_ms! >= 500); assert(v.position_age_ms! < 1);
});

test('unmatched calibration keeps the old scene but cannot expose 3D', t => {
  const f = fixture(t), r = f.scene();
  assert.equal(f.send({ ...r, objects: { ...r.objects, spatialBinding: { ...binding, calibrationSha256: 'e'.repeat(64) } } }).outcome, 'ADMITTED');
  assert.equal(first(f).surface_position_status, 'unknown'); assert.equal(first(f).surface_position_mm, null);
  assert.equal(first(f).position_status, 'current'); assert.equal(first(f).category_estimate, 'cup');
});

test('cold journal and closed eyes cannot resurrect current camera coordinates', t => {
  const f = fixture(t); assert.equal(f.send(f.scene()).outcome, 'ADMITTED'); f.cold();
  assert.equal(f.view().now.visual_scene.status, 'unknown');
  const g = fixture(t); assert.equal(g.send(g.scene()).outcome, 'ADMITTED');
  assert.equal(g.status('closed').outcome, 'ADMITTED'); assert.equal(g.view().now.visual_scene.status, 'unknown');
  g.nextSession(); assert.equal(g.view().now.visual_scene.status, 'unknown');
});

if (process.env.DEPTH_SCENE_EXPORT !== undefined) test('actual Python scene/CoreLink wire is committed and rendered unchanged', t => {
  const bytes = readFileSync(process.env.DEPTH_SCENE_EXPORT!), digest = createHash('sha256').update(bytes).digest('hex');
  assert.equal(digest, process.env.DEPTH_SCENE_EXPORT_SHA256);
  const exported = JSON.parse(bytes.toString('utf8')) as { kind: string; binding: VisualSpatialBinding; record: Scene };
  assert.equal(exported.kind, 'synthetic-depth-scene/1');
  const f = fixture(t, { ...config, spatial: { binding: exported.binding, maxAgeMs: 1000 } }, exported.record.clock);
  assert.equal(f.cycle.receive(exported.record).outcome, 'ADMITTED');
  const v = first(f); assert.deepEqual(v.surface_position_mm, exported.record.objects!.items[0]!.spatial!.point);
  assert.equal(v.visibility, 'observed'); assert.equal(v.category_estimate, 'cup');
  t.diagnostic('SYNTHETIC_PYTHON_DEPTH_WIRE_SHA256: ' + digest);
});
