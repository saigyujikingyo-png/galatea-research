import assert from 'node:assert/strict';
import test from 'node:test';
import { captureVisualSceneConfig, decodeVisualSceneRecord, assertVisualSceneBinding } from '../src/visual-scene-contract.ts';
const detector = { classSet: 'synthetic-objects/1', modelSha256: 'a'.repeat(64), preprocessSha256: 'b'.repeat(64) };
function record() {
  return { iface: 'visual-scene/1', kind: 'scene_snapshot', body_id: 'body', session: 'session', seq: 1,
    t: 10, clock: 'edge', status: 'observed', why: null,
    frame: { source: 'synthetic', sourceEpoch: 'capture', sampleSeq: 1, t: 9, clock: 'edge', width: 640, height: 480 },
    features: { sourceVersion: 'edge-visual-features/1', sourceEpoch: 'capture', sampleSeq: 1,
      values: [.5,0,.2,0,.3,.4,.1,.2,-.2,0,0,0], known: [true,false,true,false,true,true,true,true,true,false,false,false] },
    lightReference: null, objects: { binding: detector, truncated: false,
      items: [{ trackId: 'anonymous-1', classIndex: 0, score: .8, box: { x: .1, y: .1, width: .2, height: .2 } }] } };
}
test('scene contract captures trusted labels and keeps detector estimates distinct from missing or empty detection', () => {
  const labels = ['cup'], input = { version: 'visual-scene/1', maxAgeMs: 5000, detector: { ...detector, classLabels: labels } };
  const config = captureVisualSceneConfig(input); labels[0] = 'changed'; assert.equal(config.detector?.classLabels[0], 'cup');
  const a = decodeVisualSceneRecord(record()); assertVisualSceneBinding(a, config); assert(Object.isFrozen(a));
  assert(a.iface === 'visual-scene/1');
  assert.equal(a.objects?.items[0]?.classIndex, 0);
  assert.equal(decodeVisualSceneRecord({ ...record(), objects: null }).objects, null);
  assert.deepEqual(decodeVisualSceneRecord({ ...record(), objects: { binding: detector, truncated: false, items: [] } }).objects?.items, []);
  assert.throws(() => assertVisualSceneBinding(a, captureVisualSceneConfig({ ...input, detector: null })), /DETECTOR_BINDING/);
  assert.throws(() => assertVisualSceneBinding(decodeVisualSceneRecord({ ...record(), objects: { ...record().objects,
    items: [{ ...record().objects.items[0], classIndex: 1 }] } }), config), /DETECTOR_BINDING/);
});
test('scene union rejects image/instruction/held fields, invalid geometry and undeclared foveal values', () => {
  for (const extra of [{ images: [] }, { held: true }, { text: 'untrusted' }]) assert.throws(() => decodeVisualSceneRecord({ ...record(), ...extra }));
  const r = record();
  for (const i of [3,9,10,11]) { const known = [...r.features.known]; known[i] = true;
    assert.throws(() => decodeVisualSceneRecord({ ...r, features: { ...r.features, known } }), /SCENE_FEATURES/); }
  assert.throws(() => decodeVisualSceneRecord({ ...r, features: { ...r.features, sampleSeq: 2 } }), /FRAME_BINDING/);
  assert.throws(() => decodeVisualSceneRecord({ ...r, frame: { ...r.frame, t: 11 } }), /SCENE_TIME/);
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects,
    items: [{ ...r.objects.items[0], box: { x: .9, y: .1, width: .2, height: .2 } }] } }));
  assert.throws(() => decodeVisualSceneRecord({ ...r, objects: { ...r.objects, items: Array.from({length:17}, (_,i) => ({...r.objects.items[0],trackId:String(i)})) } }));
  assert.throws(() => decodeVisualSceneRecord({ ...r, features: { ...r.features, values: [...r.features.values.slice(0,11), .1] } }));
});
test('unavailable cannot carry a replacement zero observation and configuration accessors never run', () => {
  const r = record(); const unavailable = { ...r, status: 'unavailable', why: 'capture_gap', frame: null, features: null, objects: null, lightReference: null };
  assert.equal(decodeVisualSceneRecord(unavailable).status, 'unavailable');
  assert.throws(() => decodeVisualSceneRecord({ ...unavailable, features: r.features }));
  let reads = 0; const input = { version: 'visual-scene/1', maxAgeMs: 5000, get detector() { reads++; return null; } };
  assert.throws(() => captureVisualSceneConfig(input)); assert.equal(reads, 0);
  assert.throws(() => captureVisualSceneConfig({ version:'visual-scene/1',maxAgeMs:5001,detector:null }));
});
