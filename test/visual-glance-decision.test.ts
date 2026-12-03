import assert from 'node:assert/strict';
import { test } from 'node:test';
import { COGNITIVE_DECISION_V5_RESPONSE_FORMAT, decodeDecisionV5 } from '../src/cognitive-effector-decision.ts';
import { captureVisualAct, captureVisualGaze, decodeVisualDecisionV5,
  COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT } from '../src/visual-glance-decision.ts';
const scores = { THINK: 0, RECALL: 0, SPEAK: 0, ASK: 0, ACT: 4, REST: 0, SILENT: 0 };
const wire = (ACT: unknown) => JSON.stringify({ version: 5, z: scores, payloads: { ACT } });

test('visual actions need the explicit visual decoder; original V5 is unchanged', () => {
  for (const ACT of [{ action: 'LOOK' }, { action: 'LOOK', gaze: { x: 0, y: 1, zoom: 8 } },
    { action: 'SET_GAZE', gaze: { x: .5, y: .5, zoom: 1 } }, { action: 'OPEN_EYES' }, { action: 'CLOSE_EYES' }]) {
    assert.equal(decodeDecisionV5(wire(ACT)), null);
    const r = decodeVisualDecisionV5(wire(ACT));
    assert.deepEqual(r.visualAction, ACT); assert.equal(r.diagnostic.reason, 'VALID');
    assert.equal(r.decision?.payloads.ACT?.action, 'RETAIN_COMMITMENT');
  }
  const old = wire({ action: 'READ', item: 'i1' });
  assert.deepEqual(decodeVisualDecisionV5(old).decision, decodeDecisionV5(old));
  assert.equal(decodeVisualDecisionV5(old).visualAction, null);
});

test('invalid geometry is refused rather than clamped or converted into a new view', () => {
  for (const gaze of [{ x: -0.1, y: 0, zoom: 1 }, { x: 0, y: 1.1, zoom: 1 },
    { x: 0, y: 0, zoom: 0.9 }, { x: 0, y: 0, zoom: 8.1 }, { x: NaN, y: 0, zoom: 1 },
    { x: .5, y: .5, zoom: 1, motor: 1 }]) assert.equal(captureVisualGaze(gaze), null);
  for (const ACT of [{ action: 'SET_GAZE' }, { action: 'OPEN_EYES', gaze: { x: 0, y: 0, zoom: 1 } },
    { action: 'LOOK', path: '/tmp/image.jpg' }, { action: 'LOOK', gaze: null }, { action: 'LOOK', nonce: 'injected' }])
    assert.equal(decodeVisualDecisionV5(wire(ACT)).decision, null);
});

test('duplicate visual fields, score overrides and extra root fields remain invalid', () => {
  const valid = wire({ action: 'LOOK', gaze: { x: .5, y: .5, zoom: 2 } });
  for (const bad of [valid.replace('"zoom":2', '"zoom":1,"zoom":2'),
    valid.replace('"ACT":4', '"ACT":0,"ACT":4'), valid.replace('"action":"LOOK"', '"action":"OPEN_EYES","action":"LOOK"'),
    valid.slice(0, -1) + ',"grant":true}']) assert.equal(decodeVisualDecisionV5(bad).decision, null);
  assert.equal(decodeVisualDecisionV5(valid + valid).decision, null);
});

test('property traps are never read; captured gaze does not follow caller mutation', () => {
  let read = 0;
  assert.equal(captureVisualAct({ action: 'LOOK', get gaze() { read++; throw Error(); } }), null);
  assert.equal(captureVisualGaze(new Proxy({}, { ownKeys() { read++; throw Error(); } })), null);
  const gaze = { x: .2, y: .8, zoom: 2 }, captured = captureVisualAct({ action: 'LOOK', gaze });
  gaze.x = .9; assert.equal(captured?.action === 'LOOK' ? captured.gaze?.x : null, .2); assert.equal(read, 0);
});

test('visual response schema extends the action set without mutating original schema', () => {
  const old = JSON.stringify(COGNITIVE_DECISION_V5_RESPONSE_FORMAT);
  assert.equal(old.includes('SET_GAZE'), false);
  assert.equal(JSON.stringify(COGNITIVE_DECISION_V5_VISUAL_RESPONSE_FORMAT).includes('SET_GAZE'), true);
  assert.equal(JSON.stringify(COGNITIVE_DECISION_V5_RESPONSE_FORMAT), old);
});
