import assert from 'node:assert/strict';
import test from 'node:test';
import { cropContains, prepareMotionCloud, selectMotionGaze } from './motion-cloud.ts';

const past = [{ x: .30, y: .5, t: 0 }, { x: .44, y: .5, t: .25 }, { x: .58, y: .5, t: .5 }];
const frame = { width: 640, height: 480, t: .75 };
test('a moving camera, expired track or empty track yields no old-coordinate advice', () => {
  assert.equal(prepareMotionCloud(past, frame, null, true), undefined);
  assert.equal(prepareMotionCloud(past, { ...frame, t: 1.2 }, null, false), undefined);
  assert.equal(prepareMotionCloud([], frame, null, false), undefined);
});
test('a peripheral sample requires the current exposure; a repeated old cue cannot redirect a gaze', () => {
  const plain = prepareMotionCloud(past, frame, null, false)!;
  const old = prepareMotionCloud(past, frame, { x: .44, y: .5, t: .5 }, false)!;
  const next = prepareMotionCloud(past, frame, { x: .44, y: .5, t: frame.t }, false)!;
  assert.deepEqual(old.probabilities, plain.probabilities);
  assert.deepEqual(selectMotionGaze(old), selectMotionGaze(plain));
  assert.ok(next.probabilities[3]! > plain.probabilities[3]!);
  assert.deepEqual(Object.keys(selectMotionGaze(next)).sort(), ['x','y','zoom']);
});
test('the selected single crop covers the maximum candidate mass and timestamps stay outside the native gaze', () => {
  const cloud = prepareMotionCloud(past, frame, null, false)!;
  const weights = [0,0,0,1,0,0];
  const chosen = selectMotionGaze(cloud, weights);
  assert.ok(cropContains(chosen, {x:.44, y:.5}, frame));
  assert.ok(cropContains(past[2]!, past[2]!, frame));
  const mass = (row: readonly number[]) => row.reduce((sum,x,i) => sum + x * cloud.probabilities[i]!,0);
  const best = selectMotionGaze(cloud);
  const index = cloud.centres.findIndex(c => c.x === best.x && c.y === best.y);
  assert.ok(index >= 0);
  assert.ok(Math.abs(mass(cloud.coverage[index]!) - Math.max(...cloud.coverage.map(mass))) < 1e-10);
  assert.throws(() => selectMotionGaze(cloud, [0,0,0,0,0,0]));
});

test('rescaling positive motion weights preserves the winning crop and the original-gaze tie break', () => {
  const left = { x: .25, y: .5 }, right = { x: .75, y: .5 };
  const cloud = {
    original: left, probabilities: [.25, .75], centres: [right, left],
    coverage: [[0, 1], [1, 0]],
  };
  const expectedRight = { ...right, zoom: 4 };
  assert.deepEqual(selectMotionGaze(cloud), expectedRight);
  const oneToThree = [
    [1, 3], [.25e-12, .75e-12],
    [Number.MIN_VALUE, 3 * Number.MIN_VALUE], [Number.MAX_VALUE / 3, Number.MAX_VALUE],
  ];
  for (const weights of oneToThree) {
    assert.deepEqual(selectMotionGaze(cloud, weights), expectedRight, String(weights));
  }
  for (const w of [Number.MIN_VALUE, 1, Number.MAX_VALUE]) {
    assert.deepEqual(selectMotionGaze(cloud, [w, w]), { ...left, zoom: 4 });
  }
});
