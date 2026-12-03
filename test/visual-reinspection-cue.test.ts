import assert from 'node:assert/strict';
import test from 'node:test';
import { visualCrop } from '../src/visual-glance-contract.ts';
import type { VisualCrop } from '../src/visual-glance-contract.ts';
import { projectRecentMotion, suggestReinspection } from '../src/visual-reinspection.ts';
import type { ScreenSample } from '../src/visual-reinspection.ts';

type Point = Pick<ScreenSample, 'x' | 'y'>;
type Frame = { width: number; height: number; t: number };
const frame = { width: 640, height: 480, t: 10.25 };
function track(last: Point, dx: number, dy: number, dt = .25): ScreenSample[] {
  return [-2, -1, 0].map(k => ({ x: last.x + k * dx, y: last.y + k * dy, t: 10 + k * dt }));
}
function contains(c: VisualCrop, point: Point, f: Frame): boolean {
  const x = point.x * (f.width - 1), y = point.y * (f.height - 1);
  return c.x <= x && x < c.x + c.width && c.y <= y && y < c.y + c.height;
}
const horizontal = track({ x: .58, y: .5 }, .14, 0);

test('two-argument 03, malformed or asynchronous cues and unsupported histories retain their original values', () => {
  const old = suggestReinspection(horizontal, frame)!;
  assert.equal(old.basis, 'short_motion');
  assert(Math.abs(old.gaze.x - .65) < 1e-12); assert.equal(old.gaze.y, .5);
  assert.deepEqual(old.last_seen_center, { x: .58, y: .5 });
  const valid = { x: .6, y: .4, t: frame.t };
  let invoked = 0;
  const getter = { ...valid, get x() { invoked++; return .6; } };
  const proxy = new Proxy(valid, { ownKeys() { invoked++; return []; } });
  const inherited = Object.assign(Object.create({ extra: true }), valid);
  for (const cue of [null, {}, getter, proxy, inherited, { ...valid, extra: 1 }, { ...valid, [Symbol()]: 1 },
    { ...valid, x: NaN }, { ...valid, y: Infinity }, { ...valid, x: -.01 }, { ...valid, y: 1.01 },
    { ...valid, x: '0.6' }, { ...valid, t: NaN }, { ...valid, t: 10.249 }, { ...valid, t: 10.251 }]) {
    assert.deepEqual(suggestReinspection(horizontal, frame, cue as ScreenSample), old);
  }
  assert.equal(invoked, 0);
  for (const samples of [[], horizontal.slice(1), track({ x: .5, y: .5 }, 0, 0),
    [{ x: .74, y: .5, t: 9.5 }, ...horizontal.slice(1)]]) {
    assert.deepEqual(suggestReinspection(samples, frame, valid), suggestReinspection(samples, frame));
  }
  assert(suggestReinspection(horizontal, { ...frame, t: 10.6 }, { ...valid, t: 10.6 }));
  assert.equal(suggestReinspection(horizontal, { ...frame, t: 10.600001 }, { ...valid, t: 10.600001 }), undefined);
});

// Independent oracle tries every pixel origin using the native half-open rectangle,
// computes the posterior directly and breaks maximum-coverage ties by old-centre pixel distance.
function compareAllOrigins(samples: ScreenSample[], f: Frame, cue: ScreenSample) {
  const last = samples.at(-1)!, straight = projectRecentMotion(samples, f.t)!;
  assert.equal(straight.basis, 'short_motion');
  const original = suggestReinspection(samples, f)!, old = visualCrop(f.width, f.height, original.gaze);
  const result = suggestReinspection(samples, f, cue)!, actual = visualCrop(f.width, f.height, result.gaze);
  const dx = straight.gaze.x - last.x, dy = straight.gaze.y - last.y;
  const coefficients = [[1,0,.30],[0,0,.18],[-.45,0,.16],[-1,0,.14],[0,1,.11],[0,-1,.11]] as const;
  const destinations = coefficients.map(([a, b, prior]) => {
    const x = Math.min(1, Math.max(0, last.x + a * dx - b * dy));
    const y = Math.min(1, Math.max(0, last.y + a * dy + b * dx));
    const variance = .075 ** 2, d = Math.hypot(cue.x - x, cue.y - y);
    return { x, y, weight: prior * (.35 + .65 * Math.exp(-.5 * d ** 2 / variance) / (2 * Math.PI * variance)) };
  });
  const total = destinations.reduce((sum, d) => sum + d.weight, 0);
  const protectForward = contains(old, straight.gaze, f);
  let best: VisualCrop | undefined, maximum = -Infinity, minimumDistance = Infinity;
  for (let y = 0; y <= f.height - old.height; y++) for (let x = 0; x <= f.width - old.width; x++) {
    const crop = { x, y, width: old.width, height: old.height };
    if (!contains(crop, last, f) || (protectForward && !contains(crop, straight.gaze, f))) continue;
    const mass = destinations.reduce((sum, d) => sum + (contains(crop, d, f) ? d.weight / total : 0), 0);
    const distance = (x - old.x) ** 2 + (y - old.y) ** 2;
    if (mass > maximum + 1e-14 || (Math.abs(mass - maximum) <= 1e-14 && distance < minimumDistance)) {
      maximum = mass; minimumDistance = distance; best = crop;
    }
  }
  if (best === undefined) assert.deepEqual(result, original);
  else assert.deepEqual(actual, best);
  if (actual.x === old.x && actual.y === old.y) assert.deepEqual(result, original);
  assert(Number.isFinite(result.gaze.x) && Number.isFinite(result.gaze.y));
  assert.equal(result.gaze.zoom, 4);
  return { result, actual, maximum, moved: actual.x !== old.x || actual.y !== old.y };
}

test('fresh cue obtains the constrained pixel optimum beyond the finite candidate centres', () => {
  const angle = Math.PI / 12, samples = track({ x: .5, y: .5 }, .12 * Math.cos(angle), .12 * Math.sin(angle));
  const cue = { x: 0, y: 0, t: frame.t };
  const { result, maximum, moved } = compareAllOrigins(samples, frame, cue);
  assert(moved); assert(Math.abs(maximum - .86) < 1e-10);
  assert(Object.isFrozen(result) && Object.isFrozen(result.gaze) && Object.isFrozen(result.last_seen_center));
  cue.x = .9; cue.y = .9; samples[2] = { x: .7, y: .8, t: 10 };
  assert.deepEqual(result.last_seen_center, { x: .5, y: .5 });
});

test('equal-size constrained crops match exhaustive geometry for border, narrow, square and single-pixel images', () => {
  const cases = [
    { samples: horizontal, width: 64, height: 48 },
    { samples: track({ x: .94, y: .5 }, .035, .10), width: 39, height: 73 },
    { samples: track({ x: .5, y: .06 }, .10, -.025), width: 79, height: 15 },
    { samples: track({ x: .18, y: .4 }, -.075, .095), width: 41, height: 41 },
    { samples: track({ x: .52, y: .43 }, .05, .12), width: 1, height: 47 },
    { samples: track({ x: .52, y: .43 }, .12, .05), width: 53, height: 1 },
    { samples: horizontal, width: 1, height: 1 },
  ];
  let moved = 0;
  for (const fixture of cases) for (const [x, y] of [[0,0],[1,1],[.44,.5],[.58,.35]] as const) {
    const hint = compareAllOrigins(fixture.samples, { ...frame, width: fixture.width, height: fixture.height }, { x, y, t: frame.t });
    moved += Number(hint.moved);
  }
  assert(moved > 0);
});

test('a one-pixel crop unable to protect both the old forward hit and the last point falls back to 03', () => {
  const f = { width: 100, height: 1, t: 10.05 }, samples = track({ x: 10.8 / 99, y: .4 }, .4 / 99, 0, .05);
  const old = suggestReinspection(samples, f)!, crop = visualCrop(f.width, f.height, old.gaze);
  assert.equal(crop.x, 11); assert(!contains(crop, samples.at(-1)!, f));
  assert(contains(crop, projectRecentMotion(samples, f.t)!.gaze, f));
  const oracle = compareAllOrigins(samples, f, { x: 0, y: 1, t: f.t });
  assert.equal(oracle.maximum, -Infinity); assert.deepEqual(oracle.result, old);
});
