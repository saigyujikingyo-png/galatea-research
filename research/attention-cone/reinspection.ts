/** Compare a single existing-size crop. The target is available only to the simulator and the scorer. */
import type { ScreenSample } from '../../src/visual-reinspection.ts';
import { allocate, randomStream } from './allocation.ts';
import type { Rng } from './allocation.ts';
import { cropContains, prepareMotionCloud, selectMotionGaze } from './motion-cloud.ts';
import type { Point } from './motion-cloud.ts';

type Input = { past: ScreenSample[]; now: number; cue: Point | null };
type Scene = { input: Input; target: Point | null; cueClass: 'target_cue' | 'no_cue' | 'clutter' };
const kinds = ['continue', 'stop', 'partial', 'reverse', 'lateral', 'absent'] as const;
type Kind = typeof kinds[number];
const arms = ['03', 'cue_or_last', 'finite', 'shuffled_cue', 'sample12'] as const;
const width = 640, height = 480, zoom = 4 as const, count = 192;
const seeds = [103, 211, 317, 431, 541, 653, 769, 887];
const clip = (x: number) => Math.max(0, Math.min(1, x));
function gaussian(rng: Rng) {
  return Math.sqrt(-2 * Math.log(1 - rng())) * Math.cos(2 * Math.PI * rng());
}
function addCue(past: ScreenSample[], now: number, target: Point | null, index: number, rng: Rng): Scene {
  const last = past.at(-1)!;
  const schedule = index % 4;
  const cueClass = schedule < 2 ? (target ? 'target_cue' : 'clutter') : schedule === 2 ? 'no_cue' : 'clutter';
  let cue: Point | null = null;
  if (cueClass !== 'no_cue') {
    const x = cueClass === 'target_cue' ? target!.x + .05 * gaussian(rng) : last.x + .44 * (rng() - .5);
    const y = cueClass === 'target_cue' ? target!.y + .05 * gaussian(rng) : last.y + .44 * (rng() - .5);
    cue = { x: Math.round(clip(x) * 12) / 12, y: Math.round(clip(y) * 9) / 9 };
  }
  return { input: { past, now, cue }, target, cueClass };
}
function makeTemplate(kind: Kind, index: number, rng: Rng): Scene {
  const dt = .20 + .18 * rng(), fraction = .45 + .55 * rng(), angle = 2 * Math.PI * rng();
  const step = .075 + .11 * rng(), dx = step * Math.cos(angle), dy = step * Math.sin(angle);
  const last = { x: .4 + .2 * rng(), y: .4 + .2 * rng() };
  const past = [-2, -1, 0].map(k => ({ x: last.x+k*dx, y: last.y+k*dy, t: 10+k*dt }));
  const along = { continue: 1, stop: 0, partial: -.45, reverse: -1, lateral: 0, absent: 0 }[kind];
  const across = kind === 'lateral' ? (rng() < .5 ? -1 : 1) : 0;
  const target = kind === 'absent' ? null : {
    x: clip(last.x + along * (dx * fraction) - across * (dy * fraction)),
    y: clip(last.y + along * (dy * fraction) + across * (dx * fraction)),
  };
  return addCue(past, 10 + fraction * dt, target, index, rng);
}
/** This simulator has continuous speed, acceleration, angular changes and observation noise. */
function makeStress(kind: Kind, index: number, rng: Rng): Scene {
  const dt = .20 + .18 * rng(), fraction = .5 + .75 * rng(), angle = 2 * Math.PI * rng();
  const speed = .08 + .10 * rng(), aspect = .90 + .20 * rng();
  const last = { x: .42 + .16 * rng(), y: .42 + .16 * rng() };
  const olderSpeed = speed * (.78 + .44 * rng()), olderAngle = angle + .25 * (rng() - .5);
  const middle = { x: last.x - speed * Math.cos(angle), y: last.y - speed * Math.sin(angle) * aspect };
  const first = { x: middle.x - olderSpeed * Math.cos(olderAngle), y: middle.y - olderSpeed * Math.sin(olderAngle) * aspect };
  const past = [first, middle, last].map((p, i) => ({
    x: p.x + .008 * (rng() - .5), y: p.y + .008 * (rng() - .5), t: 10 + (i - 2) * dt,
  }));
  let scale = .65 + .75 * rng(), bearing = angle;
  if (kind === 'stop') scale = .15 * rng();
  if (kind === 'partial') scale = -(.18 + .67 * rng());
  if (kind === 'reverse') scale = -(.75 + .75 * rng());
  if (kind === 'lateral') bearing += (rng() < .5 ? -1 : 1) * (50 + 70 * rng()) * Math.PI / 180;
  const target = kind === 'absent' ? null : {
    x: last.x + fraction * speed * scale * Math.cos(bearing) + .018 * (rng() - .5),
    y: last.y + fraction * speed * scale * Math.sin(bearing) * aspect + .018 * (rng() - .5),
  };
  return addCue(past, 10 + fraction * dt, target, index, rng);
}
function modelFor(input: Input, cue: Point | null) {
  return prepareMotionCloud(input.past, { width, height, t: input.now }, cue && { ...cue, t: input.now }, false)!;
}
type Count = { looks: number; visible: number; hits: number };
const stress = process.argv.includes('--stress');
const results = kinds.map((kind, j) => {
  const rng = randomStream(stress ? 8117389 + j * 4919 : 3453671 + j * 2069);
  const scenes = Array.from({ length: count }, (_, i) => (stress ? makeStress : makeTemplate)(kind, i, rng));
  const groups = new Map<string, number[]>();
  for (const [i, s] of scenes.entries()) {
    const group = groups.get(s.cueClass) ?? [];
    group.push(i); groups.set(s.cueClass, group);
  }
  const prepared = scenes.map((s, i) => {
    const group = groups.get(s.cueClass)!, donor = group[(group.indexOf(i) + 17) % group.length]!;
    const model = modelFor(s.input, s.input.cue), shuffled = modelFor(s.input, scenes[donor]!.input.cue);
    const gazes = [model.original, s.input.cue ?? s.input.past.at(-1)!, selectMotionGaze(model), selectMotionGaze(shuffled)];
    return { model, gazes };
  });
  return { kind, arms: arms.map((arm, a) => ({ arm, seeds: seeds.map(seed => {
    const counters: Record<string, Count> = {};
    for (const [i, scene] of scenes.entries()) {
      const { model, gazes } = prepared[i]!;
      const gaze = arm === 'sample12' ? selectMotionGaze(model,
        allocate(model.probabilities, 12, 'iid', randomStream(seed*4099 + i*251 + j*65537))) : gazes[a]!;
      for (const key of ['all', scene.cueClass]) {
        const counter = counters[key] ??= { looks: 0, visible: 0, hits: 0 };
        counter.looks++;
        if (scene.target !== null) {
          counter.visible++; counter.hits += Number(cropContains(gaze, scene.target, { width, height }));
        }
      }
    }
    return { seed, counters };
  }) })) };
});
process.stdout.write(JSON.stringify({ synthetic: true, width, height, zoom, uniqueScenes: count * kinds.length, results }) + '\n');
