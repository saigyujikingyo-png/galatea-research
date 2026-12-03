/** One equally sized digital LOOK per synthetic trajectory, chosen without its future target. */
import { visualCrop } from '../../src/visual-glance-contract.ts';
import { projectRecentMotion, suggestReinspection } from '../../src/visual-reinspection.ts';
import type { ScreenSample } from '../../src/visual-reinspection.ts';

type Point = Readonly<{ x: number; y: number }>;
type Scene = Readonly<{ history: readonly ScreenSample[]; frameTime: number; target: Point | null }>;
const discoveryKinds = ['stationary', 'continuous', 'noisy', 'stop', 'reverse', 'absent'] as const;
const fullKinds = [...discoveryKinds, 'partial_reverse', 'lateral', 'irregular'] as const;
type Kind = typeof fullKinds[number];
const holdout = process.argv.includes('--holdout'), kinds = holdout ? fullKinds : discoveryKinds;
const W = 640, H = 480, zoom = 4 as const, count = holdout ? 192 : 120;
const seedBase = holdout ? 284401 : 76117;
function generator(seed: number) {
  let state = seed >>> 0;
  return () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state / 2 ** 32; };
}
function scenes(kind: Kind, seed: number): Scene[] {
  const random = generator(seed);
  return Array.from({ length: count }, () => {
    const dt = holdout ? .09 + random() * .42 : .12 + random() * .38;
    const fraction = holdout ? .20 + .85 * random() : .35 + .65 * random(), angle = 2 * Math.PI * random();
    const length = kind === 'stationary' ? 0 : holdout ? .045 + .155 * random() : .06 + .15 * random();
    const dx = length * Math.cos(angle), dy = length * Math.sin(angle);
    // Sample a last position whose past and possible future both lie inside the full image.
    const origin = (step: number) => {
      const lo = .04 + Math.max(2 * step, Math.abs(step)), hi = .96 + Math.min(2 * step, -Math.abs(step));
      return lo + (hi - lo) * random();
    };
    const x = origin(dx), y = origin(dy);
    const noise = () => kind === 'noisy' ? .024 * (random() - .5) : 0;
    const first = kind === 'irregular' ? -(1.6 + .4 * random()) : -2;
    const oldSpeed = kind === 'irregular' ? .65 + .35 * random() : 1;
    const history = [first, -1, 0].map(j => { const step = j < -1 ? (j + 1) * oldSpeed - 1 : j;
      return { x: x + dx * step + noise(), y: y + dy * step + noise(), t: 10 + dt * j }; });
    const speed = kind === 'stop' ? 0 : kind === 'reverse' ? -1 : kind === 'partial_reverse' ? -.45
      : kind === 'irregular' ? .65 + .65 * random() : 1;
    const target = { x: x + speed * (kind === 'lateral' ? -dy : dx) * fraction,
      y: y + speed * (kind === 'lateral' ? dx : dy) * fraction };
    const inFrame = target.x >= 0 && target.x <= 1 && target.y >= 0 && target.y <= 1;
    return { history, frameTime: 10 + fraction * dt, target: kind === 'absent' || !inFrame ? null : target };
  });
}
function score(points: readonly Point[], set: readonly Scene[]) {
  let present = 0, hits = 0, distance = 0;
  const hit: (boolean | null)[] = [];
  for (const [i, scene] of set.entries()) {
    const { x, y } = points[i]!;
    const gaze = { x, y, zoom };
    const c = visualCrop(W, H, gaze);
    if (scene.target === null) { hit.push(null); continue; }
    const px = scene.target.x * (W - 1), py = scene.target.y * (H - 1);
    const inside = px >= c.x && py >= c.y && px < c.x + c.width && py < c.y + c.height;
    hit.push(inside); present++; if (inside) hits++;
    distance += Math.hypot((gaze.x - scene.target.x) * (W - 1), (gaze.y - scene.target.y) * (H - 1));
  }
  return { looks: points.length, present, hits, meanErrorPx: present ? +(distance / present).toFixed(2) : null, hit };
}
const results = kinds.map((kind, i) => {
  const set = scenes(kind, seedBase + (holdout ? 773 : 313) * i);
  const anchors = set.map(s => s.history.at(-1)!);
  const guesses = set.map(s => projectRecentMotion(s.history, s.frameTime)!);
  const planned = holdout ? set.map(s => suggestReinspection(s.history, { width: W, height: H, t: s.frameTime })!) : guesses;
  const moves = guesses.map((g, j) => ({ x: g.gaze.x - anchors[j]!.x, y: g.gaze.y - anchors[j]!.y }));
  const clipped = (x: number) => Math.min(1, Math.max(0, x));
  // A fixed nonzero cyclic permutation keeps every estimated displacement exactly once.
  const shuffled = anchors.map((p, j) => { const move = moves[(j + 43) % count]!;
    return { x: clipped(p.x + move.x), y: clipped(p.y + move.y) }; });
  const arms = { center: score(set.map(() => ({ x: .5, y: .5 })), set), anchor: score(anchors, set),
    projected: score(guesses.map(g => g.gaze), set), predicted: score(planned.map(g => g.gaze), set), shuffled: score(shuffled, set) };
  const gained = arms.predicted.hit.filter((v, j) => v === true && arms.anchor.hit[j] === false).length;
  const lost = arms.predicted.hit.filter((v, j) => v === false && arms.anchor.hit[j] === true).length;
  const summarize = ({ hit: _hit, ...metrics }: ReturnType<typeof score>) => metrics;
  return { kind, scenes: count, extrapolated: guesses.filter(g => g.basis === 'short_motion').length,
    shiftedCrop: planned.filter(g => g.basis === 'short_motion').length, gained, lost,
    arms: Object.fromEntries(Object.entries(arms).map(([k,v]) => [k, summarize(v)])) };
});
process.stdout.write(JSON.stringify({ synthetic: true, resolution: [W, H], zoom, seedBase, holdout, results }, null, 2) + '\n');
