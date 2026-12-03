/** One optional research gaze. All samples come from one already associated camera track in normalized coordinates. */
import { projectRecentMotion, suggestReinspection } from '../../src/visual-reinspection.ts';
import type { ScreenSample } from '../../src/visual-reinspection.ts';
import { visualCrop } from '../../src/visual-glance-contract.ts';
import type { VisualFrame } from '../../src/visual-glance-contract.ts';
import { WakingHypotheses } from '../response-preparation/waking-hypotheses.ts';

export type Point = Readonly<{ x: number; y: number }>;
export type Frame = Pick<VisualFrame, 'width' | 'height' | 't'>;
type Cloud = Readonly<{
  original: Point;
  probabilities: readonly number[];
  centres: readonly Point[];
  coverage: readonly (readonly number[])[];
}>;
const names = ['continue', 'stop', 'partial', 'reverse', 'left', 'right'];
const prior = [.30, .18, .16, .14, .11, .11];
const base = Object.fromEntries(names.map((name, i) => [name, prior[i]!]));
const offsets = [[1, 0], [0, 0], [-.45, 0], [-1, 0], [0, 1], [0, -1]] as const;
const clip = (v: number) => Math.max(0, Math.min(1, v));
const squaredDistance = (a: Point, b: Point) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2;

export function cropContains(gaze: Point, target: Point, frame: Pick<Frame, 'width' | 'height'>): boolean {
  const crop = visualCrop(frame.width, frame.height, { x: gaze.x, y: gaze.y, zoom: 4 });
  const x = target.x * (frame.width - 1), y = target.y * (frame.height - 1);
  return x >= crop.x && x < crop.x + crop.width && y >= crop.y && y < crop.y + crop.height;
}

/** Inputs are the last direct track samples, this exposure's peripheral cue if present, and its camera motion flag. */
export function prepareMotionCloud(past: readonly ScreenSample[], frame: Frame, cue: ScreenSample | null,
  cameraMotion: boolean): Cloud | undefined {
  if (cameraMotion) return undefined;
  const previous = suggestReinspection(past, frame);
  const forecast = projectRecentMotion(past, frame.t);
  const last = past.at(-1);
  if (!previous || !forecast || !last) return undefined;
  const dx = forecast.gaze.x - last.x, dy = forecast.gaze.y - last.y;
  const points = offsets.map(([along, across]) => ({
    x: clip(last.x + along * dx - across * dy),
    y: clip(last.y + along * dy + across * dx),
  }));
  const beliefs = new WakingHypotheses(base);
  if (cue && cue.t === frame.t) {
    // Coarse image coordinates have localization error and can be unrelated clutter.
    const sigma = .075;
    const masses = points.map((pt, i) => prior[i]! * (.35
      + .65 * Math.exp(-squaredDistance(pt, cue) / (2 * sigma * sigma)) / (2 * Math.PI * sigma * sigma)));
    const sum = masses.reduce((a, b) => a + b, 0);
    beliefs.observe('visual', 1, 0, names.map((intent, i) => ({ intent, mass: masses[i]! / sum })));
  }
  const probabilities = beliefs.probabilities(0);
  const centres: Point[] = [previous.gaze, last, ...points];
  for (const [i, a] of points.entries()) {
    for (const b of points.slice(0, i)) centres.push({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
  }
  return { original: previous.gaze, probabilities: names.map(k => probabilities[k]!), centres,
    coverage: centres.map(c => points.map(pt => Number(cropContains(c, pt, frame)))) };
}

/** Maximize expected coverage among the finite candidate centres; ties prefer the deployed gaze. */
export function selectMotionGaze(cloud: Cloud, weights = cloud.probabilities) {
  const largest = weights.reduce((max, w) => Math.max(max, w), 0);
  if (weights.length !== cloud.probabilities.length || largest === 0 || weights.some(w => !Number.isFinite(w) || w < 0)) {
    throw Error('invalid motion weights');
  }
  // Normalize in two steps so even weights near the numeric limit have a finite total.
  const scaled = weights.map(w => w / largest);
  const total = scaled.reduce((sum, w) => sum + w, 0);
  let best = 0, bestMass = -1, bestDistance = Infinity;
  for (const [i, centre] of cloud.centres.entries()) {
    const mass = cloud.coverage[i]!.reduce((sum, inside, j) => sum + inside * scaled[j]!, 0) / total;
    const distance = squaredDistance(centre, cloud.original);
    if (mass > bestMass + 1e-10 || (Math.abs(mass - bestMass) <= 1e-10 && distance < bestDistance)) {
      best = i; bestMass = mass; bestDistance = distance;
    }
  }
  const { x, y } = cloud.centres[best]!;
  return { x, y, zoom: 4 as const };
}
