import { closedRecord, probability } from './sensory-validation.ts';
import { visualCrop } from './visual-glance-contract.ts';
import type { VisualCrop, VisualFrame } from './visual-glance-contract.ts';

/** A possible next digital crop from measured camera coordinates, never a sighting. */
export type ScreenSample = Readonly<{ x: number; y: number; t: number }>;
export type ReinspectionHint = Readonly<{ basis: 'last_seen' | 'short_motion';
  gaze: Readonly<{ x: number; y: number; zoom: 4 }>; last_seen_center?: Readonly<{ x: number; y: number }> }>;

export const REINSPECTION_MAX_AGE_MS = 600;
const MAX_STEP_SECONDS = 0.75;
const MAX_ADVANCE = 0.16;

export function projectRecentMotion(samples: readonly ScreenSample[], frameTime: number): ReinspectionHint | undefined {
  const last = samples.at(-1);
  if (last === undefined || frameTime < last.t || (frameTime - last.t) > REINSPECTION_MAX_AGE_MS / 1000) return undefined;
  const hint = (basis: ReinspectionHint['basis'], x: number, y: number): ReinspectionHint =>
    Object.freeze({ basis, gaze: Object.freeze({ x, y, zoom: 4 as const }) });
  const anchor = hint('last_seen', last.x, last.y);
  const first = samples.at(-3), middle = samples.at(-2);
  if (first === undefined || middle === undefined) return anchor;
  const a = middle.t - first.t, b = last.t - middle.t;
  if (Math.min(a, b) < 0.04 || Math.max(a, b) > MAX_STEP_SECONDS) return anchor;
  const vx = (last.x - middle.x) / b, vy = (last.y - middle.y) / b;
  const oldX = (middle.x - first.x) / a, oldY = (middle.y - first.y) / a;
  const speed = Math.hypot(vx, vy);
  if (speed < 0.04 || Math.hypot(vx - oldX, vy - oldY) > 0.5 * speed) return anchor;
  const horizon = Math.min(frameTime - last.t, b, MAX_ADVANCE / speed);
  if (horizon <= 0) return anchor;
  const x = last.x + vx * horizon, y = last.y + vy * horizon;
  // An off-screen prediction has no crop centred on it. The last observed location is still available.
  return x < 0 || y < 0 || x > 1 || y > 1 ? anchor : hint('short_motion', x, y);
}

function originalMotionHint(projected: ReinspectionHint, last: ScreenSample, frame: Frame): ReinspectionHint {
  const { x, y, zoom } = projected.gaze;
  const anchor: ReinspectionHint = Object.freeze({ basis: 'last_seen', gaze: Object.freeze({ x: last.x, y: last.y, zoom }) });
  // Use the actual pixel rectangle, including edge clamping and non-square aspect ratios.
  function contains(c: VisualCrop, px: number, py: number): boolean {
    const u = px * (frame.width - 1), v = py * (frame.height - 1);
    return u >= c.x && u < c.x + c.width && v >= c.y && v < c.y + c.height;
  }
  const previous = visualCrop(frame.width, frame.height, anchor.gaze);
  if (contains(previous, x, y)) return anchor;
  const gaze = { x: (x + last.x) / 2, y: (y + last.y) / 2, zoom };
  const proposed = visualCrop(frame.width, frame.height, gaze);
  if (!contains(proposed, last.x, last.y) || !contains(proposed, x, y)) return anchor;
  const backX = 2 * last.x - x, backY = 2 * last.y - y;
  if (contains(previous, backX, backY) && !contains(proposed, backX, backY)) return anchor;
  return Object.freeze({ basis: 'short_motion', gaze: Object.freeze(gaze), last_seen_center: Object.freeze({ x: last.x, y: last.y }) });
}

type Frame = Pick<VisualFrame, 'width' | 'height' | 't'>;
type Point = Pick<ScreenSample, 'x' | 'y'>;
type Origins = Readonly<{ left: number; right: number; top: number; bottom: number }>;

function readExposureCue(value: unknown, time: number): Point | undefined {
  if (value === undefined) return undefined;
  try {
    const cue = closedRecord(value, ['x', 'y', 't']);
    if (!Number.isFinite(time) || time < 0 || cue.t !== time) return undefined;
    return { x: probability(cue.x), y: probability(cue.y) };
  } catch {
    return undefined;
  }
}

// Integer crop origins whose half-open rectangle contains this normalized point.
function originsFor(point: Point, frame: Frame, side: number): Origins {
  const right = Math.floor(point.x * (frame.width - 1)), bottom = Math.floor(point.y * (frame.height - 1));
  return { left: right - side + 1, right, top: bottom - side + 1, bottom };
}
function intersection(a: Origins, b: Origins): Origins | undefined {
  const left = Math.max(a.left, b.left), right = Math.min(a.right, b.right);
  const top = Math.max(a.top, b.top), bottom = Math.min(a.bottom, b.bottom);
  return left <= right && top <= bottom ? { left, right, top, bottom } : undefined;
}

const clip = (value: number, low: number, high: number) => Math.max(low, Math.min(value, high));

function cueGaze(original: ReinspectionHint, last: Point, forward: Point, frame: Frame, cue: Point): ReinspectionHint {
  const old = visualCrop(frame.width, frame.height, original.gaze), side = old.width;
  const legal = { left: 0, right: frame.width - side, top: 0, bottom: frame.height - side };
  let required = intersection(legal, originsFor(last, frame, side));
  const straight = originsFor(forward, frame, side);
  if (required && old.x >= straight.left && old.x <= straight.right && old.y >= straight.top && old.y <= straight.bottom) {
    required = intersection(required, straight);
  }
  if (!required) return original;

  const dx = forward.x - last.x, dy = forward.y - last.y;
  // Continue, stop, partial/full reversal, and the two lateral turns. A peripheral
  // cue is a mixture of uniform clutter and a noisy location on the normalized image.
  const alternatives = [
    [forward.x, forward.y, .30], [last.x, last.y, .18],
    [last.x - .45 * dx, last.y - .45 * dy, .16], [last.x - dx, last.y - dy, .14],
    [last.x - dy, last.y + dx, .11], [last.x + dy, last.y - dx, .11],
  ] as const;
  const twiceVariance = 2 * .075 ** 2;
  const forecasts = alternatives.map(([x, y, prior]) => {
    const point = { x: clip(x, 0, 1), y: clip(y, 0, 1) };
    const distance2 = (point.x - cue.x) ** 2 + (point.y - cue.y) ** 2;
    const density = Math.exp(-distance2 / twiceVariance) / (Math.PI * twiceVariance);
    return { origins: originsFor(point, frame, side), weight: prior * (.35 + .65 * density) };
  });
  const total = forecasts.reduce((sum, f) => sum + f.weight, 0);
  // At most 64 subsets. The intersection is every legal origin covering the subset.
  // Positive probabilities guarantee that a maximum-weight feasible subset attains the global optimum.
  const subsets: { origins: Origins; mass: number }[] = [{ origins: required, mass: 0 }];
  for (const forecast of forecasts) {
    const probability = forecast.weight / total;
    const size = subsets.length;
    for (let i = 0; i < size; i++) {
      const prior = subsets[i]!, overlap = intersection(prior.origins, forecast.origins);
      if (overlap) subsets.push({ origins: overlap, mass: prior.mass + probability });
    }
  }
  const bestMass = Math.max(...subsets.map(s => s.mass));
  let bestX = old.x, bestY = old.y, bestDistance = Infinity;
  for (const { origins, mass } of subsets) {
    if (bestMass - mass > 4 * Number.EPSILON) continue;
    // Closest actual crop centre, measured in pixels. Equal distances prefer top, then left.
    const x = clip(old.x, origins.left, origins.right), y = clip(old.y, origins.top, origins.bottom);
    const distance = (x - old.x) ** 2 + (y - old.y) ** 2;
    if (distance < bestDistance || (distance === bestDistance && (y < bestY || (y === bestY && x < bestX)))) {
      bestX = x; bestY = y; bestDistance = distance;
    }
  }
  if (bestX === old.x && bestY === old.y) return original;
  const half = Math.floor(side / 2);
  // An unchanged axis keeps the original gaze (including a one-pixel dimension).
  const gaze = Object.freeze({ x: bestX === old.x ? original.gaze.x : (bestX + half) / (frame.width - 1),
    y: bestY === old.y ? original.gaze.y : (bestY + half) / (frame.height - 1), zoom: 4 as const });
  return Object.freeze({ basis: 'short_motion', gaze, last_seen_center: Object.freeze({ x: last.x, y: last.y }) });
}

/** Suggest one existing-size crop. The caller binds track and cue to the same camera/exposure.
 * The original two-argument policy is also the fallback for unusable cues or trajectories. */
export function suggestReinspection(samples: readonly ScreenSample[], frame: Frame, cue?: ScreenSample): ReinspectionHint | undefined {
  const projected = projectRecentMotion(samples, frame.t), last = samples.at(-1);
  if (projected?.basis !== 'short_motion' || last === undefined) return projected;
  const original = originalMotionHint(projected, last, frame);
  const point = readExposureCue(cue, frame.t);
  if (!point || !samples.slice(-3).every(s => Number.isFinite(s.t) && s.t >= 0
    && Number.isFinite(s.x) && s.x >= 0 && s.x <= 1 && Number.isFinite(s.y) && s.y >= 0 && s.y <= 1)) return original;
  return cueGaze(original, last, projected.gaze, frame, point);
}
