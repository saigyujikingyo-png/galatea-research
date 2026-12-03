import { closedRecord, fail, oneOf } from './sensory-validation.ts';
import type { TaskGoalIdentity } from './task-feedback-input.ts';
import type { VisualGaze } from './visual-glance-decision.ts';
import type { VisualAttentionRecord, VisualCommand, VisualFrame, VisualResultRecord } from './visual-glance-contract.ts';

export type VisualOrientConfig = Readonly<{ version: 'visual-orient/1'; mode: 'fixed' | 'state' }>;

export function captureVisualOrientConfig(input: unknown): VisualOrientConfig {
  const r = closedRecord(input, ['version', 'mode'], [], 'VISUAL_ORIENT_CONFIG');
  if (r.version !== 'visual-orient/1') fail('VISUAL_ORIENT_CONFIG');
  return Object.freeze({ version: 'visual-orient/1', mode: oneOf(r.mode, ['fixed', 'state'] as const, 'VISUAL_ORIENT_CONFIG') });
}

// Projection of the frozen orient-work regulator (SHA256 d381675d55742897ffecba72fe134a37bfa5545ddd8a447c824291c30832e40d).
// Its fitted state-output residuals are zero. Native foreground costs below are specified engineering terms.
const pull = 1.55 + 1.25 * .36;
const baseMargin = .50 + .052 * pull;
const afterPositive = [.007194244604316547, .49056603773584906, .7063492063492064] as const;
const trackLifeMs = 1800, confirmationLifeMs = 650;
const fastSeconds = .11, slowSeconds = .64;

type FrameId = Pick<VisualFrame, 'source' | 'sourceEpoch' | 'sampleSeq' | 'clock'>;
type Point = Readonly<{ x: number; y: number }>;
type Evidence = { at: number; latest: number; fast: number; slow: number; positives: number };
type Track = { point: Point; frame: FrameId; ambient: Evidence; inspected: number; observed: Evidence | null };
type VisualWork = Readonly<{ reading: boolean; fatigue: number | null }>;
export type OrientPlan = Readonly<{ role: 'current' | 'work' | 'inspect' | 'return' | 'explicit'; gaze: VisualGaze;
  source: FrameId | null; anchor: string | null; goal: TaskGoalIdentity | null; threshold: number }>;

function sameGoal(a: TaskGoalIdentity | null, b: TaskGoalIdentity | null): boolean {
  return a === null ? b === null : b !== null && a.id === b.id && a.revision === b.revision;
}
function sameEye(a: FrameId, b: FrameId): boolean {
  return a.source === b.source && a.sourceEpoch === b.sourceEpoch && a.clock === b.clock;
}
function near(a: Point, b: Point): boolean {
  return Math.hypot(a.x - b.x, a.y - b.y) <= .12;
}
function identity(f: FrameId): FrameId {
  return { source: f.source, sourceEpoch: f.sourceEpoch, sampleSeq: f.sampleSeq, clock: f.clock };
}

function accumulate(prior: Evidence | null, at: number, value: number): Evidence {
  const gap = prior ? (at - prior.at) / 1000 : .18;
  const span = Math.min(gap, .18);
  const update = (previous: number, tau: number) => previous * Math.exp(-gap / tau) + value * -Math.expm1(-span / tau);
  return { at, latest: value, fast: update(prior?.fast ?? 0, fastSeconds), slow: update(prior?.slow ?? 0, slowSeconds),
    positives: value > .25 ? (prior && gap < trackLifeMs / 1000 ? prior.positives : 0) + 1 : 0 };
}

function measuredMotion(record: VisualResultRecord, point: Point): number | null {
  const f = record.features, crop = record.crop, frame = record.frame;
  if (!f || !crop || !frame || ![6, 7, 8].every(i => f.known[i])) return null;
  // Motion fraction describes the whole frame. Its measured centroid must coincide with the target in the actual crop.
  const centroid = { x: (f.values[7]! + 1) / 2, y: (f.values[8]! + 1) / 2 };
  const px = centroid.x * (frame.width - 1), py = centroid.y * (frame.height - 1);
  const inside = px >= crop.x && px < crop.x + crop.width && py >= crop.y && py < crop.y + crop.height;
  return inside && near(point, centroid) ? f.values[6]! : 0;
}

export function sameOrientChoice(a: OrientPlan | undefined, b: OrientPlan): boolean {
  if (!a || a.role !== b.role || a.anchor !== b.anchor || !sameGoal(a.goal, b.goal)) return false;
  if (a.gaze.x !== b.gaze.x || a.gaze.y !== b.gaze.y || a.gaze.zoom !== b.gaze.zoom) return false;
  return a.source === null ? b.source === null : b.source !== null && sameEye(a.source, b.source) && a.source.sampleSeq === b.source.sampleSeq;
}

/** RAM for one live visual owner. Only the original subject action port can begin a measured inspection. */
export class VisualOrient {
  private readonly mode: VisualOrientConfig['mode'];
  private generation = -1;
  private goal: TaskGoalIdentity | null = null;
  private anchor: { action: string; gaze: VisualGaze; goal: TaskGoalIdentity | null } | null = null;
  private away = 0;
  private awayFrame: FrameId | null = null;
  private resumed: { goal: TaskGoalIdentity; cycle: number } | null = null;
  private pending: { command: VisualCommand; plan: OrientPlan; at: number } | null = null;
  private track: Track | null = null;
  private cueWatermark: { frame: FrameId; at: number } | null = null;
  private seen: { frame: FrameId; at: number } | null = null;
  private last: { role: OrientPlan['role']; at: number; result: VisualResultRecord['status']; frame: FrameId | null; motionInCrop: number | null } | null = null;
  private returns = { opportunities: 0, reoriented: 0, completedByTaskOwner: 0 };

  constructor(config: VisualOrientConfig) { this.mode = config.mode; }

  private clearTarget(): void {
    this.anchor = null; this.away = 0; this.awayFrame = null; this.resumed = null; this.pending = null;
  }
  reset(generation: number): void {
    this.generation = generation; this.goal = null; this.clearTarget();
    this.track = null; this.cueWatermark = null; this.seen = null; this.last = null;
    this.returns = { opportunities: 0, reoriented: 0, completedByTaskOwner: 0 };
  }
  synchronize(generation: number, goal: TaskGoalIdentity | null): void {
    if (generation !== this.generation) this.reset(generation);
    if (!sameGoal(this.goal, goal)) {
      this.goal = goal ? { id: goal.id, revision: goal.revision } : null;
      this.clearTarget();
    }
  }

  private newCapture(frame: FrameId, at: number, now: number): boolean {
    if (!Number.isFinite(at) || at > now || now - at >= trackLifeMs) return false;
    for (const prior of [this.cueWatermark, this.seen]) {
      if (prior && (at <= prior.at || (sameEye(prior.frame, frame) && frame.sampleSeq <= prior.frame.sampleSeq))) return false;
    }
    return true;
  }
  cameraMoved(frame: FrameId, at: number, now: number): void {
    if (!this.newCapture(frame, at, now)) return;
    this.clearTarget(); this.track = null; this.last = null;
    this.cueWatermark = { frame: identity(frame), at };
  }
  cue(record: VisualAttentionRecord, at: number, now: number): void {
    const frame = record.frame, point = record.point;
    if (!point || record.cameraMotion || record.selfCaused || !this.newCapture(frame, at, now)) return;
    const lastFrame = this.cueWatermark?.frame ?? this.seen?.frame;
    if (lastFrame && !sameEye(lastFrame, frame)) { this.clearTarget(); this.seen = null; }
    const prior = this.track;
    const same = prior && sameEye(prior.frame, frame) && at - prior.ambient.at < trackLifeMs && near(prior.point, point);
    this.cueWatermark = { frame: identity(frame), at };
    this.track = { point, frame: identity(frame), ambient: accumulate(same ? prior.ambient : null, at, record.strength),
      inspected: same ? prior.inspected : -1, observed: same ? prior.observed : null };
  }
  private inspect(side: Track, now: number, threshold: number): boolean {
    const age = now - side.ambient.at;
    if (age < 0 || age >= trackLifeMs || side.frame.sampleSeq <= side.inspected) return false;
    if (this.anchor && (near(this.anchor.gaze, side.point) || this.away >= 3)) return false;
    const seconds = age / 1000, evidence = side.ambient;
    const fast = evidence.fast * Math.exp(-seconds / fastSeconds), slow = evidence.slow * Math.exp(-seconds / slowSeconds);
    const latest = evidence.latest * Math.exp(-age / trackLifeMs);
    const paid = side.observed && now - side.observed.at < trackLifeMs ? side.observed : null;
    if (this.away && (!paid || paid.positives === 0)) return false;
    // One follow-up after a localized positive. Staying for a third LOOK needs two distinct positive paid frames.
    const verified = paid && paid.positives >= 2 && .31 * paid.latest + .28 * paid.fast + .41 * paid.slow > threshold;
    if (this.away >= 2 && !verified) return false;
    const p = afterPositive[latest < .40 ? 0 : latest < .70 ? 1 : 2];
    const tilt = paid && paid.positives ? 1 + .25 * Math.max(0, p - (1 - p) / 2) : 1;
    const sustained = evidence.positives >= 2 && (.31 * latest + .28 * fast + .41 * slow) * tilt > threshold;
    return fast * tilt > threshold + .05 || sustained || Boolean(verified);
  }
  plan(gaze: VisualGaze, work: VisualWork, now: number): OrientPlan {
    const fatigue = Math.max(0, Math.min(1, work.fatigue ?? 0));
    const cost = this.mode === 'state' ? Math.min(.25, (this.goal ? .14 : 0) + (work.reading ? .12 : 0) + .07 * fatigue) : 0;
    const threshold = baseMargin + cost, anchor = this.anchor, side = this.track;
    const base = { anchor: anchor?.action ?? null, goal: this.goal, threshold };
    if (side && this.inspect(side, now, threshold)) return { ...base, role: 'inspect', gaze: { ...gaze, ...side.point }, source: side.frame };
    return { ...base, role: anchor ? (this.away ? 'return' : 'work') : 'current', gaze: anchor?.gaze ?? gaze, source: null };
  }

  current(plan: OrientPlan, now: number): boolean {
    if (plan.anchor !== (this.anchor?.action ?? null) || !sameGoal(plan.goal, this.goal)) return false;
    if (plan.role === 'inspect') return Boolean(plan.source && this.track && sameEye(plan.source, this.track.frame)
      && plan.source.sampleSeq === this.track.frame.sampleSeq && this.inspect(this.track, now, plan.threshold));
    return plan.role === 'return' ? this.away > 0 : this.away === 0;
  }
  begin(command: VisualCommand, plan: OrientPlan, at: number): void {
    if (plan.role === 'explicit') this.clearTarget();
    this.pending = { command, plan, at };
    if (plan.role === 'inspect' && plan.source && this.track && sameEye(this.track.frame, plan.source))
      this.track.inspected = Math.max(this.track.inspected, plan.source.sampleSeq);
  }
  cancel(action: string): void { if (this.pending?.command.action === action) this.pending = null; }

  receive(record: VisualResultRecord, measured: number | null, now: number, lastIssuedCycle: number): void {
    const p = this.pending;
    if (!p || record.action !== p.command.action || record.nonce !== p.command.nonce || record.session !== p.command.session) return;
    this.pending = null;
    const plan = p.plan, frame = record.frame;
    if (record.status === 'unavailable' || measured === null || measured < p.at || measured > now || now - p.at > confirmationLifeMs) return;
    if (record.status === 'seen') {
      if (!frame || measured === p.at || (this.seen && (measured <= this.seen.at
        || (sameEye(this.seen.frame, frame) && frame.sampleSeq <= this.seen.frame.sampleSeq)))) return;
      const required = plan.role === 'inspect' ? plan.source : plan.role === 'return' ? this.awayFrame : null;
      if (required && (!sameEye(required, frame) || frame.sampleSeq <= required.sampleSeq)) return;
      this.seen = { frame: identity(frame), at: measured };
    }
    let motion: number | null = null;
    if (plan.role === 'explicit') {
      this.anchor = { action: record.action, gaze: record.gaze, goal: plan.goal };
    } else if (record.status === 'seen' && frame && plan.role === 'inspect') {
      const track = this.track;
      if (track && sameEye(track.frame, frame) && near(track.point, plan.gaze)
        && frame.sampleSeq > track.frame.sampleSeq && measured > track.ambient.at) {
        motion = measuredMotion(record, plan.gaze);
        if (motion !== null && (!track.observed || measured > track.observed.at))
          track.observed = accumulate(track.observed, measured, motion);
      }
      if (this.anchor && this.anchor.action === plan.anchor) {
        if (!this.away) this.returns.opportunities++;
        this.away++; this.awayFrame = identity(frame); this.resumed = null;
      }
    } else if (record.status === 'seen' && plan.role === 'return' && this.away && this.anchor?.action === plan.anchor) {
      this.away = 0; this.awayFrame = null; this.returns.reoriented++;
      // A task action dispatched while this LOOK was still awaiting a frame predates the actual return.
      this.resumed = this.anchor.goal ? { goal: this.anchor.goal, cycle: lastIssuedCycle } : null;
    }
    this.last = { role: plan.role, at: now, result: record.status, frame: frame ? identity(frame) : null, motionInCrop: motion };
  }
  completed(goal: TaskGoalIdentity, causeCycle: number | null): void {
    if (!sameGoal(goal, this.goal)) return;
    if (this.resumed && sameGoal(goal, this.resumed.goal) && causeCycle !== null && causeCycle > this.resumed.cycle)
      this.returns.completedByTaskOwner++;
    this.goal = null; this.resumed = null;
    if (this.anchor?.goal) this.clearTarget();
  }
  view(plan: OrientPlan) {
    return { version: 'visual-orient/1', mode: this.mode, unpointedLook: { role: plan.role, gaze: plan.gaze },
      threshold: plan.threshold, workTarget: this.anchor?.gaze ?? null, hasTaskGoal: this.goal !== null, away: this.away > 0,
      returns: { ...this.returns }, lastSubjectResult: this.last,
      notice: 'When LOOK is available, omitting coordinates uses the displayed focus if still current. Explicit gaze chooses its own focus. A seen return confirms a view. Work completion requires a later observed task result.' };
  }
}
