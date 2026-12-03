/** Continuous attention over known situations plus a final, undirected component. Times are milliseconds in one wake clock. */
export type AttentionPolicy = 'instant' | 'fast' | 'slow' | 'layered';
export type Exposure = Readonly<{ sequence: number; measuredAt: number; receivedAt: number; support: readonly number[] }>;
export type Focus = Readonly<{ orient: readonly number[]; situation: readonly number[] }>;

const FAST_MS = 160;
const SLOW_MS = 1500;
const FRESH_MS = 1200;

function distribution(values: readonly number[], size: number): number[] {
  if (values.length !== size || values.some(v => !Number.isFinite(v) || v < 0)) throw Error('invalid sensory support');
  const largest = Math.max(...values);
  if (largest === 0) throw Error('empty sensory support');
  const scaled = values.map(v => v / largest);
  const sum = scaled.reduce((a, b) => a + b, 0);
  return scaled.map(v => v / sum);
}

/** Exact step of two linear filters driven by a held observation. Reading at extra times costs no evidence. */
function evolve(previous: Focus, target: readonly number[], ms: number, mode: AttentionPolicy): Focus {
  const ef = Math.exp(-ms / FAST_MS), es = Math.exp(-ms / SLOW_MS);
  if (mode === 'layered') {
    const coupling = FAST_MS / (FAST_MS - SLOW_MS) * (ef - es);
    const orient = target.map((v, i) => v + (previous.orient[i]! - v) * ef);
    const situation = target.map((v, i) =>
      v + (previous.situation[i]! - v) * es + (previous.orient[i]! - v) * coupling);
    return { orient, situation };
  }
  const keep = mode === 'fast' ? ef : mode === 'slow' ? es : 0;
  const value = target.map((v, i) => v + (previous.orient[i]! - v) * keep);
  return { orient: value, situation: value };
}

export class AttentionFlow {
  private readonly background: number[];
  private readonly mode: AttentionPolicy;
  private anchor: Focus;
  private target: number[];
  private anchorTime: number;
  private expires: number;
  private sequence = -1;
  private measuredAt = -Infinity;

  constructor(topics: number, mode: AttentionPolicy = 'layered', startMs = 0) {
    if (!Number.isSafeInteger(topics) || topics < 1 || topics > 64 || !Number.isFinite(startMs)) throw Error('invalid focus dimensions or time');
    this.mode = mode;
    this.background = [...Array<number>(topics).fill(0), 1];
    this.anchor = { orient: this.background, situation: this.background };
    this.target = this.background;
    this.anchorTime = startMs;
    this.expires = startMs;
  }

  at(time: number): Focus {
    if (!Number.isFinite(time) || time < this.anchorTime) throw Error('read precedes latest accepted reception');
    if (time >= this.expires) {
      const held = evolve(this.anchor, this.target, this.expires - this.anchorTime, this.mode);
      return evolve(held, this.background, time - this.expires, this.mode);
    }
    return evolve(this.anchor, this.target, time - this.anchorTime, this.mode);
  }

  /** The owner supplies a fused stream in one clock. Different devices first need aligned exposures. */
  observe(input: Exposure): boolean {
    const { sequence, measuredAt, receivedAt } = input;
    if (!Number.isSafeInteger(sequence) || sequence < 0 || !Number.isFinite(measuredAt) ||
        !Number.isFinite(receivedAt) || measuredAt > receivedAt) throw Error('invalid exposure');
    if (sequence <= this.sequence || measuredAt < this.measuredAt || receivedAt < this.anchorTime ||
        receivedAt - measuredAt >= FRESH_MS) return false;
    const support = distribution(input.support, this.background.length);
    this.anchor = this.at(receivedAt);
    this.anchorTime = receivedAt;
    this.target = support;
    this.expires = measuredAt + FRESH_MS;
    this.sequence = sequence;
    this.measuredAt = measuredAt;
    return true;
  }
}
