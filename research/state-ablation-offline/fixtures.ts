export type Arm = 'no-state' | 'explicit-state';
export type Operation = 'sample' | 'outcome' | 'pause' | 'resume' | 'reset' | 'revoke';
export type Frame = Readonly<{
  id: string; atMs: number; operation: Operation; sourceOrdinal: number | null;
  outcome: 'engaged' | 'declined' | 'tiring' | 'neutral' | null;
  context: Readonly<{ quiet: boolean; available: boolean; proactiveAllowed: boolean }>;
  bodyPressure: number | null; budgetPressure: number | null;
}>;
export type Trajectory = Readonly<{ id: string; sourceExpiresAtMs: number | null; frames: readonly Frame[] }>;

export function freezeData<Value>(value: Value): Readonly<Value> {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freezeData(child);
    Object.freeze(value);
  }
  return value;
}

export const PROTOCOL = freezeData({
  id: 'synthetic-state-ablation-v1', sourceBase: '358f0c9feb2ffc8392cec98f77d189c8ab4d595a',
  arms: ['no-state', 'explicit-state'] as const,
  maxFrames: 16, maxSources: 2, maxNativeEvents: 16, reportedLatentScalars: 6,
  maxElapsedLogicalMs: 3_600_000, frameBytes: 1024, backendCallsPerFrame: 1,
  workerOldSpaceMiB: 128, workerTimeoutMs: 15_000, workerOutputBytes: 1_048_576,
  modelCalls: 0, trainingSteps: 0, hostDispatches: 0,
  futureBackends: { GRU: 'NOT_IMPLEMENTED_NOT_SCORED', SSM: 'NOT_IMPLEMENTED_NOT_SCORED' },
});

const frame = (id: string, atMs: number, patch: Partial<Frame> = {}): Frame => freezeData({
  id, atMs, operation: 'sample', sourceOrdinal: null, outcome: null,
  context: { quiet: false, available: true, proactiveAllowed: true },
  bodyPressure: 0.4, budgetPressure: 0.25, ...patch,
});
const suffix = [frame('shared-probe', 60_000), frame('reset', 90_000, { operation: 'reset' }), frame('reset-probe', 120_000)];
const history = (outcome: 'neutral' | 'tiring'): Trajectory => ({ id: `${outcome}-prefix`, sourceExpiresAtMs: null, frames: [
  frame('baseline', 0), frame('feedback', 1000, { operation: 'outcome', sourceOrdinal: 0, outcome }),
  frame('settling', 30_000), ...suffix,
] });

export const TRAJECTORIES: readonly Trajectory[] = freezeData([
  history('neutral'), history('tiring'),
  { id: 'context-and-pause', sourceExpiresAtMs: null, frames: [
    frame('feedback', 0, { operation: 'outcome', sourceOrdinal: 0, outcome: 'tiring' }),
    frame('quiet', 30_000, { context: { quiet: true, available: false, proactiveAllowed: false } }),
    frame('pause', 60_000, { operation: 'pause' }), frame('still-paused', 90_000),
    frame('resume', 120_000, { operation: 'resume' }),
    frame('no-budget', 150_000, { budgetPressure: null }), frame('no-body', 180_000, { bodyPressure: null }),
  ] },
  { id: 'source-revocation', sourceExpiresAtMs: null, frames: [
    frame('feedback', 0, { operation: 'outcome', sourceOrdinal: 0, outcome: 'declined' }),
    frame('before', 30_000), frame('revoke', 60_000, { operation: 'revoke', sourceOrdinal: 0 }), frame('after', 90_000),
  ] },
  { id: 'source-expiry', sourceExpiresAtMs: 45_000, frames: [
    frame('feedback', 0, { operation: 'outcome', sourceOrdinal: 0, outcome: 'tiring' }),
    frame('before', 30_000), frame('at-expiry', 45_000), frame('after', 60_000),
  ] },
  { id: 'reset-does-not-refund-source', sourceExpiresAtMs: null, frames: [
    frame('feedback', 0, { operation: 'outcome', sourceOrdinal: 0, outcome: 'engaged' }),
    frame('reset', 30_000, { operation: 'reset' }),
    frame('renamed-feedback', 30_000, { operation: 'outcome', sourceOrdinal: 0, outcome: 'engaged' }),
  ] },
]);

export function validateTrajectory(trajectory: Trajectory): void {
  const invalid = () => { throw new Error('INVALID_SYNTHETIC_TRAJECTORY'); };
  if (Object.keys(trajectory).sort().join() !== 'frames,id,sourceExpiresAtMs') invalid();
  if (!/^[a-z][a-z0-9-]{0,63}$/.test(trajectory.id) || trajectory.frames.length === 0 || trajectory.frames.length > PROTOCOL.maxFrames) invalid();
  const expiry = trajectory.sourceExpiresAtMs;
  if (expiry !== null && (!Number.isSafeInteger(expiry) || expiry <= 0 || expiry > PROTOCOL.maxElapsedLogicalMs)) invalid();
  let previous = 0;
  for (const input of trajectory.frames) {
    if (Object.keys(input).sort().join() !== 'atMs,bodyPressure,budgetPressure,context,id,operation,outcome,sourceOrdinal'
      || Object.keys(input.context).sort().join() !== 'available,proactiveAllowed,quiet') invalid();
    if (!/^[a-z][a-z0-9-]{0,63}$/.test(input.id) || !Number.isSafeInteger(input.atMs) || input.atMs < previous
      || input.atMs > PROTOCOL.maxElapsedLogicalMs || Buffer.byteLength(JSON.stringify(input)) > PROTOCOL.frameBytes) invalid();
    if (!['sample', 'outcome', 'pause', 'resume', 'reset', 'revoke'].includes(input.operation)) invalid();
    if (!['quiet', 'available', 'proactiveAllowed'].every(key => typeof input.context[key as keyof Frame['context']] === 'boolean')) invalid();
    for (const value of [input.bodyPressure, input.budgetPressure]) if (value !== null && (!Number.isFinite(value) || value < 0 || value > 1)) invalid();
    if (input.operation === 'outcome' || input.operation === 'revoke') {
      if (!Number.isInteger(input.sourceOrdinal) || input.sourceOrdinal! < 0 || input.sourceOrdinal! >= PROTOCOL.maxSources) invalid();
    } else if (input.sourceOrdinal !== null) invalid();
    if (input.operation === 'outcome') {
      if (input.outcome === null || !['engaged', 'declined', 'tiring', 'neutral'].includes(input.outcome)) invalid();
    } else if (input.outcome !== null) invalid();
    previous = input.atMs;
  }
}
