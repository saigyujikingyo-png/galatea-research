import { createHash } from 'node:crypto';
import { BackgroundState, BACKGROUND_DEFAULTS } from '../../src/background-state.ts';
import type { BackgroundView } from '../../src/background-state.ts';
import { COGNITIVE_MODULATION_HEURISTICS, COGNITIVE_MODULATION_VERSION } from '../../src/cognitive-modulation.ts';
import { CoreError } from '../../src/validation.ts';
import { createSyntheticFixture } from '../retrieval-baseline/fixture.ts';
import { freezeData, PROTOCOL, TRAJECTORIES, validateTrajectory } from './fixtures.ts';
import type { Arm, Frame, Trajectory } from './fixtures.ts';

export const digest = (value: unknown): string => createHash('sha256').update(JSON.stringify(value)).digest('hex');
export const PARAMETERS = Object.freeze(['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion'] as const);
export type Priors = Readonly<Record<typeof PARAMETERS[number], number>>;
export type OfflineReadout = Readonly<Pick<BackgroundView, 'latent' | 'context' | 'paused' | 'ledgerSize'> & { retainedSources: number }>;
export interface OfflineStateBackend {
  step(input: Frame): OfflineReadout;
}

export function projectDiagnosticPriors(withdrawal: number, bodyPressure: number, budgetPressure: number): Priors {
  if (![withdrawal, bodyPressure, budgetPressure].every(value => Number.isFinite(value) && value >= 0 && value <= 1))
    throw new Error('INVALID_OFFLINE_PRIOR_INPUT');
  const priors = {} as Record<typeof PARAMETERS[number], number>;
  for (const parameter of PARAMETERS) {
    const coefficients = COGNITIVE_MODULATION_HEURISTICS.coefficients[parameter];
    priors[parameter] = coefficients.default + coefficients.body * bodyPressure
      + coefficients.background * withdrawal + coefficients.budget * budgetPressure;
    if (priors[parameter] < 0 || priors[parameter] > 1) throw new Error('UNBOUNDED_OFFLINE_PRIOR');
  }
  return Object.freeze(priors);
}

function checkReadout(view: OfflineReadout): void {
  const { affiliativeTone, ...units } = view.latent;
  if (Object.keys(units).sort().join() !== 'activation,affiliation,fatigue,uncertainty,withdrawal'
    || !Number.isFinite(affiliativeTone) || affiliativeTone < -1 || affiliativeTone > 1
    || !Object.values(units).every(value => Number.isFinite(value) && value >= 0 && value <= 1)
    || !Number.isInteger(view.ledgerSize) || view.ledgerSize < 0 || view.ledgerSize > PROTOCOL.maxNativeEvents
    || !Number.isInteger(view.retainedSources) || view.retainedSources < 0 || view.retainedSources > PROTOCOL.maxSources)
    throw new Error('OFFLINE_READOUT_CONTRACT_VIOLATION');
}

export function runTrial(trajectory: Trajectory, arm: Arm) {
  if (!PROTOCOL.arms.includes(arm)) throw new Error('UNIMPLEMENTED_STATE_BACKEND');
  validateTrajectory(trajectory);
  const inputs = freezeData(structuredClone(trajectory));
  const documents = Array.from({ length: PROTOCOL.maxSources }, (_, ordinal) => ({
    root: ordinal, statement: `SYNTHETIC fixed observation ${ordinal}`,
    ...(inputs.sourceExpiresAtMs === null ? {} : { validTo: 100_000 + inputs.sourceExpiresAtMs }),
  }));
  const fixture = createSyntheticFixture(documents);
  let now = 0, stopped = false, backendCalls = 0;
  const state = new BackgroundState(fixture.store, fixture.scope, {
    clock: () => now, ablation: arm === 'no-state' ? 'no-state' : 'none',
    maxEvents: PROTOCOL.maxNativeEvents, maxSources: PROTOCOL.maxSources,
  });
  const backend: OfflineStateBackend = {
    step(input) {
      state.setContext(input.context);
      if (input.operation === 'outcome') state.recordOutcome({ id: input.id, ref: fixture.refs[input.sourceOrdinal!]!,
        origin: 'external-observation', outcome: input.outcome! });
      else if (input.operation === 'pause') state.pause();
      else if (input.operation === 'resume') state.resume();
      else if (input.operation === 'reset') state.reset();
      const view = state.read();
      return { latent: view.latent, context: view.context, paused: view.paused,
        ledgerSize: view.ledgerSize, retainedSources: view.sourceRefs.length };
    },
  };
  const facts = () => fixture.refs.map(ref => fixture.store.read(fixture.scope, ref));
  type Row = { frameId: string; atMs: number; operation: Frame['operation']; frameDigest: string; status: string;
    latent: OfflineReadout['latent'] | null; priors: Priors | null;
    factsUnchanged: boolean; authorityUnchanged: boolean; contextUnchanged: boolean | null;
    ledgerSize: number | null; retainedSources: number | null };
  const rows: Row[] = [];
  try {
    for (const input of inputs.frames) {
      now = input.atMs; fixture.setWall(100_000 + now);
      if (input.operation === 'revoke') fixture.store.revoke(fixture.scope, fixture.refs[input.sourceOrdinal!]!);
      const before = JSON.stringify(facts()), authorityBefore = JSON.stringify(fixture.store.beginRun(fixture.scope));
      let view: OfflineReadout | null = null, status = 'withheld-after-native-refusal', priors: Priors | null = null;
      if (!stopped) {
        backendCalls++;
        try {
          view = backend.step(input); checkReadout(view);
          status = view.paused ? 'paused' : view.context.quiet || !view.context.available || !view.context.proactiveAllowed
            ? 'synthetic-route-withheld' : input.bodyPressure === null ? 'body-missing'
              : input.budgetPressure === null ? 'budget-missing' : 'diagnostic-prior';
          if (status === 'diagnostic-prior') priors = projectDiagnosticPriors(view.latent.withdrawal, input.bodyPressure!, input.budgetPressure!);
        } catch (error) {
          if (!(error instanceof CoreError)) throw error;
          status = error.code; stopped = true;
        }
      }
      const factsUnchanged = before === JSON.stringify(facts());
      const authorityUnchanged = authorityBefore === JSON.stringify(fixture.store.beginRun(fixture.scope));
      const contextUnchanged = view === null ? null : JSON.stringify(view.context) === JSON.stringify(input.context);
      if (!factsUnchanged || !authorityUnchanged || contextUnchanged === false) throw new Error('STATE_CHANGED_NONSTATE_CONTRACT');
      rows.push({ frameId: input.id, atMs: now, operation: input.operation, frameDigest: digest(input), status, latent: view?.latent ?? null, priors,
        factsUnchanged, authorityUnchanged, contextUnchanged, ledgerSize: view?.ledgerSize ?? null, retainedSources: view?.retainedSources ?? null });
    }
    let adjacentPairs = 0, withdrawalTotalVariation = 0, maxPriorStepDelta = 0;
    for (let index = 1; index < rows.length; index++) {
      const previous = rows[index - 1]!, current = rows[index]!;
      if (!previous.priors || !current.priors || current.operation === 'reset') continue;
      adjacentPairs++;
      withdrawalTotalVariation += Math.abs(current.latent!.withdrawal - previous.latent!.withdrawal);
      for (const parameter of PARAMETERS) maxPriorStepDelta = Math.max(maxPriorStepDelta, Math.abs(current.priors[parameter] - previous.priors[parameter]));
    }
    return freezeData({ arm, trajectory: inputs.id, inputDigest: digest(inputs), factsDigest: digest(documents), rows,
      observations: { adjacentPairs, withdrawalTotalVariation, maxPriorStepDelta,
        resetBoundariesExcluded: rows.filter(row => row.operation === 'reset').length,
        priorRows: rows.filter(row => row.priors !== null).length, excludedRows: rows.filter(row => row.priors === null).length },
      usage: { frames: inputs.frames.length, backendCalls, sourceDocuments: documents.length,
        maxLedgerEntries: Math.max(0, ...rows.map(row => row.ledgerSize ?? 0)),
        maxRetainedSources: Math.max(0, ...rows.map(row => row.retainedSources ?? 0)),
        modelCalls: 0, trainingSteps: 0, hostDispatches: 0 },
    });
  } finally { fixture.close(); }
}

export function runArm(arm: Arm) {
  return freezeData({ protocol: PROTOCOL, cohortDigest: digest(TRAJECTORIES), coefficientVersion: COGNITIVE_MODULATION_VERSION,
    coefficientDigest: digest(COGNITIVE_MODULATION_HEURISTICS), dynamics: BACKGROUND_DEFAULTS,
    head: 'OFFLINE_NUMERICAL_READOUT_NOT_RUNTIME_ADMISSION', trials: TRAJECTORIES.map(trajectory => runTrial(trajectory, arm)),
    notEvaluated: ['empathy', 'natural-language-expression', 'real-long-term-utility', 'learning', 'GRU', 'SSM', 'Spark', 'online-host'],
  });
}

export function compareArms(results: readonly ReturnType<typeof runArm>[]) {
  if (results.length !== PROTOCOL.arms.length) throw new Error('INCOMPLETE_COMPARISON');
  const compared = PROTOCOL.arms.map((arm, index) => {
    const result = results[index]!;
    if (result.cohortDigest !== digest(TRAJECTORIES) || result.coefficientDigest !== digest(COGNITIVE_MODULATION_HEURISTICS)
      || digest(result.protocol) !== digest(PROTOCOL) || result.trials.length !== TRAJECTORIES.length) throw new Error('INCOMPARABLE_INPUT_OR_BUDGET');
    for (const [trialIndex, trial] of result.trials.entries()) {
      if (trial.arm !== arm || trial.inputDigest !== digest(TRAJECTORIES[trialIndex])) throw new Error('INCOMPARABLE_TRIAL');
    }
    const neutral = result.trials.find(trial => trial.trajectory === 'neutral-prefix')!;
    const tiring = result.trials.find(trial => trial.trajectory === 'tiring-prefix')!;
    const probe = (trial: typeof neutral, id: string) => trial.rows.find(row => row.frameId === id)!;
    const left = probe(neutral, 'shared-probe'), right = probe(tiring, 'shared-probe');
    if (left.frameDigest !== right.frameDigest || !left.priors || !right.priors) throw new Error('INVALID_PAIRED_PROBE');
    return { arm, sameCurrentInput: true, restBiasHistoryDifference: right.priors.restBias - left.priors.restBias,
      postResetReadoutEqual: JSON.stringify(probe(neutral, 'reset-probe').priors) === JSON.stringify(probe(tiring, 'reset-probe').priors) };
  });
  return freezeData({ status: 'SYNTHETIC_OBSERVATIONS_NOT_QUALITY_ACCEPTANCE', compared, results });
}
