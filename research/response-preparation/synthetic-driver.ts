import { performance } from 'node:perf_hooks';
import { pathToFileURL } from 'node:url';
import {
  IntentForecast, createSelfProjection, createPreparationTurn,
  type Branch, type TargetRequest, type TargetVerifier, type PrepareDraft,
} from './response-preparation.ts';

// Deliberately small synthetic target. Byte IDs are NOT the deployed model tokenizer.
export const targetKey = 'synthetic-greedy-byte-target-v1';
export function trainSyntheticForecast(): IntentForecast {
  const model = new IntentForecast(['activity', 'intention', 'repeat', 'other']);
  const features = { activity: ['ask', 'activity'], intention: ['ask', 'plan'],
    repeat: ['repeat'], other: ['correction', 'other'] };
  for (const [label, cues] of Object.entries(features))
    for (let index = 0; index < 12; index++) model.learn(label, [...cues, 'train-context-' + index % 3]);
  return model;
}
export const branches: readonly Branch[] = [
  { intent: 'activity', anticipatedInput: 'What are you doing?', dependencies: ['activity'], estimatedSavedMs: 80, estimatedPreparationMs: 8 },
  { intent: 'intention', anticipatedInput: 'What is your next step?', dependencies: ['intention'], estimatedSavedMs: 80, estimatedPreparationMs: 8 },
  { intent: 'repeat', anticipatedInput: 'Repeat the acknowledgement.', dependencies: [], estimatedSavedMs: 30, estimatedPreparationMs: 8 },
];
export function syntheticAnswer(request: TargetRequest): string {
  if (request.input === 'What are you doing?') {
    const activity = request.context.activity as { label: string; state: string } | null;
    return activity === null ? 'No current action is recorded.' : activity.state === 'unknown'
      ? 'The previous action outcome is unknown.' : 'Current activity: ' + activity.label + '.';
  }
  if (request.input === 'What is your next step?' || request.input === 'Not the current action. Tell me the next step.')
    return request.context.intention === null ? 'No intention is recorded.' : 'An intention is recorded; it is not a completed action.';
  if (request.input === 'Repeat the acknowledgement.') return 'The request has been heard.';
  return 'Please specify the new request.';
}
export const syntheticPreparer: PrepareDraft = async request => {
  const text = syntheticAnswer({ ...request, input: request.anticipatedInput });
  const tokens = [...Buffer.from(text, 'utf8')];
  // Declared work model only: small proposer cost 0.1 units per byte.
  return { targetKey, tokens, workUnits: tokens.length * 0.1 };
};
export const syntheticVerifier: TargetVerifier<string> = async (request, proposal) => {
  // Independent truth comes only from the exact FINAL request and its CURRENT context.
  const expected = [...Buffer.from(syntheticAnswer(request), 'utf8')];
  let accepted = 0;
  if (proposal !== null && proposal.targetKey === request.targetKey) {
    while (accepted < proposal.draftTokens.length && accepted < expected.length
      && proposal.draftTokens[accepted] === expected[accepted]) accepted++;
  }
  // This reference computes the whole expected answer; no actual neural parallel verification occurs.
  // The optional cost MODEL assumes one verification block plus unaccepted serial target steps.
  const tokens = [...(proposal?.draftTokens.slice(0, accepted) ?? []), ...expected.slice(accepted)];
  return { output: Buffer.from(tokens).toString('utf8'), acceptedDraftTokens: accepted,
    work: { baselineTarget: expected.length, target: proposal === null ? expected.length : 1 + expected.length - accepted } };
};

export async function runSyntheticComparison() {
  const forecast = trainSyntheticForecast();
  const definitions = [
    { name: 'activity-hit', partial: ['ask', 'activity'], final: ['ask', 'activity'], text: 'What are you doing?', change: 'none' },
    { name: 'intention-hit', partial: ['ask', 'plan'], final: ['ask', 'plan'], text: 'What is your next step?', change: 'none' },
    { name: 'partial-corrected', partial: ['ask', 'activity'], final: ['ask', 'plan'], text: 'Not the current action. Tell me the next step.', change: 'none' },
    { name: 'misleading-final-features', partial: ['ask', 'activity'], final: ['ask', 'activity'], text: 'Not the current action. Tell me the next step.', change: 'none' },
    { name: 'relevant-state-changed', partial: ['ask', 'activity'], final: ['ask', 'activity'], text: 'What are you doing?', change: 'activity' },
    { name: 'unrelated-frame-changed', partial: ['ask', 'activity'], final: ['ask', 'activity'], text: 'What are you doing?', change: 'frame' },
    { name: 'two-alternatives', partial: ['ask'], final: ['ask', 'plan'], text: 'What is your next step?', change: 'none' },
  ] as const;
  const rows: Array<ReturnType<ReturnType<typeof createPreparationTurn>['statistics']> & {
    scenario: string; outputMatchesDirectTarget: boolean; baselineCpuWallMs: number; preparedCpuWallMs: number;
  }> = [];
  for (const scenario of definitions) {
    const state = createSelfProjection();
    state.startAction('synthetic-action-1', 'checking the synthetic sensor');
    state.setIntention('synthetic-cycle-1', { choice: 'PRIVATE_NOTE', option: 'THINK', text: 'Synthetic next-step fixture.' });
    state.setExternal('camera-frame', 1, { sequence: 1 });
    const turn = createPreparationTurn({ requestId: scenario.name, targetKey, forecast, readState: state.read,
      prepareDraft: syntheticPreparer, budgetMs: 16, computePrice: 0.2, ttlMs: 2000 });
    const preparedStart = performance.now();
    await turn.prepare({ text: 'Synthetic partial utterance', features: scenario.partial, observedAtMs: performance.now() }, branches);
    if (scenario.change === 'activity') state.startAction('synthetic-action-2', 'checking the synthetic display');
    if (scenario.change === 'frame') state.setExternal('camera-frame', 2, { sequence: 2 });
    turn.refresh();
    const snapshot = state.read();
    const request = { requestId: scenario.name, targetKey, input: scenario.text,
      context: { activity: snapshot.activity, intention: snapshot.intention } };
    const baselineStart = performance.now(), baseline = await syntheticVerifier(request, null);
    const baselineCpuWallMs = performance.now() - baselineStart;
    const prepared = await turn.finalize({ text: scenario.text, features: scenario.final,
      dependencies: ['activity', 'intention'] }, syntheticVerifier);
    const preparedCpuWallMs = performance.now() - preparedStart - baselineCpuWallMs;
    rows.push({ scenario: scenario.name, outputMatchesDirectTarget: prepared.status === 'validated' && prepared.output === baseline.output,
      baselineCpuWallMs, preparedCpuWallMs, ...turn.statistics() });
  }
  const summarize = (key: 'baselineTargetWorkUnits' | 'targetWorkUnits' | 'preparationWorkUnits' | 'netWorkUnitsSaved' | 'effectiveHits' | 'acceptedDraftTokens' | 'wastedPreparedTokens') =>
    rows.every(row => row[key] !== null) ? rows.reduce((sum, row) => sum + row[key]!, 0) : null;
  return {
    version: 1, scope: 'SYNTHETIC_CPU_REFERENCE_NOT_NEURAL_SPEEDUP',
    target: targetKey, training: { labels: 4, explicitlyLabelledSyntheticExamples: 48, gpu: false },
    costModel: { targetByteSteps: 1, proposerByteSteps: 0.1, verificationBlockSteps: 1,
      note: 'Assumed comparable work units, not observed model or GPU latency. CPU timings include prototype overhead.' },
    cases: rows.length, correct: rows.filter(row => row.outputMatchesDirectTarget).length,
    effectiveHits: summarize('effectiveHits'),
    generatedTokens: rows.reduce((sum, row) => sum + row.generatedTokens, 0),
    acceptedDraftTokens: summarize('acceptedDraftTokens'),
    wastedPreparedTokens: summarize('wastedPreparedTokens'),
    modeledBaselineWorkUnits: summarize('baselineTargetWorkUnits'),
    modeledTargetWorkUnits: summarize('targetWorkUnits'),
    modeledPreparationWorkUnits: summarize('preparationWorkUnits'),
    modeledNetWorkUnitsSaved: summarize('netWorkUnitsSaved'),
    rows,
  };
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href)
  console.log(JSON.stringify(await runSyntheticComparison(), null, 2));