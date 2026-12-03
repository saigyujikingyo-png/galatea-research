import test from 'node:test';
import assert from 'node:assert/strict';
import { runNativeComparison, type NativeTrialCase } from './native-comparison.ts';
import type { NativeAdapterOptions } from './native-vllm-adapter.ts';

const sample: NativeTrialCase = {
  id: 'corrected-preference',
  draft: { partialInput: 'I would like...', anticipatedInput: 'I would like tea.', intent: 'tea', context: {} },
  final: { input: 'No, coffee, not tea.', context: {} }, expectedLiteral: 'coffee',
};
function response(content: string, ids = [11, 12, 13, 14, 15, 16], finishReason = 'stop') {
  return new Response('data: ' + JSON.stringify({ choices: [{ index: 0,
    delta: { content }, token_ids: ids, finish_reason: finishReason }] }) +
    '\n\ndata: ' + JSON.stringify({ choices: [], usage: { completion_tokens: ids.length },
      metrics: { speculative_decoding: { num_accepted_draft_tokens: 99 } } }) + '\n\ndata: [DONE]\n\n');
}
function setup(handle: (body: Record<string, unknown>) => Response | Promise<Response> = () => response('coffee')) {
  let at = 0; const sent: Record<string, unknown>[] = [];
  const native: Omit<NativeAdapterOptions, 'onTargetContent' | 'targetSignal'> = {
    endpoint: 'http://127.0.0.1:1/v1/chat/completions', model: 'm', targetKey: 'exact-synthetic-target',
    vocabularySize: 100, now: () => at,
    buildDraft: r => ({ messages: [{ role: 'user', content: r.anticipatedInput }], temperature: 0, max_tokens: 16 }),
    buildTarget: r => ({ messages: [{ role: 'user', content: r.input }], temperature: 1, top_p: .95, max_tokens: 32 }),
    fetch: async (_url, init) => { at += 10; const body = JSON.parse(String(init?.body)); sent.push(body); return handle(body); },
  };
  return { sent, native, time: (value: number) => { at = value; } };
}
test('finite paired comparison freezes final body and counterbalances arms without inventing acceptance', async () => {
  const f = setup();
  const report = await runNativeComparison({ runId: 'synthetic-pair', native: f.native,
    cases: [sample, { ...sample, id: 'second' }], ttlMs: 1000, signal: new AbortController().signal });
  assert.equal(report.status, 'completed'); assert.equal(report.callsStarted, 6); assert.equal(report.completedCases, 2);
  assert.deepEqual(report.rows.map(r => r.arm), ['mtp-only', 'mtp-plus-proposal', 'mtp-plus-proposal', 'mtp-only']);
  assert.deepEqual(f.sent[1]!.messages, f.sent[2]!.messages);
  assert.equal(f.sent[1]!.temperature, f.sent[2]!.temperature);
  assert.equal(f.sent[1]!.top_p, f.sent[2]!.top_p);
  assert.equal(f.sent[1]!.vllm_xargs, undefined); assert.ok(f.sent[2]!.vllm_xargs);
  assert.equal(report.rows[1]!.acceptedExternalTokens, null);
  assert.equal(report.rows[1]!.expectedLiteralMatched, true);
  assert.equal(report.rows[1]!.firstExpectedLiteralMs, 10);
  assert.equal(report.rows[1]!.serializedPreparationPlusTargetMs, 20);
  assert.equal(report.foregroundInterference, null); assert.equal(report.semanticCorrectness, 'REQUIRES_REVIEW');
  assert.equal(report.physicalCancellation, 'NOT_OBSERVED');
  assert.equal(Object.hasOwn(report.rows[1]!, 'content'), false);
  assert.equal(report.rows[0]!.promptFingerprint, report.rows[1]!.promptFingerprint);
});
test('whole original TTL includes preparation and earlier arm; no renewed candidate lifetime', async () => {
  const f = setup();
  const report = await runNativeComparison({ runId: 'expired', native: f.native,
    cases: [sample], ttlMs: 20, signal: new AbortController().signal });
  assert.equal(report.status, 'completed'); assert.equal(report.rows[1]!.proposalSubmitted, false);
  assert.equal(report.rows[1]!.acceptedExternalTokens, 0);
});
test('incorrect final response remains a negative and never turns token count into semantic success', async () => {
  const f = setup(() => response('tea'));
  const report = await runNativeComparison({ runId: 'negative', native: f.native,
    cases: [sample], ttlMs: 1000, signal: new AbortController().signal });
  assert.equal(report.rows.every(r => !r.expectedLiteralMatched && r.firstExpectedLiteralMs === null), true);
  assert.equal(report.rows[1]!.acceptedExternalTokens, null);
});
test('HTTP failure stops finite run and preserves prior result without retrying or proceeding', async () => {
  let calls = 0; const f = setup(() => ++calls === 3 ? new Response('failure', { status: 503 }) : response('coffee'));
  const report = await runNativeComparison({ runId: 'failure', native: f.native,
    cases: [sample, { ...sample, id: 'never-started' }], ttlMs: 1000, signal: new AbortController().signal });
  assert.equal(report.status, 'stopped'); assert.equal(report.rows.length, 1);
  assert.equal(report.callsStarted, 3); assert.equal(f.sent.length, 3); assert.equal(report.completedCases, 0);
});
test('foreground cancellation stops later target calls and preserves completed rows', async () => {
  const controller = new AbortController(), f = setup();
  const report = await runNativeComparison({ runId: 'cancel', native: f.native,
    cases: [sample], ttlMs: 1000, signal: controller.signal, onRow: () => controller.abort() });
  assert.equal(report.status, 'stopped'); assert.equal(report.failure, 'ABORTED');
  assert.equal(report.rows.length, 1); assert.equal(f.sent.length, 2);
});
test('malformed or nonfinite trial plans make no network call', async () => {
  const f = setup();
  await assert.rejects(runNativeComparison({ runId: 'invalid', native: f.native,
    cases: [sample, sample], ttlMs: 1000, signal: new AbortController().signal }), /TRIAL_OPTIONS/);
  await assert.rejects(runNativeComparison({ runId: 'invalid', native: f.native,
    cases: [sample], ttlMs: Infinity, signal: new AbortController().signal }), /TRIAL_OPTIONS/);
  assert.equal(f.sent.length, 0);
});

test('length plus DONE remains truncated even when the expected literal was already produced', async () => {
  const f = setup(() => response('coffee', [11, 12], 'length'));
  const report = await runNativeComparison({ runId: 'truncated', native: f.native,
    cases: [sample], ttlMs: 1000, signal: new AbortController().signal });
  assert.equal(report.status, 'completed');
  assert.equal(report.rows[0]!.finishReason, 'length');
  assert.equal(report.rows[0]!.truncated, true);
  assert.equal(report.rows[0]!.completeComparable, false);
  assert.equal(report.rows[0]!.expectedLiteralMatched, true);
  assert.equal(report.completedCases, 0);
  assert.equal(report.transportCompletedCases, 1);
  assert.equal(report.rows[0]!.elapsedMs, 10);
});

function observed(content: string, ids: number[], usage: Record<string, unknown>, finishReason = 'stop') {
  const events = [{ choices: [{ index: 0, delta: { content }, token_ids: ids, finish_reason: finishReason }] },
    { choices: [], usage, metrics: { speculative_decoding: { num_accepted_draft_tokens: 99 } } }];
  return new Response(events.map(x => 'data: ' + JSON.stringify(x) + '\n\n').join('') + 'data: [DONE]\n\n');
}

type MeasuredArm = { ids: number[]; content?: string; usage?: Record<string, unknown>; finish?: string };
async function measure(control: MeasuredArm, proposed: MeasuredArm, draft: number[], temperature = 0, ttlMs = 1000) {
  const f = setup(body => {
    if (String(body.request_id).includes('-prepare-')) return response('prediction', draft);
    const arm = body.vllm_xargs === undefined ? control : proposed;
    return observed(arm.content ?? 'coffee', arm.ids, arm.usage ?? { completion_tokens: arm.ids.length }, arm.finish);
  });
  const native = { ...f.native, buildTarget: (req: Parameters<typeof f.native.buildTarget>[0]) =>
    ({ ...f.native.buildTarget(req), temperature }) };
  return runNativeComparison({ runId: 'observed', native, cases: [sample], ttlMs,
    signal: new AbortController().signal });
}

test('wrong prediction can recover to the complete greedy control while upstream MTP counts remain mixed', async () => {
  const control = [2, 3, 8, 4, 6, 7];
  const out = await measure({ ids: control, usage: { completion_tokens: 6, prompt_tokens: 40,
    prompt_tokens_details: { cached_tokens: 0 } } }, { ids: control, usage: { completion_tokens: 6,
    prompt_tokens: 40, prompt_tokens_details: { cached_tokens: 16 } } }, [2, 3, 5, 4, 6, 7]);
  assert.deepEqual(out.rows.map(r => r.reportedPromptCache), [
    { promptTokens: 40, cachedTokens: 0, uncachedTokens: 40 },
    { promptTokens: 40, cachedTokens: 16, uncachedTokens: 24 }]);
  assert.deepEqual(out.pairs, [{ caseId: sample.id, explicitGreedyTarget: true,
    predictionVsControl: { outcome: 'diverged', matchingPrefixTokens: 2 },
    sameCompleteTokenSequence: true, sameCompleteVisibleAnswer: true, sameGreedyAnswerAfterSubmittedWrongPrediction: true }]);
  assert.equal(out.rows[1]!.acceptedExternalTokens, null);
});

test('control classifies the wrong prediction even when that prediction takes over the treatment', async () => {
  const divergent = await measure({ ids: [1, 9] }, { ids: [1, 7] }, [1, 7]);
  assert.deepEqual(divergent.pairs[0]!.predictionVsControl, { outcome: 'diverged', matchingPrefixTokens: 1 });
  assert.equal(divergent.pairs[0]!.sameCompleteVisibleAnswer, true);
  assert.equal(divergent.pairs[0]!.sameGreedyAnswerAfterSubmittedWrongPrediction, false);
  const visibleDiff = await measure({ ids: [1, 9] }, { ids: [1, 9], content: 'tea' }, [1, 7]);
  assert.equal(visibleDiff.pairs[0]!.sameCompleteTokenSequence, true);
  assert.equal(visibleDiff.pairs[0]!.sameGreedyAnswerAfterSubmittedWrongPrediction, false);
});

test('missing token usage, partial IDs, truncated output and a short control preserve unknowns', async () => {
  for (const arm of [{ ids: [3, 4], usage: {} }, { ids: [3], usage: { completion_tokens: 2 } },
    { ids: [3, 4], finish: 'length' }, { ids: [], usage: { completion_tokens: 0 } }]) {
    const out = await measure(arm, { ids: [3, 4] }, [1, 2]);
    assert.equal(out.pairs[0]!.predictionVsControl, null);
    assert.equal(out.pairs[0]!.sameCompleteTokenSequence, null);
    assert.equal(out.pairs[0]!.sameGreedyAnswerAfterSubmittedWrongPrediction, null);
  }
  const shorter = await measure({ ids: [3] }, { ids: [3] }, [3, 4]);
  assert.deepEqual(shorter.pairs[0]!.predictionVsControl, { outcome: 'target-ended-first', matchingPrefixTokens: 1 });
  assert.equal(shorter.pairs[0]!.sameGreedyAnswerAfterSubmittedWrongPrediction, null);
});

test('correct prefixes, expired proposals and stochastic targets have no greedy wrong-prediction result', async () => {
  const correct = await measure({ ids: [1, 2, 3] }, { ids: [1, 2, 3] }, [1, 2]);
  assert.deepEqual(correct.pairs[0]!.predictionVsControl, { outcome: 'proposal-matched', matchingPrefixTokens: 2 });
  assert.equal(correct.pairs[0]!.sameGreedyAnswerAfterSubmittedWrongPrediction, null);
  const sampled = await measure({ ids: [8, 9] }, { ids: [8, 9] }, [1, 2], 1);
  assert.equal(sampled.pairs[0]!.sameCompleteTokenSequence, true);
  assert.equal(sampled.pairs[0]!.sameGreedyAnswerAfterSubmittedWrongPrediction, null);
  const expired = await measure({ ids: [8, 9] }, { ids: [8, 9] }, [1, 2], 0, 20);
  assert.equal(expired.rows[1]!.proposalSubmitted, false);
  assert.equal(expired.pairs[0]!.sameGreedyAnswerAfterSubmittedWrongPrediction, null);
});

test('absent or impossible cache counters stay unknown, including when token IDs are present', async () => {
  for (const fields of [{}, { prompt_tokens: 8 }, { prompt_tokens: 8, prompt_tokens_details: { cached_tokens: 9 } },
    { prompt_tokens: 8, prompt_tokens_details: { cached_tokens: -1 } }]) {
    const out = await measure({ ids: [1, 2], usage: { completion_tokens: 2, ...fields } }, { ids: [1, 2] }, [1]);
    assert.equal(out.rows[0]!.reportedPromptCache, null);
  }
});

test('a finished token stream without a visible answer cannot establish answer recovery', async () => {
  for (const content of ['', '   ']) {
    const report = await measure({ ids: [2, 3, 8, 4, 6, 7], content },
      { ids: [2, 3, 8, 4, 6, 7], content }, [2, 3, 5, 4, 6, 7]);
    assert.equal(report.completedCases, 1);
    assert.equal(report.pairs[0]!.sameCompleteTokenSequence, true);
    assert.equal(report.pairs[0]!.sameCompleteVisibleAnswer, null);
    assert.equal(report.pairs[0]!.sameGreedyAnswerAfterSubmittedWrongPrediction, null);
  }
});
