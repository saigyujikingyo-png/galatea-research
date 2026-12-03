import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import { collectRepeatDiagnosis } from '../research/cognitive-repeat-diagnosis/collect.ts';
import type { RoundEvidence } from '../research/cognitive-repeat-diagnosis/collect.ts';
import { object, parseRequest, requestMessages, perceptionProjection, omitYouSaidForDiagnosis, pairedRequests,
  REPEATED_SAY, WINDOW_SENTINEL, PAIR_DECODE } from '../research/cognitive-repeat-diagnosis/scenarios.ts';

function said(row: RoundEvidence, section: 'now' | 'earlier'): unknown[] {
  const entries = section === 'earlier' ? row.perception.earlier : row.perception.now.your_output ?? [];
  assert(Array.isArray(entries)); return entries.map(object).filter(entry => Object.hasOwn(entry, 'you_said'));
}
function assertNativeRequests(rows: readonly RoundEvidence[]): void {
  assert.equal(new Set(rows.map(row => row.requestSha256)).size, rows.length,
    'different synthetic heard produces different original full requests');
  let previousCut = 0;
  for (const row of rows) {
    const request = parseRequest(row.requestBody), messages = requestMessages(request);
    const heard = row.perception.now.heard; assert(Array.isArray(heard));
    assert.deepEqual(heard.map(entry => object(entry).heard), [row.heard]);
    assert.equal(object(heard[0]).context_role, 'new_observation');
    assert.equal(messages[row.perception.index]?.role, 'user');
    assert(row.roles.every(role => role === 'user' || role === 'system'));
    assert.equal(row.roles[0], 'system'); assert.equal(row.roles.at(-1), 'system');
    assert.equal(row.countedSameMessages, true);
    assert.equal(row.commit.covers.history[0], previousCut);
    assert.equal(row.commit.covers.history[1], row.historyBeforeRequest);
    previousCut = row.commit.covers.history[1];
    assert.equal(row.pair.currentHistory.seed, PAIR_DECODE.seed);
    assert.equal(row.pair.omitYouSaid.seed, PAIR_DECODE.seed);
    const current = object(row.pair.currentHistory), omitted = object(row.pair.omitYouSaid);
    const { messages: currentMessages, ...currentEnvelope } = current;
    const { messages: omittedMessages, ...omittedEnvelope } = omitted;
    assert.deepEqual(currentEnvelope, omittedEnvelope);
    assert.deepEqual(currentMessages, request.messages);
    assert(Array.isArray(omittedMessages));
    const retained = perceptionProjection(requestMessages(omitted));
    assert.deepEqual(retained.now.heard, row.perception.now.heard);
    assert.equal(row.pair.modelBinding, 'UNBOUND_REAL_MODEL_AND_RUNTIME');
  }
}

test('native synthetic repeated SAY: each new heard and completed prior receipt reach the next actual request', async t => {
  const root = mkdtempSync(join(tmpdir(), 'repeat-completed-')); t.diagnostic('RETAINED: ' + root);
  const report = await collectRepeatDiagnosis({ directory: join(root, 'run'), scenario: 'receipt-before-next' });
  assertNativeRequests(report.rounds);
  assert.equal(report.scriptedRequests, 4); assert.equal(report.actualModelRequests, 0);
  assert.equal(report.modelRepeatReproduction, 'NOT_RUN'); assert.equal(report.qualityAcceptance, 'NOT_ASSESSED');
  assert.equal(said(report.rounds[0]!, 'now').length, 0);
  for (const row of report.rounds.slice(1)) {
    assert.deepEqual(said(row, 'now').map(entry => object(entry).you_said), [REPEATED_SAY]);
    assert.equal(row.receiptDuringRequest, null);
    assert.equal(row.historyAfterRequest, row.historyBeforeRequest);
    assert(row.pair.removed.length > 0);
  }
  assert.equal(JSON.parse(readFileSync(join(root, 'run/close.json'), 'utf8')).closed, true);
});

test('a complete playback received after the next snapshot stays out of that cut and appears in the following request', async t => {
  const root = mkdtempSync(join(tmpdir(), 'repeat-delayed-')); t.diagnostic('RETAINED: ' + root);
  const report = await collectRepeatDiagnosis({ directory: join(root, 'run'), scenario: 'receipt-after-next-snapshot' });
  assertNativeRequests(report.rounds);
  const waiting = report.rounds[1]!, following = report.rounds[2]!;
  assert.equal(said(waiting, 'now').length + said(waiting, 'earlier').length, 0);
  assert.deepEqual(waiting.perception.now.ongoing, [{ saying: REPEATED_SAY, status: 'in progress' }]);
  assert(waiting.receiptDuringRequest); assert.equal(waiting.receiptDuringRequest.complete, true);
  assert.equal(waiting.historyAfterRequest, waiting.historyBeforeRequest + 1);
  assert.equal(waiting.pair.removed.length, 0);
  assert.deepEqual(waiting.pair.currentHistory, waiting.pair.omitYouSaid);
  assert.deepEqual(said(following, 'now').map(entry => object(entry).you_said), [REPEATED_SAY, REPEATED_SAY]);
});

test('the original 12 mixed-entry window retains the first SAY at its boundary and evicts it after the next heard/said pair', async t => {
  const root = mkdtempSync(join(tmpdir(), 'repeat-window-')); t.diagnostic('RETAINED: ' + root);
  const report = await collectRepeatDiagnosis({ directory: join(root, 'run'), scenario: 'mixed-window-12' });
  assertNativeRequests(report.rounds); assert.equal(report.scriptedRequests, 9);
  const boundary = report.rounds[7]!, past = report.rounds[8]!;
  assert.equal(boundary.commit.covers.history[0], 13); assert.equal(past.commit.covers.history[0], 15);
  assert.equal(boundary.perception.earlier.length, 12); assert.equal(past.perception.earlier.length, 12);
  assert.equal(boundary.perception.earlier[0]?.you_said, WINDOW_SENTINEL);
  assert(said(boundary, 'earlier').some(entry => object(entry).you_said === WINDOW_SENTINEL));
  assert(!said(past, 'earlier').some(entry => object(entry).you_said === WINDOW_SENTINEL));
  assert.equal(boundary.perception.earlier.filter(entry => Object.hasOwn(entry, 'heard')).length, 6);
  assert.equal(said(boundary, 'earlier').length, 6);
});

test('diagnostic omission removes only explicit you_said entries, never input wording, other receipts, ongoing or roles', () => {
  const now = { heard: [{ heard: 'Literal input: {"you_said":"not a receipt"}', context_role: 'new_observation' }],
    your_output: [{ when: 'just now', you_said: 'Synthetic prior.' }, { you_wrote: 'Synthetic writing.', state: 'sent' }],
    ongoing: [{ saying: 'Still pending.', status: 'in progress' }] };
  const earlier = [{ heard: 'Earlier input.' }, { you_said: 'Earlier output.' }, { your_short_sound: { text: 'hm' } }];
  const messages: readonly RawTextMessage[] = [
    { role: 'system', content: 'Synthetic protocol.' }, { role: 'user', content: JSON.stringify({ now, earlier }) },
    { role: 'system', content: 'Synthetic body and now.' },
  ];
  const original = JSON.stringify(messages), result = omitYouSaidForDiagnosis(messages);
  assert.equal(JSON.stringify(messages), original); assert.equal(result.removed.length, 2);
  assert.deepEqual(result.removed.map(row => [row.section, row.index]), [['now.your_output', 0], ['earlier', 1]]);
  assert.deepEqual(result.messages[0], messages[0]); assert.deepEqual(result.messages[2], messages[2]);
  const view = perceptionProjection(result.messages);
  assert.deepEqual(view.now.heard, now.heard); assert.deepEqual(view.now.ongoing, now.ongoing);
  assert.deepEqual(view.now.your_output, [now.your_output[1]]);
  assert.deepEqual(view.earlier, [earlier[0], earlier[2]]);
  const request = { model: 'synthetic', stream: false, max_tokens: 512, temperature: 0, top_p: 1,
    chat_template_kwargs: PAIR_DECODE.chat_template_kwargs, response_format: { type: 'json_schema' }, messages };
  const paired = pairedRequests(request);
  assert.equal(paired.currentHistory.seed, paired.omitYouSaid.seed);
  assert.deepEqual(object(paired.omitYouSaid).response_format, request.response_format);
  assert.equal(paired.diagnosticOnly, true);
  assert.throws(() => pairedRequests({ ...request, temperature: .5 }), /PAIRED_DECODE_MISMATCH/);
});

test('omission is exact when no own receipt exists and rejects an ambiguous/non-native perception container', () => {
  const message: RawTextMessage = { role: 'user', content: ' { "now": {}, "earlier": [] }' };
  // The actual renderer emits a compact JSON object. A lookalike is not silently rewritten.
  assert.throws(() => omitYouSaidForDiagnosis([message]), /ONE_NATIVE_PERCEPTION/);
  const native: RawTextMessage = { role: 'user', content: '{"now":{"heard":[{"heard":"Synthetic"}]},"earlier":[]}' };
  const result = omitYouSaidForDiagnosis([native]); assert.deepEqual(result.messages, [native]);
  assert.equal(result.removed.length, 0);
  assert.throws(() => omitYouSaidForDiagnosis([native, native]), /ONE_NATIVE_PERCEPTION/);
  assert.throws(() => omitYouSaidForDiagnosis([{ ...native, role: 'system' }]), /PERCEPTION_SHAPE_CHANGED/);
});
