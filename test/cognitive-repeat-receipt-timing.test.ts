import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { before, test } from 'node:test';
import { collectRepeatDiagnosis } from '../research/cognitive-repeat-diagnosis/collect.ts';
import type { RepeatReport, RoundEvidence } from '../research/cognitive-repeat-diagnosis/collect.ts';
import { REPEAT_SCENARIOS, RECEIPT_TIMING_SCENARIOS, PAIR_DECODE, object, parseRequest, sha256 }
  from '../research/cognitive-repeat-diagnosis/scenarios.ts';
import type { ScenarioId } from '../research/cognitive-repeat-diagnosis/scenarios.ts';

const runs = new Map<ScenarioId, { directory: string; report: RepeatReport }>();
const beforeId = 'fixed-playback-before-next', afterId = 'fixed-playback-after-next';
const markers = ['AMBER-A', 'AMBER-B'];
before(async () => {
  const root = mkdtempSync(join(tmpdir(), 'repeat-receipt-timing-'));
  console.log('RETAINED_SYNTHETIC_ROOT: ' + root);
  for (const scenario of RECEIPT_TIMING_SCENARIOS) {
    const directory = join(root, scenario.id);
    const report = await collectRepeatDiagnosis({ directory, scenario: scenario.id });
    runs.set(scenario.id, { directory, report });
  }
});
function run(id: ScenarioId) { const found = runs.get(id); assert(found); return found; }
function said(row: RoundEvidence, section: 'now' | 'earlier') {
  const entries = section === 'earlier' ? row.perception.earlier : row.perception.now.your_output ?? [];
  assert(Array.isArray(entries));
  return entries.map(object).filter(entry => Object.hasOwn(entry, 'you_said'));
}
function sources(report: RepeatReport) { assert(report.timingSources); return report.timingSources; }
function json(directory: string, name: string) { return JSON.parse(readFileSync(join(directory, name), 'utf8')); }

test('timing fixtures are explicit and leave the original three default scenarios and 17 requests intact', () => {
  assert.deepEqual(REPEAT_SCENARIOS.map(s => [s.id, s.rounds.length, s.firstPlayback]), [
    ['receipt-before-next', 4, 'after-output'], ['receipt-after-next-snapshot', 4, 'after-next-snapshot'],
    ['mixed-window-12', 9, 'after-output'],
  ]);
  assert(REPEAT_SCENARIOS.every(s => !Object.hasOwn(s, 'fixedPlaybackSeconds') && s.rounds.every(r => typeof r.say === 'string')));
  assert.equal(REPEAT_SCENARIOS.reduce((n, s) => n + s.rounds.length, 0), 17);
  assert.deepEqual(RECEIPT_TIMING_SCENARIOS.map(s => s.id), [beforeId, afterId]);
  assert.deepEqual(RECEIPT_TIMING_SCENARIOS[0]!.rounds, RECEIPT_TIMING_SCENARIOS[1]!.rounds);
  assert.deepEqual(RECEIPT_TIMING_SCENARIOS[0]!.rounds.map(r => r.say), [...markers, null]);
});

test('both schedules run three native requests with two different actual SAY actions and a final SILENT cut, zero N', () => {
  for (const { report, directory } of runs.values()) {
    assert.equal(report.status, 'MECHANICS_COLLECTED'); assert.equal(report.actualModelRequests, 0);
    assert.equal(report.scriptedRequests, 3); assert.equal(report.rounds.length, 3);
    assert.equal(report.modelRepeatReproduction, 'NOT_RUN'); assert.equal(report.qualityAcceptance, 'NOT_ASSESSED');
    assert.deepEqual(report.rounds.map(r => r.scriptedSay), [...markers, null]);
    assert.equal(sources(report).length, 2);
    assert.equal(json(directory, 'synthetic-wire.json').filter((r: { kind: string }) => r.kind === 'playback').length, 2);
    assert(report.rounds.every(r => r.countedSameMessages));
    for (const row of report.rounds) {
      assert.equal(row.requestSha256, sha256(row.requestBody));
      const request = parseRequest(row.requestBody);
      assert.equal(request.max_tokens, PAIR_DECODE.max_tokens);
      assert.equal(request.temperature, 0); assert.equal(request.top_p, 1);
      assert.deepEqual(request.chat_template_kwargs, PAIR_DECODE.chat_template_kwargs);
      assert.equal(row.commit.covers.history[1], row.historyBeforeRequest);
    }
  }
});

test('physical start/end and played units are identical in both schedules, independently of receipt arrival', () => {
  const a = sources(run(beforeId).report), b = sources(run(afterId).report);
  const physical = (rows: typeof a) => rows.map(r => [r.playback.t_start, r.playback.t_end,
    r.playback.played_units, r.playback.total_units, r.playback.complete, r.playback.clock]);
  assert.deepEqual(physical(a), physical(b));
  assert.deepEqual(a.map(r => [r.playback.t_start, r.playback.t_end]), [[100, 100.25], [102, 102.25]]);
  for (const rows of [a, b]) rows.forEach((r, i) => {
    assert.equal(r.playback.t_start, r.command.at);
    assert.equal(r.playback.t_end - r.playback.t_start, .25);
    assert.equal(r.playback.played_units, [...markers[i]!].length);
    assert.equal(r.playback.total_units, r.playback.played_units); assert.equal(r.playback.interrupted_by, null);
  });
  assert.deepEqual(a.map(r => r.source.receivedAtMs), [100250, 102250]);
  assert.deepEqual(b.map(r => r.source.receivedAtMs), [102000, 102250]);
});

test('each received playback retains its original action/nonce and committed native source, not the adjacent SAY', () => {
  for (const { report, directory } of runs.values()) {
    const rows = sources(report), wire = json(directory, 'synthetic-wire.json');
    assert.equal(new Set(rows.map(r => r.command.action)).size, 2);
    assert.equal(new Set(rows.map(r => r.command.nonce)).size, 2);
    rows.forEach((r, i) => {
      assert.equal(r.playback.action, r.command.action); assert.equal(r.playback.nonce, r.command.nonce);
      assert.equal(r.source.action, r.command.action); assert.equal(r.source.percept, 'said');
      assert.equal(r.source.sequence, r.playback.seq);
      assert.equal(r.source.bodyId, r.playback.body_id); assert.equal(r.source.session, r.playback.session);
      assert.equal(r.source.contentSha256, sha256(markers[i]!));
      assert.equal(r.command.textSha256, r.source.contentSha256);
      assert.deepEqual(wire.filter((w: { kind: string; action?: string }) => w.kind === 'playback' && w.action === r.command.action), [r.playback]);
    });
  }
});

test('receipt after capture cannot backfill that committed request and first appears in the following cut', () => {
  const a = run(beforeId).report, b = run(afterId).report;
  const early = a.rounds[1]!, waiting = b.rounds[1]!, following = b.rounds[2]!;
  assert.deepEqual(said(early, 'now').map(e => e.you_said), ['AMBER-A']);
  assert.equal(early.receiptDuringRequest, null); assert.equal(early.historyAfterRequest, early.historyBeforeRequest);
  assert.deepEqual(waiting.commit.covers.history, [1, 2]);
  assert.equal(waiting.historyBeforeRequest, 2); assert.equal(waiting.historyAfterRequest, 3);
  assert.equal(sources(b)[0]!.source.historyIndex, waiting.commit.covers.history[1]);
  assert.equal(said(waiting, 'now').length + said(waiting, 'earlier').length, 0);
  assert.deepEqual(waiting.perception.now.ongoing, [{ saying: 'AMBER-A', status: 'in progress' }]);
  assert.deepEqual(waiting.receiptDuringRequest, sources(b)[0]!.playback);
  assert.deepEqual(following.commit.covers.history, [2, 5]);
  assert.deepEqual(said(following, 'now').map(e => e.you_said), markers);
  assert.equal(said(following, 'earlier').length, 0);
  assert.equal(following.perception.now.ongoing, undefined);
});

test('late arrival does not renew the original observed physical end', () => {
  const a = sources(run(beforeId).report), b = sources(run(afterId).report);
  // Original anchor=100, maxClockDrift=.001: floor(1000*(end-.001*abs(end-100))).
  // This is the native conservative bound, not the wire end or a new tolerance.
  assert.deepEqual(a.map(r => r.source.observedAtMs), [100249, 102247]);
  assert.deepEqual(b.map(r => r.source.observedAtMs), [100249, 102247]);
  assert.equal(b[0]!.source.receivedAtMs - b[0]!.source.observedAtMs!, 1751);
  assert.equal(a[0]!.source.receivedAtMs - a[0]!.source.observedAtMs!, 1);
  assert.equal(104000 - b[0]!.source.observedAtMs!, 3751);
  assert.notEqual(b[0]!.source.observedAtMs, b[0]!.source.receivedAtMs);
});

test('each receipt is new in exactly one cut and never duplicated across now and earlier', () => {
  for (const { report } of runs.values()) {
    const rows = sources(report), counts = new Map(markers.map(marker => [sha256(marker), 0]));
    let priorCut = 0;
    for (const round of report.rounds) {
      const [lo, hi] = round.commit.covers.history;
      assert.equal(lo, priorCut); priorCut = hi;
      const expectedNow = rows.filter(r => r.source.historyIndex >= lo && r.source.historyIndex < hi).map(r => r.source.contentSha256);
      const expectedEarlier = rows.filter(r => r.source.historyIndex >= Math.max(0, lo - 12) && r.source.historyIndex < lo).map(r => r.source.contentSha256);
      const actualNow = said(round, 'now').map(e => { assert.equal(typeof e.you_said, 'string'); return sha256(e.you_said as string); });
      const actualEarlier = said(round, 'earlier').map(e => { assert.equal(typeof e.you_said, 'string'); return sha256(e.you_said as string); });
      assert.deepEqual(actualNow, expectedNow); assert.deepEqual(actualEarlier, expectedEarlier);
      assert.equal(new Set([...actualNow, ...actualEarlier]).size, actualNow.length + actualEarlier.length);
      for (const hash of actualNow) counts.set(hash, counts.get(hash)! + 1);
    }
    assert.deepEqual([...counts.values()], [1, 1]);
  }
  const finalEarly = run(beforeId).report.rounds[2]!;
  assert.deepEqual(said(finalEarly, 'now').map(e => e.you_said), ['AMBER-B']);
  assert.deepEqual(said(finalEarly, 'earlier').map(e => e.you_said), ['AMBER-A']);
});

test('original source and native-owner close evidence remain explicit for both new schedules', () => {
  for (const { report, directory } of runs.values()) {
    assert.equal(report.sourceUnchanged, true);
    assert.deepEqual(json(directory, 'source-before.json'), json(directory, 'source-after.json'));
    assert.deepEqual(json(directory, 'close.json'), { closed: true, precedingFailure: null, errors: [] });
    assert.deepEqual(json(directory, 'result.json'), report);
    const runtime = json(directory, 'runtime.json');
    assert.equal(runtime.network, 'SUBSTITUTED_FETCH_ONLY'); assert.equal(runtime.media, 'NOT_OPENED');
    assert.equal(runtime.realModel, 'NOT_RUN');
  }
});
