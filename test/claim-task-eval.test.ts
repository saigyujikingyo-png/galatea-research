import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync, existsSync, statSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { CLAIM_TASK_POLICY, CLAIM_TASK_TEMPORAL_RELATION_POLICY, claimTaskSha256 } from '../src/claim-task-evaluation.ts';
import type { PreparedClaimNliTasks } from '../src/claim-task-evaluation.ts';

const cli = fileURLToPath(new URL('../scripts/claim-task-eval.ts', import.meta.url));
const encode = (rows: readonly unknown[]): string => rows.map(row => JSON.stringify(row) + '\n').join('');
function lab() {
  const directory = mkdtempSync(join(tmpdir(), 'claim-task-cli-'));
  writeFileSync(join(directory, 'INDEX'), 'Synthetic task/worker-output fixtures only. No model, worker, GPU, real dev or gold is read. Retain files.\n', { flag: 'wx' });
  let invocation = 0;
  function run(args: readonly string[]) {
    const childTemp = mkdtempSync(join(directory, 'child-TEMP-'));
    const result = spawnSync(process.execPath, [cli, ...args], { encoding: 'utf8', timeout: 20_000, cwd: directory,
      env: { ...process.env, TEMP: childTemp, TMP: childTemp, TMPDIR: childTemp } });
    writeFileSync(join(directory, 'child-' + (++invocation) + '.json'), JSON.stringify({ args, status: result.status,
      signal: result.signal, stdout: result.stdout, stderr: result.stderr, error: result.error?.message ?? null }), { flag: 'wx' });
    assert.equal(result.error, undefined); assert.equal(result.signal, null);
    return { status: result.status, summary: JSON.parse((result.stdout || result.stderr).trim()) as any };
  }
  function put(name: string, value: string) {
    const path = join(directory, name); writeFileSync(path, value, { encoding: 'utf8', flag: 'wx' });
    return { path, sha256: claimTaskSha256(value) };
  }
  const input = put('visible-input.jsonl', encode(['zh', 'en', 'ja'].map((lang, index) => ({
    itemId: 'synthetic-item-' + index, lang, claim: 'Synthetic claim ' + index + '.', asOf: '2026-07-01',
    evidence: [{ memoryId: 'synthetic-memory-' + index, recorded: '2026-07-01', statement: 'Synthetic statement ' + index + '.' }],
  }))));
  return { directory, run, put, input };
}
type Lab = ReturnType<typeof lab>;
function prepared(lab: Lab, policy?: string) {
  const directory = join(lab.directory, 'prepared');
  const result = lab.run(['prepare', '--input', lab.input.path, '--input-sha256', lab.input.sha256,
    '--expected-items', '3', '--out', directory, ...(policy === undefined ? [] : ['--policy', policy])]);
  assert.equal(result.status, 0);
  const path = join(directory, 'prepared.json');
  const data = JSON.parse(readFileSync(path, 'utf8')) as PreparedClaimNliTasks;
  return { directory, path, data, sha256: result.summary.preparedSha256 as string };
}
function scoredFixture(lab: Lab, prepare: ReturnType<typeof prepared>, mutate?: (rows: any[], report: any) => void) {
  const p = CLAIM_TASK_POLICY;
  const modelKey = p.modelId + '@' + p.revision + ';assets=' + p.assetsSha256 + ';fp32;device=cpu;max=512;tokenizer=DebertaV2TokenizerFast';
  const logits = [[4, 0, 0], [0, 4, 0], [0, 0, 4]];
  const rows: any[] = prepare.data.requests.map((request, index) => ({ id: request.id, modelKey,
    pairSha256: prepare.data.bindings[index]!.pairSha256, claimText: request.hypothesis, evidenceText: request.premise,
    logits: logits[index], scoreBinding: { nliModelKey: modelKey, claimText: request.hypothesis, evidenceText: request.premise },
    missing: { nli: false }, status: 'SCORED', tokenization: { originalPairTokens: 24, inputTokens: 24, removedTokens: 0, truncated: false } }));
  const report: any = { status: 'COMPLETE', inputPairs: 3, tokenizedPairs: 3, writtenPairs: 3, scoredPairs: 3, truncatedPairs: 0,
    removedTokens: 0, forwardBatchesAttempted: 3, forwardBatchesCompleted: 3, device: 'cpu', dtype: 'float32', maxLength: 512,
    batchSize: 1, labelOrder: ['entailment', 'neutral', 'contradiction'], stage: 'done', unwrittenPairs: 0,
    modelId: p.modelId, revision: p.revision, assetsSha256: p.assetsSha256, modelKey,
    runtime: { torch: 'SYNTHETIC', transformers: 'SYNTHETIC', tokenizerClass: 'DebertaV2TokenizerFast', modelClass: 'DebertaV2ForSequenceClassification' } };
  mutate?.(rows, report);
  return { rows, report, scoresFile: lab.put('synthetic-scores.jsonl', encode(rows)), reportFile: lab.put('synthetic-report.json', JSON.stringify(report) + '\n') };
}
function consume(lab: Lab, prepare: ReturnType<typeof prepared>, scores: ReturnType<typeof scoredFixture>, adapterSha256?: string) {
  const directory = join(lab.directory, 'consumed');
  const result = lab.run(['consume', '--prepared', prepare.path, '--prepared-sha256', prepare.sha256,
    '--scores', scores.scoresFile.path, '--scores-sha256', scores.scoresFile.sha256,
    '--worker-report', scores.reportFile.path, '--worker-report-sha256', scores.reportFile.sha256, '--out', directory,
    ...(adapterSha256 === undefined ? [] : ['--expected-adapter-sha256', adapterSha256])]);
  return { directory, result, predictions: join(directory, 'predictions.jsonl'), freeze: join(directory, 'freeze.json') };
}
function gold(lab: Lab, mutate?: (rows: any[]) => void) {
  const rows = [
    { itemId: 'synthetic-item-0', label: 'entails', type: 'T1', factId: 'family-one', lang: 'zh' },
    { itemId: 'synthetic-item-1', label: 'neutral', type: 'T6', factId: 'family-two', lang: 'en' },
    { itemId: 'synthetic-item-2', label: 'contradicts', type: 'T7', factId: 'family-three', lang: 'ja' },
  ];
  mutate?.(rows);
  return lab.put('synthetic-gold.jsonl', encode(rows));
}
function score(lab: Lab, consumed: ReturnType<typeof consume>, answers: ReturnType<typeof gold>, suffix = '', adapterSha256?: string) {
  const directory = join(lab.directory, 'scored' + suffix);
  const result = lab.run(['score', '--freeze', consumed.freeze, '--freeze-sha256', consumed.result.summary.freezeSha256,
    '--predictions', consumed.predictions, '--gold', answers.path, '--gold-sha256', answers.sha256, '--out', directory,
    ...(adapterSha256 === undefined ? [] : ['--expected-adapter-sha256', adapterSha256])]);
  return { directory, result };
}

test('candidate consume and score require the same explicit adapter and preserve the original metric exit', () => {
  const instance = lab(), prepare = prepared(instance), sha = 'a'.repeat(64);
  const produced = scoredFixture(instance, prepare, (rows, report) => {
    report.adapterSha256 = sha; report.modelKey += ';adapter=' + sha;
    for (const row of rows) { row.modelKey = report.modelKey; row.scoreBinding.nliModelKey = report.modelKey; }
  });
  const denied = consume(instance, prepare, produced);
  assert.equal(denied.result.status, 1); assert.equal(existsSync(denied.directory), false);
  const accepted = consume(instance, prepare, produced, sha);
  assert.equal(accepted.result.status, 0);
  assert.equal(JSON.parse(readFileSync(accepted.freeze, 'utf8')).adapterSha256, sha);
  const missingGold = { path: join(instance.directory, 'gold-not-opened.jsonl'), sha256: '0'.repeat(64) };
  for (const supplied of [undefined, 'b'.repeat(64)]) {
    const refused = score(instance, accepted, missingGold, '-denied-' + String(supplied), supplied);
    assert.equal(refused.result.status, 1); assert.equal(existsSync(refused.directory), false);
    assert.match(refused.result.summary.reason, /INVALID_FIELDS|ADAPTER_IDENTITY_MISMATCH/);
  }
  const answers = gold(instance), result = score(instance, accepted, answers, '-candidate', sha);
  assert.equal(result.result.status, 0); assert.equal(result.result.summary.gates.decision, 'PASS');
  assert.equal(JSON.parse(readFileSync(join(result.directory, 'metrics.json'), 'utf8')).overall.n, 3);
  // Removing the explicit adapter field cannot turn a candidate modelKey into a default freeze.
  const frozen = JSON.parse(readFileSync(accepted.freeze, 'utf8')); delete frozen.adapterSha256;
  const stripped = instance.put('stripped-freeze.json', JSON.stringify(frozen) + '\n');
  const refused = instance.run(['score', '--freeze', stripped.path, '--freeze-sha256', stripped.sha256,
    '--predictions', accepted.predictions, '--gold', missingGold.path, '--gold-sha256', missingGold.sha256,
    '--out', join(instance.directory, 'stripped-score')]);
  assert.equal(refused.status, 1); assert.match(refused.summary.reason, /ADAPTER_IDENTITY_MISMATCH/);
});

test('synthetic prepare → consume → frozen prediction → actual public metric consumer joins without starting a model', () => {
  const instance = lab(), prepare = prepared(instance), produced = scoredFixture(instance, prepare);
  const pairRows = readFileSync(join(prepare.directory, 'pairs.jsonl'), 'utf8').trim().split('\n').map(line => JSON.parse(line));
  assert.equal(pairRows.length, 3);
  for (const row of pairRows) assert.deepEqual(Object.keys(row).sort(), ['hypothesis', 'id', 'premise']);
  const consumed = consume(instance, prepare, produced);
  assert.equal(consumed.result.status, 0); assert.equal(consumed.result.summary.status, 'COMPLETE');
  const predictionBytes = readFileSync(consumed.predictions, 'utf8');
  assert.equal(claimTaskSha256(predictionBytes), consumed.result.summary.predictionsSha256);
  assert.deepEqual(predictionBytes.trim().split('\n').map(row => JSON.parse(row).label), ['entails', 'neutral', 'contradicts']);
  assert.equal(predictionBytes.includes('Synthetic statement'), false);
  // Gold is created only after the consume process has frozen predictions.
  const result = score(instance, consumed, gold(instance));
  assert.equal(result.result.status, 0); assert.equal(result.result.summary.gates.decision, 'PASS');
  const metrics = JSON.parse(readFileSync(join(result.directory, 'metrics.json'), 'utf8'));
  assert.equal(metrics.overall.n, 3); assert.equal(metrics.overall.familyCount, 3); assert.equal(metrics.overall.macroF1, 1);
  assert.equal(metrics.groups.T6.n, 1); assert.equal(metrics.groups.T7.n, 1);
  assert.equal(metrics.intervals.method, 'FAMILY_CLUSTER_PERCENTILE'); assert.equal(metrics.intervals.replicates, 1000);
  assert.equal(metrics.intervals.seed, 20261106); assert.equal(metrics.intervals.quantile, 'TYPE7_LINEAR');
  assert.equal(metrics.intervals.usedForPointGates, false);
  // Entire original default artifact bytes, captured at unchanged 0812f720 before this opt-in.
  const hashes: Record<string, string> = {
    'prepared/prepared.json': '60e7ae69f6ad104800a65d9fd4efa3ce9c81d5ac7372cdaff96071b97275b61e',
    'prepared/pairs.jsonl': '1479e40da6bdcce4b9d4c8317d20062ee69a1c7a72be59c210a06297cbd4e5ec',
    'prepared/prepare.json': 'dd74c58efc062aac6184ff27b9c4b3f69160f47910665926813c17715ff6dde9',
    'consumed/predictions.jsonl': '69bb979724b76029a6224505cd4b2c081bfb347108a27c6654be991b2f15dd28',
    'consumed/assessment.json': 'bdd637293d83b1da0a44404846a2dce14163b78f35026f3ee99a4d035e09765c',
    'consumed/freeze.json': '000bd018cd6693b4af663ada7351a6294d9d833de73846c9b187aa705f6ef04a',
    'scored/metrics.json': 'bb0818e1b8a11df828a6de596fbd93ea521e76ec939fca93b68b08791a211c92',
    'scored/score.json': '4436e8d8f6fecf861be994778b4f947ba6a110c1aa4678bebdfcf790cdfc75ce',
  };
  for (const [file, expected] of Object.entries(hashes)) assert.equal(claimTaskSha256(readFileSync(join(instance.directory, file), 'utf8')), expected, file);
});

test('explicit original CLI policy emits the same prepared files as the default', () => {
  const first = prepared(lab()), second = prepared(lab(), CLAIM_TASK_POLICY.version);
  for (const file of ['prepared.json', 'pairs.jsonl', 'prepare.json']) {
    assert.deepEqual(readFileSync(join(first.directory, file)), readFileSync(join(second.directory, file)));
  }
});

test('explicit temporal policy flows through prepare consume freeze and score using synthetic model rows only', () => {
  const instance = lab();
  const claims = ['2032年3月，合成主张。', 'By March 2032, Synthetic claim.', '2032年3月の時点で、合成の主張。'];
  const inputRows = readFileSync(instance.input.path, 'utf8').trim().split('\n').map((line, index) => ({
    ...JSON.parse(line), claim: claims[index], asOf: '2032-12-31',
  }));
  instance.input = instance.put('temporal-visible.jsonl', encode(inputRows));
  const prepare = prepared(instance, CLAIM_TASK_TEMPORAL_RELATION_POLICY.version);
  assert.deepEqual(prepare.data.policy, CLAIM_TASK_TEMPORAL_RELATION_POLICY);
  assert.deepEqual(prepare.data.requests.map(r => r.hypothesis), claims);
  assert(prepare.data.requests.every(r => r.premise.includes('2032-03') && r.premise.includes('BEFORE')));
  const consumed = consume(instance, prepare, scoredFixture(instance, prepare));
  assert.equal(consumed.result.status, 0);
  assert.deepEqual(JSON.parse(readFileSync(consumed.freeze, 'utf8')).policy, CLAIM_TASK_TEMPORAL_RELATION_POLICY);
  assert.deepEqual(JSON.parse(readFileSync(join(consumed.directory, 'assessment.json'), 'utf8')).policy, CLAIM_TASK_TEMPORAL_RELATION_POLICY);
  const result = score(instance, consumed, gold(instance));
  assert.equal(result.result.status, 0); assert.equal(result.result.summary.gates.decision, 'PASS');
  const metrics = JSON.parse(readFileSync(join(result.directory, 'metrics.json'), 'utf8'));
  assert.equal(metrics.overall.n, 3); assert.equal(metrics.overall.familyCount, 3);
});

test('temporal policy truncation and tied logits keep all items in the score denominator', () => {
  const instance = lab(), prepare = prepared(instance, CLAIM_TASK_TEMPORAL_RELATION_POLICY.version);
  const produced = scoredFixture(instance, prepare, (rows, report) => {
    rows[0].logits = null; rows[0].missing.nli = true; rows[0].status = 'TRUNCATED_NOT_SCORED';
    rows[0].tokenization = { originalPairTokens: 513, inputTokens: 512, removedTokens: 1, truncated: true };
    rows[1].logits = [3, 3, 0];
    Object.assign(report, { scoredPairs: 2, truncatedPairs: 1, removedTokens: 1, forwardBatchesAttempted: 2, forwardBatchesCompleted: 2 });
  });
  const consumed = consume(instance, prepare, produced);
  assert.equal(consumed.result.status, 2); assert.equal(consumed.result.summary.unavailable, 2);
  const result = score(instance, consumed, gold(instance));
  assert.equal(result.result.status, 2);
  const metrics = JSON.parse(readFileSync(join(result.directory, 'metrics.json'), 'utf8'));
  assert.equal(metrics.overall.n, 3); assert.equal(metrics.overall.missing, 2); assert.equal(metrics.overall.correct, 1);
});

test('policy is optional only on prepare and never replaces a required option', () => {
  const instance = lab(), out = join(instance.directory, 'not-created');
  const args = ['prepare', '--input', instance.input.path, '--input-sha256', instance.input.sha256,
    '--expected-items', '3', '--out', out];
  const unknown = instance.run([...args, '--policy', 'UNKNOWN_POLICY']);
  assert.equal(unknown.status, 1); assert.equal(unknown.summary.reason, 'CLAIM_TASK_UNSUPPORTED_POLICY'); assert(!existsSync(out));
  const missing = instance.run([...args.slice(0, -2), '--policy', CLAIM_TASK_TEMPORAL_RELATION_POLICY.version]);
  assert.equal(missing.status, 1); assert.equal(missing.summary.reason, 'CLAIM_TASK_INVALID_ARGUMENTS');
  const duplicate = instance.run([...args, '--policy', CLAIM_TASK_POLICY.version, '--policy', CLAIM_TASK_TEMPORAL_RELATION_POLICY.version]);
  assert.equal(duplicate.status, 1); assert.equal(duplicate.summary.reason, 'CLAIM_TASK_INVALID_ARGUMENTS');
  for (const stage of ['consume', 'score']) {
    const result = instance.run([stage, '--policy', CLAIM_TASK_TEMPORAL_RELATION_POLICY.version]);
    assert.equal(result.status, 1); assert.equal(result.summary.reason, 'CLAIM_TASK_INVALID_ARGUMENTS');
  }
});

test('unknown or drifted frozen temporal policies refuse before any gold read', () => {
  for (const kind of ['unknown', 'drift'] as const) {
    const instance = lab(), prepare = prepared(instance, CLAIM_TASK_TEMPORAL_RELATION_POLICY.version);
    const consumed = consume(instance, prepare, scoredFixture(instance, prepare));
    const frozen = JSON.parse(readFileSync(consumed.freeze, 'utf8'));
    if (kind === 'unknown') frozen.policy.version = 'UNKNOWN_POLICY'; else frozen.policy.temperature = 2;
    const changed = instance.put('changed-freeze.json', JSON.stringify(frozen) + '\n');
    const out = join(instance.directory, 'not-created');
    const result = instance.run(['score', '--freeze', changed.path, '--freeze-sha256', changed.sha256,
      '--predictions', consumed.predictions, '--gold', join(instance.directory, 'nonexistent-gold'),
      '--gold-sha256', '0'.repeat(64), '--out', out]);
    assert.equal(result.status, 1);
    assert.equal(result.summary.reason, kind === 'unknown' ? 'CLAIM_TASK_UNSUPPORTED_POLICY' : 'CLAIM_TASK_POLICY_MISMATCH');
    assert(!existsSync(out));
  }
});

test('prepare and consume have no gold parameter and prepare rejects answer-bearing visible input', () => {
  const instance = lab();
  const out = join(instance.directory, 'refused');
  const extra = instance.run(['prepare', '--input', instance.input.path, '--input-sha256', instance.input.sha256,
    '--expected-items', '3', '--out', out, '--gold', join(instance.directory, 'never-exists')]);
  assert.equal(extra.status, 1); assert.equal(extra.summary.reason, 'CLAIM_TASK_INVALID_ARGUMENTS'); assert(!existsSync(out));
  const raw = readFileSync(instance.input.path, 'utf8').trim().split('\n').map(line => ({ ...JSON.parse(line), label: 'entails' }));
  const tainted = instance.put('tainted-input.jsonl', encode(raw));
  const bad = instance.run(['prepare', '--input', tainted.path, '--input-sha256', tainted.sha256,
    '--expected-items', '3', '--out', out]);
  assert.equal(bad.status, 1); assert.equal(bad.summary.reason, 'CLAIM_TASK_INVALID_FIELDS'); assert(!existsSync(out));
  const badConsume = instance.run(['consume', '--gold', join(instance.directory, 'never-exists')]);
  assert.equal(badConsume.status, 1); assert.equal(badConsume.summary.reason, 'CLAIM_TASK_INVALID_ARGUMENTS');
});

test('score refuses changed predictions before attempting to open a gold path', () => {
  const instance = lab(), prepare = prepared(instance), consumed = consume(instance, prepare, scoredFixture(instance, prepare));
  const changed = instance.put('changed-predictions.jsonl', readFileSync(consumed.predictions, 'utf8') + '\n');
  const result = instance.run(['score', '--freeze', consumed.freeze, '--freeze-sha256', consumed.result.summary.freezeSha256,
    '--predictions', changed.path, '--gold', join(instance.directory, 'nonexistent-gold'), '--gold-sha256', '0'.repeat(64),
    '--out', join(instance.directory, 'must-not-exist')]);
  assert.equal(result.status, 1); assert.equal(result.summary.reason, 'CLAIM_TASK_FILE_HASH_MISMATCH');
  assert(!existsSync(join(instance.directory, 'must-not-exist')));
});

test('duplicate and unknown prediction IDs are refused before gold reads, even with matching file hashes', () => {
  for (const kind of ['duplicate', 'unknown'] as const) {
    const instance = lab(), prepare = prepared(instance), consumed = consume(instance, prepare, scoredFixture(instance, prepare));
    const rows = readFileSync(consumed.predictions, 'utf8').trim().split('\n').map(line => JSON.parse(line));
    rows[2].itemId = kind === 'duplicate' ? rows[0].itemId : 'unknown-id';
    const changed = instance.put('changed.jsonl', encode(rows));
    const frozen = JSON.parse(readFileSync(consumed.freeze, 'utf8')); frozen.predictionsSha256 = changed.sha256;
    const newFreeze = instance.put('changed-freeze.json', JSON.stringify(frozen) + '\n');
    const result = instance.run(['score', '--freeze', newFreeze.path, '--freeze-sha256', newFreeze.sha256,
      '--predictions', changed.path, '--gold', join(instance.directory, 'nonexistent-gold'), '--gold-sha256', '0'.repeat(64),
      '--out', join(instance.directory, 'not-created')]);
    assert.equal(result.status, 1);
    assert.equal(result.summary.reason, kind === 'duplicate' ? 'CLAIM_TASK_DUPLICATE_PREDICTION_ID' : 'CLAIM_TASK_UNKNOWN_PREDICTION_ID');
  }
});

test('truncated and tied tasks remain missing in the original score denominator instead of becoming neutral', () => {
  const instance = lab(), prepare = prepared(instance);
  const produced = scoredFixture(instance, prepare, (rows, report) => {
    rows[0].logits = [3, 3, 0]; rows[1].logits = null; rows[1].missing.nli = true; rows[1].status = 'TRUNCATED_NOT_SCORED';
    rows[1].tokenization = { originalPairTokens: 514, inputTokens: 512, removedTokens: 2, truncated: true };
    Object.assign(report, { scoredPairs: 2, truncatedPairs: 1, removedTokens: 2, forwardBatchesAttempted: 2, forwardBatchesCompleted: 2 });
  });
  const consumed = consume(instance, prepare, produced);
  assert.equal(consumed.result.status, 2); assert.equal(consumed.result.summary.scored, 1); assert.equal(consumed.result.summary.unavailable, 2);
  const assessment = JSON.parse(readFileSync(join(consumed.directory, 'assessment.json'), 'utf8'));
  assert.deepEqual(assessment.items.map((item: any) => item.reason), ['TIED_MAXIMUM', 'TRUNCATED_NOT_SCORED', null]);
  const result = score(instance, consumed, gold(instance));
  assert.equal(result.result.status, 2);
  const metrics = JSON.parse(readFileSync(join(result.directory, 'metrics.json'), 'utf8'));
  assert.equal(metrics.overall.n, 3); assert.equal(metrics.overall.missing, 2); assert.equal(metrics.overall.correct, 1);
  assert.equal(metrics.groups.T6.missing, 1); assert.equal(metrics.gates.decision, 'FAIL');
});

test('canonical gold fact maps shared families without inventing item families', () => {
  const instance = lab(), prepare = prepared(instance), consumed = consume(instance, prepare, scoredFixture(instance, prepare));
  const predictionsBefore = readFileSync(consumed.predictions);
  const answers = gold(instance, rows => {
    for (const [index, row] of rows.entries()) {
      row.fact = index < 2 ? 'shared-family' : 'separate-family';
      delete row.factId;
    }
  });
  const result = score(instance, consumed, answers);
  assert.equal(result.result.status, 0, JSON.stringify(result.result.summary));
  const metrics = JSON.parse(readFileSync(join(result.directory, 'metrics.json'), 'utf8'));
  assert.equal(metrics.overall.n, 3); assert.equal(metrics.overall.familyCount, 2);
  assert.equal(metrics.overall.macroF1, 1); assert.equal(metrics.gates.decision, 'PASS');
  assert.deepEqual(readFileSync(consumed.predictions), predictionsBefore);
});

for (const shape of ['legacy factId', 'matching fact and factId'] as const) {
  test('gold family compatibility accepts ' + shape, () => {
    const instance = lab(), prepare = prepared(instance), consumed = consume(instance, prepare, scoredFixture(instance, prepare));
    const answers = gold(instance, rows => {
      for (const [index, row] of rows.entries()) {
        row.factId = index < 2 ? 'shared-family' : 'separate-family';
        if (shape === 'matching fact and factId') row.fact = row.factId;
      }
    });
    const result = score(instance, consumed, answers);
    assert.equal(result.result.status, 0, JSON.stringify(result.result.summary));
    const metrics = JSON.parse(readFileSync(join(result.directory, 'metrics.json'), 'utf8'));
    assert.equal(metrics.overall.n, 3); assert.equal(metrics.overall.familyCount, 2);
    assert.equal(metrics.overall.macroF1, 1); assert.equal(metrics.gates.decision, 'PASS');
  });
}

test('conflicting fact and factId refuse without silently selecting or normalizing either field', () => {
  const conflicts = [
    ['family-one', 'family-two'], [' family-one', 'family-one'], ['Family-one', 'family-one'],
    ['\u00e9', 'e\u0301'], [null, 'family-one'], ['family-one', null], [1, '1'],
  ];
  for (const [fact, factId] of conflicts) {
    const instance = lab(), prepare = prepared(instance), consumed = consume(instance, prepare, scoredFixture(instance, prepare));
    const predictionsBefore = readFileSync(consumed.predictions);
    const answers = gold(instance, rows => { Object.assign(rows[0], { fact, factId }); });
    const result = score(instance, consumed, answers);
    assert.equal(result.result.status, 1);
    assert.equal(result.result.summary.reason, 'CLAIM_TASK_GOLD_FAMILY_CONFLICT');
    assert(!existsSync(result.directory));
    assert.deepEqual(readFileSync(consumed.predictions), predictionsBefore);
  }
});

test('invalid canonical or equal dual family fields remain subject to R validation', () => {
  const cases = [
    [null, 'FAMILY_ID_REQUIRED'], ['', 'FAMILY_ID_REQUIRED'], [' \t ', 'FAMILY_ID_REQUIRED'],
    [1, 'FAMILY_ID_REQUIRED'], ['x'.repeat(257), 'LIMIT_EXCEEDED'],
  ] as const;
  for (const [value, refusal] of cases) {
    for (const both of [false, true]) {
      const instance = lab(), prepare = prepared(instance), consumed = consume(instance, prepare, scoredFixture(instance, prepare));
      const answers = gold(instance, rows => {
        rows[0].fact = value;
        if (both) rows[0].factId = value;
        else delete rows[0].factId;
      });
      const result = score(instance, consumed, answers);
      assert.equal(result.result.status, 1); assert.equal(result.result.summary.refusal, refusal);
    }
  }
});

test('gold without fact or factId is refused instead of receiving an item family', () => {
  const instance = lab(), prepare = prepared(instance), consumed = consume(instance, prepare, scoredFixture(instance, prepare));
  const answers = gold(instance, rows => { delete rows[0].factId; });
  const result = score(instance, consumed, answers);
  assert.equal(result.result.status, 1); assert.equal(result.result.summary.refusal, 'FAMILY_ID_REQUIRED');
});

test('fresh output directories prevent overwrites, and output inside the source tree is rejected', () => {
  const instance = lab(), prepare = prepared(instance);
  const before = readFileSync(prepare.path);
  const repeated = instance.run(['prepare', '--input', instance.input.path, '--input-sha256', instance.input.sha256,
    '--expected-items', '3', '--out', prepare.directory]);
  assert.equal(repeated.status, 1); assert.deepEqual(readFileSync(prepare.path), before);
  const forbidden = fileURLToPath(new URL('../test/claim-task-output-must-not-exist', import.meta.url));
  const inSource = instance.run(['prepare', '--input', instance.input.path, '--input-sha256', instance.input.sha256,
    '--expected-items', '3', '--out', forbidden]);
  assert.equal(inSource.status, 1); assert.equal(inSource.summary.reason, 'CLAIM_TASK_OUTPUT_MUST_BE_OUTSIDE_SOURCE');
  assert(!existsSync(forbidden));
});

test('an incomplete worker invocation keeps both missing and completed prefix tasks unavailable without retry', () => {
  const instance = lab(), prepare = prepared(instance);
  const produced = scoredFixture(instance, prepare, (rows, report) => {
    rows.pop(); Object.assign(report, { status: 'FAILED', stage: 'inference', writtenPairs: 2, scoredPairs: 2, unwrittenPairs: 1,
      forwardBatchesCompleted: 2, errorType: 'SyntheticFailure', error: 'SYNTHETIC_PRIVATE_ERROR' });
  });
  const consumed = consume(instance, prepare, produced);
  assert.equal(consumed.result.status, 2); assert.equal(consumed.result.summary.status, 'WORKER_FAILED');
  assert.equal(readFileSync(consumed.predictions, 'utf8'), '');
  const assessment = JSON.parse(readFileSync(join(consumed.directory, 'assessment.json'), 'utf8'));
  assert.deepEqual(assessment.items.map((item: any) => item.reason), ['WORKER_FAILED', 'WORKER_FAILED', 'MISSING_SCORE']);
  assert.equal(JSON.stringify(consumed.result.summary).includes('SYNTHETIC_PRIVATE_ERROR'), false);
});

test('large UTF-8 artifacts remain readable across prepare, original worker parsing and truncated-score consumption', () => {
  const instance = lab(), count = 217;
  const visible = instance.put('large-visible.jsonl', encode(Array.from({ length: count }, (_, index) => ({
    itemId: 'synthetic-large-' + index, lang: 'zh', claim: '合成记录包含占位文字。', asOf: '2026-07-01',
    evidence: [{ memoryId: 'synthetic-large-memory-' + index, recorded: '2026-07-01', statement: '证'.repeat(24_000) }],
  }))));
  assert(statSync(visible.path).size < 16 * 1024 * 1024);
  const directory = join(instance.directory, 'prepared-large');
  const made = instance.run(['prepare', '--input', visible.path, '--input-sha256', visible.sha256,
    '--expected-items', String(count), '--out', directory]);
  assert.equal(made.status, 0);
  const path = join(directory, 'prepared.json'), pairs = join(directory, 'pairs.jsonl');
  const prepare = { directory, path, data: JSON.parse(readFileSync(path, 'utf8')) as PreparedClaimNliTasks,
    sha256: made.summary.preparedSha256 as string };
  assert(statSync(path).size > 16 * 1024 * 1024);
  const parserTemp = mkdtempSync(join(instance.directory, 'parser-TEMP-'));
  const workerPath = fileURLToPath(new URL('../scripts/claim-nli-worker.py', import.meta.url));
  const parser = spawnSync(process.env.CLAIM_NLI_PYTHON ?? 'python', ['-B', '-c',
    'import runpy,sys,json; from pathlib import Path; w=runpy.run_path(sys.argv[1]); rows=w["load_requests"](Path(sys.argv[2]),217); assert "torch" not in sys.modules and "transformers" not in sys.modules; print(json.dumps({"pairs":len(rows),"modelImported":False}))',
    workerPath, pairs], { encoding: 'utf8', timeout: 20_000, cwd: instance.directory,
    env: { ...process.env, TEMP: parserTemp, TMP: parserTemp, TMPDIR: parserTemp, PYTHONDONTWRITEBYTECODE: '1', PYTHONIOENCODING: 'utf-8' } });
  instance.put('parser-result.json', JSON.stringify({ status: parser.status, error: parser.error?.message ?? null,
    stdout: parser.stdout, stderr: parser.stderr }) + '\n');
  assert.equal(parser.status, 0, parser.stderr);
  assert.deepEqual(JSON.parse(parser.stdout), { pairs: count, modelImported: false });
  // Real tokenization/inference is deliberately absent: these rows exercise the worker's truncated-output wire shape.
  const produced = scoredFixture(instance, prepare, (rows, report) => {
    for (const row of rows) {
      row.logits = null; row.missing.nli = true; row.status = 'TRUNCATED_NOT_SCORED';
      row.tokenization = { originalPairTokens: 24_100, inputTokens: 512, removedTokens: 23_588, truncated: true };
    }
    Object.assign(report, { inputPairs: count, tokenizedPairs: count, writtenPairs: count, scoredPairs: 0,
      truncatedPairs: count, removedTokens: count * 23_588, forwardBatchesAttempted: 0, forwardBatchesCompleted: 0 });
  });
  assert(statSync(produced.scoresFile.path).size > 16 * 1024 * 1024);
  instance.put('capacity.json', JSON.stringify({ synthetic: true, items: count, inputBytes: statSync(visible.path).size,
    preparedBytes: statSync(path).size, pairsBytes: statSync(pairs).size, scoresBytes: statSync(produced.scoresFile.path).size }) + '\n');
  const consumed = consume(instance, prepare, produced);
  assert.equal(consumed.result.status, 2, JSON.stringify(consumed.result.summary));
  assert.equal(consumed.result.summary.status, 'PARTIAL'); assert.equal(consumed.result.summary.unavailable, count);
  assert.equal(readFileSync(consumed.predictions, 'utf8'), '');
  const assessment = JSON.parse(readFileSync(join(consumed.directory, 'assessment.json'), 'utf8'));
  assert(assessment.items.every((item: any) => item.reason === 'TRUNCATED_NOT_SCORED'));
});

test('prepare refuses an unsupported derived worker-input size before creating any output directory', () => {
  const instance = lab();
  const visible = instance.put('near-limit-visible.jsonl', encode(Array.from({ length: 217 }, (_, index) => ({
    itemId: 'synthetic-large-' + index, lang: 'zh', claim: '合成记录包含占位文字。', asOf: '2026-07-01',
    evidence: [{ memoryId: 'synthetic-large-memory-' + index, recorded: '2026-07-01', statement: '证'.repeat(25_700) }],
  }))));
  assert(statSync(visible.path).size < 16 * 1024 * 1024);
  const directory = join(instance.directory, 'unsupported-output');
  const result = instance.run(['prepare', '--input', visible.path, '--input-sha256', visible.sha256,
    '--expected-items', '217', '--out', directory]);
  assert.equal(result.status, 1); assert.equal(result.summary.reason, 'CLAIM_TASK_WORKER_INPUT_LIMIT');
  assert(!existsSync(directory));
});
