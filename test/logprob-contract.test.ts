import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import test from 'node:test';
import { compareLogprobReceipts, LOGPROB_CONTRACT, parseLogprobReceipt, validateLogprobReceipt } from '../src/logprob-contract.ts';

type Fixture = Record<string, any>;
const exact = { absolute:0, relative:0 };
function fixture(name = 'golden-vllm'): Fixture {
  return JSON.parse(readFileSync(new URL(`../research/logprob-contract/${name}.json`, import.meta.url), 'utf8')) as Fixture;
}
function reference(): Fixture { return fixture('golden-reference'); }
function choice(receipt: Fixture): Fixture { return receipt.response.choices[0] as Fixture; }
function verdict(receipt: Fixture, status: string, reason?: string): void {
  const result = validateLogprobReceipt(receipt);
  assert.equal(result.status, status);
  if (reason) { assert.notEqual(result.status, 'VALID'); assert.equal('reason' in result && result.reason, reason); }
}
function secondNative(): Fixture {
  const second = fixture();
  second.attempt.id = 'synthetic-vllm-002';
  second.request.request_id = second.attempt.id;
  second.response.id = `cmpl-${second.attempt.id}`;
  return second;
}

test('synthetic golden extracts reference IDs at top-k zero and compares the exact loss mask', () => {
  const native = validateLogprobReceipt(fixture());
  assert.equal(native.status, 'VALID');
  if (native.status !== 'VALID') throw new Error('golden');
  assert.deepEqual(native.positions, [2, 3]);
  assert.deepEqual(native.values, [-3, -0.5]);
  const report = compareLogprobReceipts(fixture(), reference(), exact);
  assert.equal(report.numericalResult, 'WITHIN_TOLERANCE');
  assert.deepEqual(report.metrics, { comparedTokens:2, maxAbsoluteDelta:0, meanAbsoluteDelta:0,
    leftMeanNll:1.75, rightMeanNll:1.75, violatingPositions:[] });
  assert.equal(report.evidence, 'SYNTHETIC_ONLY');
  assert.equal(report.serverExecution, 'UNKNOWN');
  assert.equal(report.bitwiseEquality, 'NOT_ESTABLISHED');
  assert.equal(report.trainingEffect, 'NOT_EVALUATED');
  assert.equal(report.sameDeclaredRuntime, false);
  assert.equal(compareLogprobReceipts(fixture(), secondNative(), exact).sameDeclaredRuntime, true);
});

test('sampled logprobs, generated text, decoded fragments and response extras cannot replace prompt values', () => {
  const native = fixture();
  choice(native).text = 'SYNTHETIC_PRIVATE_CANARY';
  choice(native).logprobs = { token_logprobs:[0], top_logprobs:[{ '7':0 }], bytes:[255] };
  choice(native).prompt_logprobs[2]['7'].decoded_token = '\ufffd';
  native.response.metrics = { content:'SYNTHETIC_PRIVATE_CANARY' };
  const report = compareLogprobReceipts(native, reference(), exact);
  assert.equal(report.numericalResult, 'WITHIN_TOLERANCE');
  assert.equal(JSON.stringify(report).includes('SYNTHETIC_PRIVATE_CANARY'), false);
  delete choice(native).prompt_logprobs;
  verdict(native, 'UNKNOWN', 'MISSING_PROMPT_LOGPROBS');
});

test('a returned top token is not a substitute for a missing reference token', () => {
  const native = fixture();
  native.request.prompt_logprobs = 1;
  choice(native).prompt_logprobs[2] = { '9':{ logprob:-0.01, rank:1 } };
  verdict(native, 'UNKNOWN', 'REFERENCE_OUTSIDE_RETURNED_SET');
  choice(native).prompt_logprobs[2]['7'] = { logprob:-3, rank:10 };
  verdict(native, 'VALID');
  assert.equal(compareLogprobReceipts(native, reference(), exact).numericalResult, 'WITHIN_TOLERANCE');
});

test('missing reference coverage never produces partial PASS, zero or a floor substitution', () => {
  for (const replacement of [null, undefined]) {
    const native = fixture();
    choice(native).prompt_logprobs[2]['7'].logprob = replacement;
    verdict(native, 'UNKNOWN', 'MISSING_REFERENCE_LOGPROB');
    assert.equal(compareLogprobReceipts(native, reference(), exact).metrics, undefined);
  }
  const native = fixture();
  choice(native).prompt_logprobs[1] = null;
  verdict(native, 'UNKNOWN', 'MISSING_PROMPT_ROW');
  const forward = reference();
  forward.response.token_logprobs[2] = null;
  verdict(forward, 'UNKNOWN', 'MISSING_REFERENCE_LOGPROB');
  forward.response.token_logprobs = [null, null, -3, -0.5];
  verdict(forward, 'VALID');
});

test('nonfinite, positive and string logprobs are rejected; a finite raw value is not silently clipped', () => {
  for (const invalid of [NaN, Infinity, -Infinity, 0.01, '-3', {}, true]) {
    const native = fixture();
    choice(native).prompt_logprobs[2]['7'].logprob = invalid;
    verdict(native, 'INVALID', 'LOGPROB_NUMBER');
  }
  const native = fixture(), forward = reference();
  choice(native).prompt_logprobs[2]['7'].logprob = -12000;
  forward.response.token_logprobs[2] = -12000;
  assert.equal(compareLogprobReceipts(native, forward, exact).metrics?.leftMeanNll, 6000.25);
});

test('completion clamp sentinel cannot hide nonfinite values behind an exact numerical match', () => {
  const native = fixture(), forward = reference();
  choice(native).prompt_logprobs[2]['7'].logprob = -9999;
  forward.response.token_logprobs[2] = -9999;
  verdict(forward, 'VALID');
  verdict(native, 'UNKNOWN', 'AMBIGUOUS_CLAMPED_LOGPROB');
  const report = compareLogprobReceipts(native, forward, exact);
  assert.equal(report.status, 'UNKNOWN');
  assert.equal(report.reason, 'AMBIGUOUS_CLAMPED_LOGPROB');
  assert.equal(report.metrics, undefined);
  assert.notEqual(report.numericalResult, 'WITHIN_TOLERANCE');
  const unscored = fixture();
  choice(unscored).prompt_logprobs[1]['4'].logprob = -9999;
  verdict(unscored, 'UNKNOWN', 'AMBIGUOUS_CLAMPED_LOGPROB');
  const alternative = fixture();
  alternative.request.prompt_logprobs = 1;
  choice(alternative).prompt_logprobs[2]['9'] = { logprob:-9999, rank:11 };
  verdict(alternative, 'UNKNOWN', 'AMBIGUOUS_CLAMPED_LOGPROB');
});

test('position zero, shifted arrays, missing IDs and token order mismatches fail closed', () => {
  const mutations: Array<(receipt: Fixture) => void> = [
    receipt => { choice(receipt).prompt_logprobs[0] = { '1':{ logprob:-1 } }; },
    receipt => { choice(receipt).prompt_logprobs.shift(); },
    receipt => { choice(receipt).prompt_token_ids = [1, 7, 4, 8]; },
    receipt => { receipt.request.prompt = [1, 4, 8, 7]; },
    receipt => { choice(receipt).prompt_logprobs[2] = { '07':{ logprob:-3 } }; },
  ];
  for (const mutate of mutations) { const native = fixture(); mutate(native); verdict(native, 'INVALID'); }
  const native = fixture();
  choice(native).prompt_token_ids = null;
  verdict(native, 'UNKNOWN', 'MISSING_PROMPT_TOKEN_IDS');
});

test('mask is explicit, nonempty, unique, ordered and includes only conditional positions', () => {
  for (const mask of [[], [0], [4], [2, 2], [3, 2], ['2'], [1.5]]) {
    const native = fixture(); native.input.scorePositions = mask; verdict(native, 'INVALID');
  }
  const forward = reference(); forward.input.scorePositions = [2];
  assert.equal(compareLogprobReceipts(fixture(), forward, exact).reason, 'COMPARISON_BINDING');
});

test('BOS/EOS, truncation, padding, multimodal and template flags are explicit', () => {
  const cases: Array<[string, unknown, string]> = [
    ['bosTokenId', 2, 'INVALID'], ['eosIncluded', false, 'INVALID'], ['eosTokenId', 9, 'INVALID'],
    ['addSpecialTokens', true, 'UNSUPPORTED'], ['truncation', 'left', 'UNSUPPORTED'],
    ['modality', 'image', 'UNSUPPORTED'], ['modality', 'text-padded', 'UNSUPPORTED'],
    ['assembly', 'encode-prefix-and-reference-separately', 'UNSUPPORTED'], ['thinking', null, 'UNKNOWN'],
    ['thinking', ['disabled'], 'UNKNOWN'], ['addGenerationPrompt', 'false', 'INVALID'],
  ];
  for (const [key, value, status] of cases) { const native = fixture(); native.input[key] = value; verdict(native, status); }
  const native = fixture(); native.input.addGenerationPrompt = true; native.input.continueFinalMessage = true;
  verdict(native, 'INVALID', 'TEMPLATE_FLAGS');
});

test('identical scores with changed tokenizer/template/thinking/prompt/weights/adapter are not comparable', () => {
  const changes: Array<[string, string, unknown]> = [
    ['model','tokenizerRevision','3'.repeat(40)], ['model','tokenizerArtifactsSha256','3'.repeat(64)],
    ['model','chatTemplateSha256','3'.repeat(64)], ['model','baseWeightsSha256','3'.repeat(64)],
    ['model','adapterSha256','3'.repeat(64)], ['input','thinking','enabled'],
    ['input','templateOptionsSha256','3'.repeat(64)], ['input','renderedUtf8Sha256','3'.repeat(64)],
    ['input','addGenerationPrompt',true],
  ];
  for (const [section, key, value] of changes) {
    const forward = reference(); forward[section][key] = value;
    assert.equal(compareLogprobReceipts(fixture(), forward, exact).reason, 'COMPARISON_BINDING');
  }
  const forward = reference(); forward.model.tokenizerArtifactsSha256 = null;
  verdict(forward, 'UNKNOWN', 'UNFROZEN_BINDING');
});

test('declared precision is distinct from weight storage and unknown execution modes cannot be scored', () => {
  for (const key of ['computeDtype','kvCacheDtype','ssmStateDtype']) {
    const native = fixture(); native.runtime[key] = 'unknown'; verdict(native, 'UNKNOWN', 'PRECISION_UNKNOWN');
  }
  for (const mode of ['raw_logits','processed_logits','processed_logprobs']) {
    const native = fixture(); native.runtime.logprobsMode = mode; verdict(native, 'UNSUPPORTED', 'LOGPROBS_MODE');
  }
  const native = fixture(); native.runtime.logprobsMode = null;
  verdict(native, 'UNKNOWN', 'LOGPROBS_MODE_UNKNOWN');
  for (const key of ['prefixCaching','speculativeDecoding']) {
    const unsupported = fixture(); unsupported.runtime[key] = true; verdict(unsupported, 'UNSUPPORTED', 'RUNTIME_PROFILE');
  }
});

test('frozen vLLM and model versions cannot be upgraded by a response label', () => {
  const native = fixture(); native.runtime.engineVersion = '0.32.0';
  verdict(native, 'UNSUPPORTED', 'ENGINE_REVISION');
  const model = fixture(); model.model.modelRevision = '3'.repeat(40);
  verdict(model, 'UNSUPPORTED', 'MODEL_REVISION');
  const changed = fixture(); changed.runtime.engineCommit = '3'.repeat(40);
  verdict(changed, 'UNSUPPORTED', 'ENGINE_REVISION');
});

test('UNKNOWN/FAILED attempts remain unknown, have no metrics and are not mutated or retried', () => {
  for (const status of ['UNKNOWN','FAILED']) {
    const native = fixture(); native.attempt.status = status;
    const before = structuredClone(native);
    const report = compareLogprobReceipts(native, reference(), exact);
    assert.equal(report.reason, 'ATTEMPT_NOT_COMPLETED');
    assert.equal(report.status, 'UNKNOWN');
    assert.equal(report.metrics, undefined);
    assert.deepEqual(native, before);
  }
  assert.equal(compareLogprobReceipts(fixture(), fixture(), exact).reason, 'SAME_ATTEMPT');
});

test('captured declarations never establish execution and cannot be mixed with synthetic evidence', () => {
  const native = fixture(), forward = reference();
  native.provenance = 'CAPTURED';
  assert.equal(compareLogprobReceipts(native, forward, exact).reason, 'MIXED_PROVENANCE');
  forward.provenance = 'CAPTURED';
  const report = compareLogprobReceipts(native, forward, exact);
  assert.equal(report.evidence, 'CAPTURED_UNATTESTED');
  assert.equal(report.serverExecution, 'UNKNOWN');
});

test('explicit absolute/relative tolerance is symmetric and boundary inclusive, not a scientific threshold', () => {
  const forward = reference(); forward.response.token_logprobs[2] = -3.25;
  assert.equal(compareLogprobReceipts(fixture(), forward, { absolute:0.25, relative:0 }).numericalResult, 'WITHIN_TOLERANCE');
  assert.equal(compareLogprobReceipts(fixture(), forward, { absolute:0.249, relative:0 }).numericalResult, 'OUTSIDE_TOLERANCE');
  const tolerance = { absolute:0, relative:0.1 };
  assert.equal(compareLogprobReceipts(fixture(), forward, tolerance).numericalResult, 'WITHIN_TOLERANCE');
  assert.equal(compareLogprobReceipts(forward, fixture(), tolerance).numericalResult, 'WITHIN_TOLERANCE');
  for (const absolute of [-1, NaN, Infinity]) assert.equal(compareLogprobReceipts(fixture(), forward, { absolute, relative:0 }).reason, 'TOLERANCE');
  assert.equal(compareLogprobReceipts(fixture(), forward, { absolute:0, relative:1e308 }).reason, 'NUMERICAL_OVERFLOW');
  assert.equal(compareLogprobReceipts(fixture(), forward, {} as any).reason, 'TOLERANCE');
});

test('equal average NLL does not hide per-token disagreement', () => {
  const forward = reference(); forward.response.token_logprobs = [null, -0.2, -2.5, -1];
  const report = compareLogprobReceipts(fixture(), forward, exact);
  assert.equal(report.metrics?.leftMeanNll, report.metrics?.rightMeanNll);
  assert.equal(report.numericalResult, 'OUTSIDE_TOLERANCE');
  assert.deepEqual(report.metrics?.violatingPositions, [2, 3]);
  assert.equal(report.metrics?.maxAbsoluteDelta, 0.5);
});

test('wrong request/response association, usage and extra generation cannot pass', () => {
  const mutations: Array<(receipt: Fixture) => void> = [
    receipt => { receipt.request.request_id = 'other'; },
    receipt => { receipt.response.id = 'cmpl-other'; },
    receipt => { receipt.response.model = 'other'; },
    receipt => { receipt.response.object = 'chat.completion'; },
    receipt => { receipt.response.usage.prompt_tokens = 3; },
    receipt => { receipt.response.usage.total_tokens = 6; },
    receipt => { receipt.response.choices.push(choice(receipt)); },
    receipt => { choice(receipt).token_ids.push(100); },
  ];
  for (const mutate of mutations) { const native = fixture(); mutate(native); verdict(native, 'INVALID'); }
  const native = fixture(); choice(native).finish_reason = null;
  verdict(native, 'UNKNOWN', 'INCOMPLETE_RESPONSE');
  native.response.error = { message:'SYNTHETIC_PRIVATE_CANARY' };
  verdict(native, 'UNKNOWN', 'SERVER_ERROR');
});

test('out-of-profile requests and schema additions reject rather than silently transform', () => {
  for (const [key, value] of [['max_tokens',0],['echo',true],['stream',true],['n',2],['temperature',0]] as const) {
    const native = fixture(); native.request[key] = value; verdict(native, 'UNSUPPORTED', 'REQUEST_PROFILE');
  }
  for (const key of ['logit_bias','messages','prompt_embeds','truncate_prompt_tokens']) {
    const native = fixture(); native.request[key] = null; verdict(native, 'INVALID', 'FIELDS');
  }
  const native = fixture(); native.extra = true; verdict(native, 'INVALID', 'FIELDS');
  const forward = reference(); forward.response.semantics = 'sampled-next-token';
  verdict(forward, 'UNSUPPORTED', 'REFERENCE_SEMANTICS');
});

test('JSON input bounds, duplicate escaped keys, depth and punctuation inside strings are checked', () => {
  assert.throws(() => parseLogprobReceipt('{"a":1,"a":2}'), /RECEIPT_DUPLICATE_KEY/u);
  assert.throws(() => parseLogprobReceipt('{"row":{"7":1,"\\u0037":2}}'), /RECEIPT_DUPLICATE_KEY/u);
  assert.throws(() => parseLogprobReceipt('['.repeat(33) + '0' + ']'.repeat(33)), /RECEIPT_DEPTH_LIMIT/u);
  assert.throws(() => parseLogprobReceipt(' '.repeat(LOGPROB_CONTRACT.maxReceiptBytes + 1)), /RECEIPT_BYTE_LIMIT/u);
  const json = { text:'{},:"\\', nested:[{ key:1 }, { key:2 }] };
  assert.deepEqual(parseLogprobReceipt(JSON.stringify(json)), json);
  assert.equal(validateLogprobReceipt(parseLogprobReceipt('[]')).status, 'INVALID');
});

test('JSON key order does not change the comparison binding', () => {
  const forward = reference(); forward.input = Object.fromEntries(Object.entries(forward.input).reverse());
  assert.equal(compareLogprobReceipts(fixture(), forward, exact).numericalResult, 'WITHIN_TOLERANCE');
});

test('CLI only reads local synthetic receipts and distinguishes matching, divergence and unknown', context => {
  const directory = mkdtempSync(join(tmpdir(), 'galatea-logprob-test-'));
  context.after(() => rmSync(directory, { recursive:true, force:true }));
  const leftPath = join(directory, 'left.json'), rightPath = join(directory, 'right.json');
  const cli = fileURLToPath(new URL('../src/logprob-contract-cli.ts', import.meta.url));
  const run = () => spawnSync(process.execPath, [cli, leftPath, rightPath, '0', '0'], { encoding:'utf8', timeout:15000 });
  writeFileSync(leftPath, JSON.stringify(fixture()));
  writeFileSync(rightPath, JSON.stringify(reference()));
  const matching = run(); assert.equal(matching.status, 0, matching.stderr);
  assert.equal(JSON.parse(matching.stdout).serverExecution, 'UNKNOWN');
  const forward = reference(); forward.response.token_logprobs[2] = -4;
  writeFileSync(rightPath, JSON.stringify(forward)); assert.equal(run().status, 1);
  forward.attempt.status = 'UNKNOWN';
  writeFileSync(rightPath, JSON.stringify(forward)); assert.equal(run().status, 2);
  writeFileSync(rightPath, Buffer.from([0xff]));
  const invalid = run(); assert.equal(invalid.status, 2); assert.equal(invalid.stdout, '');
  assert.equal(invalid.stderr.includes(rightPath), false);
  writeFileSync(rightPath, ' '.repeat(LOGPROB_CONTRACT.maxReceiptBytes + 1)); assert.equal(run().status, 2);
});
