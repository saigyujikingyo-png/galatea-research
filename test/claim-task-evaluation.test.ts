import assert from 'node:assert/strict';
import test from 'node:test';
import { CLAIM_TASK_POLICY, CLAIM_TASK_TEMPORAL_RELATION_POLICY, claimTaskSha256, consumeClaimNliTasks,
  parseClaimTaskTargetMonth, prepareClaimNliTasks,
  validatePreparedClaimNliTasks } from '../src/claim-task-evaluation.ts';
import type { ClaimTaskInput, PreparedClaimNliTasks } from '../src/claim-task-evaluation.ts';

function input(lang: ClaimTaskInput['lang'] = 'en'): ClaimTaskInput[] {
  return [{ itemId: 'synthetic-claim-1', lang, claim: '  Mira lives in Amber City in July 2026.  ', asOf: '2026-07-01', evidence: [
    { memoryId: 'new', recorded: '2026-06-15', statement: 'Mira moved to Violet City.\nSynthetic record 🙂.' },
    { memoryId: 'old', recorded: '2026-01-01', statement: 'Mira lives in Amber City.' },
  ] }];
}
function worker(prepared: PreparedClaimNliTasks, logits: unknown = [4, 0, 0]) {
  // Synthetic mechanism data; no worker, tokenizer, torch, model, GPU or actual forward is called.
  const p = CLAIM_TASK_POLICY;
  const modelKey = p.modelId + '@' + p.revision + ';assets=' + p.assetsSha256 + ';fp32;device=cpu;max=512;tokenizer=DebertaV2TokenizerFast';
  const rows: any[] = prepared.requests.map((request, index) => ({ id: request.id, modelKey,
    pairSha256: prepared.bindings[index]!.pairSha256, claimText: request.hypothesis, evidenceText: request.premise, logits,
    scoreBinding: { claimText: request.hypothesis, evidenceText: request.premise, nliModelKey: modelKey },
    missing: { nli: false }, status: 'SCORED', tokenization: { originalPairTokens: 12, inputTokens: 12, removedTokens: 0, truncated: false } }));
  const report: any = { status: 'COMPLETE', inputPairs: rows.length, tokenizedPairs: rows.length, writtenPairs: rows.length,
    scoredPairs: rows.length, truncatedPairs: 0, removedTokens: 0, forwardBatchesAttempted: rows.length, forwardBatchesCompleted: rows.length,
    device: 'cpu', dtype: 'float32', maxLength: 512, batchSize: 1, labelOrder: ['entailment', 'neutral', 'contradiction'], stage: 'done', unwrittenPairs: 0,
    modelId: p.modelId, revision: p.revision, assetsSha256: p.assetsSha256, modelKey,
    runtime: { torch: 'SYNTHETIC', transformers: 'SYNTHETIC', tokenizerClass: 'DebertaV2TokenizerFast', modelClass: 'DebertaV2ForSequenceClassification' } };
  return { rows, report };
}

test('candidate identity requires explicit matching SHA and binds every score to base plus adapter', () => {
  const prepared = prepareClaimNliTasks(input()), produced = worker(prepared);
  const adapterSha = 'a'.repeat(64), key = produced.report.modelKey + ';adapter=' + adapterSha;
  produced.report.adapterSha256 = adapterSha; produced.report.modelKey = key;
  for (const row of produced.rows) { row.modelKey = key; row.scoreBinding.nliModelKey = key; }
  assert.throws(() => consumeClaimNliTasks(prepared, produced.rows, produced.report), /ADAPTER_IDENTITY_MISMATCH/);
  assert.throws(() => consumeClaimNliTasks(prepared, produced.rows, produced.report, 'b'.repeat(64)), /ADAPTER_IDENTITY_MISMATCH/);
  const accepted = consumeClaimNliTasks(prepared, produced.rows, produced.report, adapterSha);
  assert.equal(accepted.status, 'COMPLETE'); assert.equal(accepted.modelKey, key);
  assert.equal(accepted.prediction[0]!.label, 'entails');
  const original = worker(prepared);
  assert.throws(() => consumeClaimNliTasks(prepared, original.rows, original.report, adapterSha), /ADAPTER_IDENTITY_MISMATCH/);
  const edited = structuredClone(produced.rows); edited[0].scoreBinding.nliModelKey = original.report.modelKey;
  assert.throws(() => consumeClaimNliTasks(prepared, edited, produced.report, adapterSha), /SCORE_BINDING_MISMATCH/);
  const wrongBase = { ...produced.report, assetsSha256: '0'.repeat(64) };
  assert.throws(() => consumeClaimNliTasks(prepared, produced.rows, wrongBase, adapterSha), /MODEL_MISMATCH/);
  for (const sha of ['', 'A'.repeat(64), 'a'.repeat(63), null, 1]) {
    assert.throws(() => consumeClaimNliTasks(prepared, produced.rows, produced.report, sha as string), /INVALID_ADAPTER_SHA256/);
  }
  const temporal = prepareClaimNliTasks(input(), CLAIM_TASK_TEMPORAL_RELATION_POLICY.version);
  assert.throws(() => consumeClaimNliTasks(temporal, produced.rows, produced.report, adapterSha), /ADAPTER_POLICY_MISMATCH/);
});

test('an admitted candidate retains unavailable tied outputs instead of supplying task rules', () => {
  const prepared = prepareClaimNliTasks(input()), produced = worker(prepared, [2, 2, 0]), sha = 'c'.repeat(64);
  produced.report.adapterSha256 = sha; produced.report.modelKey += ';adapter=' + sha;
  for (const row of produced.rows) { row.modelKey = produced.report.modelKey; row.scoreBinding.nliModelKey = row.modelKey; }
  const result = consumeClaimNliTasks(prepared, produced.rows, produced.report, sha);
  assert.equal(result.status, 'PARTIAL'); assert.equal(result.items[0]!.reason, 'TIED_MAXIMUM');
  assert.deepEqual(result.prediction, []);
});

test('omitted and explicit original policy preserve the pre-change three-language prepared bytes', () => {
  // Captured from unchanged 0812f720 with input(lang), before the opt-in implementation.
  const hashes = { en: 'f5a142d177d102e7ea6f8701a2ec0471c23ced0608565f437b71d13a55251878',
    zh: '575711e046ba1a22f7280467695c872a7f910dc3162ba61715dc9161c4cec5b3',
    ja: 'd705f5377c98922093106c87f6ea92c1c39d8e8d7b830363d97633e2250f7b96' };
  for (const lang of ['en', 'zh', 'ja'] as const) {
    const implicit = prepareClaimNliTasks(input(lang));
    assert.equal(claimTaskSha256(JSON.stringify(implicit)), hashes[lang]);
    assert.equal(JSON.stringify(prepareClaimNliTasks(input(lang), CLAIM_TASK_POLICY.version)), JSON.stringify(implicit));
  }
});

test('literal month prefixes retain IN, BY and ASOF meanings and month granularity', () => {
  const cases = [
    ['2032年3月，米拉在合成城市。', '2032-03', 'IN'],
    ['到2032年03月，米拉完成了合成行程。', '2032-03', 'BY'],
    ['截至2032年3月，米拉在合成城市。', '2032-03', 'ASOF'],
    ['2032年3月、ミラは合成都市にいる。', '2032-03', 'IN'],
    ['2032年3月までに、ミラは合成の旅を終えた。', '2032-03', 'BY'],
    ['2032年3月の時点で、ミラは合成都市にいる。', '2032-03', 'ASOF'],
    ['2032年3月時点で、ミラは合成都市にいる。', '2032-03', 'ASOF'],
    ['In March 2032, Mira lives in the synthetic city.', '2032-03', 'IN'],
    ['By March 2032, Mira completed the synthetic trip.', '2032-03', 'BY'],
    ['aS\tof\tMARCH\t2032, Mira lives in the synthetic city.', '2032-03', 'ASOF'],
    ['0001年1月，合成记录。', '0001-01', 'IN'], ['9999年12月，合成记录。', '9999-12', 'IN'],
    ['In March 2032, Mira quotes "In May 2033, a different time".', '2032-03', 'IN'],
    ['2032年3月，“2033年4月，另一日期”是引文。', '2032-03', 'IN'],
  ] as const;
  for (const [claim, month, mode] of cases) {
    const parsed = parseClaimTaskTargetMonth(claim);
    assert.deepEqual(parsed, { month, mode, granularity: 'MONTH' }, claim); assert(Object.isFrozen(parsed));
  }
  const months = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'];
  for (const [index, month] of months.entries()) assert.equal(parseClaimTaskTargetMonth('In ' + month + ' 2041, Synthetic claim.').month,
    '2041-' + String(index + 1).padStart(2, '0'));
});

test('unsupported, ambiguous, quoted and body-only dates never become target months', () => {
  const cases = [undefined, null, 1, {}, '', ' ', 'Mira wrote "In March 2032, a claim".', '“2032年3月，合成。”',
    ' In March 2032, Synthetic.', '\ufeff2032年3月，合成。', 'Before March 2032, Synthetic.',
    'In Mar 2032, Synthetic.', 'In March 32, Synthetic.', 'In March 0000, Synthetic.', 'In March 20320, Synthetic.',
    'In March\n2032, Synthetic.', 'In March 2032: Synthetic.', 'In March 2032, \t\n',
    '2032年0月，合成。', '2032年13月，合成。', '0000年3月，合成。', '2032年3月1日，合成。',
    'In March 1 2032, Synthetic.', 'In March 2032 and April 2032, Synthetic.', '2032年3月から4月、合成。',
    '到2032年3月の時点で、合成。', '截至2032年3月までに、合成。',
    'In March 2032, in April 2032, Synthetic.', 'In March 2032, or April 2032, Synthetic.', 'In March 2032, or April, Synthetic.',
    '2032年3月，2032年4月，合成。', '2032年3月，或4月，合成。', 'In March 2032, 2032-04, Synthetic.',
  ];
  for (const claim of cases) assert.deepEqual(parseClaimTaskTargetMonth(claim),
    { month: null, mode: 'UNSPECIFIED', granularity: 'UNSPECIFIED' }, String(claim));
});

test('opt-in compiles recording-month relations without changing statements, hypotheses or member order', () => {
  const claims = { en: ['In March 2032, Synthetic claim.', 'By March 2032, Synthetic claim.', 'As of March 2032, Synthetic claim.'],
    zh: ['2032年3月，合成主张。', '到2032年3月，合成主张。', '截至2032年3月，合成主张。'],
    ja: ['2032年3月、合成の主張。', '2032年3月までに、合成の主張。', '2032年3月の時点で、合成の主張。'] };
  for (const lang of ['en', 'zh', 'ja'] as const) for (const [index, claim] of claims[lang].entries()) {
    const rows: ClaimTaskInput[] = [{ itemId: 'synthetic-time', lang, claim, asOf: '2032-12-31', evidence: [
      { memoryId: 'after', recorded: '2032-04-01', statement: 'This April record retells a January event. 🙂' },
      { memoryId: 'within-end', recorded: '2032-03-31', statement: 'A March record with a planned July event.\n原句。' },
      { memoryId: 'before', recorded: '2032-02-29', statement: 'A February record promises an April event.' },
      { memoryId: 'within-start', recorded: '2032-03-01', statement: 'A March record quotes "2031年4月".' },
    ] }];
    const legacy = prepareClaimNliTasks(rows), compiled = prepareClaimNliTasks(rows, CLAIM_TASK_TEMPORAL_RELATION_POLICY.version);
    const request = compiled.requests[0]!, binding = compiled.bindings[0]!, bytes = Buffer.from(request.premise);
    assert.equal(request.hypothesis, claim); assert.deepEqual(compiled.items, legacy.items);
    assert.deepEqual(binding.members.map(m => m.memoryId), legacy.bindings[0]!.members.map(m => m.memoryId));
    assert(request.premise.includes(['IN', 'BY', 'ASOF'][index]!)); assert(request.premise.includes('MONTH'));
    assert(request.premise.includes('2032-03')); assert.notEqual(binding.pairSha256, legacy.bindings[0]!.pairSha256);
    for (const member of binding.members) {
      const original = rows[0]!.evidence.find(e => e.memoryId === member.memoryId)!;
      assert.equal(bytes.subarray(member.startInclusive, member.endExclusive).toString('utf8'), original.statement);
      assert.equal(member.statementSha256, claimTaskSha256(original.statement));
      const relationLine = bytes.subarray(0, member.startInclusive).toString('utf8').split('\n').at(-2)!;
      assert(relationLine.includes(member.memoryId === 'before' ? 'BEFORE' : member.memoryId === 'after' ? 'AFTER' : 'WITHIN'));
      assert.equal(Object.hasOwn(member, 'validFrom'), false); assert.equal(Object.hasOwn(member, 'supersedes'), false);
    }
    assert.deepEqual(validatePreparedClaimNliTasks(JSON.parse(JSON.stringify(compiled))), compiled);
  }
});

test('the explicit policy compiles all 217 synthetic rows uniformly and never uses asOf as a missing target', () => {
  const rows = Array.from({ length: 217 }, (_, index) => ({ ...input()[0]!, itemId: 'synthetic-' + index,
    claim: index % 2 === 0 ? 'In July 2026, A synthetic claim.' : 'A synthetic quotation: "In July 2026, a claim".' }));
  const compiled = prepareClaimNliTasks(rows, CLAIM_TASK_TEMPORAL_RELATION_POLICY.version);
  assert.equal(compiled.policy, CLAIM_TASK_TEMPORAL_RELATION_POLICY); assert.equal(compiled.items.length, 217);
  for (const [index, request] of compiled.requests.entries()) {
    assert(request.premise.startsWith('Knowledge cutoff: 2026-07-01\n'));
    assert(request.premise.includes(index % 2 === 0 ? 'Claim month: 2026-07\n' : 'Claim month: UNSPECIFIED\n'));
    assert.equal(request.hypothesis, rows[index]!.claim);
    if (index % 2 !== 0) assert(request.premise.includes('Recording time relative to claim month: UNSPECIFIED\n'));
  }
});

test('policy selection and reconstruction reject unknown versions, drift and cross-policy score reuse', () => {
  for (const value of ['unknown', '', null, {}, { version: CLAIM_TASK_TEMPORAL_RELATION_POLICY.version }]) {
    assert.throws(() => prepareClaimNliTasks(input(), value), /UNSUPPORTED_POLICY/);
  }
  const compiled = prepareClaimNliTasks(input(), CLAIM_TASK_TEMPORAL_RELATION_POLICY.version), produced = worker(compiled);
  for (const change of [
    (p: any) => { p.policy.version = 'unknown'; },
    (p: any) => { p.policy.version = CLAIM_TASK_POLICY.version; },
    (p: any) => { p.policy.maxLength = 1024; },
    (p: any) => { p.requests[0].premise = p.requests[0].premise.replace('UNSPECIFIED', '2032-03'); },
  ]) {
    const copy = structuredClone(compiled); change(copy);
    assert.throws(() => consumeClaimNliTasks(copy, produced.rows, produced.report), /UNSUPPORTED_POLICY|PREPARED_BINDING_MISMATCH/);
  }
  const legacy = prepareClaimNliTasks(input()), old = worker(legacy);
  assert.throws(() => consumeClaimNliTasks(compiled, old.rows, old.report), /UNKNOWN_SCORE_ID/);
  assert.equal(consumeClaimNliTasks(compiled, produced.rows, produced.report).policy, CLAIM_TASK_TEMPORAL_RELATION_POLICY);
});

test('temporal relations never supply labels or rescue invalid, tied, missing or truncated model output', () => {
  const compiled = prepareClaimNliTasks(input(), CLAIM_TASK_TEMPORAL_RELATION_POLICY.version);
  for (const [logits, label] of [[[4, 0, 0], 'entails'], [[0, 4, 0], 'neutral'], [[0, 0, 4], 'contradicts']] as const) {
    const produced = worker(compiled, logits);
    assert.equal(consumeClaimNliTasks(compiled, produced.rows, produced.report).prediction[0]!.label, label);
  }
  for (const logits of [[3, 3, 0], [NaN, 0, 0]]) {
    const produced = worker(compiled, logits), result = consumeClaimNliTasks(compiled, produced.rows, produced.report);
    assert.equal(result.items.length, 1); assert.equal(result.items[0]!.status, 'UNAVAILABLE'); assert.deepEqual(result.prediction, []);
  }
  const produced = worker(compiled);
  produced.rows[0].logits = null; produced.rows[0].missing.nli = true; produced.rows[0].status = 'TRUNCATED_NOT_SCORED';
  produced.rows[0].tokenization = { originalPairTokens: 513, inputTokens: 512, removedTokens: 1, truncated: true };
  Object.assign(produced.report, { scoredPairs: 0, truncatedPairs: 1, removedTokens: 1, forwardBatchesAttempted: 0, forwardBatchesCompleted: 0 });
  const truncated = consumeClaimNliTasks(compiled, produced.rows, produced.report);
  assert.equal(truncated.items[0]!.reason, 'TRUNCATED_NOT_SCORED'); assert.deepEqual(truncated.prediction, []);
  Object.assign(produced.report, { status: 'FAILED', stage: 'inference', writtenPairs: 0, unwrittenPairs: 1, truncatedPairs: 0, removedTokens: 0 });
  assert.equal(consumeClaimNliTasks(compiled, [], produced.report).items[0]!.reason, 'MISSING_SCORE');
});

test('fixed three-language templates preserve original hypotheses and every dated statement with UTF-8 member bindings', () => {
  const heads = { en: 'As of 2026-07-01.\nEvidence in recorded-date order:\nRecorded: 2026-01-01\n',
    zh: '基准日期：2026-07-01。\n按记录日期列出的证据：\n记录日期：2026-01-01\n',
    ja: '基準日：2026-07-01。\n記録日順の証拠：\n記録日：2026-01-01\n' };
  for (const lang of ['en', 'zh', 'ja'] as const) {
    const original = input(lang), prepared = prepareClaimNliTasks(original), request = prepared.requests[0]!, binding = prepared.bindings[0]!;
    assert(request.premise.startsWith(heads[lang])); assert.equal(request.hypothesis, original[0]!.claim);
    assert.deepEqual(binding.members.map(member => member.memoryId), ['old', 'new']);
    assert.equal(binding.pairSha256, claimTaskSha256(JSON.stringify([request.premise, request.hypothesis])));
    for (const member of binding.members) {
      const statement = original[0]!.evidence.find(e => e.memoryId === member.memoryId)!.statement;
      assert.equal(Buffer.from(request.premise).subarray(member.startInclusive, member.endExclusive).toString('utf8'), statement);
      assert.equal(member.statementSha256, claimTaskSha256(statement));
    }
    assert(Object.isFrozen(prepared)); assert(Object.isFrozen(prepared.items[0]!.evidence[0])); assert(Object.isFrozen(binding.members));
    assert.equal(Object.isFrozen(original), false);
    assert.deepEqual(validatePreparedClaimNliTasks(JSON.parse(JSON.stringify(prepared))), prepared);
  }
});

test('chronology retains plans and historical retellings; it does not declare latest recorded text effective or discard older witnesses', () => {
  const rows: any = input();
  rows[0].evidence.push({ memoryId: 'plan', recorded: '2026-06-30', statement: 'Mira plans to move in September; the move has not happened.' });
  rows[0].evidence.push({ memoryId: 'retelling', recorded: '2026-06-30', statement: 'This is a recollection of January, when Mira lived in Amber City.' });
  const prepared = prepareClaimNliTasks(rows), request = prepared.requests[0]!;
  assert.equal(prepared.bindings[0]!.members.length, 4);
  for (const evidence of rows[0].evidence) assert(request.premise.includes(evidence.statement));
  assert.equal(request.hypothesis, rows[0].claim);
  assert.equal(Object.hasOwn(prepared.bindings[0]!, 'supersedes'), false);
  assert.equal(Object.hasOwn(prepared.bindings[0]!, 'validFrom'), false);
});

test('same-day order is deterministic Unicode code point order and unrelated row ordering cannot change a context', () => {
  const rows: any = input();
  rows[0].evidence = [{ memoryId: '𐀀', recorded: '2026-01-01', statement: 'Synthetic astral ID.' },
    { memoryId: '\ue000', recorded: '2026-01-01', statement: 'Synthetic BMP ID.' }];
  const first = prepareClaimNliTasks(rows); rows[0].evidence.reverse(); const second = prepareClaimNliTasks(rows);
  assert.deepEqual(first.bindings[0]!.members.map(e => e.memoryId), ['\ue000', '𐀀']);
  assert.equal(first.requests[0]!.premise, second.requests[0]!.premise);
  assert.equal(first.bindings[0]!.contextSha256, second.bindings[0]!.contextSha256);
  assert.notEqual(first.bindings[0]!.inputSha256, second.bindings[0]!.inputSha256);
});

test('closed visible input rejects gold fields, malformed dates, duplicate IDs, future evidence and source aliasing', () => {
  const attempts: [unknown, RegExp][] = [
    [[{ ...input()[0], label: 'contradicts' }], /INVALID_FIELDS/],
    [[{ ...input()[0], type: 'T7' }], /INVALID_FIELDS/],
    [[{ ...input()[0], asOf: '2026-02-30' }], /INVALID_DATE/],
    [[{ ...input()[0], asOf: '2026-01-01' }], /EVIDENCE_AFTER_ASOF/],
    [[input()[0], input()[0]], /DUPLICATE_ITEM_ID/],
    [[{ ...input()[0], evidence: [input()[0]!.evidence[0], input()[0]!.evidence[0]] }], /DUPLICATE_MEMORY_ID/],
    [[input()[0], { ...input()[0], itemId: 'other', evidence: [{ ...input()[0]!.evidence[0], statement: 'Different bytes.' }] }], /MEMORY_BODY_MISMATCH/],
    [[{ ...input()[0], claim: '\ud800' }], /INVALID_TEXT/],
    [[{ ...input()[0], evidence: [] }], /NO_EVIDENCE/],
    [Array.from({ length: 218 }, (_, i) => ({ ...input()[0], itemId: String(i) })), /LIMIT/],
  ];
  for (const [value, reason] of attempts) assert.throws(() => prepareClaimNliTasks(value), reason);
});

test('input getters and proxies are refused without executing their code', () => {
  let calls = 0;
  const row = Object.defineProperty({ ...input()[0] }, 'claim', { enumerable: true, get() { calls++; return 'injected'; } });
  assert.throws(() => prepareClaimNliTasks([row]), /INVALID_INPUT/);
  const proxy = new Proxy(input()[0]!, { ownKeys(target) { calls++; return Reflect.ownKeys(target); } });
  assert.throws(() => prepareClaimNliTasks([proxy]), /INVALID_INPUT/);
  assert.equal(calls, 0);
});

test('prepared inputs are snapshots and any changed policy, pair or member locator is rejected at consumption', () => {
  const rows: any = input(), prepared = prepareClaimNliTasks(rows), produced = worker(prepared);
  rows[0].claim = 'mutated'; rows[0].evidence[0].statement = 'mutated';
  assert.equal(consumeClaimNliTasks(prepared, produced.rows, produced.report).items[0]!.status, 'SCORED');
  for (const change of [
    (p: any) => { p.policy.temperature = 2; },
    (p: any) => { p.requests[0].premise += ' changed'; },
    (p: any) => { p.bindings[0].members[0].recorded = '2026-01-02'; },
    (p: any) => { p.items[0].claim = 'changed'; },
  ]) {
    const copy = JSON.parse(JSON.stringify(prepared)); change(copy);
    assert.throws(() => consumeClaimNliTasks(copy, produced.rows, produced.report), /PREPARED_BINDING_MISMATCH/);
  }
});

test('task argmax labels are independent of the original conservative kernel action and remain model estimates', () => {
  const prepared = prepareClaimNliTasks(input());
  for (const [logits, label] of [[[1, 0, 0], 'entails'], [[0, 1, 0], 'neutral'], [[0, 0, 1], 'contradicts']] as const) {
    const produced = worker(prepared, logits), result = consumeClaimNliTasks(prepared, produced.rows, produced.report);
    assert.equal(result.status, 'COMPLETE'); assert.equal(result.prediction[0]!.label, label);
    assert.equal(result.items[0]!.kernelAdvice!.classification, 'uncertain');
    assert.equal(result.items[0]!.kernelAdvice!.action, 'lookup');
    assert.equal(result.policy.semantics, 'JOINT_DATED_CONTEXT_NLI_NOT_WORLD_TRUTH');
    assert(result.items[0]!.kernelAdvice!.evidence[0]!.citation.sourceRef.id.startsWith('derived-claim-context-'));
  }
});

test('nonfinite, malformed and tied logits are unavailable and are never filled with neutral', () => {
  const prepared = prepareClaimNliTasks(input());
  for (const logits of [[Infinity, 0, 0], [NaN, 0, 0], [true, 0, 0], [0, 0], [1e7, 0, 0], [3, 3, 0]]) {
    const produced = worker(prepared, logits), result = consumeClaimNliTasks(prepared, produced.rows, produced.report);
    assert.equal(result.status, 'PARTIAL'); assert.deepEqual(result.prediction, []);
    assert.equal(result.items[0]!.status, 'UNAVAILABLE'); assert.equal(result.items[0]!.label, null);
    assert.equal(result.items[0]!.reason, logits[0] === 3 ? 'TIED_MAXIMUM' : 'INVALID_LOGITS');
  }
});

test('a truncated full premise is unavailable, with no selected-evidence or shorter-text fallback', () => {
  const prepared = prepareClaimNliTasks(input()), produced = worker(prepared);
  produced.rows[0].logits = null; produced.rows[0].missing.nli = true; produced.rows[0].status = 'TRUNCATED_NOT_SCORED';
  produced.rows[0].tokenization = { originalPairTokens: 513, inputTokens: 512, removedTokens: 1, truncated: true };
  Object.assign(produced.report, { scoredPairs: 0, truncatedPairs: 1, removedTokens: 1, forwardBatchesAttempted: 0, forwardBatchesCompleted: 0 });
  const result = consumeClaimNliTasks(prepared, produced.rows, produced.report);
  assert.equal(result.items[0]!.reason, 'TRUNCATED_NOT_SCORED'); assert.equal(result.items[0]!.kernelAdvice, null);
  assert.deepEqual(result.prediction, []); assert.equal(prepared.requests[0]!.premise, produced.rows[0].evidenceText);
});

test('failed and missing worker results remain unavailable; a nonterminal run is never consumed or resumed', () => {
  const prepared = prepareClaimNliTasks(input()), produced = worker(prepared);
  Object.assign(produced.report, { status: 'FAILED', stage: 'inference' });
  const failed = consumeClaimNliTasks(prepared, produced.rows, produced.report);
  assert.equal(failed.status, 'WORKER_FAILED'); assert.equal(failed.items[0]!.reason, 'WORKER_FAILED');
  Object.assign(produced.report, { writtenPairs: 0, scoredPairs: 0, unwrittenPairs: 1 });
  const missing = consumeClaimNliTasks(prepared, [], produced.report);
  assert.equal(missing.items[0]!.reason, 'MISSING_SCORE'); assert.deepEqual(missing.prediction, []);
  produced.report.status = 'STARTED';
  assert.throws(() => consumeClaimNliTasks(prepared, [], produced.report), /WORKER_NOT_TERMINAL/);
});

test('unknown/duplicate rows, untranslated-pair edits and wrong model assets cannot acquire a task label', () => {
  const prepared = prepareClaimNliTasks(input());
  for (const change of [
    (w: any) => { w.rows[0].id = 'unknown'; },
    (w: any) => { w.rows[0].pairSha256 = '0'.repeat(64); },
    (w: any) => { w.rows[0].scoreBinding.claimText = 'translated claim'; },
    (w: any) => { w.rows[0].evidenceText = 'latest only'; },
    (w: any) => { w.report.assetsSha256 = '0'.repeat(64); },
    (w: any) => { w.report.labelOrder.reverse(); },
    (w: any) => { w.report.maxLength = 256; },
    (w: any) => { w.rows[0].tokenization.removedTokens = 1; },
  ]) {
    const produced = worker(prepared); change(produced);
    assert.throws(() => consumeClaimNliTasks(prepared, produced.rows, produced.report), /CLAIM_TASK_/);
  }
  const two = prepareClaimNliTasks([...input(), { ...input()[0]!, itemId: 'second' }]), produced = worker(two);
  produced.rows[1] = structuredClone(produced.rows[0]);
  assert.throws(() => consumeClaimNliTasks(two, produced.rows, produced.report), /DUPLICATE_SCORE_ID/);
});

test('a complete worker summary must match actual per-row truncation and the nonempty forward batches', () => {
  const prepared = prepareClaimNliTasks(input());
  for (const change of [
    (w: any) => { Object.assign(w.report, { scoredPairs: 0, truncatedPairs: 1 }); },
    (w: any) => { w.report.removedTokens = 5; },
    (w: any) => { Object.assign(w.report, { forwardBatchesAttempted: 0, forwardBatchesCompleted: 0 }); },
  ]) {
    const produced = worker(prepared); change(produced);
    assert.throws(() => consumeClaimNliTasks(prepared, produced.rows, produced.report), /WORKER_COUNTS_MISMATCH/);
  }
});
