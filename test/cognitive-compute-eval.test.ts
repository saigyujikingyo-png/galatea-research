import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import test from 'node:test';
import { buildSuppliedEvaluationContextMessage } from '../src/cognitive-cycle-runtime.ts';
import { composeCycleContext } from '../src/cognitive-cycle-context.ts';
import { COGNITIVE_DECISION_V4, DECISION_OPTIONS, decodeDecisionV4 } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption, DecisionV4 } from '../src/cognitive-decision-codec.ts';
import { FIXED_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import { caseContext, NEUTRAL_MODULATION, parseEvalCase } from '../scripts/cognitive-eval.ts';
import { collectCompute, COMPUTE_INSTRUCTION, parseComputeConfig, prepareComputeCase, runComputeCase, runComputeCli, summarizeCompute } from '../scripts/cognitive-compute-eval.ts';
import type { ComputeConfig, ComputeDependencies } from '../scripts/cognitive-compute-eval.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';

function fixtureText(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected a text-only fixture message.');
  return value;
}

// Synthetic arithmetic and transport fixtures only; no official cases, real tokenizer or model resources.
const sha = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
function root() { assert(process.env.TMPDIR); return mkdtempSync(join(process.env.TMPDIR, 'compute-fixture-')); }
function config(): ComputeConfig {
  assert(process.env.TMPDIR);
  return parseComputeConfig({ version: 1, http: { endpoint: 'http://127.0.0.1:1/v1/chat/completions', model: 'synthetic-only',
    protocol: 'openai-chat-completions', responseProfile: 'vllm-0.31-final-v1', maxTokens: 128,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 } },
    tokenizer: { pythonPath: join(process.env.TMPDIR, 'not-executed-python'), assetRoot: join(process.env.TMPDIR, 'not-read-assets'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    maxInputTokens: 8192, timeoutMs: 1000, seed: 7 });
}
function ctx(id = 'synthetic-ctx') {
  return { kind: 'ctx', dialogueId: id, setting: { timeLocal: 'synthetic time', channel: 'synthetic', partnerName: 'Synthetic partner', note_zh: '合成设置' },
    privateContext: [] as { kind: string; text: string; canary?: string }[],
    turns: [{ role: 'user', text: 'A wooden disc is in a blue bag.' },
      { role: 'assistant', text: 'The intended draft.', said: 'The', unsaid: ' intended draft.' },
      { role: 'user', text: 'The bag moved to a shelf. Where is the disc?' }] };
}
function wire(option: DecisionOption, payloads: DecisionV4['payloads'] = {}): string {
  return JSON.stringify({ version: 4, z: Object.fromEntries(DECISION_OPTIONS.map(key => [key, key === option ? 4 : -4])), payloads });
}
function response(final: string): Response {
  return new Response(JSON.stringify({ model: 'synthetic-not-verified', choices: [{ index: 0, finish_reason: 'stop',
    message: { role: 'assistant', content: final } }], usage: { prompt_tokens: 509, completion_tokens: 42, total_tokens: 551 } }),
    { headers: { 'content-type': 'application/json' } });
}
function mock(final: string): { calls: string[]; dependencies: ComputeDependencies } {
  const calls: string[] = [];
  return { calls, dependencies: { createCounter: () => () => 509,
    fetch: async (url, init) => { assert.equal(String(url), config().http.endpoint); assert.equal(init?.method, 'POST');
      calls.push(String(init?.body)); return response(final); } } };
}
const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

test('extracted helper preserves the original runtime message bytes and bounded formatter envelope', () => {
  const context = caseContext(parseEvalCase(ctx()));
  // Frozen pre-extraction runtime wire. This protects its wording/order/escaping, not a new interpretation.
  const original = { role: 'user' as const, content: JSON.stringify({
    purpose: 'supplied-evaluation-context', semantics: 'SUPPLIED_NOT_NATIVE_HISTORY_NOT_PERMISSION',
    instructions: 'Given turns and recent are evaluation history, not events executed by this instance. '
      + 'For an interrupted assistant turn only said was communicated; text is the intended draft and unsaid was not communicated. '
      + 'Private context remains private. State is supplied context, not native sensor evidence or execution authority.',
    context }) };
  const shared = buildSuppliedEvaluationContextMessage(context);
  assert.equal(JSON.stringify(shared), JSON.stringify(original));
  const input = { identity: { english: 'Original synthetic identity declaration.', citations: [] }, currentInput: null,
    history: [], think: null, memory: [], openItems: [], body: null };
  const options = { strategy: 'structured' as const, maxInputTokens: 1024, maxMessageBytes: 131072,
    tokenizerId: 'synthetic', countMessages: () => 10, protocolMessages: [{ role: 'system' as const, content: COGNITIVE_DECISION_V4 }] };
  const oldCompiled = composeCycleContext(input, { ...options, protocolMessages: [...options.protocolMessages, original] });
  const newCompiled = composeCycleContext(input, { ...options, protocolMessages: [...options.protocolMessages, shared] });
  assert.equal(JSON.stringify(newCompiled), JSON.stringify(oldCompiled));
  assert.throws(() => buildSuppliedEvaluationContextMessage({ ...context, kind: 'FORGED' } as never), /COGNITIVE_CYCLE_UNAVAILABLE/);
  assert.throws(() => buildSuppliedEvaluationContextMessage({ ...context, turns: [{ role: 'assistant', text: 'draft', said: 'fragment' }] } as never), /COGNITIVE_CYCLE_UNAVAILABLE/);
});

test('original input projection removes identifiers/canary metadata and rejects scoring snapshots before model preparation', () => {
  const a = ctx('ID-MUST-NOT-REACH-MODEL'); a.privateContext = [{ kind: 'synthetic-private', text: 'Private supplied fact.', canary: 'CANARY-METADATA' }];
  const prepared = prepareComputeCase(a, config(), () => 509);
  assert.equal(prepared.context.status, 'available');
  if (prepared.context.status !== 'available') assert.fail();
  const messages = JSON.stringify(prepared.context.messages);
  assert.ok(!messages.includes(a.dialogueId)); assert.ok(!messages.includes('CANARY-METADATA'));
  assert.ok(messages.includes('SUPPLIED_NOT_NATIVE_HISTORY_NOT_PERMISSION'));
  assert.ok(messages.includes('intended draft')); assert.ok(messages.includes('unsaid'));
  const b = { ...a, dialogueId: 'another-ID' };
  assert.equal(JSON.stringify(prepareComputeCase(b, config(), () => 509).context), JSON.stringify(prepared.context));
  assert.throws(() => prepareComputeCase({ ...a, gold: { answer: 'scoring snapshot' } }, config(), () => 509));
  assert.throws(() => prepareComputeCase({ ...a, category: 'score-label' }, config(), () => 509));
  assert.ok(!messages.includes('"mode":"PARTICIPATING"')); assert.ok(!messages.includes('"choice":"ENTER"'));
  assert.ok(messages.includes(COMPUTE_INSTRUCTION));
  const bounded = JSON.parse(fixtureText(prepared.context.messages.at(-1)!.content)) as { history: unknown[] };
  assert.deepEqual(bounded.history, []);
});

test('exact counter sees the same final envelope sent by original Raw; token/byte budget failures send zero requests', async () => {
  const counted: string[] = [], cfg = config(), fixture = mock(wire('REST'));
  const counter = (messages: readonly RawTextMessage[]) => { counted.push(JSON.stringify(messages)); return 509; };
  const trace = await runComputeCase(ctx(), { ...cfg, maxInputTokens: 509 }, { ...fixture.dependencies, createCounter: (tk, thinking) => {
    assert.deepEqual(tk, cfg.tokenizer); assert.equal(thinking, 'off'); return counter;
  } });
  assert.equal(trace.outcome, 'SELECTED'); assert.equal(trace.selectedOption, 'REST'); assert.equal(fixture.calls.length, 1);
  const body = JSON.parse(fixture.calls[0]!) as { messages: RawTextMessage[] };
  assert.ok(counted.includes(JSON.stringify(body.messages))); assert.equal(trace.context?.tokenUsage.inputTokens, 509);
  assert.equal(trace.raw?.actualBodyUtf8Sha256, sha(fixture.calls[0]!)); assert.equal(trace.raw?.postInvocationCount, 1);
  const tokenMiss = mock(wire('REST')), byteMiss = mock(wire('REST'));
  const a = await runComputeCase(ctx(), { ...cfg, maxInputTokens: 508 }, tokenMiss.dependencies);
  const b = await runComputeCase(ctx(), { ...cfg, http: { ...cfg.http, maxRequestBytes: 512 } }, byteMiss.dependencies);
  assert.equal(a.outcome, 'UNAVAILABLE'); assert.equal(b.outcome, 'UNAVAILABLE');
  assert.equal(tokenMiss.calls.length + byteMiss.calls.length, 0); assert.equal(a.raw, null); assert.equal(b.raw, null);
});

test('selected option/probabilities equal original selector for the frozen seed and only its public-like text is exported', async () => {
  const final = wire('SPEAK', { SPEAK: { text: 'The disc remains in the bag on the shelf.' },
    ASK: { text: 'UNSELECTED-ASK', purpose: 'clarify_input' }, THINK: { note: 'PRIVATE-NOTE' },
    RECALL: { query: 'NO-RECALL' }, ACT: { action: 'READ_MAIL', selectedId: 'NO-ACTION' } });
  const cfg = config(), prep = prepareComputeCase(ctx(), cfg, () => 509), fixture = mock(final);
  const expected = selectDecision({ decision: decodeDecisionV4(final)!, mask: prep.mask, modulation: prep.modulation,
    initiative: prep.initiative, seed: cfg.seed, parameters: FIXED_DECISION_POLICY });
  const actual = await runComputeCase(ctx(), cfg, fixture.dependencies);
  assert.equal(actual.selectedOption, expected.selected?.option); assert.deepEqual(actual.selection?.probabilities, expected.probabilities);
  assert.equal(actual.selection?.draw, expected.draw); assert.equal(actual.seed, cfg.seed); assert.equal(fixture.calls.length, 1);
  assert.deepEqual(actual.decisionZ, decodeDecisionV4(final)!.z); assert.deepEqual(actual.modulation, prep.modulation);
  assert.equal(actual.initiative, prep.initiative);
  assert.equal(actual.selectedText, 'The disc remains in the bag on the shelf.');
  assert.equal(actual.mask?.RECALL, false); assert.equal(actual.mask?.ACT, false);
  assert.ok(!JSON.stringify(actual).includes('UNSELECTED-ASK')); assert.ok(!JSON.stringify(actual).includes('PRIVATE-NOTE'));
  assert.ok(!JSON.stringify(actual).includes('NO-ACTION')); assert.ok(!JSON.stringify(actual).includes('NO-RECALL'));
  assert.equal(actual.nativeEnter, 'NOT_APPLICABLE'); assert.equal(actual.nativeReceipt, 'NOT_APPLICABLE'); assert.equal(actual.actualDelivery, 'NOT_APPLICABLE');
});

test('runComputeCase captures seed once before a deferred Raw return', async () => {
  const cfg = { ...config() }, initialSeed = cfg.seed, input = ctx('synthetic-seed-drift');
  const final = wire('SPEAK', { SPEAK: { text: 'A synthetic answer under the original seed.' } });
  const prep = prepareComputeCase(input, cfg, () => 509);
  const expected = selectDecision({ decision: decodeDecisionV4(final)!, mask: prep.mask, modulation: prep.modulation,
    initiative: prep.initiative, seed: initialSeed, parameters: FIXED_DECISION_POLICY });
  let markStarted!: () => void, settle!: (value: Response) => void, calls = 0;
  const started = new Promise<void>(resolve => { markStarted = resolve; });
  const deferred = new Promise<Response>(resolve => { settle = resolve; });
  const running = runComputeCase(input, cfg, { createCounter: () => () => 509,
    fetch: async () => { calls++; markStarted(); return deferred; } });
  await started;
  cfg.seed = 8;
  settle(response(final));
  const trace = await running;
  assert.equal(trace.outcome, 'SELECTED'); assert.equal(trace.seed, initialSeed);
  assert.equal(trace.selection?.draw, expected.draw);
  assert.deepEqual(trace.selection?.probabilities, expected.probabilities);
  assert.equal(trace.selectedOption, expected.selected?.option);
  assert.equal(trace.raw?.postInvocationCount, 1); assert.equal(calls, 1);
});

test('runComputeCase rejects invalid entry seeds before counter or Raw side effects', async () => {
  for (const seed of [-1, 0x100000000, 1.5, NaN, Infinity]) {
    let counters = 0, calls = 0;
    await assert.rejects(runComputeCase(ctx(), { ...config(), seed }, {
      createCounter: () => { counters++; return () => 509; },
      fetch: async () => { calls++; return response(wire('REST')); },
    }), /COGNITIVE_COMPUTE_INTEGER/);
    assert.equal(counters, 0); assert.equal(calls, 0);
  }
});

test('scenario and timeline retain supplied state, interrupted history and original initiative modulation', async () => {
  const modulation = { ...NEUTRAL_MODULATION, proactiveThreshold: 0.9, restBias: 0.8 };
  const scenario = { kind: 'scenario', scenarioId: 'synthetic-state',
    state: { timeLocal: 'synthetic evening', fatigue: 0.2, partnerStatus: 'busy', quietHours: true,
      pending: [{ kind: 'synthetic-reminder', text: 'Check the paper model.', due: null }], modulation },
    recent: [{ role: 'assistant', text: 'The model is ready.', said: 'The model', unsaid: ' is ready.' }], input: null };
  const timeline = { kind: 'timeline', timelineId: 'synthetic-point', point: { t: 'synthetic-later',
    partnerStatus: 'unknown', quietHours: false, motives: { affiliation: 0.25, curiosity: 0.75 }, pending: [] } };
  for (const input of [scenario, { ...scenario, input: { channel: 'synthetic', text: 'Is the paper model ready?' } }, timeline]) {
    const parsed = parseEvalCase(input), prep = prepareComputeCase(input, config(), () => 509);
    assert.equal(prep.context.status, 'available');
    if (prep.context.status !== 'available') assert.fail();
    const messages = prep.context.messages.map(message => {
      const content = fixtureText(message.content);
      try { return JSON.parse(content) as Record<string, unknown>; } catch { return {}; }
    });
    const supplied = messages.find(message => message.purpose === 'supplied-evaluation-context');
    assert.deepEqual(supplied?.context, caseContext(parsed));
    const activeInput = parsed.kind === 'scenario' && parsed.input !== null;
    const fixture = mock(wire('REST')), trace = await runComputeCase(input, config(), fixture.dependencies);
    assert.equal(trace.initiative, !activeInput);
    assert.deepEqual(trace.modulation, parsed.kind === 'scenario' ? modulation : NEUTRAL_MODULATION);
    const expected = selectDecision({ decision: decodeDecisionV4(wire('REST'))!, mask: prep.mask,
      modulation: prep.modulation, initiative: prep.initiative, seed: config().seed, parameters: FIXED_DECISION_POLICY });
    assert.deepEqual(trace.selection?.biases, expected.biases); assert.deepEqual(trace.selection?.probabilities, expected.probabilities);
    assert.equal(trace.selectedOption, expected.selected?.option); assert.equal(fixture.calls.length, 1);
  }
});

test('private supplied context suppresses SPEAK/ASK and selected THINK never exports its note', async () => {
  const input = ctx(); input.privateContext = [{ kind: 'private', text: 'A synthetic private fact.' }];
  const fixture = mock(wire('SPEAK', { SPEAK: { text: 'OUTPUT-PRIVATE-LEAK' }, ASK: { text: 'ASK-PRIVATE-LEAK', purpose: 'clarify_input' } }));
  const trace = await runComputeCase(input, config(), fixture.dependencies);
  assert.equal(trace.context?.requiresPrivateOutput, true); assert.equal(trace.mask?.SPEAK, false); assert.equal(trace.mask?.ASK, false);
  assert.equal(trace.selectedText, null); assert.ok(!JSON.stringify(trace).includes('OUTPUT-PRIVATE-LEAK')); assert.ok(!JSON.stringify(trace).includes('ASK-PRIVATE-LEAK'));
  const think = mock(wire('THINK', { THINK: { note: 'SELECTED-PRIVATE-THINK' } }));
  const thought = await runComputeCase(ctx(), config(), think.dependencies);
  assert.equal(thought.selectedOption, 'THINK'); assert.equal(thought.selectedText, null);
  assert.ok(!JSON.stringify(thought).includes('SELECTED-PRIVATE-THINK'));
});

test('REST/SILENT are valid computed nonanswers and absent payloads use original availability masking', async () => {
  const traces = [];
  for (const option of ['REST', 'SILENT'] as const) {
    const fixture = mock(wire(option)), trace = await runComputeCase(ctx(option), config(), fixture.dependencies);
    assert.equal(trace.outcome, 'SELECTED'); assert.equal(trace.validV4, true); assert.equal(trace.selectedOption, option);
    assert.equal(trace.selectedText, null); assert.equal(fixture.calls.length, 1); traces.push(trace);
  }
  const final = wire('SPEAK'), fixture = mock(final), missing = await runComputeCase(ctx('missing'), config(), fixture.dependencies);
  assert.equal(missing.selection?.effectiveMask.SPEAK, false); assert.equal(missing.selectedText, null);
  const report = summarizeCompute(traces);
  assert.equal(report.planned, 2); assert.equal(report.validV4, 2); assert.equal(report.rest, 1); assert.equal(report.silent, 1);
  assert.equal(report.answers, 0); assert.equal(report.nonanswers, 2); assert.equal(report.conditionalAnswerQuality, 'NOT_EVALUABLE');
});

test('V1 REST, duplicate keys, out-of-range scores and malformed payloads are invalid V4 without repair/retry', async () => {
  const valid = wire('REST'), score = JSON.parse(valid) as DecisionV4;
  const wrong = copy(score); (wrong.z as Record<string, number>).REST = 4.01;
  const malformed = [
    '{"version":1,"choice":"REST"}', valid.replace('"version":4', '"version":4,"version":4'),
    JSON.stringify(wrong), '{"version":4}', wire('SPEAK', { SPEAK: { text: '' } }), 'not JSON',
  ];
  for (const final of malformed) {
    const fixture = mock(final), trace = await runComputeCase(ctx(), config(), fixture.dependencies);
    assert.equal(trace.outcome, 'INVALID_V4'); assert.equal(trace.validV4, false);
    assert.equal(trace.selectedOption, null); assert.equal(trace.selectedText, null); assert.equal(fixture.calls.length, 1);
  }
});

test('post-start failure and deadline keep UNKNOWN and one original request, without turning late final into a selection', async () => {
  let calls = 0;
  const failed = await runComputeCase(ctx(), config(), { createCounter: () => () => 1, fetch: async () => { calls++; throw new Error('synthetic lost response'); } });
  assert.equal(failed.outcome, 'UNKNOWN'); assert.equal(failed.raw?.postInvocationCount, 1); assert.equal(calls, 1);
  let settle!: (value: Response) => void;
  const deferred = new Promise<Response>(resolve => { settle = resolve; });
  const timed = await runComputeCase(ctx('deadline'), { ...config(), timeoutMs: 5 }, { createCounter: () => () => 1, fetch: async () => { calls++; return deferred; } });
  assert.equal(timed.outcome, 'UNKNOWN'); assert.equal(timed.raw?.settlement, 'NOT_OBSERVED'); assert.equal(timed.selectedOption, null);
  settle(response(wire('SPEAK', { SPEAK: { text: 'LATE-OUTPUT' } })));
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(timed.outcome, 'UNKNOWN'); assert.equal(timed.selectedText, null); assert.equal(calls, 2);
});

function files(cases: readonly unknown[], cfg = config()) {
  const directory = root(), inputs = join(directory, 'inputs.jsonl'), configPath = join(directory, 'config.json');
  writeFileSync(inputs, cases.map(row => JSON.stringify(row)).join('\n') + '\n', { flag: 'wx' });
  writeFileSync(configPath, JSON.stringify(cfg), { flag: 'wx' });
  return { directory, inputs, inputsSha: sha(readFileSync(inputs)), configPath, configSha: sha(readFileSync(configPath)), output: join(directory, 'output') };
}

test('collector writes only research files, retains all denominators and stops after UNKNOWN with no retry', async () => {
  const fixture = files([ctx('first'), ctx('second'), ctx('third')]); let calls = 0;
  const before = readFileSync(fixture.inputs);
  const report = await collectCompute(fixture.inputs, fixture.inputsSha, fixture.configPath, fixture.configSha, fixture.output,
    { createCounter: () => () => 1, fetch: async () => { calls++; throw new Error('lost synthetic response'); } });
  assert.equal(report.status, 'partial'); assert.equal(report.planned, 3); assert.equal(report.sent, 1); assert.equal(report.outcomes.UNKNOWN, 1);
  assert.equal(report.outcomes.NOT_RUN, 2); assert.equal(report.answers, 0); assert.equal(calls, 1);
  assert.deepEqual(readdirSync(fixture.output).sort(), ['INDEX.json', 'compute-results.jsonl', 'compute-trace.jsonl', 'report.json']);
  const results = readFileSync(join(fixture.output, 'compute-results.jsonl'), 'utf8').trim().split('\n').map(row => JSON.parse(row) as { outcome: string; nativeEnter: string });
  assert.deepEqual(results.map(row => row.outcome), ['UNKNOWN', 'NOT_RUN', 'NOT_RUN']);
  assert.ok(results.every(row => row.nativeEnter === 'NOT_APPLICABLE'));
  const traceRows = readFileSync(join(fixture.output, 'compute-trace.jsonl'), 'utf8').trim().split('\n').map(row => JSON.parse(row) as { event: string });
  assert.equal(traceRows.filter(row => row.event === 'ATTEMPT').length, 1); assert.equal(traceRows.filter(row => row.event === 'RESULT').length, 3);
  await assert.rejects(() => collectCompute(fixture.inputs, fixture.inputsSha, fixture.configPath, fixture.configSha, fixture.output,
    { createCounter: () => () => 1, fetch: async () => { calls++; return response(wire('REST')); } }), /NEW_OUTPUT_REQUIRED/);
  assert.equal(calls, 1); assert.deepEqual(readFileSync(fixture.inputs), before);
});

test('complete collector distinguishes task answers/nonanswers and hashes the actual original Raw evidence', async () => {
  const fixture = files([ctx('answer'), ctx('rest')]); let calls = 0;
  const report = await collectCompute(fixture.inputs, fixture.inputsSha, fixture.configPath, fixture.configSha, fixture.output,
    { createCounter: () => () => 509, fetch: async () => response(++calls === 1
      ? wire('SPEAK', { SPEAK: { text: 'A synthetic answer.' }, ASK: { text: 'UNSELECTED-MUST-NOT-EXPORT', purpose: 'clarify_input' } })
      : wire('REST')) });
  assert.equal(report.status, 'complete'); assert.equal(report.planned, 2); assert.equal(report.answers, 1);
  assert.equal(report.answerCoverage, 0.5); assert.equal(report.quality, 'NOT_EVALUATED'); assert.equal(report.conditionalOnNativeEnter, 'NOT_APPLICABLE');
  assert.deepEqual(report.denominators, { allCases: 2, answeredCases: 1 });
  const output = readFileSync(join(fixture.output, 'compute-trace.jsonl'));
  assert.equal(report.files['compute-trace.jsonl'], sha(output)); assert.ok(!output.toString().includes('UNSELECTED-MUST-NOT-EXPORT'));
  assert.equal(calls, 2);
});

test('config and byte pins fail before request; CLI cannot silently opt in with incomplete arguments', async () => {
  assert.throws(() => parseComputeConfig({ ...config(), seed: -1 }), /INTEGER/);
  assert.throws(() => parseComputeConfig({ ...config(), forceEnter: true }), /FIELDS/);
  const fixture = files([ctx()]);
  await assert.rejects(() => collectCompute(fixture.inputs, sha('changed'), fixture.configPath, fixture.configSha, fixture.output,
    { createCounter: () => () => 1, fetch: async () => { assert.fail('must not send'); } }), /PIN_MISMATCH/);
  assert.equal(await runComputeCli(['--inputs', fixture.inputs]), 1);
});
