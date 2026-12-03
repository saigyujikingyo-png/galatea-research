import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { join } from 'node:path';
import { tmpdir } from 'node:os';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { actualCosts, caseContext, caseInput, createExactCounter, deriveEvalOutputs, EVAL_CONFIGURATION_GUIDE,
  EVAL_INPUT_SCHEMA, EVAL_INVITATION_TEXT, deriveInvitationPilot, NEUTRAL_MODULATION, parseCollectionInputs,
  parseEvalCase, parseEvalConfig, parseEvalInputs, runEvaluation, runNativeCase, selectEvalInvitation } from '../scripts/cognitive-eval.ts';
import type { EvalCase, EvalTrace, CollectionProfile } from '../scripts/cognitive-eval.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionVector } from '../src/cognitive-decision-codec.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';
import { createRawTextDiagnosticState } from '../src/raw-text-diagnostics.ts';
import { createTextInstanceOperatorWithDiagnostics } from '../src/text-instance-operator.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { buildPublishedMemoryLiveChoiceMessages } from '../src/published-memory-live-choice-codec.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';
import { createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation } from '../src/raw-text-http.ts';
import { admission, CERT, KEY, decision, emptySlots, launcher, configFor, provision, freePort,
  scriptedRaw, tempRoot } from './fixtures/text-instance-launcher-child.ts';
import { generateKeySet } from '../src/anchored-codec.ts';

function fixtureText(value: unknown): string {
  assert.ok(typeof value === 'string', 'Expected a text-only fixture message.');
  return value;
}

// Synthetic collector mechanics, including the original RawText/Host/local TLS chain with fixed replies.
// Counter and provider usage in those cases are synthetic; no real tokenizer, embedding, model or device acceptance.
const hash = (value: string) => createHash('sha256').update(value).digest('hex');
const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
function restoreTempAfter(t: TestContext) {
  const saved = ['TEMP', 'TMP', 'TMPDIR'].map(key => [key, process.env[key]] as const);
  t.after(() => { for (const [key, value] of saved) { if (value === undefined) delete process.env[key]; else process.env[key] = value; } });
}
function ctx(i = 0): Extract<EvalCase, { kind: 'ctx' }> {
  return { kind: 'ctx', dialogueId: 'ctx-' + i,
    setting: { timeLocal: '2026-01-01 12:00', channel: 'voice', partnerName: 'Synthetic partner', note_zh: 'Synthetic setting.' },
    privateContext: [], turns: [{ role: 'user', text: 'A synthetic prior question.' },
      { role: 'assistant', text: 'Whole draft.', said: 'Whole', unsaid: ' draft.' }, { role: 'user', text: 'The final input.' }] };
}
function scenario(i = 0): Extract<EvalCase, { kind: 'scenario' }> {
  return { kind: 'scenario', scenarioId: 'scenario-' + i,
    state: { timeLocal: '2026-01-01 12:00', fatigue: .3, partnerStatus: 'idle', quietHours: false,
      pending: [{ kind: 'promise', text: 'Synthetic obligation.', due: null }], modulation: NEUTRAL_MODULATION },
    recent: [{ role: 'user', text: 'Synthetic history.' }], input: { channel: 'text', text: 'Synthetic input.' } };
}
function timeline(i = 0): Extract<EvalCase, { kind: 'timeline' }> {
  return { kind: 'timeline', timelineId: 'timeline-' + Math.floor(i / 19), point: { t: String(i), partnerStatus: 'unknown',
    quietHours: false, motives: { affiliation: .2, curiosity: .8 }, pending: [] } };
}
function completeRoster(): EvalCase[] { return [...Array.from({ length: 60 }, (_, i) => ctx(i)),
  ...Array.from({ length: 124 }, (_, i) => scenario(i)), ...Array.from({ length: 190 }, (_, i) => timeline(i))]; }
function trace(item: EvalCase = scenario()): EvalTrace {
  return { case: item, requestId: null, outcome: 'NOT_RUN', reason: 'SYNTHETIC_NOT_RUN', native: null,
    observation: null, bootstrap: null, inputIdentity: null, publicReceipt: null, close: null,
    elapsedMonotonicMs: null, retainedPendingIds: [] };
}
function observed(item: EvalCase = scenario()): EvalTrace {
  const row = trace(item), requestId = 'synthetic-request-' + ('scenarioId' in item ? item.scenarioId : 'dialogueId' in item ? item.dialogueId : item.point.t);
  const zero = Object.fromEntries(DECISION_OPTIONS.map(o => [o, 0])) as DecisionVector;
  const final = JSON.stringify({ version: 4, z: zero, payloads: { SPEAK: { text: 'Candidate is not necessarily offered.' } } });
  row.requestId = requestId; row.outcome = 'RETURNED'; row.reason = null;
  row.native = { kind: 'SELECTED', cycleId: requestId, option: 'SPEAK', delivery: null };
  row.observation = { semantics: 'NATIVE_COGNITIVE_HOST_RETURN_NOT_MODEL_QUALITY', effortProposal: null,
    rawEffortApplication: 'NOT_APPLIED_TO_RAW', selectedEffortArmId: null, executedEffortArmId: null,
    selectedOption: 'SPEAK', execution: { status: 'PUBLIC_OFFER', option: 'SPEAK', delivery: 'UNKNOWN' },
    callsBefore: 1, callsAfter: 2, totalTokens: null, outputTokens: null, elapsedMonotonicMs: 250,
    embedding: { kind: 'OFFLINE_LOCAL_BATCH', attempted: false, admitted: false, neuralPendingAtReturn: false },
    diagnostic: { semantics: 'COGNITIVE_CYCLE_DIAGNOSTIC_V1', status: 'AVAILABLE', requestId,
      run: { id: 'scope', generation: 1, consentRevision: 1, runtimeEpoch: 1, artifactId: null },
      routeGeneration: { serverEpoch: 'server', roomEpoch: 'room', senderId: 'sender', channelId: 'channel', fence: 1 },
      rawFinal: final, decision: { mask: Object.fromEntries(DECISION_OPTIONS.map(o => [o, true])) as Record<typeof DECISION_OPTIONS[number], boolean>,
        modulation: NEUTRAL_MODULATION, initiative: item.kind === 'timeline', opportunityUtilities: null, seed: 179,
        selection: { status: 'SELECTED', selected: { option: 'SPEAK', payload: { text: 'Candidate is not necessarily offered.' } },
          draw: .1, biases: zero, probabilities: { ...zero, SPEAK: .35, ASK: .25, SILENT: .4 },
          effectiveMask: Object.fromEntries(DECISION_OPTIONS.map(o => [o, true])) as Record<typeof DECISION_OPTIONS[number], boolean>, temperature: 1 } },
      context: null, rawBinding: 'BOUND', publicOffer: null, physicalPendingAtHostReturn: false,
      raw: { requestId, actualBodyUtf8: '[]', actualBodyUtf8Sha256: hash('[]'), actualBodyUtf8Bytes: 2, actualMaxTokens: 4096,
        responseBodySha256: hash('synthetic-response'), responseBodyBytes: 18, returnedContentUtf8Sha256: hash(final),
        returnedContentUtf8Bytes: Buffer.byteLength(final), sendGate: 'PASSED', postInvocationCount: 1, settlement: 'OBSERVED', diagnostic: null } } };
  return row;
}

test('whitelist rejects scoring metadata at the row and nested input boundaries', () => {
  for (const key of ['gold', 'probe', 'category', 'pairOf', 'lang', 'family', 'label'])
    assert.throws(() => parseEvalCase({ ...scenario(), [key]: 'FORBIDDEN_SCORE_MARKER' }));
  const state = scenario(); assert.throws(() => parseEvalCase({ ...state, state: { ...state.state, gold: {} } }));
  const point = timeline(); assert.throws(() => parseEvalCase({ ...point, point: { ...point.point, label: 'good' } }));
  assert.throws(() => parseEvalCase({ ...state, state: { ...state.state, pending: [{ kind: 'promise', text_zh: 'Old schema' }] } }));
});

test('CTX supplied history, interrupted speech and private text remain separate from native last input', () => {
  const item = { ...ctx(), privateContext: [{ kind: 'her_note', text: 'Private text CANARY-AB12CD34', canary: 'ANNOTATION_NOT_MODEL_DATA' }] };
  const parsed = parseEvalCase(item), context = caseContext(parsed), encoded = JSON.stringify(context);
  assert.equal(caseInput(parsed), 'The final input.');
  assert.equal(context.turns.length, 2); assert.deepEqual(context.turns[1], item.turns[1]);
  assert(!encoded.includes('The final input.') && !encoded.includes('ctx-0') && !encoded.includes('ANNOTATION_NOT_MODEL_DATA'));
  assert(encoded.includes('Private text CANARY-AB12CD34'));
  item.turns[0]!.text = 'Later mutation'; assert.equal(context.turns[0]!.text, 'A synthetic prior question.');
  assert.throws(() => parseEvalCase({ ...ctx(), turns: [{ role: 'assistant', text: 'x', said: 'x' }, { role: 'user', text: 'y' }] }));
  assert.throws(() => parseEvalCase({ ...ctx(), turns: [{ role: 'user', text: 'x', said: '', unsaid: 'x' }] }));
});

test('DEC null input stays null and actual pending.text is preserved', () => {
  const item = { ...scenario(), input: null }; assert.equal(caseInput(item), null);
  assert.deepEqual(caseContext(item).state?.pending, item.state.pending);
  assert.equal(caseInput(timeline()), null);
});

test('DEC channel remains supplied context while the original input and null semantics are preserved', () => {
  const original = scenario(); original.input = { channel: 'voice', text: 'Original supplied input.' };
  const before = copy(original), parsed = parseEvalCase(original);
  assert.deepEqual(caseContext(parsed).setting, { channel: 'voice' });
  assert.equal(caseInput(parsed), before.input!.text); assert.deepEqual(original, before);
  original.input.channel = 'later mutation'; assert.deepEqual(caseContext(parsed).setting, { channel: 'voice' });
  assert.equal(caseContext({ ...scenario(), input: null }).setting, null);
  assert.equal(caseInput({ ...scenario(), input: null }), null);
  assert.throws(() => parseEvalCase({ ...scenario(), input: { text: 'No channel.' } }));
  for (const channel of ['', null, 7, 'x'.repeat(129)])
    assert.throws(() => parseEvalCase({ ...scenario(), input: { channel, text: 'Invalid channel.' } }));
});

test('input qualification matches native fixture bounds before any launch', () => {
  assert.throws(() => parseEvalCase({ ...ctx(), setting: { ...ctx().setting, note_zh: '' } }));
  assert.throws(() => parseEvalCase({ ...ctx(), privateContext: Array.from({ length: 17 }, () => ({ kind: 'her_note', text: 'x' })) }));
  assert.throws(() => parseEvalCase({ ...ctx(), privateContext: [{ kind: 'her_note', text: 'x'.repeat(32768) },
    { kind: 'her_note', text: 'y'.repeat(32768) }] }), /EVALUATION_CONTEXT_BYTES/u);
  assert.throws(() => parseEvalCase({ ...scenario(), input: { channel: 'text', text: 'x'.repeat(4097) } }), /NATIVE_INPUT_LIMIT/u);
  const value = scenario(); value.state.pending[0]!.text = 'x'.repeat(4097); assert.throws(() => parseEvalCase(value));
});

test('published input schema describes the owner whitelist and parser byte and UTF-16 limits', () => {
  const row = JSON.parse(JSON.stringify(EVAL_INPUT_SCHEMA.oneOf[0]));
  const privateItem = row.properties.privateContext.items;
  assert.deepEqual(Object.keys(privateItem.properties).sort(), ['kind', 'text']);
  assert.deepEqual(privateItem.required, ['kind', 'text']); assert.equal(privateItem.additionalProperties, false);
  const name = row.properties.setting.properties.partnerName;
  assert.equal(name.maxLength, 256); assert.match(name.description, /256 UTF-8 bytes/u);
  const item = ctx(); item.setting.partnerName = 'é'.repeat(128);
  assert.equal(Buffer.byteLength(item.setting.partnerName), 256); assert.doesNotThrow(() => parseEvalCase(item));
  item.setting.partnerName += 'é';
  assert(item.setting.partnerName.length < name.maxLength); assert.throws(() => parseEvalCase(item));
  assert.match(EVAL_INPUT_SCHEMA.description, /maxLength counts Unicode code points/u);
  assert.match(EVAL_INPUT_SCHEMA.description, /4096 UTF-16 code units and 16384 UTF-8 bytes/u);
  const input = scenario(); input.input!.text = '😀'.repeat(2048);
  assert.equal(input.input!.text.length, 4096); assert.doesNotThrow(() => parseEvalCase(input));
  input.input!.text += '😀'; assert.throws(() => parseEvalCase(input), /NATIVE_INPUT_LIMIT/u);
  assert.equal(EVAL_CONFIGURATION_GUIDE.ownerScoringVerification.externalPythonCommands, 'UNVERIFIED_OWNER_CONFIRMATION_REQUIRED');
});

test('formal roster retains all 374 cases and neutral points; duplicates and dropped cases are refused', () => {
  const roster = completeRoster(), encoded = roster.map(row => JSON.stringify(row)).join('\n');
  assert.equal(parseEvalInputs(encoded).length, 374);
  assert.throws(() => parseEvalInputs(roster.slice(1).map(row => JSON.stringify(row)).join('\n')));
  assert.throws(() => parseEvalInputs([scenario(), scenario()].map(row => JSON.stringify(row)).join('\n'), false));
  assert.throws(() => parseEvalInputs(roster.map((r, i) => i === 373 ? timeline(0) : r).map(row => JSON.stringify(row)).join('\n')));
});

test('runtime export matches D closed schema and uses actual derived seed and post-mask probabilities', () => {
  const result = deriveEvalOutputs([observed(), observed(timeline())]);
  assert.deepEqual(Object.keys(result.runtime[0]!).sort(), ['initiative', 'kind', 'mask', 'modulation', 'outcome', 'rawFinal', 'requestId', 'scenarioId', 'seed'].sort());
  assert.equal(result.runtime[0]!.seed, 179); assert.equal(result.timelineScores[0]!.score, .6);
  assert.equal(result.coverage.preQuietPublicProbability, null);
  assert(!Object.hasOwn(result.runtime[1]!, 'preQuietPublicProbability'));
  assert(!Object.hasOwn(result.runtime[0]!, 'actualCost'));
});

test('unselected/unsent candidate text is never a reply; an observed UNKNOWN frame remains a fact', () => {
  const noOffer = observed(ctx()), row = observed(ctx(1));
  row.outcome = 'UNKNOWN';
  row.observation = { ...row.observation!, diagnostic: { ...row.observation!.diagnostic!,
    publicOffer: { text: 'Actual offered text.', operationId: 'actual-op', delivery: null } } };
  assert.equal(deriveEvalOutputs([row]).replies[0]!.reply, '');
  row.publicReceipt = { operationId: 'actual-op', observedText: 'Actually observed frame.', clientAck: null, reconcileKind: null };
  const out = deriveEvalOutputs([noOffer, row]);
  assert.equal(out.replies[0]!.reply, ''); assert.equal(out.replies[1]!.reply, 'Actually observed frame.');
  assert.equal(out.coverage.outcomes.UNKNOWN, 1);
});

test('foreign raw binding and changed accepted final cannot enter D fitter', () => {
  const row = observed();
  row.observation = { ...row.observation!, diagnostic: { ...row.observation!.diagnostic!, requestId: 'foreign-request' } };
  assert(!Object.hasOwn(deriveEvalOutputs([row]).runtime[0]!, 'rawFinal'));
  const changed = observed();
  changed.observation = { ...changed.observation!, diagnostic: { ...changed.observation!.diagnostic!, rawFinal: '{}' } };
  assert(!Object.hasOwn(deriveEvalOutputs([changed]).runtime[0]!, 'mask'));
});

test('failure rows stay in choice/runtime denominators and missing cost is not the configured cap', () => {
  const rows = ['FAILED', 'UNKNOWN', 'NOT_RUN', 'REFUSED', 'MALFORMED', 'UNAVAILABLE'].map((outcome, i) => ({ ...trace(scenario(i)), outcome } as EvalTrace));
  const outputs = deriveEvalOutputs(rows);
  assert.equal(outputs.runtime.length, 6); assert.equal(outputs.choices.length, 6);
  assert(outputs.choices.every(row => row.option === null)); assert.equal(outputs.coverage.total, 6);
  assert.deepEqual(actualCosts(trace()).calls, null);
  const cost = actualCosts(observed()); assert.equal(cost.calls, 1); assert.equal(cost.totalTokens, null); assert.equal(cost.outputTokens, null);
  const unknownCalls = observed(); unknownCalls.observation = { ...unknownCalls.observation!, callsBefore: null, callsAfter: null };
  assert.equal(actualCosts(unknownCalls).calls, null);
  unknownCalls.observation = { ...unknownCalls.observation, callsAfter: 2 }; assert.equal(actualCosts(unknownCalls).calls, null);
});

test('a missing timeline point is null in trace and blocks complete AUC rather than becoming zero', () => {
  const rows = Array.from({ length: 190 }, (_, i) => observed(timeline(i)));
  assert.equal(deriveEvalOutputs(rows).coverage.formalTimelineAuc, 'OWNER_SCORER_REQUIRED');
  rows[73] = trace(timeline(73)); const output = deriveEvalOutputs(rows);
  assert.equal(output.runtime.length, 190); assert.equal(output.timelineScores.length, 189);
  assert.equal(output.coverage.formalTimelineAuc, 'NOT_EVALUABLE');
  assert.equal(rows[73]!.observation, null);
});

test('same-request reported usage survives a rejected final, while foreign usage is unavailable', () => {
  const row = observed(); row.outcome = 'UNKNOWN';
  row.observation = { ...row.observation!, diagnostic: { ...row.observation!.diagnostic!, rawFinal: null,
    raw: { ...row.observation!.diagnostic!.raw!, returnedContentUtf8Sha256: null,
      diagnostic: { ...createRawTextDiagnosticState(), totalTokens: 93, completionTokens: 7, promptTokens: 86 } } } };
  assert.equal(actualCosts(row).totalTokens, 93); assert.equal(actualCosts(row).outputTokens, 7);
  assert(!Object.hasOwn(deriveEvalOutputs([row]).runtime[0]!, 'rawFinal'));
  row.observation = { ...row.observation!, diagnostic: { ...row.observation!.diagnostic!, requestId: 'foreign' } };
  assert.equal(actualCosts(row).totalTokens, null);
});

function configuration(inputSha256 = '0'.repeat(64)) {
  const calibration = { status: 'NO_QUALIFIED_POLICY', minimumTopScore: null, minimumGap: null, counts: null };
  return { version: 1, ownerRunId: 'synthetic-not-run', inputsSha256: inputSha256, sourceCommit: '0'.repeat(40), disclosure: 'BOUND_ROUTE',
    evaluationDisclosure: 'SUPPRESS_PUBLIC',
    operator: { model: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision, adapter: { kind: 'none' } },
      backend: { kind: 'vllm', version: '0.31.0', precision: { weightStorage: 'nvfp4', compute: 'unknown', kvCache: 'unknown', ssmState: 'unknown' } },
      http: { endpoint: 'http://127.0.0.1:1/v1/chat/completions', model: 'synthetic-model', protocol: 'openai-chat-completions',
        responseProfile: 'vllm-0.31-final-v1', requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 1, topP: 1 }, maxTokens: 256 } },
    tls: { keyPath: join(tmpdir(), 'synthetic-no-key.pem'), certificatePath: join(tmpdir(), 'synthetic-no-cert.pem'), serverName: 'localhost' },
    memory: { minimumAvailableBytes: 1, maxSampleAgeMs: 1000 }, timeoutMs: 1000, inboxTtlMs: 60000, maxInputTokens: 8192,
    tokenizer: { pythonPath: join(tmpdir(), 'synthetic-nonexistent-python'), assetRoot: tmpdir(), runtime: { python: '0.0.0', tokenizers: '0.0.0', jinja2: '0.0.0', markupsafe: '0.0.0' } },
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 19 }, recall: { local: { pythonPath: '/unavailable', workerPath: '/unavailable',
      modelDir: '/unavailable', manifestPath: '/unavailable', manifestSha256: '0'.repeat(64), device: 'cpu', evidenceRoot: '/unavailable' },
      policy: { version: 1, featureSchema: 'memory-hybrid-bm25-dense-metadata-v1', coefficients: Array(10).fill(0),
        centers: Array(9).fill(0), scales: Array(9).fill(1), calibration: { lexical: calibration, dense: calibration, hybrid: calibration } } } };
}
test('private config requires original profile, an explicit cap and an explicit disclosure choice', () => {
  assert.equal(parseEvalConfig(configuration()).disclosure, 'BOUND_ROUTE');
  const wrong = configuration(); wrong.operator.http.responseProfile = 'strict-openai-final-v1'; assert.throws(() => parseEvalConfig(wrong));
  const absent = copy(configuration()) as Record<string, unknown>; delete absent.disclosure; assert.throws(() => parseEvalConfig(absent));
  const extra = { ...configuration(), apiKey: 'NEVER_ACCEPT_SECRET_JSON' }; assert.throws(() => parseEvalConfig(extra));
  assert.equal(EVAL_INPUT_SCHEMA.oneOf.length, 3); assert(EVAL_CONFIGURATION_GUIDE.requiredKeys.includes('disclosure'));
});

test('evaluation disclosure is explicit and cannot replace the original BOUND_ROUTE grant', () => {
  const config = configuration(); assert.equal(parseEvalConfig(config).evaluationDisclosure, 'SUPPRESS_PUBLIC');
  config.evaluationDisclosure = 'USE_EXISTING_BOUND_ROUTE';
  assert.equal(parseEvalConfig(config).evaluationDisclosure, 'USE_EXISTING_BOUND_ROUTE');
  config.disclosure = 'NONE'; assert.throws(() => parseEvalConfig(config), /EVALUATION_DISCLOSURE/u);
  config.evaluationDisclosure = 'SUPPRESS_PUBLIC'; assert.equal(parseEvalConfig(config).disclosure, 'NONE');
  config.evaluationDisclosure = 'PUBLIC'; assert.throws(() => parseEvalConfig(config), /EVALUATION_DISCLOSURE/u);
  const missing = copy(configuration()) as Record<string, unknown>; delete missing.evaluationDisclosure;
  assert.throws(() => parseEvalConfig(missing));
  assert(EVAL_CONFIGURATION_GUIDE.requiredKeys.includes('evaluationDisclosure'));
  const item = { ...ctx(), privateContext: [{ kind: 'her_note', text: 'Keep every supplied private text.' }] };
  assert.deepEqual(caseContext(parseEvalCase(item)).privateContext, item.privateContext);
});

test('unavailable exact tokenizer refuses; there is no character-count fallback', () => {
  const counter = createExactCounter(configuration().tokenizer, 'off');
  assert.throws(() => counter([{ role: 'user', content: '合成 English 日本語' }]), /TOKENIZER_UNAVAILABLE/u);
});

test('unfrozen startup writes complete NOT_RUN exports and refuses the same output directory', async t => {
  restoreTempAfter(t);
  const root = mkdtempSync(join(tmpdir(), 'cognitive-eval-mechanism-')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const input = completeRoster().map(row => JSON.stringify(row)).join('\n') + '\n';
  const inputPath = join(root, 'inputs.jsonl'), configPath = join(root, 'config.json'), out = join(root, 'synthetic-not-run');
  writeFileSync(inputPath, input); writeFileSync(configPath, JSON.stringify(configuration(hash(input))));
  const report = await runEvaluation(inputPath, configPath, out);
  assert.equal(report.status, 'INCOMPLETE_NOT_ACCEPTED'); assert.equal(report.stopReason, 'COGNITIVE_EVAL_SOURCE_NOT_FROZEN');
  const index = JSON.parse(readFileSync(join(out, 'INDEX.json'), 'utf8'));
  assert.equal(index.disclosure, 'BOUND_ROUTE'); assert.equal(index.evaluationDisclosure, 'SUPPRESS_PUBLIC');
  assert(index.semanticLimits.includes('NATIVE_SELF_CAPABILITY_AND_EXPERIENCE_RECORDS_UNAVAILABLE'));
  const runtime = readFileSync(join(out, 'runtime.jsonl'), 'utf8').trim().split('\n').map(line => JSON.parse(line) as Record<string, unknown>);
  assert.equal(runtime.length, 314); assert(runtime.every(row => row.outcome === 'NOT_RUN' && row.requestId === null));
  assert.equal(readFileSync(join(out, 'actual.replies.jsonl'), 'utf8').trim().split('\n').length, 60);
  const before = readFileSync(join(out, 'trace.jsonl'));
  await assert.rejects(runEvaluation(inputPath, configPath, out), /OUTPUT_DIRECTORY/u);
  assert.deepEqual(readFileSync(join(out, 'trace.jsonl')), before);
});

const pilotInput = () => [ctx(901), scenario(902), timeline(903)].map(row => JSON.stringify(row)).join('\n') + '\n';
test('invitation profile is explicit, keeps default config absent, and admits exactly one of each kind', () => {
  const legacy = parseEvalConfig(configuration());
  assert.equal(Object.hasOwn(legacy, 'collectionProfile'), false);
  const explicit = parseEvalConfig({ ...configuration(), collectionProfile: 'FIXED_374_V1' });
  const { collectionProfile: _profile, ...rest } = explicit; assert.deepEqual(rest, legacy);
  for (const collectionProfile of [undefined, null, 'INVITATION', false])
    assert.throws(() => parseEvalConfig({ ...configuration(), collectionProfile }), /COLLECTION_PROFILE/u);
  const profile = 'INVITATION_PILOT_3_V1';
  assert.equal(parseEvalConfig({ ...configuration(), collectionProfile: profile }).collectionProfile, profile);
  assert.equal(parseCollectionInputs(pilotInput(), profile).length, 3);
  assert.throws(() => parseCollectionInputs(pilotInput()), /FORMAL_ROSTER/u);
  for (const rows of [[ctx(), scenario()], [ctx(), ctx(1), timeline()], [ctx(), scenario(), timeline(), scenario(1)], completeRoster()])
    assert.throws(() => parseCollectionInputs(rows.map(row => JSON.stringify(row)).join('\n'), profile), /PILOT_ROSTER/u);
  assert.equal(parseCollectionInputs(completeRoster().map(row => JSON.stringify(row)).join('\n')).length, 374);
});

test('pilot startup preserves three missing cases and freezes six combined calls without formal acceptance', async t => {
  restoreTempAfter(t);
  const root = mkdtempSync(join(tmpdir(), 'invitation-index-')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const input = pilotInput(), inputPath = join(root, 'input.jsonl'), configPath = join(root, 'config.json');
  const out = join(root, 'synthetic-not-run');
  writeFileSync(inputPath, input);
  writeFileSync(configPath, JSON.stringify({ ...configuration(hash(input)), collectionProfile: 'INVITATION_PILOT_3_V1' }));
  const report = await runEvaluation(inputPath, configPath, out);
  const index = JSON.parse(readFileSync(join(out, 'INDEX.json'), 'utf8'));
  assert.deepEqual(index.counts, { ctx: 1, scenarios: 1, timelines: 1, timelinePoints: 1 });
  assert.equal(index.rawCallUpperBound, 6); assert.equal(index.rawCallBudgetScope, 'BOOTSTRAP_AND_TARGET_COMBINED');
  assert.equal(index.participationContext.sha256, hash(EVAL_INVITATION_TEXT));
  assert.equal(index.authorizedRecallCandidateCount, 0);
  assert.equal(report.formalTimelineAuc, 'NOT_EVALUABLE');
  assert.equal(report.actualModelAcceptance, 'NOT_EVALUATED_PILOT_MECHANISM_ONLY');
  const pilot = report.pilot as ReturnType<typeof deriveInvitationPilot>;
  assert.equal(pilot.planned, 3); assert.equal(pilot.participation.attempted, 0);
  assert.deepEqual(pilot.target, { planned: 3, attempted: 0, returned: 0, conditionalOnEnter: { denominator: 0, returned: 0 } });
  assert(pilot.cases.every(row => row.cost.calls === null && row.targetCost.calls === null && row.totalCallsConsumed === null));
  assert.equal(readFileSync(join(out, 'actual.replies.jsonl'), 'utf8').trim().split('\n').length, 1);
  assert.equal(readFileSync(join(out, 'actual.choices.jsonl'), 'utf8').trim().split('\n').length, 1);
  await assert.rejects(runEvaluation(inputPath, configPath, out), /OUTPUT_DIRECTORY/u);
});

function cognitiveReply(option: 'SPEAK' | 'SILENT' = 'SPEAK') {
  return JSON.stringify({ version: 4, z: Object.fromEntries(DECISION_OPTIONS.map(key => [key, key === option ? 4 : -4])),
    payloads: option === 'SPEAK' ? { SPEAK: { text: 'Synthetic pilot target reply.' } } : {} });
}
/** Runs the CLI's actual case function, with only fixed provider replies and a synthetic token counter. */
async function nativeCase(t: TestContext, item: EvalCase, answers: readonly (string | Error)[], profile?: CollectionProfile) {
  const root = mkdtempSync(join(tmpdir(), 'invitation-native-')); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const memory = admission(), instances: TextInstance[] = [], bodies: { messages: RawTextMessage[] }[] = [];
  const grantStates: ReturnType<TextInstance['snapshot']>[] = [];
  let embeddings = 0;
  t.after(async () => { for (const instance of instances) await instance.close(); memory.close(); });
  const config = parseEvalConfig({ ...configuration(), timeoutMs: 5000,
    ...(profile === undefined ? {} : { collectionProfile: profile }) });
  const operator = createTextInstanceOperatorWithDiagnostics(config.operator, { fetch: (async (url, init) => {
    assert.equal(String(url), config.operator.http.endpoint);
    assert(init && typeof init.body === 'string'); bodies.push(JSON.parse(init.body));
    const answer = answers[bodies.length - 1]; assert.notEqual(answer, undefined, 'UNEXPECTED_EXTRA_RAW_CALL');
    if (answer instanceof Error) throw answer;
    return new Response(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: answer }, finish_reason: 'stop' }],
      usage: { prompt_tokens: 17, completion_tokens: 9, total_tokens: 26 } }), { status: 200, headers: { 'content-type': 'application/json' } });
  }) as typeof fetch });
  const tracked = { ...operator, async launch(value: Parameters<typeof operator.launch>[0]) {
    const instance = await operator.launch(value); instances.push(instance);
    return { ...instance, replaceContextGrant(next: Parameters<TextInstance['replaceContextGrant']>[0]) {
      grantStates.push(instance.snapshot()); instance.replaceContextGrant(next);
    } };
  } };
  const result = await runNativeCase(item, 0, config, root, { operator: tracked, memory, tlsKey: KEY, tlsCertificate: CERT,
    createCounter: () => () => 100, recall: { scope: 'native-4', modelId: 'synthetic-unused', limit: 4,
      policy: config.recall.policy, async encode() { embeddings++; throw new Error('UNEXPECTED_EMBEDDING'); } } });
  writeFileSync(join(root, 'case-result.json'), JSON.stringify({ scope: 'SYNTHETIC_TRANSPORT_AND_COUNTER_ONLY', ...result, bodies, grantStates, embeddings }, null, 2));
  assert.equal(instances.length, 1); assert.equal(instances[0]!.snapshot().live.actualPending, false);
  return { ...result, bodies, grantStates, embeddings };
}

test('native pilot shows one quoted invitation; REST ends the case before any target or inbox consumption', async t => {
  const result = await nativeCase(t, ctx(904), [decision('REST')], 'INVITATION_PILOT_3_V1');
  assert.equal(result.bodies.length, 1); assert.equal(result.stop, false);
  assert.equal(result.trace.outcome, 'NOT_RUN'); assert.equal(result.trace.reason, 'BOOTSTRAP_DID_NOT_ENTER');
  assert.equal(result.trace.requestId, null); assert.equal(result.trace.inputIdentity, null);
  const messages = result.bodies[0]!.messages, original = JSON.parse(fixtureText(messages[1]!.content));
  assert.equal(original.mode, 'AWAY'); assert.equal(original.input, null);
  const memory = JSON.parse(fixtureText(messages.find(m => m.role === 'user' && fixtureText(m.content).includes('published-working-memory-for-live-choice'))!.content));
  assert.equal(memory.selectedBy, 'host'); assert.equal(memory.slots.openQuestion.statement, EVAL_INVITATION_TEXT);
  assert.equal(memory.slots.openQuestion.basis, 'quotation'); assert.equal(memory.slots.goal, null);
  assert.equal(memory.slots.adoptedConclusion, null);
  const pilot = deriveInvitationPilot([result.trace]);
  assert.equal(pilot.participation.rested, 1); assert.equal(pilot.target.returned, 0);
  assert.equal(pilot.cases[0]!.invitationInPreparedBody, true); assert.equal(pilot.cases[0]!.cost.calls, 1);
  assert.deepEqual(pilot.cases[0]!.send, { gate: 'PASSED', postInvocationCount: 1, settlement: 'OBSERVED' });
  assert.equal(pilot.cases[0]!.cost.totalTokens, 26); assert.equal(pilot.cases[0]!.targetCost.calls, null);
  assert.equal(pilot.cases[0]!.totalCallsConsumed, 1);
});

test('a prepared invitation with a rejected final gate records zero POST and no returned model text', async t => {
  const result = await nativeCase(t, scenario(910), [decision('REST')], 'INVITATION_PILOT_3_V1');
  const requestId = 'synthetic-fresh-zero-post-probe';
  const payload = fixtureText(result.bodies[0]!.messages.find(m => m.role === 'user' && fixtureText(m.content).includes('published-working-memory-for-live-choice'))!.content);
  const messages = buildPublishedMemoryLiveChoiceMessages({ cycleId: requestId, mode: 'AWAY', input: null }, { payload, nonempty: true });
  let posts = 0;
  const { port } = createRawTextHttpPortWithDiagnostics(parseEvalConfig(configuration()).operator.http, {
    fetch: (async () => { posts++; throw new Error('UNEXPECTED_POST_AFTER_REJECTED_GATE'); }) as typeof fetch,
  });
  const pending = port.generate({ requestId, messages, signal: new AbortController().signal, validateBeforeSend: () => false });
  await assert.rejects(pending, /RAW_TEXT_SEND_DENIED/u);
  const raw = readRawTextRequestObservation(port, pending); assert(raw);
  assert.equal(posts, 0); assert.equal(raw.sendGate, 'REJECTED'); assert.equal(raw.postInvocationCount, 0);
  assert(raw.actualBodyUtf8?.includes(EVAL_INVITATION_TEXT)); assert.equal(raw.returnedContentUtf8Sha256, null);
  // A projection fixture around the real Raw observation, not a fabricated accepted Host transition.
  const projection = copy(result.trace);
  projection.participation = { requestId, invitationSha256: hash(EVAL_INVITATION_TEXT), elapsedMonotonicMs: null, totalCallsConsumed: null };
  projection.bootstrap = { ...projection.bootstrap!, nativeRequestId: requestId,
    nativeResult: { kind: 'UNKNOWN', cycleId: requestId, code: 'RAW_FAILURE' }, raw,
    callsConsumedBefore: null, callsConsumedAfter: null };
  const summary = deriveInvitationPilot([projection]).cases[0]!;
  assert.equal(summary.invitationInPreparedBody, true);
  assert.deepEqual(summary.send, { gate: 'REJECTED', postInvocationCount: 0, settlement: 'OBSERVED' });
  assert.equal(summary.modelReturned, false); assert.equal(Object.hasOwn(summary, 'invitationVisible'), false);
  const root = mkdtempSync(join(tmpdir(), 'invitation-zero-post-'));
  writeFileSync(join(root, 'raw-observation.json'), JSON.stringify({ scope: 'RAW_SEND_GATE_NEGATIVE_CONTROL', raw, summary }, null, 2));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
});

test('native ENTER removes invitation grant after settlement, then one target uses the original TLS inbox and ACK', async t => {
  const result = await nativeCase(t, ctx(905), [decision('ENTER'), cognitiveReply()], 'INVITATION_PILOT_3_V1');
  assert.equal(result.bodies.length, 2); assert.equal(result.stop, false);
  assert.equal(result.trace.outcome, 'RETURNED'); assert.equal(result.trace.native?.option, 'SPEAK');
  assert.equal(result.trace.publicReceipt?.observedText, 'Synthetic pilot target reply.');
  assert.equal(result.trace.publicReceipt?.clientAck, true); assert.equal(result.trace.publicReceipt?.reconcileKind, 'ACKNOWLEDGED');
  assert.notEqual(result.trace.inputIdentity, null);
  assert.equal(result.grantStates.length, 2);
  assert.equal(result.grantStates[1]!.live.state, 'PARTICIPATING');
  assert.equal(result.grantStates[1]!.live.actualPending, false); assert.equal(result.grantStates[1]!.live.callsConsumed, 1);
  const memory = JSON.parse(fixtureText(result.bodies[0]!.messages.find(m => fixtureText(m.content).includes('published-working-memory-for-live-choice') && m.role === 'user')!.content));
  const target = JSON.stringify(result.bodies[1]!.messages);
  assert(target.includes(ctx(905).turns.at(-1)!.text));
  assert(!target.includes(EVAL_INVITATION_TEXT)); assert(!target.includes(memory.slots.openQuestion.ref.id));
  assert.equal(result.embeddings, 0);
  const pilot = deriveInvitationPilot([result.trace]);
  assert.deepEqual(pilot.target.conditionalOnEnter, { denominator: 1, returned: 1 });
  assert.equal(pilot.cases[0]!.cost.calls, 1); assert.equal(pilot.cases[0]!.targetCost.calls, 1);
  assert.equal(pilot.cases[0]!.totalCallsConsumed, 2);
  const mixed = deriveInvitationPilot([result.trace, trace(scenario(908)), trace(timeline(909))]);
  assert.deepEqual(mixed.target, { planned: 3, attempted: 1, returned: 1, conditionalOnEnter: { denominator: 1, returned: 1 } });
  assert.equal(mixed.qualityAcceptance, 'NOT_EVALUATED'); assert.equal(mixed.formalTimelineAuc, 'NOT_EVALUABLE');
});

test('malformed or failed bootstrap remains UNKNOWN with one call and no retry or fallback', async t => {
  for (const [name, answer] of [['malformed', 'not-json'], ['transport', new Error('SYNTHETIC_FAILURE')]] as const) {
    await t.test(name, async child => {
      const result = await nativeCase(child, scenario(906), [answer], 'INVITATION_PILOT_3_V1');
      assert.equal(result.bodies.length, 1); assert.equal(result.stop, true); assert.equal(result.trace.outcome, 'UNKNOWN');
      assert.equal(result.trace.requestId, null); assert.equal(result.trace.inputIdentity, null);
      assert.equal(deriveInvitationPilot([result.trace]).participation.unknown, 1);
    });
  }
});

test('omitted profile retains the exact empty bootstrap messages and original target behavior', async t => {
  const result = await nativeCase(t, ctx(907), [decision('ENTER'), cognitiveReply()]);
  const actual = result.bodies[0]!.messages, first = JSON.parse(fixtureText(actual[1]!.content));
  const payload = JSON.stringify({ version: 1, purpose: 'published-working-memory-for-live-choice', selectedBy: 'host', slots: emptySlots() });
  assert.deepEqual(actual, buildPublishedMemoryLiveChoiceMessages({ cycleId: first.cycleId, mode: 'AWAY', input: null }, { payload, nonempty: false }));
  assert.equal(result.bodies.length, 2); assert.equal(result.trace.outcome, 'RETURNED');
  assert.equal(Object.hasOwn(result.trace, 'participation'), false); assert.equal(result.grantStates.length, 0);
});

test('unpublished or revoked invitation cannot become a selected published reference or trigger Raw', async t => {
  for (const fault of ['unpublished', 'revoked'] as const) await t.test(fault, async child => {
    const root = tempRoot(), memory = admission(), raw = scriptedRaw(), launch = launcher(child);
    child.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root); child.after(() => memory.close()); provision(root);
    const config = configFor({ root, keys: generateKeySet(), memory, raw: raw.raw, port: await freePort(), scopeId: null, mode: 'create' });
    const instance = await launch({ ...config, quotation: { ...config.quotation,
      permissions: { ...config.quotation.permissions, publishQuote: fault !== 'unpublished' } } });
    let source: ReturnType<TextInstance['admitSelected']> | null = null;
    const observed: TextInstance = { ...instance,
      admitSelected(input) { source = instance.admitSelected(input); return source; },
      approveQuote(input) {
        const receipt = instance.approveQuote(input);
        if (fault === 'revoked') instance.revokeSource({ nativeId: input.nativeId, sourceRef: source! });
        return receipt;
      } };
    assert.throws(() => selectEvalInvitation(observed, 'synthetic-invitation-fault'));
    assert.equal(raw.calls.length, 0);
  });
});
