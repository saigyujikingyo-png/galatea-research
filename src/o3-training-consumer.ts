/** One bounded Core -> original owner -> merged O3 serving artifact chain.
 * No transport, scheduler, model execution, lease renewal, or automatic recovery lives here. */
import { types } from 'node:util';
import { isAbsolute } from 'node:path';
import { MemoryStore } from './store.ts';
import type { Job, RunTicket, SourceRef } from './contracts.ts';
import { TrainingJournal } from './training-journal.ts';
import { tjId } from './training-journal-format.ts';
import type { NativeTrainingMode, TrainingEvent } from './training-journal-format.ts';
import { LEGACY_O3_NEMOTRON_BASE } from './training-artifact-version.ts';
import { canonical, frozenCopy } from './curation-types.ts';
import type { Frozen } from './curation-types.ts';
import { traceDigest } from './memory-trace.ts';
import type { ReplayKLRecipe } from './sleep-replay-core.ts';
import { copyJson, digest, fields, integer, list, oneOf, text } from './wf1-json.ts';
import type { MemoryTraceLearning, MemoryTraceMaterialHandle, MemoryTraceLearningMaterial,
  MemoryTraceLearningRow } from './memory-trace-learning.ts';
import { isMemoryTraceLearningForStore } from './memory-trace-learning.ts';

export type O3Recipe = Readonly<{
  modelId: string; baseDigest: string; tokenizerDigest: string; templateDigest: string; labelsRecipeDigest: string;
  trainingConfigDigest: string; mergeRecipeDigest: string; servingRecipeDigest: string;
  /** Frozen exact names, not a supplied count or an old 112-module shorthand. */
  coveredModules: readonly string[];
}>;
export type O3EvaluationPolicy = Readonly<{ id: string;
  /** Integer-valued metrics with explicit units (e.g. micro-nats/token). */
  gates: readonly Readonly<{ name: string; unit: string; comparison: 'AT_MOST'|'AT_LEAST'; threshold: number }>[] }>;
/** maximumTrainTokens bounds actual attended tokens, including repeated whole-row uses. */
export type O3Budget = Readonly<{ plannedSteps: number; maximumTrainTokens: number; durationMs: number; routeTimeoutMs: number }>;
export type O3TokenizedRow = Readonly<{
  mode: NativeTrainingMode; ownerId: string; rowId: string; memoryRef: Readonly<SourceRef>; textSha256: string;
  tokenizerDigest: string; templateDigest: string; labelsRecipeDigest: string;
  tokenIds: readonly number[]; attentionMask: readonly number[]; lossMask: readonly number[];
  tokenIdsDigest: string; attentionMaskDigest: string; lossMaskDigest: string;
  attendedTokenCost: number; lossTokenCount: number; rowDigest: string;
}>;
export type O3ReplayBinding = Readonly<{ rows: readonly O3TokenizedRow[];
  selectionDatasetDigest: string; selectionConfigDigest: string; kl: ReplayKLRecipe }>;
/** KL is evaluated at exactly the loss-mask positions, with a fixed pre-sleep reference.
 * Receipts are trusted-owner declarations of actual uses, never proof from a digest alone. */
export type O3ReplayConsumption = Readonly<{ replayDigest: string; klRecipeDigest: string;
  rows: readonly Readonly<{ rowId: string; rowDigest: string; tokenIdsDigest: string;
    attentionMaskDigest: string; lossMaskDigest: string; uses: number }>[];
  attendedTokens: number; lossTokens: number; klPositions: number }>;
export type O3Task = Frozen<{
  version: 1; mode: NativeTrainingMode; ownerId: string; runId: string; attemptId: string; job: Job;
  materialDigest: string; trainDigest: string; evalDigest: string; parentServingDigest: string;
  recipe: O3Recipe; recipeDigest: string; evaluationPolicyDigest: string; budget: O3Budget;
  replay: O3ReplayBinding; replayDigest: string; klRecipeDigest: string;
  approvedTrainingRoot: string; train: MemoryTraceLearningRow[]; taskDigest: string;
}>;
export type O3Product = Readonly<{
  kind: 'O3_MERGED_BF16'; taskDigest: string; recipeDigest: string; materialDigest: string;
  parentServingDigest: string; baseDigest: string; modelId: string; tokenizerDigest: string;
  checkpointDigest: string; adapterWeightsDigest: string; mergedWeightsDigest: string;
  optimizerDigest: string; rngDigest: string; dataPositionDigest: string;
  tokenIdsDigest: string; labelsDigest: string; trainingRows: number; trainingTokens: number;
  replayConsumption: O3ReplayConsumption;
  completedSteps: number; coveredModules: readonly string[]; runtimeAdapter: null;
}>;
type OwnerIdentity = Readonly<{ ownerId: string; operationId: string; taskDigest: string }>;
export type O3OwnerResult = OwnerIdentity & Readonly<{
  outcome: 'COMPLETED'|'FAILED'|'ABORTED'|'UNKNOWN'; product: O3Product|null;
}>;
export type O3OwnerOperation = Readonly<{
  operationId: string; started: Promise<OwnerIdentity>; result: Promise<O3OwnerResult>;
  settled: Promise<OwnerIdentity & { status: 'PHYSICALLY_SETTLED'; receiptDigest: string }>;
  cancel(): void;
}>;
/** Result/ACK is not physical settlement. Even a rejected result retains its original
 * physical hold until this separately bound settlement arrives; cancellation is once.
 * operationId is unique across this task's train/check/route operations. */
export type O3OwnerStage<T> = Readonly<{ operationId: string; result: Promise<T & OwnerIdentity>;
  settled: Promise<OwnerIdentity & { status: 'PHYSICALLY_SETTLED'; receiptDigest: string }>; cancel(): void }>;
export type O3Route = Readonly<{ ownerId: string; routeId: string; revision: number; artifactDigest: string }>;
export type O3OwnerPort = Readonly<{
  mode: NativeTrainingMode; ownerId: string;
  submit(task: O3Task): O3OwnerOperation;
  verifyArtifact(input: Readonly<{ task: O3Task; product: O3Product; artifactDigest: string }>): O3OwnerStage<Readonly<{
    ownerId: string; taskDigest: string; artifactDigest: string; mergedWeightsDigest: string;
    result: 'PASS'|'FAIL'|'UNKNOWN'; receiptDigest: string;
  }>>;
  /** Called only after the original operation completed AND physically settled. */
  evaluate(input: Readonly<{ taskDigest: string; artifactDigest: string; policy: O3EvaluationPolicy;
    evaluationPolicyDigest: string; evalDigest: string; rows: readonly MemoryTraceLearningRow[] }>): O3OwnerStage<Readonly<{
      ownerId: string; taskDigest: string; artifactDigest: string; evaluationPolicyDigest: string; evalDigest: string;
      metrics: readonly Readonly<{ name: string; unit: string; value: number }>[]; receiptDigest: string;
  }>>;
  observeRoute(input: Readonly<{ taskDigest: string; challenge: string }>): O3OwnerStage<Readonly<{ challenge: string; route: O3Route }>>;
  /** Owner-side compare-and-switch. A thrown/lost ACK is UNKNOWN, never a refund. */
  switchRoute(input: Readonly<{ taskDigest: string; challenge: string; expected: O3Route; targetArtifactDigest: string }>):
    O3OwnerStage<Readonly<{ challenge: string; route: O3Route }>>;
}>;
export type O3ServingBinding = Readonly<{ run: RunTicket; artifactDigest: string; route: O3Route; modelId: string; baseDigest: string;
  trainingRoots: readonly SourceRef[]; holdoutRoots: readonly SourceRef[];
  /** The exact original registration, including its inherited source closure. */
  registration: Readonly<{ job: Frozen<Job>; leaseToken: string; manifest: { sha256: string; implementation: string } }>;
}>;
export type O3Authorization = (request: Readonly<{ mode: NativeTrainingMode; phase: 'TRAIN'|'REGISTER'|'ACTIVATE'|'ROLLBACK';
  taskDigest: string; materialDigest: string; run: RunTicket; sourceRefs: readonly SourceRef[];
  targetArtifactDigest: string|null; approvedTrainingRoot: string }>) => boolean;
declare const preparedBrand: unique symbol, attemptBrand: unique symbol, candidateBrand: unique symbol, activationBrand: unique symbol;
export type O3Prepared = Readonly<{ [preparedBrand]: true; task: O3Task }>;
export type O3Attempt = Readonly<{ [attemptBrand]: true; taskDigest: string }>;
export type O3Candidate = Readonly<{ [candidateBrand]: true; artifactDigest: string; artifactId: string; mode: NativeTrainingMode }>;
export type O3Activation = Readonly<{ [activationBrand]: true; run: RunTicket; artifactDigest: string; mode: NativeTrainingMode;
  servingBinding: O3ServingBinding }>;
export type O3State = 'PREPARED'|'SUBMITTED'|'RUNNING'|'RESULT_RECORDED'|'VERIFYING'|'REGISTERED'|
  'ACTIVATING'|'ACTIVE'|'ROLLING_BACK'|'ROLLED_BACK'|'REJECTED'|'FAILED'|'CANCELLED'|'UNKNOWN';
export type O3TrainingConsumer = Readonly<{
  prepare(input: Readonly<{ materialHandle: MemoryTraceMaterialHandle; expectedRun: RunTicket;
    runId: string; attemptId: string; approvedTrainingRoot: string; recipe: O3Recipe;
    evaluationPolicy: O3EvaluationPolicy; budget: O3Budget; replay: O3ReplayBinding }>): O3Prepared;
  runOnce(prepared: O3Prepared): O3Attempt;
  status(attempt: O3Attempt): Readonly<{ state: O3State; mode: NativeTrainingMode; physical: 'NOT_SUBMITTED'|'HELD'|'SETTLED';
    cancelRequested: boolean; realTrainingPerformed: false|'UNKNOWN'|'OWNER_REPORTED'; targetPlatformAcceptance: 'NOT_ESTABLISHED' }>;
  cancel(attempt: O3Attempt): void;
  consumeResult(attempt: O3Attempt): Promise<O3Candidate|null>;
  activate(candidate: O3Candidate): Promise<O3Activation>;
  rollback(activation: O3Activation): Promise<Readonly<{ status: 'ROLLED_BACK'; run: RunTicket }>|Readonly<{ status: 'UNAVAILABLE' }>>;
}>;
const native = Object.freeze({ run: MemoryStore.prototype.validateRun, begin: MemoryStore.prototype.beginJob,
  lease: MemoryStore.prototype.claimLease, checkLease: MemoryStore.prototype.validateTrainingJobLease,
  register: MemoryStore.prototype.registerArtifact, activate: MemoryStore.prototype.activateArtifact,
  abandon: MemoryStore.prototype.abandonJob });
const owners = new WeakMap<MemoryStore, Set<string>>();
function require(ok: unknown, code: string): asserts ok { if (!ok) throw new Error('O3_' + code); }
function data<T>(value: unknown): T { return frozenCopy<unknown>(copyJson(value)) as T; }
const same = (a: unknown, b: unknown) => canonical(a) === canonical(b);
function copyRun(value: unknown): RunTicket {
  const r = fields(copyJson(value), ['id','generation','consentRevision','runtimeEpoch','artifactId']);
  return { id: text(r.id, 128), generation: integer(r.generation), consentRevision: integer(r.consentRevision),
    runtimeEpoch: integer(r.runtimeEpoch), artifactId: r.artifactId === null ? null : text(r.artifactId, 128) };
}
function modules(value: unknown): string[] {
  const names = list(value, 272, 272).map(n => text(n, 256));
  require(new Set(names).size === 272, 'COVERAGE'); return names;
}
function copyRecipe(value: unknown, mode: NativeTrainingMode): O3Recipe {
  const r = fields(copyJson(value), ['modelId','baseDigest','tokenizerDigest','templateDigest','labelsRecipeDigest',
    'trainingConfigDigest','mergeRecipeDigest','servingRecipeDigest','coveredModules']);
  const modelId = text(r.modelId, 256);
  // The original O3 owner attests its 272-module Nemotron recipe.
  require(mode === 'NATIVE_OWNER' ? modelId === LEGACY_O3_NEMOTRON_BASE : modelId.startsWith('synthetic:'), 'BASE_IDENTITY');
  return frozenCopy({ modelId, baseDigest: digest(r.baseDigest), tokenizerDigest: digest(r.tokenizerDigest),
    templateDigest: digest(r.templateDigest), labelsRecipeDigest: digest(r.labelsRecipeDigest),
    trainingConfigDigest: digest(r.trainingConfigDigest), mergeRecipeDigest: digest(r.mergeRecipeDigest),
    servingRecipeDigest: digest(r.servingRecipeDigest), coveredModules: modules(r.coveredModules) });
}
function copyPolicy(value: unknown): O3EvaluationPolicy {
  const p = fields(copyJson(value), ['id','gates']);
  const gates = list(p.gates, 16, 1).map(raw => { const g = fields(raw, ['name','unit','comparison','threshold']);
    return { name: tjId(g.name), unit: text(g.unit, 32), comparison: oneOf(g.comparison, ['AT_MOST','AT_LEAST'] as const),
      threshold: integer(g.threshold, -Number.MAX_SAFE_INTEGER) }; });
  require(new Set(gates.map(g => g.name)).size === gates.length, 'EVALUATION_POLICY'); return frozenCopy({ id: tjId(p.id), gates });
}
function copyBudget(value: unknown): O3Budget {
  const b = fields(copyJson(value), ['plannedSteps','maximumTrainTokens','durationMs','routeTimeoutMs']);
  return { plannedSteps: integer(b.plannedSteps, 1), maximumTrainTokens: integer(b.maximumTrainTokens, 1),
    durationMs: integer(b.durationMs, 1, 86400000), routeTimeoutMs: integer(b.routeTimeoutMs, 1, 60000) };
}
/** The tokenizer is an explicitly trusted owner. Core freezes the actual supplied arrays
 * and derives cost/digests itself; this function does not verify the tokenizer algorithm.
 * The returned frozen arrays are sent unchanged in task.replay, not replaced after selection. */
export function bindO3TokenizedRow(input: Readonly<{ mode: NativeTrainingMode; ownerId: string; row: MemoryTraceLearningRow;
  tokenizerDigest: string; templateDigest: string; labelsRecipeDigest: string;
  tokenIds: readonly number[]; attentionMask: readonly number[]; lossMask: readonly number[] }>): O3TokenizedRow {
  const r = fields(copyJson(input), ['mode','ownerId','row','tokenizerDigest','templateDigest','labelsRecipeDigest',
    'tokenIds','attentionMask','lossMask']);
  const row = fields(r.row, ['memoryRef','rootEventRefs','groupId','text','textSha256','traceSha256','language',
    'semanticKind','qualification','acquiredAtMs','split']);
  require(row.split === 'train' && row.qualification === 'MODEL_CLAIMS_NOT_VERIFIED', 'TOKEN_ROW');
  const ref = fields(row.memoryRef, ['id','revision']);
  const memoryRef = { id: text(ref.id, 128), revision: integer(ref.revision, 1) }, textSha256 = digest(row.textSha256);
  const tokenIds = list(r.tokenIds, 4096, 1).map(token => integer(token, 0, 0x7fffffff));
  const attentionMask = list(r.attentionMask, 4096, 1).map(bit => integer(bit, 0, 1));
  const lossMask = list(r.lossMask, 4096, 1).map(bit => integer(bit, 0, 1));
  require(tokenIds.length === attentionMask.length && tokenIds.length === lossMask.length, 'TOKEN_SHAPE');
  require(lossMask.every((bit, i) => bit <= attentionMask[i]!) && lossMask[0] === 0, 'LOSS_MASK');
  const attendedTokenCost = attentionMask.reduce((n, bit) => n + bit, 0), lossTokenCount = lossMask.reduce((n, bit) => n + bit, 0);
  require(attendedTokenCost > 0 && lossTokenCount > 0, 'LOSS_MASK');
  const descriptor = { mode: oneOf(r.mode, ['NATIVE_OWNER','OWNER_PORT_FIXTURE'] as const), ownerId: tjId(r.ownerId),
    rowId: traceDigest(['o3-row-id-v1', memoryRef, textSha256]), memoryRef, textSha256,
    tokenizerDigest: digest(r.tokenizerDigest), templateDigest: digest(r.templateDigest), labelsRecipeDigest: digest(r.labelsRecipeDigest),
    tokenIdsDigest: traceDigest(tokenIds), attentionMaskDigest: traceDigest(attentionMask), lossMaskDigest: traceDigest(lossMask),
    attendedTokenCost, lossTokenCount };
  return frozenCopy({ ...descriptor, tokenIds, attentionMask, lossMask, rowDigest: traceDigest(['o3-tokenized-row-v1', descriptor]) });
}
function copyKL(value: unknown): ReplayKLRecipe {
  const k = fields(value, ['direction','referenceVersionDigest','temperature','coefficient']);
  require(k.direction === 'PRE_SLEEP_TO_CANDIDATE' && typeof k.temperature === 'number' && Number.isFinite(k.temperature)
    && k.temperature >= 0.05 && k.temperature <= 100 && typeof k.coefficient === 'number' && Number.isFinite(k.coefficient)
    && k.coefficient >= 0 && k.coefficient <= 100, 'KL_RECIPE');
  return frozenCopy({ direction: k.direction, referenceVersionDigest: digest(k.referenceVersionDigest),
    temperature: k.temperature, coefficient: k.coefficient });
}
function rowList(value: unknown): unknown[] {
  require(value && typeof value === 'object' && !types.isProxy(value) && Array.isArray(value)
    && Object.getPrototypeOf(value) === Array.prototype, 'REPLAY_ROWS');
  const descriptors = Object.getOwnPropertyDescriptors(value as object), size = integer(descriptors.length!.value, 1, 32);
  require(Reflect.ownKeys(descriptors).length === size + 1, 'REPLAY_ROWS');
  return Array.from({ length: size }, (_, i) => { const d = descriptors[String(i)];
    require(d && 'value' in d && d.enumerable, 'REPLAY_ROWS'); return d.value as unknown; });
}
function copyReplay(value: unknown, material: MemoryTraceLearningMaterial, recipe: O3Recipe,
  mode: NativeTrainingMode, ownerId: string, parent: string, budget: O3Budget): O3ReplayBinding {
  // KL may contain finite fractions. Copy it separately from the integer-only WF codec.
  const b = fields(value, ['rows','selectionDatasetDigest','selectionConfigDigest','kl']);
  const rows = rowList(b.rows).map(value => {
    const r = fields(copyJson(value), ['mode','ownerId','rowId','memoryRef','textSha256','tokenizerDigest','templateDigest','labelsRecipeDigest',
      'tokenIds','attentionMask','lossMask','tokenIdsDigest','attentionMaskDigest','lossMaskDigest','attendedTokenCost','lossTokenCount','rowDigest']);
    const row = material.train.find(row => same(row.memoryRef, r.memoryRef)); require(row, 'REPLAY_ROW');
    const bound = bindO3TokenizedRow({ mode, ownerId, row, tokenizerDigest: recipe.tokenizerDigest,
      templateDigest: recipe.templateDigest, labelsRecipeDigest: recipe.labelsRecipeDigest,
      tokenIds: r.tokenIds as number[], attentionMask: r.attentionMask as number[], lossMask: r.lossMask as number[] });
    require(same(bound, r), 'REPLAY_BINDING'); return bound;
  });
  require(rows.length === material.train.length && new Set(rows.map(row => row.rowId)).size === rows.length, 'REPLAY_ROWS');
  require(rows.reduce((sum, row) => sum + row.attendedTokenCost, 0) <= budget.maximumTrainTokens, 'TOKEN_BUDGET');
  const kl = copyKL(b.kl); require(kl.referenceVersionDigest === parent, 'KL_REFERENCE');
  return frozenCopy({ rows, selectionDatasetDigest: digest(b.selectionDatasetDigest), selectionConfigDigest: digest(b.selectionConfigDigest), kl });
}
function checkConsumption(value: unknown, task: O3Task): O3ReplayConsumption {
  const c = fields(value, ['replayDigest','klRecipeDigest','rows','attendedTokens','lossTokens','klPositions']);
  require(c.replayDigest === task.replayDigest && c.klRecipeDigest === task.klRecipeDigest, 'CONSUMPTION_BINDING');
  let attended = 0, loss = 0, uses = 0;
  const rows = list(c.rows, 32, 1).map(value => { const row = fields(value,
    ['rowId','rowDigest','tokenIdsDigest','attentionMaskDigest','lossMaskDigest','uses']);
    const expected = task.replay.rows.find(r => r.rowId === row.rowId); require(expected, 'CONSUMPTION_ROW');
    for (const name of ['rowDigest','tokenIdsDigest','attentionMaskDigest','lossMaskDigest'] as const)
      require(row[name] === expected[name], 'CONSUMPTION_BINDING');
    const count = integer(row.uses, 1, task.budget.maximumTrainTokens);
    attended = integer(attended + expected.attendedTokenCost * count); loss = integer(loss + expected.lossTokenCount * count);
    uses = integer(uses + count); return { rowId: expected.rowId, rowDigest: expected.rowDigest,
      tokenIdsDigest: expected.tokenIdsDigest, attentionMaskDigest: expected.attentionMaskDigest, lossMaskDigest: expected.lossMaskDigest, uses: count };
  });
  require(rows.length === task.replay.rows.length && new Set(rows.map(row => row.rowId)).size === rows.length
    && uses >= task.budget.plannedSteps, 'CONSUMPTION_ROWS');
  require(integer(c.attendedTokens, 1, task.budget.maximumTrainTokens) === attended && integer(c.lossTokens, 1) === loss
    && integer(c.klPositions) === (task.replay.kl.coefficient > 0 ? loss : 0), 'CONSUMPTION_TOTALS');
  return frozenCopy({ replayDigest: task.replayDigest, klRecipeDigest: task.klRecipeDigest, rows,
    attendedTokens: attended, lossTokens: loss, klPositions: c.klPositions as number });
}
function copyProduct(raw: unknown, task: O3Task): O3Product {
  const p = fields(copyJson(raw), ['kind','taskDigest','recipeDigest','materialDigest','parentServingDigest','baseDigest','modelId',
    'tokenizerDigest','checkpointDigest','adapterWeightsDigest','mergedWeightsDigest','optimizerDigest','rngDigest','dataPositionDigest',
    'tokenIdsDigest','labelsDigest','trainingRows','trainingTokens','completedSteps','coveredModules','runtimeAdapter','replayConsumption']);
  require(p.kind === 'O3_MERGED_BF16' && p.runtimeAdapter === null, 'PRODUCT_KIND');
  for (const name of ['taskDigest','recipeDigest','materialDigest','parentServingDigest','baseDigest','tokenizerDigest',
    'checkpointDigest','adapterWeightsDigest','mergedWeightsDigest','optimizerDigest','rngDigest','dataPositionDigest','tokenIdsDigest','labelsDigest']) digest(p[name]);
  require(p.taskDigest === task.taskDigest && p.recipeDigest === task.recipeDigest && p.materialDigest === task.materialDigest
    && p.parentServingDigest === task.parentServingDigest && p.baseDigest === task.recipe.baseDigest
    && p.modelId === task.recipe.modelId && p.tokenizerDigest === task.recipe.tokenizerDigest, 'PRODUCT_BINDING');
  require(integer(p.trainingRows, 1) === task.train.length && integer(p.completedSteps, 1) === task.budget.plannedSteps,
    'UPDATE_OR_ROW_COUNT');
  const consumption = checkConsumption(p.replayConsumption, task);
  require(integer(p.trainingTokens, 1, task.budget.maximumTrainTokens) === consumption.attendedTokens
    && p.tokenIdsDigest === traceDigest(task.replay.rows.map(row => row.tokenIdsDigest))
    && p.labelsDigest === traceDigest(task.replay.rows.map(row => ({ tokenIdsDigest: row.tokenIdsDigest, lossMaskDigest: row.lossMaskDigest }))), 'CONSUMPTION_TOTALS');
  require(same(modules(p.coveredModules), task.recipe.coveredModules), 'COVERAGE');
  return data<O3Product>(p);
}
function copyRoute(value: unknown, ownerId: string): O3Route {
  const r = fields(copyJson(value), ['ownerId','routeId','revision','artifactDigest']);
  require(r.ownerId === ownerId, 'ROUTE_OWNER');
  return frozenCopy({ ownerId, routeId: tjId(r.routeId), revision: integer(r.revision), artifactDigest: digest(r.artifactDigest) });
}
type Stage = { kind: 'VERIFY'|'EVALUATE'|'OBSERVE_ROUTE'|'SWITCH_ROUTE'; operationId: string|null;
  settled: boolean; cancelRequested: boolean; cancel: (() => void)|null };
type Record = { prepared: O3Prepared; attempt: O3Attempt; materialHandle: MemoryTraceMaterialHandle;
  material: MemoryTraceLearningMaterial; policy: O3EvaluationPolicy; run: RunTicket; state: O3State;
  operation: O3OwnerOperation|null; started: boolean; result: O3OwnerResult|null; settled: boolean;
  stopRecorded: boolean;
  stages: Stage[];
  cancelRequested: boolean; sequence: number; terminal: boolean; deadline: number; timer: ReturnType<typeof setTimeout>|null;
  stop: Promise<never>; rejectStop(error: Error): void; consume: Promise<O3Candidate|null>|null;
  candidate: O3Candidate|null; product: O3Product|null; manifest: {sha256:string;implementation:string}|null;
  leaseToken: string|null; route: O3Route|null; activation: O3Activation|null; rollbackConsumed: boolean };

/** Trusted local ports, not a sandbox for callback code. The Host serializes ALL Store
 * activation writes in this scope; Store has no expected-run CAS. Its trusted aroundAccess
 * must execute the native body once, return its original value, and not mutate/reenter Store
 * after that body: curationSnapshot/validateRun lack a callback-free tail proof. The short
 * publication lease DOES use the existing native validateTrainingJobLease tail proof.
 * A new consumer cannot adopt or replay any nonempty journal. Explicit reconciliation is
 * outside this one-attempt slice, and must never create another submit opportunity. */
export function createO3TrainingConsumer(options: Readonly<{ store: MemoryStore; journal: TrainingJournal;
  materials: MemoryTraceLearning; owner: O3OwnerPort; authorization: O3Authorization;
  initialServingBinding: O3ServingBinding|null; clock: () => number }>): O3TrainingConsumer {
  const { store, journal, materials, owner, authorization, clock } = options;
  require(!types.isProxy(store) && store instanceof MemoryStore && !types.isProxy(journal) && journal instanceof TrainingJournal, 'OWNERS');
  require(isMemoryTraceLearningForStore(materials, store), 'MATERIAL_OWNER');
  const revalidateMaterial = materials.revalidate.bind(materials);
  const port = fields(owner, ['mode','ownerId','submit','verifyArtifact','evaluate','observeRoute','switchRoute']);
  const mode = oneOf(port.mode, ['NATIVE_OWNER','OWNER_PORT_FIXTURE'] as const), ownerId = tjId(port.ownerId);
  for (const name of ['submit','verifyArtifact','evaluate','observeRoute','switchRoute']) require(typeof port[name] === 'function', 'PORT');
  require(typeof authorization === 'function' && typeof clock === 'function', 'PORT');
  // Capture functions once; later property replacement cannot change the original owner.
  const submit = owner.submit.bind(owner), verify = owner.verifyArtifact.bind(owner), evaluate = owner.evaluate.bind(owner);
  const observe = owner.observeRoute.bind(owner), switchRoute = owner.switchRoute.bind(owner);
  const initial = options.initialServingBinding === null ? null : data<O3ServingBinding>(options.initialServingBinding);
  if (initial) { copyRun(initial.run); digest(initial.artifactDigest); copyRoute(initial.route, ownerId);
    require(initial.run.artifactId !== null, 'INITIAL_BINDING'); }
  const originalStatus = journal.status();
  require(originalStatus.recovery === 'COMPLETE', 'JOURNAL_RECOVERY');
  let events = originalStatus.events, record: Record|null = null, busy = false, lastTime = -1, challenge = 0;
  const recoveryUnknown = events !== 0;
  function now(): number { const n = integer(clock()); require(n >= lastTime, 'CLOCK_ROLLBACK'); lastTime = n; return n; }
  function exclusive<T>(fn: () => T): T { require(!busy, 'REENTRANT'); busy = true; try { return fn(); } finally { busy = false; } }
  function owned(handle: O3Attempt): Record { require(record && record.attempt === handle, 'ATTEMPT'); return record; }
  function clearTimer(r: Record): void { if (r.timer !== null) { clearTimeout(r.timer); r.timer = null; } }
  function armDeadline(r: Record): void {
    clearTimer(r); r.timer = setTimeout(() => stop(r, 'CANCELLED', 'DEADLINE'), Math.max(1, r.deadline - now()));
  }
  function append(r: Record, kind: TrainingEvent['kind'], payload: unknown): void {
    require(journal.status().events === events, 'JOURNAL_CHANGED');
    const t = r.prepared.task;
    const event = { version: 2, executionMode: mode, datasetOrigin: mode === 'NATIVE_OWNER' ? 'PROCESSED_MEMORY_TRACE' : 'SYNTHETIC',
      runId: t.runId, attemptId: t.attemptId, runnerId: ownerId, jobId: t.job.id, eventId: 'o3-' + (r.sequence + 1),
      sequence: String(r.sequence + 1), kind, data: payload };
    const receipt = journal.append(JSON.stringify(event));
    require(!receipt.duplicate && receipt.sequence === events + 1, 'JOURNAL_CHANGED'); r.sequence++; events++;
  }
  function note(r: Record, kind: string, value: unknown): void {
    append(r, 'NOTE', { relatedEventId: 'o3-1', code: 'LATE_EVIDENCE', text: JSON.stringify({ kind,
      ownerId, operationId: r.operation?.operationId ?? null, taskDigest: r.prepared.task.taskDigest,
      observation: value }) });
  }
  function stop(r: Record, state: 'UNKNOWN'|'FAILED'|'CANCELLED', code: string): void {
    if (['ACTIVE','ROLLED_BACK'].includes(r.state)) return;
    if (r.state !== 'UNKNOWN') r.state = state;
    clearTimer(r); r.rejectStop(new Error('O3_' + code));
    if (!r.terminal && r.sequence > 0) {
      try { append(r, 'TERMINAL', { outcome: state === 'FAILED' && r.started ? 'FAILED' : 'UNKNOWN' }); r.terminal = true; }
      catch { r.state = 'UNKNOWN'; }
    }
    if (!r.stopRecorded && r.sequence > 0) {
      r.stopRecorded = true;
      try { note(r, 'STOP', { state: r.state, code }); } catch { r.state = 'UNKNOWN'; }
    }
    const cancel = r.operation && !r.settled && !r.cancelRequested;
    if (state === 'CANCELLED' || cancel) r.cancelRequested = true;
    if (cancel) { try { r.operation!.cancel(); } catch { r.state = 'UNKNOWN'; } }
    for (const stage of r.stages) if (!stage.settled && !stage.cancelRequested) {
      stage.cancelRequested = true; r.cancelRequested = true;
      if (stage.cancel) try { stage.cancel(); } catch { r.state = 'UNKNOWN'; }
    }
  }
  function active(r: Record, checkDeadline = true): void {
    require(!['UNKNOWN','FAILED','CANCELLED','REJECTED'].includes(r.state), 'ATTEMPT_UNUSABLE');
    if (checkDeadline && now() >= r.deadline) { stop(r, 'CANCELLED', 'DEADLINE'); throw new Error('O3_DEADLINE'); }
  }
  function current(r: Record, run = r.run, deadline = true): void {
    active(r, deadline);
    const observation = journal.observeCurrentness(); require(observation.events === events, 'JOURNAL_CHANGED');
    revalidateMaterial(r.materialHandle, run); native.run.call(store, run);
    require(journal.isCurrentObservation(observation), 'JOURNAL_CHANGED');
  }
  function authorized(r: Record, phase: Parameters<O3Authorization>[0]['phase'], target: string|null, run = r.run): void {
    current(r, run, phase !== 'ROLLBACK');
    require(authorization(frozenCopy({ mode, phase, taskDigest: r.prepared.task.taskDigest, materialDigest: r.material.materialDigest,
      run, sourceRefs: r.prepared.task.job.sourceRefs, targetArtifactDigest: target,
      approvedTrainingRoot: r.prepared.task.approvedTrainingRoot })) === true, 'AUTHORIZATION');
    current(r, run, phase !== 'ROLLBACK');
  }
  function identity(value: unknown, r: Record): OwnerIdentity {
    const i = fields(copyJson(value), ['ownerId','operationId','taskDigest']);
    require(i.ownerId === ownerId && i.operationId === r.operation!.operationId
      && i.taskDigest === r.prepared.task.taskDigest, 'OWNER_IDENTITY'); return i as OwnerIdentity;
  }
  async function limited<T>(r: Record, operation: Promise<T>): Promise<T> { return Promise.race([operation, r.stop]); }
  function ownerStage<T>(r: Record, kind: Stage['kind'], invoke: () => O3OwnerStage<T>): Promise<T & OwnerIdentity> {
    const stage: Stage = { kind, operationId: null, settled: false, cancelRequested: false, cancel: null };
    require(r.stages.length < 6, 'STAGE_ONCE'); r.stages.push(stage); // A thrown submit cannot erase its possible physical hold.
    const original = invoke(), op = fields(original, ['operationId','result','settled','cancel']);
    const operationId = tjId(op.operationId);
    require(operationId !== r.operation?.operationId && !r.stages.some(other => other !== stage && other.operationId === operationId), 'OPERATION_REUSED');
    stage.operationId = operationId;
    require(types.isPromise(op.result) && types.isPromise(op.settled) && typeof op.cancel === 'function', 'OPERATION');
    stage.cancel = (op.cancel as () => void).bind(original);
    if (stage.cancelRequested) try { stage.cancel(); } catch { stop(r, 'UNKNOWN', 'STAGE_CANCEL'); }
    const matches = (value: unknown) => { const v = fields(value, ['ownerId','operationId','taskDigest']);
      require(v.ownerId === ownerId && v.operationId === stage.operationId && v.taskDigest === r.prepared.task.taskDigest, 'OWNER_IDENTITY'); };
    const result = (op.result as Promise<T & OwnerIdentity>).then(value => {
      const copied = copyJson(value) as unknown as T & OwnerIdentity;
      matches({ ownerId: copied.ownerId, operationId: copied.operationId, taskDigest: copied.taskDigest }); return copied;
    });
    const settled = (op.settled as O3OwnerStage<T>['settled']).then(value => {
      exclusive(() => {
        const s = fields(copyJson(value), ['ownerId','operationId','taskDigest','status','receiptDigest']);
        matches({ ownerId: s.ownerId, operationId: s.operationId, taskDigest: s.taskDigest });
        require(s.status === 'PHYSICALLY_SETTLED', 'SETTLEMENT'); digest(s.receiptDigest); stage.settled = true;
        note(r, kind + '_SETTLED', { operationId: stage.operationId, receiptDigest: s.receiptDigest });
      });
    });
    // Keep observing the original settlement even after result rejection or a cancelled race.
    void settled.catch(() => stop(r, 'UNKNOWN', 'STAGE_SETTLEMENT'));
    return Promise.all([result, settled]).then(([answer]) => answer);
  }
  function registration(binding: O3ServingBinding, currentRun: RunTicket): void {
    const implementations = mode === 'NATIVE_OWNER' ? ['o3-base-owner-v1','o3-merged-bf16-owner-v1']
      : ['o3-base-fixture-v1','o3-merged-bf16-fixture-v1'];
    require(binding.run.id === currentRun.id && binding.run.generation === currentRun.generation
      && binding.run.consentRevision === currentRun.consentRevision && binding.registration.job.epoch.id === currentRun.id
      && binding.registration.manifest.sha256 === binding.artifactDigest
      && implementations.includes(binding.registration.manifest.implementation), 'INITIAL_BINDING');
    native.run.call(store, currentRun);
    // At prepare this run names the parent; at rollback it names our child, whose
    // original beginJob inherited every stored parent ref. validateRun validates
    // that complete native ancestry, including TTL, revisions and revocation.
    // receiptSourceWindow also adds the whole active artifact, imposing its smaller
    // retrieval cap even when callers chunk refs; it is not a training source gate.
    const receipt = native.register.call(store, binding.registration.job.epoch, binding.registration.job.id,
      binding.registration.leaseToken, binding.registration.manifest);
    require(receipt.id === binding.run.artifactId && receipt.currentStatus === 'active', 'PREVIOUS_ARTIFACT');
    native.run.call(store, currentRun);
  }
  async function routeCall(r: Record, expected: O3Route|null, target: string|null): Promise<O3Route> {
    require(target === null || expected !== null, 'ROUTE_BINDING');
    const nonce = traceDigest([r.prepared.task.taskDigest, ++challenge, target]);
    let timer: ReturnType<typeof setTimeout>|undefined;
    const timeout = new Promise<never>((_, reject) => { timer = setTimeout(() => reject(new Error('O3_ROUTE_TIMEOUT')),
      r.prepared.task.budget.routeTimeoutMs); });
    try {
      const taskDigest = r.prepared.task.taskDigest;
      const operation = target === null ? ownerStage(r, 'OBSERVE_ROUTE', () => observe({ taskDigest, challenge: nonce }))
        : ownerStage(r, 'SWITCH_ROUTE', () => switchRoute({ taskDigest, challenge: nonce, expected: expected!, targetArtifactDigest: target }));
      const raw = await limited(r, Promise.race([operation, timeout]));
      const answer = fields(copyJson(raw), ['ownerId','operationId','taskDigest','challenge','route']); require(answer.challenge === nonce, 'ROUTE_CHALLENGE');
      const route = copyRoute(answer.route, ownerId);
      require(target === null ? expected === null ? route.artifactDigest === r.prepared.task.parentServingDigest : same(route, expected)
        : route.routeId === expected!.routeId && route.revision > expected!.revision
        && route.artifactDigest === target, 'ROUTE_BINDING'); return route;
    } finally { if (timer !== undefined) clearTimeout(timer); }
  }
  return Object.freeze({
    prepare(input: Parameters<O3TrainingConsumer['prepare']>[0]) {
      return exclusive(() => {
        require(record === null && !recoveryUnknown, 'RECOVERY_OR_ONCE');
        // The material capability is checked by identity before copying only the data envelope.
        const envelope = fields(input, ['materialHandle','expectedRun','runId','attemptId',
          'approvedTrainingRoot','recipe','evaluationPolicy','budget','replay']);
        const materialHandle = envelope.materialHandle as MemoryTraceMaterialHandle;
        const raw = fields(copyJson({ ...envelope, materialHandle: null, replay: null }), ['materialHandle','expectedRun','runId','attemptId',
          'approvedTrainingRoot','recipe','evaluationPolicy','budget','replay']);
        const run = copyRun(raw.expectedRun), material = revalidateMaterial(materialHandle);
        require(same(run, material.authority), 'MATERIAL_RUN');
        require(material.train.length > 0 && material.eval.length > 0, 'TRAIN_AND_EVAL_REQUIRED');
        const recipe = copyRecipe(raw.recipe, mode), policy = copyPolicy(raw.evaluationPolicy), budget = copyBudget(raw.budget);
        const runId = tjId(raw.runId), attemptId = tjId(raw.attemptId);
        const approvedTrainingRoot = text(raw.approvedTrainingRoot, 2048); require(isAbsolute(approvedTrainingRoot), 'TRAINING_ROOT');
        require(initial === null ? run.artifactId === null : same(initial.run, run), 'INITIAL_BINDING');
        require(same(material.parentTrainingRoots, initial?.trainingRoots ?? [])
          && same(material.protectedHoldoutRoots, initial?.holdoutRoots ?? []), 'MATERIAL_LINEAGE');
        if (initial) { require(initial.route.artifactDigest === initial.artifactDigest && initial.modelId === recipe.modelId
          && initial.baseDigest === recipe.baseDigest, 'INITIAL_BINDING'); registration(initial, run); }
        const parentServingDigest = initial?.artifactDigest ?? recipe.baseDigest;
        const replay = copyReplay(envelope.replay, material, recipe, mode, ownerId, parentServingDigest, budget);
        const deadline = integer(now() + budget.durationMs);
        native.run.call(store, run);
        let scopes = owners.get(store); if (!scopes) { scopes = new Set(); owners.set(store, scopes); }
        require(!scopes.has(run.id), 'SCOPE_OWNER'); scopes.add(run.id);
        const job = native.begin.call(store, run, material.sourceRefs.map(r => ({ ...r })), 'training', initial?.run.artifactId ?? undefined);
        const body = { version: 1 as const, mode, ownerId, runId, attemptId, job,
          materialDigest: material.materialDigest, trainDigest: material.trainDigest, evalDigest: material.evalDigest,
          parentServingDigest, recipe, recipeDigest: traceDigest(recipe), replay, replayDigest: traceDigest(replay), klRecipeDigest: traceDigest(replay.kl),
          evaluationPolicyDigest: traceDigest(policy), budget, approvedTrainingRoot, train: material.train.map(row => ({ ...row })) };
        const task: O3Task = frozenCopy({ ...body, taskDigest: traceDigest(body) });
        const prepared = Object.freeze({ task }) as O3Prepared, attempt = Object.freeze({ taskDigest: task.taskDigest }) as O3Attempt;
        let rejectStop!: (error: Error) => void;
        const stopped = new Promise<never>((_, reject) => { rejectStop = reject; }); void stopped.catch(() => {});
        record = { prepared, attempt, materialHandle, material, policy, run, state: 'PREPARED', operation: null,
          started: false, result: null, settled: false, cancelRequested: false, sequence: 0, terminal: false,
          stopRecorded: false, stages: [], deadline, timer: null, stop: stopped, rejectStop, consume: null, candidate: null,
          product: null, manifest: null, leaseToken: null, route: initial?.route ?? null, activation: null, rollbackConsumed: false };
        try { authorized(record, 'TRAIN', null); }
        catch (error) { stop(record, 'FAILED', 'PREPARATION'); native.abandon.call(store, job); throw error; }
        return prepared;
      });
    },
    runOnce(prepared: O3Prepared) {
      return exclusive(() => {
        const r = record; require(r && r.prepared === prepared, 'PREPARED');
        if (r.state !== 'PREPARED') return r.attempt;
        try {
          authorized(r, 'TRAIN', null);
          append(r, 'INTENT', { purpose: 'Processed MemoryTrace to O3 merged BF16', requestDigest: r.prepared.task.taskDigest,
            datasetDigest: r.material.materialDigest, modelDigest: r.prepared.task.parentServingDigest,
            parentAttemptId: null, seed: null, plannedSteps: String(r.prepared.task.budget.plannedSteps) });
          current(r); r.state = 'SUBMITTED';
          armDeadline(r);
          const originalOperation = submit(r.prepared.task);
          const op = fields(originalOperation, ['operationId','started','result','settled','cancel']);
          tjId(op.operationId); require(types.isPromise(op.started) && types.isPromise(op.result) && types.isPromise(op.settled)
            && typeof op.cancel === 'function', 'OPERATION');
          r.operation = Object.freeze({ operationId: op.operationId as string, started: op.started as O3OwnerOperation['started'],
            result: op.result as O3OwnerOperation['result'], settled: op.settled as O3OwnerOperation['settled'],
            cancel: (op.cancel as () => void).bind(originalOperation) });
          const watch = <T>(promise: Promise<T>, action: (value: T) => void) => {
            void promise.then(value => { try { exclusive(() => action(value)); } catch { stop(r, 'UNKNOWN', 'OWNER_OBSERVATION'); } },
              () => stop(r, 'UNKNOWN', 'OWNER_OBSERVATION'));
          };
          watch(r.operation.started, value => { identity(value, r); if (r.terminal) return;
            current(r); append(r, 'STARTED', {}); r.started = true; r.state = 'RUNNING'; note(r, 'OWNER_STARTED', { receiptDigest: traceDigest(value) }); });
          watch(r.operation.result, value => {
            const result = fields(copyJson(value), ['ownerId','operationId','taskDigest','outcome','product']);
            identity({ ownerId: result.ownerId, operationId: result.operationId, taskDigest: result.taskDigest }, r);
            oneOf(result.outcome, ['COMPLETED','FAILED','ABORTED','UNKNOWN'] as const);
            if (r.terminal) return;
            require(r.started, 'START_NOT_OBSERVED'); current(r);
            if (result.outcome !== 'COMPLETED') { stop(r, result.outcome === 'FAILED' ? 'FAILED' : 'UNKNOWN', 'OWNER_RESULT'); return; }
            r.product = copyProduct(result.product, r.prepared.task); r.result = data<O3OwnerResult>(result); r.state = 'RESULT_RECORDED';
            note(r, 'OWNER_RESULT', { receiptDigest: traceDigest(r.result), replayDigest: r.prepared.task.replayDigest,
              consumptionDigest: traceDigest(r.product.replayConsumption) });
          });
          watch(r.operation.settled, value => {
            const settled = fields(copyJson(value), ['ownerId','operationId','taskDigest','status','receiptDigest']);
            identity({ ownerId: settled.ownerId, operationId: settled.operationId, taskDigest: settled.taskDigest }, r);
            require(settled.status === 'PHYSICALLY_SETTLED', 'SETTLEMENT'); digest(settled.receiptDigest); r.settled = true;
            note(r, 'OWNER_SETTLED', { receiptDigest: settled.receiptDigest });
          });
        } catch { stop(r, 'UNKNOWN', 'SUBMIT_OR_COMMIT_UNKNOWN'); }
        return r.attempt;
      });
    },
    status(attempt: O3Attempt) {
      return exclusive(() => {
        const r = owned(attempt);
        if (!['ACTIVE','ROLLED_BACK','UNKNOWN','FAILED','CANCELLED','REJECTED'].includes(r.state)) {
          try { current(r); } catch { stop(r, 'UNKNOWN', 'CURRENTNESS'); }
        }
        if (['ACTIVE','ROLLED_BACK'].includes(r.state)) {
          try { current(r, r.run, false); } catch { r.state = 'UNKNOWN'; stop(r, 'UNKNOWN', 'CURRENTNESS'); }
        }
        return Object.freeze({ state: r.state, mode, physical: r.settled && r.stages.every(stage => stage.settled)
          ? 'SETTLED' : r.sequence === 0 ? 'NOT_SUBMITTED' : 'HELD',
          cancelRequested: r.cancelRequested, realTrainingPerformed: mode === 'OWNER_PORT_FIXTURE' ? false as const
            : r.result?.outcome === 'COMPLETED' ? 'OWNER_REPORTED' as const : 'UNKNOWN' as const,
          targetPlatformAcceptance: 'NOT_ESTABLISHED' as const });
      });
    },
    cancel(attempt: O3Attempt) { exclusive(() => { const r = owned(attempt); require(!['ACTIVE','ROLLED_BACK'].includes(r.state), 'EXPLICIT_ROLLBACK_REQUIRED');
      if (!r.cancelRequested) stop(r, 'CANCELLED', 'CANCELLED'); }); },
    consumeResult(attempt: O3Attempt) {
      return exclusive(() => {
        const r = owned(attempt); active(r); require(r.operation !== null, 'NOT_SUBMITTED');
        if (r.consume) return r.consume;
        r.consume = (async () => {
          try {
            await limited(r, Promise.all([r.operation!.started, r.operation!.result, r.operation!.settled]));
            current(r); require(r.started && r.result?.outcome === 'COMPLETED' && r.settled && r.product, 'RESULT_NOT_SETTLED');
            r.state = 'VERIFYING';
            append(r, 'STEP', { optimizerSteps: String(r.product.completedSteps), batches: null, metrics: [] });
            append(r, 'TERMINAL', { outcome: 'COMPLETED' }); r.terminal = true;
            const artifactDigest = traceDigest(['o3-merged-serving-v1', mode, r.product]);
            r.manifest = { sha256: artifactDigest, implementation: mode === 'NATIVE_OWNER' ? 'o3-merged-bf16-owner-v1' : 'o3-merged-bf16-fixture-v1' };
            append(r, 'ARTIFACT', { artifactDigest: r.product.checkpointDigest, artifactKind: 'CHECKPOINT' });
            append(r, 'ARTIFACT', { artifactDigest, artifactKind: 'EXPORT' });
            current(r);
            const verified = fields(copyJson(await limited(r, ownerStage(r, 'VERIFY', () => verify({ task: r.prepared.task, product: r.product!, artifactDigest })))),
              ['ownerId','operationId','taskDigest','artifactDigest','mergedWeightsDigest','result','receiptDigest']);
            require(verified.ownerId === ownerId && verified.taskDigest === r.prepared.task.taskDigest && verified.artifactDigest === artifactDigest
              && verified.mergedWeightsDigest === r.product.mergedWeightsDigest, 'VERIFICATION_BINDING');
            digest(verified.receiptDigest); oneOf(verified.result, ['PASS','FAIL','UNKNOWN'] as const); current(r);
            append(r, 'RELOAD', { artifactDigest, result: verified.result });
            note(r, 'OWNER_RELOAD', { receiptDigest: verified.receiptDigest, artifactDigest });
            if (verified.result !== 'PASS') { if (verified.result === 'UNKNOWN') stop(r, 'UNKNOWN', 'RELOAD_UNKNOWN');
              else { r.state = 'REJECTED'; clearTimer(r); } return null; }
            current(r);
            const evaluation = fields(copyJson(await limited(r, ownerStage(r, 'EVALUATE', () => evaluate({ taskDigest: r.prepared.task.taskDigest, artifactDigest,
              policy: r.policy, evaluationPolicyDigest: r.prepared.task.evaluationPolicyDigest, evalDigest: r.material.evalDigest, rows: r.material.eval })))),
              ['ownerId','operationId','taskDigest','artifactDigest','evaluationPolicyDigest','evalDigest','metrics','receiptDigest']);
            require(evaluation.ownerId === ownerId && evaluation.taskDigest === r.prepared.task.taskDigest && evaluation.artifactDigest === artifactDigest
              && evaluation.evaluationPolicyDigest === r.prepared.task.evaluationPolicyDigest && evaluation.evalDigest === r.material.evalDigest, 'EVALUATION_BINDING');
            digest(evaluation.receiptDigest);
            const metrics = list(evaluation.metrics, 16, 1).map(raw => { const m = fields(raw, ['name','unit','value']);
              return { name: tjId(m.name), unit: text(m.unit, 32), value: integer(m.value, -Number.MAX_SAFE_INTEGER) }; });
            require(metrics.length === r.policy.gates.length && new Set(metrics.map(m => m.name)).size === metrics.length, 'METRICS');
            const passed = r.policy.gates.every(g => { const m = metrics.find(m => m.name === g.name);
              require(m && m.unit === g.unit, 'METRICS'); return g.comparison === 'AT_MOST' ? m.value <= g.threshold : m.value >= g.threshold; });
            current(r);
            append(r, 'EVALUATION', { artifactDigest, policyDigest: r.prepared.task.evaluationPolicyDigest, result: passed ? 'PASS' : 'FAIL',
              metrics: metrics.map(m => { const b = Buffer.alloc(8); b.writeDoubleBE(m.value); return { name: m.name, unit: m.unit,
                value: { dtype: 'f64', shape: [], bits: b.toString('hex') } }; }) });
            note(r, 'OWNER_EVALUATION', { receiptDigest: evaluation.receiptDigest, artifactDigest });
            if (!passed) { r.state = 'REJECTED'; clearTimer(r); return null; }
            authorized(r, 'REGISTER', artifactDigest);
            // No lease exists during training/verification. This original job is claimed only now.
            const lease = native.lease.call(store, r.run, r.prepared.task.job.id); r.leaseToken = lease.token;
            current(r); native.checkLease.call(store, r.prepared.task.job as Job, lease.token);
            const receipt = native.register.call(store, r.run, r.prepared.task.job.id, lease.token, r.manifest);
            require(receipt.currentStatus === 'active', 'ARTIFACT_REVOKED'); current(r);
            r.candidate = Object.freeze({ artifactDigest, artifactId: receipt.id, mode }) as O3Candidate;
            r.state = 'REGISTERED'; clearTimer(r); return r.candidate;
          } catch (error) { stop(r, 'UNKNOWN', 'RESULT_CONSUMPTION'); throw error; }
        })(); return r.consume;
      });
    },
    async activate(candidate: O3Candidate) {
      const r = exclusive(() => { require(record && record.candidate === candidate && record.state === 'REGISTERED', 'CANDIDATE');
        authorized(record, 'ACTIVATE', candidate.artifactDigest); record.state = 'ACTIVATING'; armDeadline(record); return record; });
      let switchAttempted = false;
      try {
        // A base-only initial route is observed freshly; it confers no rollback Store artifact.
        const expected = await limited(r, routeCall(r, r.route, null));
        authorized(r, 'ACTIVATE', candidate.artifactDigest);
        switchAttempted = true; const changed = await limited(r, routeCall(r, expected, candidate.artifactDigest));
        current(r);
        const next = native.activate.call(store, r.run, candidate.artifactId);
        require(next.id === r.run.id && next.generation === r.run.generation && next.consentRevision === r.run.consentRevision
          && next.runtimeEpoch > r.run.runtimeEpoch && next.artifactId === candidate.artifactId, 'ACTIVATION_RUN');
        r.run = next; r.route = changed; current(r);
        append(r, 'ACTIVATION', { artifactDigest: candidate.artifactDigest, state: 'ACTIVE' }); current(r);
        const union = (refs: readonly Readonly<SourceRef>[]): SourceRef[] => [...new Map(refs.map(ref =>
          [canonical(ref), { ...ref }])).values()];
        const servingBinding: O3ServingBinding = frozenCopy({ run: next, artifactDigest: candidate.artifactDigest, route: changed,
          modelId: r.prepared.task.recipe.modelId, baseDigest: r.prepared.task.recipe.baseDigest,
          registration: { job: r.prepared.task.job, leaseToken: r.leaseToken!, manifest: r.manifest! },
          trainingRoots: union([...(initial?.trainingRoots ?? []), ...r.material.train.flatMap(row => row.rootEventRefs)]),
          holdoutRoots: union([...(initial?.holdoutRoots ?? []), ...r.material.eval.flatMap(row => row.rootEventRefs)]) });
        r.activation = Object.freeze({ run: frozenCopy(next), artifactDigest: candidate.artifactDigest, mode, servingBinding }) as O3Activation;
        r.state = 'ACTIVE'; clearTimer(r); return r.activation;
      } catch (error) {
        if (switchAttempted) try { append(r, 'ACTIVATION', { artifactDigest: candidate.artifactDigest, state: 'UNKNOWN' }); } catch { /* Preserve original uncertain commit. */ }
        stop(r, switchAttempted ? 'UNKNOWN' : 'FAILED', 'ACTIVATION'); throw error;
      }
    },
    async rollback(activation: O3Activation) {
      const r = exclusive(() => { require(record && record.activation === activation && record.state === 'ACTIVE'
        && !record.rollbackConsumed, 'ACTIVATION');
        if (initial === null) return null;
        record.rollbackConsumed = true; record.state = 'ROLLING_BACK'; return record; });
      if (r === null) return Object.freeze({ status: 'UNAVAILABLE' as const });
      let switchAttempted = false;
      try {
        // Never validate initial.run's obsolete runtimeEpoch after our successful activation.
        authorized(r, 'ROLLBACK', initial!.artifactDigest, r.run); registration(initial!, r.run);
        require(r.route !== null, 'ROUTE_BINDING'); await routeCall(r, r.route, null);
        authorized(r, 'ROLLBACK', initial!.artifactDigest, r.run); registration(initial!, r.run);
        switchAttempted = true; const changed = await routeCall(r, r.route, initial!.artifactDigest);
        current(r, r.run, false); registration(initial!, r.run);
        const next = native.activate.call(store, r.run, initial!.run.artifactId!);
        require(next.id === r.run.id && next.generation === r.run.generation && next.consentRevision === r.run.consentRevision
          && next.runtimeEpoch > r.run.runtimeEpoch && next.artifactId === initial!.run.artifactId, 'ROLLBACK_RUN');
        r.run = next; r.route = changed; current(r, next, false);
        append(r, 'ACTIVATION', { artifactDigest: activation.artifactDigest, state: 'ROLLED_BACK' }); current(r, next, false);
        r.state = 'ROLLED_BACK'; return Object.freeze({ status: 'ROLLED_BACK' as const, run: frozenCopy(next) });
      } catch (error) {
        if (switchAttempted) try { append(r, 'ACTIVATION', { artifactDigest: activation.artifactDigest, state: 'UNKNOWN' }); } catch { /* No automatic replay. */ }
        stop(r, switchAttempted ? 'UNKNOWN' : 'FAILED', 'ROLLBACK'); throw error;
      }
    },
  });
}
