import { syntheticTraceReference } from './fixtures/trace-producer.ts';
import assert from 'node:assert/strict';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { mkdirSync, mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel } from '../src/body-state.ts';
import type { BodyControl, CoreBodyControlAdvance } from '../src/core-body-control.ts';
import type { CognitiveBodyControlConfig } from '../src/cognitive-cycle-runtime.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { RunTicket } from '../src/contracts.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, ReadCommand, SayCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createMemoryTraceLearning } from '../src/memory-trace-learning.ts';
import type { MemoryTraceLearningRow } from '../src/memory-trace-learning.ts';
import { traceDigest, traceProposalFields, traceTextDigest } from '../src/memory-trace.ts';
import type { MemoryTrace, PerceptualMemorySource } from '../src/memory-trace.ts';
import { createNightConsolidation } from '../src/night-consolidation.ts';
import { createSubjectSleep } from '../src/sleep-autonomy.ts';
import type { NightAutomaticOwner, NightBindings, NightDreamResult, NightFinish, NightInput, NightLightResult, NightOwnerStage, NightPreSleepCopy, NightStatus } from '../src/night-consolidation.ts';
import { createO3TrainingConsumer } from '../src/o3-training-consumer.ts';
import type { O3OwnerPort, O3OwnerResult, O3OwnerStage, O3Product, O3Recipe, O3ReplayConsumption, O3ServingBinding, O3Task } from '../src/o3-training-consumer.ts';
import { createPerceptualCycle, readNativePerceptualSpeech } from '../src/perceptual-cycle.ts';
import { computeReplayKL, fitReplaySalience } from '../src/sleep-replay-core.ts';
import type { ReplayFeatures } from '../src/sleep-replay-core.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { TrainingJournal } from '../src/training-journal.ts';
import { emptySlots, scriptedRaw, WHO } from './fixtures/text-instance-launcher-child.ts';

// Same-process composition of the original Host/Body/Store/materials/O3/journal.
// Only sensor, tokenizer, training owner and edge handoff are finite synthetic ports.
// No real model, weight update, device or cold-process acceptance is claimed here.
// These mechanics do not replace the historical STATE_RULE quality FAIL or its evidence.
const NOW = Date.parse('2026-11-09T12:00:00Z'), h = (n: number) => n.toString(16).padStart(64, '0');
const oldText = 'Old processed fact.', newText = 'New processed fact.';
const extraText = 'Oversized processed synthetic fact. '.repeat(4), evalText = 'PRIVATE_EVAL_SENTINEL processed fact.';
function deferred<T>() { let resolve!: (value: T) => void;
  const promise = new Promise<T>(r => { resolve = r; }); return { promise, resolve }; }
async function tick() { await new Promise<void>(resolve => setImmediate(resolve)); }
function tokenArrays(text: string) {
  // Explicit synthetic byte tokenizer, including padding: attended cost is not array length.
  const tokenIds = [1, ...Buffer.from(text, 'utf8'), 2, 0, 0];
  const attentionMask = tokenIds.map((_, i): 0 | 1 => i < tokenIds.length - 2 ? 1 : 0);
  const lossMask = tokenIds.map((_, i): 0 | 1 => i > 0 && i < tokenIds.length - 2 ? 1 : 0);
  return { tokenIds, attentionMask, lossMask };
}
const cost = (text: string) => tokenArrays(text).attentionMask.reduce<number>((n, bit) => n + bit, 0);
const importance = (value: number): ReplayFeatures => ({
  values: { predictionError: 0, novelty: 0, explicitImportance: value, affect: 0 },
  mask: { predictionError: false, novelty: false, explicitImportance: true, affect: false },
});
function advanced(result: CoreBodyControlAdvance) {
  if (result.status !== 'advanced') assert.fail(JSON.stringify(result)); return result;
}
type Start = { ownerId: string; operationId: string; taskDigest: string };
type Host = ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost>;

function fixture(t: TestContext, options: { automatic?: NightAutomaticOwner; onBodyControl?(packet: BodyControl): void; holdTokenizer?: boolean; loseSubmit?: boolean; holdEvaluationSettlement?: boolean;
  withFactory?: boolean; factoryMismatch?: boolean; pauseAtSwitch?: boolean; holdSwitchSettlement?: boolean; lostSwitchAck?: boolean } = {}) {
  const directory = realpathSync(mkdtempSync(join(tmpdir(), 'night-consolidation-')));
  assert(!directory.toLowerCase().includes('onedrive'));
  writeFileSync(join(directory, 'INDEX.json'), JSON.stringify({ synthetic: true, retained: true, test: t.name,
    execution: 'SAME_PROCESS_OWNER_PORT_FIXTURE', realModel: false, targetPlatformAcceptance: 'NOT_ESTABLISHED',
    policySeed: 11, maximumOldActionOpportunities: 8, maximumSuccessorOpportunities: 1 }) + '\n', { flag: 'wx' });
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const hostTime = createManualLiveChoiceClock(1000), wall = createManualLiveChoiceClock(NOW);
  const bodyTime = createManualLiveChoiceClock(100), edgeTime = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'), authorityId: 'synthetic-night-authority', custodyDomain: 'synthetic-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'synthetic-night-vault', identity: 'synthetic-night-instance',
    storageDomain: 'synthetic-payload', schemaVersion: 3, authority, keys: generateKeySet() }, 16, { clock: { wall: wall.read, monotonic: hostTime.read } });
  const store = vault.store, scope = store.setLearningConsent(store.ensureScope(WHO), true);
  let run = store.beginRun(scope), traceSequence = 0;
  function publish(statement: string, receivedAtMs: number) {
    const sequence = ++traceSequence;
    const source: PerceptualMemorySource = { version: 1, kind: 'perceptual_memory_source', referenceDigest: syntheticTraceReference, record: {
      kind: 'percept_record_ref', journalId: 'synthetic-memory-journal', bodyId: 'synthetic-body', session: 'synthetic-memory-session',
      sequence, historyIndex: sequence - 1, percept: 'heard', readAction: null, contentSha256: h(100 + sequence), contentUnits: 64,
      receivedAtMs, observedAtMs: null }, formationSha256: h(10), extractionRecipeSha256: h(11),
      topology: [{ id: 0, op: 'assert', targets: [] }], rejected: [], suppressedItemIds: [], approvedItemIds: [0], invalidations: [] };
    const trace: MemoryTrace = { version: 1, kind: 'memory_trace', referenceDigest: syntheticTraceReference, qualification: 'MODEL_CLAIMS_NOT_VERIFIED', statement,
      language: 'en', semanticKind: 'fact', semantics: { subject: null, relation: 'synthetic', value: null, polarity: 'positive', modality: 'asserted' },
      validFromDay: '2026-11-01', validToDay: null, source: source.record, formationSha256: h(10), extractionRecipeSha256: h(11),
      contributors: [{ itemId: 0, op: 'assert', targets: [], spans: [{ start: 0, end: 4, quoteSha256: h(12) }] }] };
    const receipt = store.publishApprovedPerceptualMemories(run, { source, items: [{ itemId: 0, proposal: { ...traceProposalFields(trace), trace } }] });
    return { ref: receipt.results[0]!.ref, root: receipt.sourceRef };
  }
  const old = publish(oldText, NOW - 5000), recent = publish(newText, NOW - 2000);
  const extra = publish(extraText, NOW - 3000), evaluation = publish(evalText, NOW - 500);
  const previous = publish('Previous processed parent training fact.', NOW - 6000);
  const recipe: O3Recipe = { modelId: 'synthetic:night-owner-fixture', baseDigest: h(1), tokenizerDigest: h(2), templateDigest: h(3),
    labelsRecipeDigest: h(4), trainingConfigDigest: h(5), mergeRecipeDigest: h(6), servingRecipeDigest: h(7),
    coveredModules: Array.from({ length: 272 }, (_, i) => 'synthetic.module.' + String(i).padStart(3, '0')) };
  const previousJob = store.beginJob(scope, [previous.ref], 'training'), previousLease = store.claimLease(scope, previousJob.id);
  const previousManifest = { sha256: h(8), implementation: 'o3-base-fixture-v1' };
  const previousReceipt = store.registerArtifact(scope, previousJob.id, previousLease.token, previousManifest);
  run = store.activateArtifact(scope, previousReceipt.id);
  const initial: O3ServingBinding = { run, artifactDigest: h(8), modelId: recipe.modelId, baseDigest: recipe.baseDigest,
    route: { ownerId: 'synthetic-night-owner', routeId: 'synthetic-night-route', revision: 0, artifactDigest: h(8) },
    trainingRoots: [previous.root], holdoutRoots: [], registration: { job: previousJob, leaseToken: previousLease.token, manifest: previousManifest } };

  const channel: BodyChannel = { id: 'load', unit: 'percent', calibrationVersion: 'synthetic-v1', low: 0, high: 100,
    fastTauMs: 100, slowTauMs: 1000, maxAgeMs: 5000 };
  const body = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: 'synthetic-body-clock', channels: [channel], clock: bodyTime.read });
  const sourceIdentity = { sourceId: 'synthetic-source', bootId: 'synthetic-boot' }, publisher = body.bindSource(sourceIdentity);
  let bodySequence = 0;
  function sample(value: number) { publisher.ingest({ ...sourceIdentity, sequence: ++bodySequence, observedAtMs: bodyTime.read(),
    readings: [{ channelId: channel.id, kind: 'value', value }] }); }
  sample(100);
  const originalBody = body.snapshot(), originalSource = originalBody.source!;
  const expected = { ownerEpoch: originalBody.ownerEpoch, deviceId: originalBody.deviceId, clockDomain: originalBody.clockDomain,
    sourceId: originalSource.sourceId, bootId: originalSource.bootId, sourceEpoch: originalSource.epoch };
  mkdirSync(join(directory, 'perception'), { mode: 0o700 });
  const commands: EffectorCommand[] = []; let edgeSequence = 0, unknownCommands = false;
  const perception = createPerceptualCycle({ instanceDirectory: join(directory, 'perception'), journalId: 'synthetic-night-perception',
    body: { body_id: 'synthetic-body', label: 'Synthetic body' }, clock: edgeTime.read, monotonic: edgeTime.read,
    send(command) { commands.push(command); if (unknownCommands) throw new Error('SYNTHETIC_COMMAND_UNKNOWN'); return 'handed_over'; } });
  const edgeRef = () => ({ iface: EDGE_IFACE, body_id: 'synthetic-body', session: 'synthetic-edge-session', seq: ++edgeSequence });
  assert.equal(perception.receive({ ...edgeRef(), kind: 'link_echo',
    nonce: perception.probe().nonce, clocks: { 'synthetic-edge-clock': 100 } }).outcome, 'ADMITTED');
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: hostTime.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const raw = scriptedRaw(), worker = createAnchoredLiveChoiceWorker({ vault, raw: raw.raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: hostTime.read });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-night-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const controls: BodyControl[] = [];
  const common: Omit<CognitiveBodyControlConfig, 'initialState' | 'handoff'> = {
    linkBody: { bodyId: 'synthetic-body', deviceId: expected.deviceId }, inputs: [{ channel, direction: 'increasing' }],
    profile: { refillPerSecond: .2, channels: [{ id: channel.id, workCostPerSecond: .8,
      fast: { formationPerSecond: .6, recoveryPerSecond: .4, recoveryCost: 0 }, slow: { formationPerSecond: .06, recoveryPerSecond: .04, recoveryCost: 0 } }] },
    numerics: { absoluteTolerance: 1e-7, maxStepSeconds: 1 },
    send(packet, validate) { if (!validate()) return 'not_sent'; controls.push(packet); options.onBodyControl?.(packet); return 'handed_over'; },
  };
  const hosts: Host[] = [], services: ReturnType<typeof createChatHttpService>[] = [];
  function makeHost(nextRun: RunTicket, control: CognitiveBodyControlConfig) {
    const service = createChatHttpService({ publicOrigin: 'https://night.synthetic.invalid',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
      clock: { wall: wall.read, monotonic: hostTime.read } });
    services.push(service);
    const next = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run: nextRun, identity: WHO, service,
      route: { lease: 'synthetic-night-host-route' + (services.length === 1 ? '' : '-' + services.length),
        senderId: 'synthetic-sender', channelId: 'synthetic-channel', decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [old.ref], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
      timeoutMs: 5000, clock: hostTime.read,
      cognitiveCycle: { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
        tokenizerId: 'synthetic-counter', countMessages: messages => messages.length }, self: () => self.context({ kind: 'identity' }),
        perception: perception.port, decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11,
          read: () => ({ modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 }, initiative: false }) },
        bodyControl: control },
      bodyChoice: { purpose: 'BODY_OBSERVATION_FOR_EXPLICIT_CHOICE', owner: body, expected, channel, clock: bodyTime.read } });
    hosts.push(next); return next;
  }
  const host = makeHost(run, { ...common, initialState: { atSeconds: .1, reserve: .9, channels: [{ id: channel.id, fast: 0, slow: 0 }] } });
  advanced(host.advanceBodyControl({ fromMs: 100, toMs: 100 }));
  mkdirSync(join(directory, 'training'), { mode: 0o700 });
  const journal = TrainingJournal.create({ directory: join(directory, 'training'), journalId: 'synthetic-night-training',
    authority: () => ({ scopeId: scope.id, generation: String(scope.generation), consentRevision: String(scope.consentRevision),
      runtimeId: 'synthetic-runtime', now: wall.read(), expiresAt: NOW + 10000000, read: true, write: true, export: true }) });
  const materials = createMemoryTraceLearning(store);
  let task: O3Task | null = null, submits = 0, cancels = 0, verifications = 0, evaluations = 0, switches = 0, metric = 5;
  let tokenizerCalls = 0, klCalls = 0, klLoss = 0, stageSequence = 0, stageCancels = 0, factoryCalls = 0, routeObservations = 0;
  let route = initial.route;
  const factoryModes: string[] = [];
  const tokenGate = deferred<void>(), tokenized: MemoryTraceLearningRow[] = [], evaluated: MemoryTraceLearningRow[][] = [];
  const started = deferred<Start>(), result = deferred<O3OwnerResult>();
  const settled = deferred<Start & { status: 'PHYSICALLY_SETTLED'; receiptDigest: string }>();
  const settleStages: Array<() => void> = [];
  let settleEvaluation: (() => void) | null = null, settleSwitch: (() => void) | null = null;
  function stage<T extends object>(taskDigest: string, value: T, held = false, lostResult = false): { operation: O3OwnerStage<T>; settle(): void } {
    const identity = { ownerId: 'synthetic-night-owner', operationId: 'synthetic-stage-' + (++stageSequence), taskDigest };
    const physical = deferred<Start & { status: 'PHYSICALLY_SETTLED'; receiptDigest: string }>();
    const settle = () => physical.resolve({ ...identity, status: 'PHYSICALLY_SETTLED', receiptDigest: h(93) });
    settleStages.push(settle); if (!held) settle();
    return { settle, operation: { operationId: identity.operationId,
      result: lostResult ? Promise.reject(new Error('SYNTHETIC_LOST_STAGE_ACK')) : Promise.resolve({ ...value, ...identity }),
      settled: physical.promise, cancel() { stageCancels++; } } };
  }
  const owner: O3OwnerPort = { mode: 'OWNER_PORT_FIXTURE', ownerId: 'synthetic-night-owner',
    submit(value) { submits++; task = value;
      assert.equal(host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(host.snapshot().actualPending, false);
      assert.equal(journal.readEvent(1).event.kind, 'INTENT');
      assert(!JSON.stringify(value).includes('PRIVATE_EVAL_SENTINEL'));
      if (options.loseSubmit) throw new Error('SYNTHETIC_LOST_SUBMIT_ACK');
      return { operationId: 'synthetic-original-operation', started: started.promise, result: result.promise, settled: settled.promise,
        cancel() { cancels++; } };
    },
    verifyArtifact(input) { verifications++; return stage(input.task.taskDigest, {
      artifactDigest: input.artifactDigest, mergedWeightsDigest: input.product.mergedWeightsDigest, result: 'PASS' as const, receiptDigest: h(90) }).operation; },
    evaluate(input) { evaluations++; evaluated.push([...input.rows]);
      const evaluationStage = stage(input.taskDigest, { artifactDigest: input.artifactDigest,
        evaluationPolicyDigest: input.evaluationPolicyDigest, evalDigest: input.evalDigest,
        metrics: [{ name: 'heldoutLoss', unit: 'micro-nats/token', value: metric }], receiptDigest: h(91) }, options.holdEvaluationSettlement);
      settleEvaluation = evaluationStage.settle; return evaluationStage.operation; },
    observeRoute(input) { routeObservations++; return stage(input.taskDigest, { challenge: input.challenge, route }).operation; },
    switchRoute(input) {
      switches++; assert.equal(options.withFactory, true); assert.deepEqual(input.expected, route);
      route = { ...route, revision: route.revision + 1, artifactDigest: input.targetArtifactDigest };
      if (options.pauseAtSwitch) host.pause();
      const changed = stage(input.taskDigest, { challenge: input.challenge, route }, options.holdSwitchSettlement, options.lostSwitchAck);
      settleSwitch = changed.settle; return changed.operation;
    },
  };
  const consumer = createO3TrainingConsumer({ store, journal, materials, owner, authorization: () => true,
    initialServingBinding: initial, clock: hostTime.read });
  const trustedHostFactory: NonNullable<NightBindings['trustedHostFactory']> = input => {
    factoryCalls++;
    const next = makeHost(input.run, { ...common, handoff: input.handoff,
      ...(options.factoryMismatch ? { profile: { ...common.profile, refillPerSecond: .3 } } : {}) });
    factoryModes.push(next.snapshot().bodyMode!); return next;
  };
  const night = createNightConsolidation({ run, host, materials, consumer,
    ...(options.automatic === undefined ? {} : { automatic: options.automatic }),
    ...(options.withFactory ? { trustedHostFactory } : {}),
    salienceModel: fitReplaySalience([{ features: importance(0), target: 0 }, { features: importance(1), target: 1 }],
      { steps: 8, learningRate: .1, l2: .01 }),
    features: row => ({ features: importance(row.text === extraText ? .1 : .9), diversityKey: row.groupId }),
    tokenizer: { mode: owner.mode, ownerId: owner.ownerId, async tokenize(input) {
      tokenizerCalls++; tokenized.push(input.row); assert.equal(input.row.split, 'train');
      assert.equal(input.tokenizerDigest, recipe.tokenizerDigest);
      if (options.holdTokenizer) await tokenGate.promise;
      return tokenArrays(input.row.text);
    } } });
  const input: NightInput = { material: { publishedRefs: [old.ref, recent.ref, extra.ref, evaluation.ref],
    policy: { receivedCutoffMs: NOW - 1000, minimumStableMs: 0, allowedSemanticKinds: ['fact'], maximumRows: 32, maximumBytes: 262144 },
    parentTrainingRoots: initial.trainingRoots, protectedHoldoutRoots: initial.holdoutRoots },
    replay: { recentSince: NOW - 2500, tokenBudget: cost(oldText) + cost(newText), maxSourceRefs: 2,
      oldTokenFraction: .5, diversityWeight: .25, kl: { direction: 'PRE_SLEEP_TO_CANDIDATE', referenceVersionDigest: initial.artifactDigest,
        temperature: 1.5, coefficient: .05 } },
    training: { runId: 'night-run', attemptId: 'night-attempt', approvedTrainingRoot: directory, recipe,
      evaluationPolicy: { id: 'synthetic-frozen-policy', gates: [{ name: 'heldoutLoss', unit: 'micro-nats/token', comparison: 'AT_MOST', threshold: 10 }] },
      budget: { plannedSteps: 2, maximumTrainTokens: cost(oldText) + cost(newText), durationMs: 3600000, routeTimeoutMs: 2000 } } };
  function currentTask() { assert(task, 'original O3 submit must have occurred'); return task; }
  function identity(): Start { return { ownerId: owner.ownerId, operationId: 'synthetic-original-operation', taskDigest: currentTask().taskDigest }; }
  function product(): O3Product {
    const submitted = currentTask(); let attendedTokens = 0, lossTokens = 0, klPositions = 0;
    const rows: O3ReplayConsumption['rows'][number][] = [];
    for (const row of submitted.replay.rows) {
      // The fixture traverses the submitted bytes and masks once; receipts derive from that traversal.
      for (let i = 0; i < row.tokenIds.length; i++) {
        attendedTokens += row.attentionMask[i]!;
        if (row.lossMask[i] === 1) {
          lossTokens++;
          if (submitted.replay.kl.coefficient > 0) {
            const computed = computeReplayKL({ versionDigest: submitted.parentServingDigest, logits: [.1, .4, -.2] },
              [(row.tokenIds[i]! % 3) / 10, .25, -.5], submitted.replay.kl);
            klCalls++; klPositions++; klLoss += computed.loss;
          }
        }
      }
      rows.push({ rowId: row.rowId, rowDigest: row.rowDigest, tokenIdsDigest: row.tokenIdsDigest,
        attentionMaskDigest: row.attentionMaskDigest, lossMaskDigest: row.lossMaskDigest, uses: 1 });
    }
    return { kind: 'O3_MERGED_BF16', taskDigest: submitted.taskDigest, recipeDigest: submitted.recipeDigest,
      materialDigest: submitted.materialDigest, parentServingDigest: submitted.parentServingDigest, baseDigest: recipe.baseDigest,
      modelId: recipe.modelId, tokenizerDigest: recipe.tokenizerDigest, checkpointDigest: h(20), adapterWeightsDigest: h(21),
      mergedWeightsDigest: traceTextDigest('SYNTHETIC WEIGHTS; NO TRAINING'), optimizerDigest: h(22), rngDigest: h(23), dataPositionDigest: h(24),
      tokenIdsDigest: traceDigest(submitted.replay.rows.map(row => row.tokenIdsDigest)),
      labelsDigest: traceDigest(submitted.replay.rows.map(row => ({ tokenIdsDigest: row.tokenIdsDigest, lossMaskDigest: row.lossMaskDigest }))),
      trainingRows: submitted.train.length, trainingTokens: attendedTokens, completedSteps: submitted.budget.plannedSteps,
      replayConsumption: { replayDigest: submitted.replayDigest, klRecipeDigest: submitted.klRecipeDigest, rows, attendedTokens, lossTokens, klPositions },
      coveredModules: [...recipe.coveredModules], runtimeAdapter: null };
  }
  let pending: Promise<NightStatus> | null = null, finishing: Promise<NightFinish> | null = null, setupOpportunities = 0;
  const setupResults: Array<{ requestId: string; kind: string; option: string | null; readContinuation: string | null }> = [];
  const receiptCounts = { read: 0, playback: 0 };
  function launch() { pending = night.runOnce(input); return pending; }
  function beginActivation() { finishing = night.finish('ACTIVATE'); return finishing; }
  async function complete(settle = true) {
    started.resolve(identity()); await tick(); const value = product();
    result.resolve({ ...identity(), outcome: 'COMPLETED', product: value }); await tick();
    if (settle) { settled.resolve({ ...identity(), status: 'PHYSICALLY_SETTLED', receiptDigest: h(92) }); await tick(); }
    return value;
  }
  function hear(content: string) {
    const ref = edgeRef();
    const received = perception.receive({ ...ref, kind: 'observed', sense: 'mic', artifact: { asr: 'synthetic-asr' },
      label_ns: 'synthetic-labels', calib: { asr: 'synthetic-calibration' }, t_start: 99, t_end: 100, clock: 'synthetic-edge-clock', clock_unc: 0,
      valid_until: null, stage: 'final', segment: ref.seq, content, confidence: .7, alternatives: [], lang: 'en', affect_other: null,
      events: [], track_id: 'synthetic-track', speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text',
      self_output: false, raw_ref: null, turn: { endProbability: .8, backchannel: false, event: 'ended' } });
    assert.equal(received.outcome, 'ADMITTED'); assert.equal(received.salient, 'heard');
  }
  async function oldAction(kind: 'SAY' | 'READ') {
    if (kind === 'READ') assert.equal(perception.receive({ ...edgeRef(), kind: 'text_arrival', device: 'chat', item: 'old-night-unread',
      sender_label: 'Reader', t_arrival: 100, clock: 'synthetic-edge-clock', size: 'short' }).outcome, 'ADMITTED');
    // One frozen budget shared by BOTH old actions. Quiet decisions remain actual consumed calls.
    while (setupOpportunities < 8) {
      const number = ++setupOpportunities, desired = kind === 'SAY' ? 'SPEAK' : 'ACT';
      hear('Synthetic old ' + kind + ' opportunity ' + number);
      const item = perception.port.capture().readableItems[0];
      if (kind === 'READ') assert(item);
      const wire: DecisionV5 = { version: 5,
        z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, option === desired ? 4 : -4])) as DecisionV5['z'],
        payloads: kind === 'SAY' ? { SPEAK: { mode: 'SAY', say: 'Synthetic prior speech.' } } : { ACT: { action: 'READ', item: item! } } };
      unknownCommands = kind === 'SAY'; raw.answer(JSON.stringify(wire));
      const before = commands.length, requestId = 'night-old-' + kind + '-' + number;
      const original = host.considerCognitive({ requestId, selection: host.select({ ...emptySlots(), goal: old.ref }) });
      void original.then(value => { setupResults.push({ requestId, kind: value.kind,
        option: value.kind === 'SELECTED' ? value.option : null, readContinuation: value.readContinuation?.status ?? null }); },
      () => { setupResults.push({ requestId, kind: 'REJECTED', option: null, readContinuation: null }); });
      await tick();
      const command = commands[before];
      if (command?.kind === (kind === 'SAY' ? 'say' : 'read')) return { command, pending: original, requestId };
      const quiet = await original;
      assert.equal(quiet.kind, 'SELECTED');
      assert(quiet.kind === 'SELECTED' && ['REST', 'SILENT'].includes(quiet.option), 'error/UNKNOWN is never another setup opportunity');
    }
    assert.fail('FROZEN_EIGHT_OPPORTUNITIES_DID_NOT_COVER_' + kind);
  }
  const lateReadText = 'synthetic-late-original-read';
  function completeRead(command: ReadCommand) {
    edgeTime.advanceTo(1001); receiptCounts.read++;
    return perception.receive({ ...edgeRef(), kind: 'read_result', action: command.action, nonce: command.nonce,
      device: command.device, item: command.item, sender_label: 'Reader', text: lateReadText,
      from: command.from, upto: command.from + lateReadText.length, total: command.from + lateReadText.length,
      complete: true, read_s: 1, interrupted_by: null, t_start: 100, t_end: 101, clock: 'synthetic-edge-clock' });
  }
  function played(command: SayCommand) {
    edgeTime.advanceTo(1001); receiptCounts.playback++;
    return perception.receive({ ...edgeRef(), kind: 'playback', action: command.action, nonce: command.nonce,
      played_units: [...command.text].length, total_units: [...command.text].length, complete: true,
      interrupted_by: null, t_start: 100, t_end: 101, clock: 'synthetic-edge-clock' });
  }
  async function freshCognitive(next: Host) {
    hear('Synthetic fresh successor opportunity');
    const wire: DecisionV5 = { version: 5,
      z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, 0])) as DecisionV5['z'], payloads: {} };
    raw.answer(JSON.stringify(wire));
    const result = await next.considerCognitive({ requestId: 'night-successor-cognitive', selection: next.select({ ...emptySlots(), goal: old.ref }) });
    await tick(); assert.equal(result.kind, 'SELECTED');
    assert(result.kind === 'SELECTED' && ['REST', 'SILENT'].includes(result.option)); return result;
  }
  t.after(async () => {
    tokenGate.resolve(); night.cancelAndWake();
    if (task) { started.resolve(identity()); result.resolve({ ...identity(), outcome: 'UNKNOWN', product: null });
      settled.resolve({ ...identity(), status: 'PHYSICALLY_SETTLED', receiptDigest: h(92) }); }
    for (const settle of settleStages) settle();
    await pending?.catch(() => {});
    await finishing?.catch(() => {});
    writeFileSync(join(directory, 'native-night-audit.json'), JSON.stringify({ policySeed: 11,
      maximumOldActionOpportunities: 8, setupOpportunities, setupResults, maximumSuccessorOpportunities: 1, receiptCounts,
      rawCalls: raw.calls.map(call => ({ requestId: call.requestId, receipt: vault.requestReceipt(call.requestId) })),
      gates: raw.gates, commands: commands.map(command => ({ kind: command.kind, action: command.action })),
      submits, switches, factoryCalls, controls: controls.map(control => ({ sequence: control.sequence, mode: control.mode })) }) + '\n', { flag: 'wx' });
    for (const original of hosts) original.close();
    perception.close(); for (const service of services) service.owner.close(); memory.close(); journal.close(); vault.close(); authority.close();
  });
  return { directory, night, input, host, hosts, store, vault, run, old, recent, extra, evaluation, previous, initial, controls, raw, journal,
    perception, commands, hear, factoryModes, route: () => route,
    tokenized, evaluated, started, result, settled, currentTask, identity, product, launch, complete, beginActivation,
    oldAction, completeRead, played, freshCognitive, lateReadText, receiptCounts, setupResults, setupOpportunities: () => setupOpportunities,
    releaseTokenizer: () => tokenGate.resolve(), metric: (value: number) => { metric = value; },
    settleEvaluation() { assert(settleEvaluation); settleEvaluation(); },
    settleSwitch() { assert(settleSwitch); settleSwitch(); },
    stats: () => ({ submits, cancels, verifications, evaluations, switches, tokenizerCalls, klCalls, klLoss, stageCancels, factoryCalls, routeObservations }),
    at(ms: number) { bodyTime.advanceTo(ms); body.advance(); }, sample,
  };
}

test('one native night binds selected old/new token rows and KL, preserves holdout and serving pointer, and wakes the same loaded Body', async t => {
  const f = fixture(t), running = f.launch(); await tick(); const task = f.currentTask();
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(f.controls.length, 1);
  assert.deepEqual(await f.night.finish('ACTIVATE'), { kind: 'REFUSED', code: 'HOST_RUN_HANDOFF_UNAVAILABLE' });
  assert.equal((await f.night.finish('KEEP_CURRENT')).kind, 'WAITING');
  assert.deepEqual(new Set(task.train.map(row => row.text)), new Set([oldText, newText]));
  assert.equal(f.tokenized.length, 3); assert(!f.tokenized.some(row => row.text === evalText));
  const materialRefs = [f.old.ref, f.recent.ref, f.extra.ref, f.evaluation.ref];
  assert.deepEqual(f.input.material.publishedRefs, materialRefs);
  assert.deepEqual(f.initial.registration.job.sourceRefs, [f.previous.ref]);
  assert.deepEqual(f.initial.trainingRoots, [f.previous.root]);
  // Store.beginJob inherits the original serving artifact's source in addition to all four material refs.
  assert.deepEqual(task.job.sourceRefs, [...materialRefs, f.previous.ref]);
  assert.deepEqual(new Set(task.train.map(row => row.memoryRef)), new Set([f.old.ref, f.recent.ref]));
  assert.deepEqual(new Set(f.tokenized.map(row => row.memoryRef)), new Set([f.old.ref, f.recent.ref, f.extra.ref]));
  const material = f.night.status().material!;
  assert.deepEqual([material.eligibleTrainRows, material.selectedTrainRows, material.evalRows, material.quarantinedRows], [3, 2, 1, 0]);
  const selected = f.night.status().selection!;
  assert.deepEqual(selected.eligibility, { inputCount: 3, eligibleCount: 3, duplicateCount: 0, futureCount: 0 });
  assert.equal(selected.usage.oldTokens, cost(oldText)); assert.equal(selected.usage.newTokens, cost(newText));
  assert.equal(selected.unselected.length, 1); assert.deepEqual(selected.unselected[0]!.sourceRefs, [f.extra.ref]);
  assert.equal(task.replay.selectionDatasetDigest, selected.datasetDigest); assert.equal(task.replay.selectionConfigDigest, selected.configDigest);
  for (const row of task.replay.rows) {
    const original = task.train.find(value => value.memoryRef.id === row.memoryRef.id)!;
    assert.deepEqual(row.tokenIds, tokenArrays(original.text).tokenIds);
    assert.equal(row.attendedTokenCost, row.tokenIds.length - 2);
    assert.equal(selected.episodes.find(value => value.sourceRefs[0]!.id === row.memoryRef.id)!.exampleDigest, row.rowDigest);
  }
  const produced = await f.complete(), review = await running;
  assert.equal(review.localPending, false); assert.equal(review.phase, 'REVIEW'); assert.equal(review.outcome, 'CANDIDATE');
  assert.equal(review.training!.physical, 'SETTLED'); assert.equal(review.training!.realTrainingPerformed, false);
  assert.equal(review.training!.targetPlatformAcceptance, 'NOT_ESTABLISHED'); assert.equal(review.activation, 'NOT_REQUESTED');
  assert.deepEqual(f.evaluated[0]!.map(row => row.memoryRef), [f.evaluation.ref]);
  assert.equal(produced.replayConsumption.klPositions, f.stats().klCalls); assert(f.stats().klLoss > 0);
  assert.equal(produced.replayConsumption.attendedTokens, selected.usage.tokens);
  assert.equal(produced.replayConsumption.lossTokens, task.replay.rows.reduce((n, row) => n + row.lossTokenCount, 0));
  assert.equal(f.controls.length, 1, 'completion never wakes automatically');
  assert.deepEqual(await f.night.finish('ACTIVATE'), { kind: 'REFUSED', code: 'HOST_RUN_HANDOFF_UNAVAILABLE' });
  f.at(1100); const loaded = advanced(f.host.advanceBodyControl({ fromMs: 100, toMs: 1100 }));
  f.sample(0); advanced(f.host.advanceBodyControl({ fromMs: 1100, toMs: 1100 }));
  f.at(2100); const rested = advanced(f.host.advanceBodyControl({ fromMs: 1100, toMs: 2100 }));
  assert(rested.state.reserve > loaded.state.reserve && rested.state.reserve < .9);
  const finish = await f.night.finish('KEEP_CURRENT'); assert.equal(finish.kind, 'KEPT_CURRENT');
  if (finish.kind !== 'KEPT_CURRENT' || finish.wake.kind !== 'AWAKE') assert.fail(JSON.stringify(finish));
  assert.equal(finish.wake.body.sequence, 2); assert.equal(finish.wake.body.raw, 0);
  assert.equal(f.controls[1]!.values.drive!.find(value => value.channel === 'reserve')!.value, rested.state.reserve);
  assert.equal(f.night.status().phase, 'ENDED'); f.store.validateRun(f.run);
  assert.equal(f.run.artifactId, f.initial.run.artifactId); assert.equal(f.stats().switches, 0); assert.equal(f.raw.calls.length, 0);
  assert.deepEqual(await f.night.finish('KEEP_CURRENT'), finish); // Original packet is never re-sent.
  assert.equal(f.controls.length, 2); await assert.rejects(f.night.runOnce(f.input), /NIGHT_ONCE/); assert.equal(f.stats().submits, 1);
});

test('new frozen evaluation FAIL is retained in the original journal and KEEP_CURRENT performs no activation', async t => {
  const f = fixture(t); f.metric(11); const pending = f.launch(); await tick(); await f.complete(); const review = await pending;
  assert.equal(review.outcome, 'NO_CANDIDATE'); assert.equal(review.training!.state, 'REJECTED');
  const record = f.journal.readAttempt('night-run', 'night-attempt').projection;
  assert.deepEqual(Object.values(record.evaluations), ['FAIL']); assert.equal(f.controls.length, 1);
  const finish = await f.night.finish('KEEP_CURRENT'); assert.equal(finish.kind === 'KEPT_CURRENT' && finish.wake.kind, 'AWAKE');
  f.store.validateRun(f.run); assert.equal(f.stats().switches, 0); assert.equal(f.stats().evaluations, 1);
  assert.deepEqual(Object.values(f.journal.readAttempt('night-run', 'night-attempt').projection.evaluations), ['FAIL']);
});

test('cancelled training remains asleep through late result and physical settlement until an explicit fresh wake', async t => {
  const f = fixture(t), pending = f.launch(); await tick(); f.started.resolve(f.identity()); await tick();
  assert.equal(f.night.cancelAndWake().kind, 'WAITING'); assert.equal(f.stats().cancels, 1);
  await pending; assert.equal(f.night.status().training!.physical, 'HELD');
  assert.deepEqual(f.night.cancelAndWake(), { kind: 'WAITING', code: 'PHYSICAL_SETTLEMENT_PENDING' });
  f.result.resolve({ ...f.identity(), outcome: 'COMPLETED', product: f.product() }); await tick();
  assert.equal(f.stats().verifications, 0); assert.equal(f.stats().evaluations, 0); assert.equal(f.controls.length, 1);
  f.settled.resolve({ ...f.identity(), status: 'PHYSICALLY_SETTLED', receiptDigest: h(92) }); await tick();
  assert.equal(f.night.status().training!.physical, 'SETTLED'); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(f.controls.length, 1); assert.equal(f.night.cancelAndWake().kind, 'KEPT_CURRENT');
  assert.equal(f.stats().cancels, 1); assert.equal(f.stats().submits, 1); assert.equal(f.stats().switches, 0);
  assert.equal(f.controls.length, 2); await assert.rejects(f.night.runOnce(f.input), /NIGHT_ONCE/);
});

test('cancellation while actual tokenization is pending cannot submit or wake, even before an O3 attempt exists', async t => {
  const f = fixture(t, { holdTokenizer: true }), pending = f.launch();
  assert.equal(f.stats().tokenizerCalls, 1); assert.deepEqual(f.night.cancelAndWake(), { kind: 'WAITING', code: 'LOCAL_WORK_PENDING' });
  assert.equal(f.controls.length, 1); assert.equal(f.stats().submits, 0);
  f.releaseTokenizer(); const review = await pending;
  assert.equal(review.outcome, 'CANCELLED'); assert.equal(review.training, null); assert.equal(review.localPending, false);
  assert.equal(f.controls.length, 1); assert.equal(f.stats().tokenizerCalls, 1); assert.equal(f.stats().submits, 0);
  assert.equal(f.night.cancelAndWake().kind, 'KEPT_CURRENT'); assert.equal(f.controls.length, 2);
});

for (const change of ['close', 'pause'] as const) test('native Host ' + change + ' during tokenization prevents submit without resuming or waking it', async t => {
  const f = fixture(t, { holdTokenizer: true }), pending = f.launch();
  assert.equal(f.stats().tokenizerCalls, 1); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  f.host[change]();
  const state = change === 'close' ? 'CLOSED' : 'PAUSED';
  assert.equal(f.host.snapshot().state, state); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  f.store.validateRun(f.run); // Host lifecycle does not manufacture a separate Store revocation.
  f.releaseTokenizer(); const review = await pending;
  assert.equal(review.outcome, 'FAILED'); assert.equal(review.code, 'HOST_UNAVAILABLE'); assert.equal(review.training, null);
  assert.equal(f.stats().submits, 0); assert.equal(f.stats().tokenizerCalls, 1); assert.equal(f.raw.calls.length, 0);
  const finish = await f.night.finish('KEEP_CURRENT');
  assert.equal(finish.kind, 'KEPT_CURRENT');
  if (finish.kind !== 'KEPT_CURRENT' || finish.wake.kind !== 'UNAVAILABLE') assert.fail(JSON.stringify(finish));
  assert.equal(finish.wake.reason, change === 'close' ? 'closed' : 'paused');
  assert.equal(f.host.snapshot().state, state); assert.equal(f.controls.length, 1); f.store.validateRun(f.run);
});

test('an evaluation result cannot release its original unsettled stage after cancellation', async t => {
  const f = fixture(t, { holdEvaluationSettlement: true }), pending = f.launch(); await tick(); await f.complete();
  assert.equal(f.stats().evaluations, 1); assert.equal(f.night.status().training!.physical, 'HELD');
  assert.equal(f.night.cancelAndWake().kind, 'WAITING'); await pending;
  assert.equal(f.stats().stageCancels, 1);
  assert.deepEqual(f.night.cancelAndWake(), { kind: 'WAITING', code: 'PHYSICAL_SETTLEMENT_PENDING' });
  assert.equal(f.controls.length, 1); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  f.settleEvaluation(); await tick();
  assert.equal(f.night.status().training!.physical, 'SETTLED'); assert.equal(f.controls.length, 1);
  assert.deepEqual(Object.values(f.journal.readAttempt('night-run', 'night-attempt').projection.evaluations), []);
  assert.equal(f.night.cancelAndWake().kind, 'KEPT_CURRENT'); assert.equal(f.controls.length, 2);
  assert.equal(f.stats().stageCancels, 1); assert.equal(f.stats().evaluations, 1); assert.equal(f.stats().switches, 0);
});

test('settled training cannot turn a stale Body observation into wake', async t => {
  const f = fixture(t), pending = f.launch(); await tick(); await f.complete(); await pending; f.at(5200);
  const finish = await f.night.finish('KEEP_CURRENT'); assert.equal(finish.kind, 'KEPT_CURRENT');
  if (finish.kind !== 'KEPT_CURRENT') assert.fail(JSON.stringify(finish));
  assert.equal(finish.wake.kind, 'UNAVAILABLE'); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(f.controls.length, 1); assert.equal(f.stats().switches, 0); f.store.validateRun(f.run);
});

test('lost owner submit acknowledgement stays UNKNOWN and HELD without another attempt or implicit wake', async t => {
  const f = fixture(t, { loseSubmit: true }), review = await f.launch();
  assert.equal(review.outcome, 'FAILED'); assert.equal(review.training!.state, 'UNKNOWN'); assert.equal(review.training!.physical, 'HELD');
  assert.deepEqual(await f.night.finish('KEEP_CURRENT'), { kind: 'WAITING', code: 'PHYSICAL_SETTLEMENT_PENDING' });
  assert.equal(f.night.cancelAndWake().kind, 'WAITING'); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  await assert.rejects(f.night.runOnce(f.input), /NIGHT_ONCE/); assert.equal(f.stats().submits, 1); assert.equal(f.stats().switches, 0);
});

test('explicit night activation transfers the same native Body and original SAY/READ ledgers before fresh wake and one new cognitive opportunity', async t => {
  const f = fixture(t, { withFactory: true });
  const saying = await f.oldAction('SAY'), said = await saying.pending;
  assert.equal(saying.command.kind, 'say'); assert.equal(said.kind === 'SELECTED' && said.option, 'SPEAK');
  assert.equal(said.perception!.commands[0]!.state, 'UNKNOWN'); assert.equal(readNativePerceptualSpeech(f.perception.port), 'unknown');
  const reading = await f.oldAction('READ'); assert.equal(reading.command.kind, 'read');
  assert.equal(f.host.snapshot().logicalPending, true);
  const running = f.launch(), interrupted = await reading.pending; await tick();
  assert(['UNKNOWN', 'NOT_CONTINUED'].includes(interrupted.readContinuation?.status ?? ''));
  assert.equal(interrupted.readContinuation?.result, undefined);
  assert.equal(f.host.snapshot().actualPending, false); assert.equal(f.host.snapshot().logicalPending, false);
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  await f.complete(); assert.equal((await running).outcome, 'CANDIDATE');

  f.at(1100); const loaded = advanced(f.host.advanceBodyControl({ fromMs: 100, toMs: 1100 }));
  f.sample(0); advanced(f.host.advanceBodyControl({ fromMs: 1100, toMs: 1100 }));
  f.at(2100); const rested = advanced(f.host.advanceBodyControl({ fromMs: 1100, toMs: 2100 }));
  assert(rested.state.reserve > loaded.state.reserve && rested.state.reserve < .9);
  assert(rested.state.channels[0]!.fast > 0 && rested.state.channels[0]!.fast < loaded.state.channels[0]!.fast);
  assert(rested.state.channels[0]!.slow > 0 && rested.state.channels[0]!.slow < loaded.state.channels[0]!.slow);
  const before = f.controls.at(-1)!, ledger = f.perception.port.capture().text, calls = f.raw.calls.length;
  assert.equal(calls, f.setupOpportunities()); assert(calls >= 2 && calls <= 8);
  assert.equal(f.commands.length, 2); assert.equal(JSON.parse(ledger).now.unread[0].progress, 'reading now');

  const original = f.beginActivation(); assert.strictEqual(f.night.finish('ACTIVATE'), original);
  assert.deepEqual(await f.night.finish('KEEP_CURRENT'), { kind: 'WAITING', code: 'ACTIVATION_PENDING' });
  const finish = await original;
  if (finish.kind !== 'ACTIVATED' || finish.hostStatus !== 'READY' || finish.host === null || finish.wake?.kind !== 'AWAKE')
    assert.fail(JSON.stringify({ kind: finish.kind, status: f.night.status() }));
  const next = finish.host, wake = finish.wake, packet = f.controls.at(-1)!;
  assert.strictEqual(next, f.hosts[1]); assert.deepEqual(f.factoryModes, ['NORMAL_SLEEP']);
  assert.equal(f.host.snapshot().state, 'CLOSED'); assert.throws(() => f.store.validateRun(f.run), /STALE_RUN/);
  f.store.validateRun(finish.activation.run);
  assert(finish.activation.run.runtimeEpoch > f.run.runtimeEpoch);
  assert.equal(finish.activation.mode, 'OWNER_PORT_FIXTURE'); assert.equal(f.night.status().training!.state, 'ACTIVE');
  assert.equal(f.night.status().activation, 'CONFIRMED'); assert.equal(f.night.status().phase, 'ENDED');
  assert.equal(wake.mode, 'AWAKE_TALKING'); assert.equal(wake.bodyControl.status, 'handed_over');
  assert.equal(wake.body.sequence, 2); assert.equal(wake.body.raw, 0);
  assert.equal(packet.sequence, before.sequence + 1); assert.notEqual(packet.requestId, before.requestId);
  assert.equal(packet.linkSession, before.linkSession); assert.equal(packet.generation, before.generation);
  assert.deepEqual(packet.binding, before.binding); assert.equal(packet.mode, 'AWAKE_TALKING');
  assert.deepEqual(packet.values.drive, [{ channel: 'reserve', value: rested.state.reserve },
    { channel: 'fast:load', value: rested.state.channels[0]!.fast }, { channel: 'slow:load', value: rested.state.channels[0]!.slow }]);
  assert.equal(packet.sourceObservedAtMs, rested.sourceObservedAtMs); assert.equal(packet.sourceExpiresAtMs, rested.sourceExpiresAtMs);
  assert.equal(packet.issuedAtMs, 2100); assert.equal(packet.remainingTtlMs, packet.expiresAtMs - 2100);
  assert.equal(f.perception.port.capture().text, ledger, 'activation and construction neither settle nor replay original edge work');
  assert.equal(f.raw.calls.length, calls); assert.equal(f.commands.length, 2);
  assert.equal(f.stats().switches, 1); assert.equal(f.stats().routeObservations, 1); assert.equal(f.stats().factoryCalls, 1);

  assert.equal(f.completeRead(reading.command as ReadCommand).outcome, 'ADMITTED');
  assert.equal(f.played(saying.command as SayCommand).outcome, 'ADMITTED'); await tick();
  assert.deepEqual(f.receiptCounts, { read: 1, playback: 1 });
  assert.equal(f.raw.calls.length, calls, 'late old nonce callbacks never resume the sleeping old READ continuation');
  assert.equal(f.commands.length, 2); assert.equal(f.vault.requestReceipt(reading.requestId)?.state, 'unknown');
  assert.equal(f.vault.requestReceipt(saying.requestId)?.state, 'unknown');
  assert.equal(readNativePerceptualSpeech(f.perception.port), 'idle'); assert.equal(next.snapshot().bodyMode, 'AWAKE_IDLE');
  assert.equal(JSON.parse(f.perception.port.capture().text).now.read[0].read, f.lateReadText);
  await f.freshCognitive(next);
  assert.equal(f.raw.calls.length, calls + 1); assert.equal(f.vault.reserved, calls + 1);
  assert.equal(f.setupResults.length, calls);
  assert.equal(f.setupResults.filter(value => value.option === 'SPEAK').length, 1);
  assert.equal(f.setupResults.filter(value => value.option === 'ACT').length, 1);
  assert.equal(f.setupResults.filter(value => value.option === 'REST' || value.option === 'SILENT').length, calls - 2);
  assert(f.raw.gates.every(value => value)); assert.equal(f.raw.gates.length, calls + 1);
  assert(f.raw.calls.at(-1)!.messages.includes(f.lateReadText)); assert(f.raw.calls.at(-1)!.messages.includes('Synthetic prior speech.'));
  assert.equal(f.commands.length, 2);
  for (const call of f.raw.calls) {
    const receipt = f.vault.requestReceipt(call.requestId)!; assert.equal(receipt.reserved, true);
    assert.equal(receipt.state, [reading.requestId, saying.requestId].includes(call.requestId) ? 'unknown' : 'completed_no_output');
  }
  const controls = f.controls.length;
  assert.strictEqual(f.night.finish('ACTIVATE'), original); assert.strictEqual(await original, finish);
  assert.strictEqual(await f.night.finish('KEEP_CURRENT'), finish); assert.strictEqual(f.night.cancelAndWake(), finish);
  assert.equal(f.controls.length, controls); assert.equal(f.stats().switches, 1); assert.equal(f.stats().factoryCalls, 1);
});

for (const lostAck of [false, true]) test('night activation ' + (lostAck ? 'lost route ACK' : 'cancellation while route is held')
  + ' stays UNKNOWN after original physical settlement without a Host or replay', async t => {
  const f = fixture(t, { withFactory: true, holdSwitchSettlement: true, lostSwitchAck: lostAck });
  const running = f.launch(); await tick(); await f.complete(); assert.equal((await running).outcome, 'CANDIDATE');
  const original = f.beginActivation(); await tick();
  assert.equal(f.stats().switches, 1); assert.equal(f.night.status().training!.physical, 'HELD');
  assert.equal(f.stats().factoryCalls, 0); assert.equal(f.controls.length, 1);
  if (!lostAck) {
    assert.equal(f.night.status().activation, 'PENDING');
    assert.deepEqual(await f.night.finish('KEEP_CURRENT'), { kind: 'WAITING', code: 'ACTIVATION_PENDING' });
    assert.deepEqual(f.night.cancelAndWake(), { kind: 'WAITING', code: 'ACTIVATION_PENDING' });
  }
  assert.deepEqual(await original, { kind: 'UNKNOWN', code: 'ACTIVATION_UNCONFIRMED' });
  assert.equal(f.night.status().activation, 'UNKNOWN'); assert.equal(f.night.status().training!.physical, 'HELD');
  assert.deepEqual(await f.night.finish('KEEP_CURRENT'), { kind: 'UNKNOWN', code: 'ACTIVATION_UNCONFIRMED' });
  assert.deepEqual(f.night.cancelAndWake(), { kind: 'UNKNOWN', code: 'ACTIVATION_UNCONFIRMED' });
  assert.equal(f.stats().stageCancels, 1); f.store.validateRun(f.run);
  assert.notEqual(f.route().artifactDigest, f.initial.artifactDigest, 'an unconfirmed route is not evidence of retained old weights');
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  f.settleSwitch(); await tick();
  assert.equal(f.night.status().training!.physical, 'SETTLED'); assert.equal(f.night.status().activation, 'UNKNOWN');
  assert.strictEqual(f.night.finish('ACTIVATE'), original); assert.equal((await original).kind, 'UNKNOWN');
  assert.equal(f.night.cancelAndWake().kind, 'UNKNOWN'); assert.equal(f.stats().switches, 1);
  assert.equal(f.stats().factoryCalls, 0); assert.equal(f.controls.length, 1); assert.equal(f.raw.calls.length, 0);
});

for (const failure of ['paused-detach', 'changed-native-config'] as const)
  test('confirmed night activation retains its new run when ' + failure + ' prevents the native successor', async t => {
    const f = fixture(t, { withFactory: true, pauseAtSwitch: failure === 'paused-detach', factoryMismatch: failure === 'changed-native-config' });
    const running = f.launch(); await tick(); await f.complete(); assert.equal((await running).outcome, 'CANDIDATE');
    const original = f.beginActivation(), finish = await original;
    if (finish.kind !== 'ACTIVATED') assert.fail(JSON.stringify(finish));
    assert.equal(finish.hostStatus, 'HOST_INCOMPLETE'); assert.equal(finish.host, null); assert.equal(finish.wake, null);
    assert.equal(finish.code, failure === 'paused-detach' ? 'BODY_HANDOFF_PAUSED' : 'HOST_CONSTRUCTION_FAILED');
    assert.equal(f.night.status().activation, 'CONFIRMED'); assert.equal(f.night.status().phase, 'HOST_INCOMPLETE');
    assert.equal(f.night.status().training!.state, 'ACTIVE'); f.store.validateRun(finish.activation.run);
    assert.throws(() => f.store.validateRun(f.run), /STALE_RUN/); assert.equal(f.controls.length, 1);
    assert.equal(f.stats().factoryCalls, failure === 'paused-detach' ? 0 : 1); assert.equal(f.stats().switches, 1);
    assert.equal(f.raw.calls.length, 0); assert.strictEqual(f.night.finish('ACTIVATE'), original);
    assert.strictEqual(await f.night.finish('KEEP_CURRENT'), finish); assert.strictEqual(f.night.cancelAndWake(), finish);
    assert.equal(f.controls.length, 1); assert.equal(f.stats().switches, 1);
  });

test('confirmed native successor with stale Body remains incomplete until an explicit fresh wake on that successor', async t => {
  const f = fixture(t, { withFactory: true }), running = f.launch(); await tick(); await f.complete(); await running;
  f.at(5200); const original = f.beginActivation(), finish = await original;
  if (finish.kind !== 'ACTIVATED' || finish.host === null || finish.wake?.kind !== 'UNAVAILABLE') assert.fail(JSON.stringify(finish));
  assert.equal(finish.hostStatus, 'HOST_INCOMPLETE'); assert.equal(f.night.status().activation, 'CONFIRMED');
  assert.equal(f.host.snapshot().state, 'CLOSED'); assert.equal(finish.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  f.store.validateRun(finish.activation.run); assert.equal(f.controls.length, 1); assert.equal(f.stats().factoryCalls, 1);
  assert.strictEqual(await f.night.finish('KEEP_CURRENT'), finish);
  f.sample(0); const fresh = f.night.cancelAndWake();
  if (fresh.kind !== 'ACTIVATED' || fresh.wake?.kind !== 'AWAKE') assert.fail(JSON.stringify(fresh));
  assert.strictEqual(fresh.host, finish.host); assert.equal(fresh.hostStatus, 'READY');
  assert.equal(fresh.wake.body.sequence, 2); assert.equal(fresh.wake.body.raw, 0);
  assert.equal(fresh.wake.bodyControl.status, 'not_sent', 'fresh local Body wake cannot renew the expired original engine hold');
  assert.equal(f.controls.length, 1); assert.equal(f.stats().switches, 1); assert.equal(f.stats().factoryCalls, 1);
  assert.equal(f.night.status().training!.state, 'ACTIVE'); assert.strictEqual(f.night.finish('ACTIVATE'), original);
  assert.strictEqual(await original, finish, 'the once activation promise retains its original observation');
  assert.strictEqual(await f.night.finish('KEEP_CURRENT'), fresh); assert.equal(f.raw.calls.length, 0);
});


// Same original Host/Store/O3 fixture above, now with independently settling pre-sleep owner ports.
function automaticPort() {
  type Value = NightPreSleepCopy | NightLightResult | NightDreamResult;
  type Kind = 'FREEZE' | 'LIGHT' | 'DREAM';
  const stages: Array<{ kind: Kind; reference: NightPreSleepCopy | null; cancels: number;
    complete(value?: Value, referenceDigest?: string): void; settle(operationId?: string): void }> = [];
  let lightRefs: NightLightResult['publishedRefs'] = [];
  function stage<T extends Value>(kind: Kind, value: T, referenceDigest: string, reference: NightPreSleepCopy | null): NightOwnerStage<T> {
    const operationId = 'synthetic-auto-' + stages.length;
    const result = deferred<{ operationId: string; referenceDigest: string; value: T }>();
    const settled = deferred<{ operationId: string; status: 'PHYSICALLY_SETTLED'; receiptDigest: string }>();
    const observed = { kind, reference, cancels: 0,
      complete(override: Value = value, digest = referenceDigest) { result.resolve({ operationId, referenceDigest: digest, value: override as T }); },
      settle(id = operationId) { settled.resolve({ operationId: id, status: 'PHYSICALLY_SETTLED', receiptDigest: h(64) }); } };
    stages.push(observed);
    return { operationId, result: result.promise, settled: settled.promise, cancel() { observed.cancels++; } };
  }
  const owner: NightAutomaticOwner = { mode: 'OWNER_PORT_FIXTURE',
    freezeCurrent(input) { return stage('FREEZE', { kind: 'PRE_SLEEP_SELF_COPY', referenceDigest: input.referenceDigest,
      snapshotDigest: h(61), receiptDigest: h(62) }, input.referenceDigest, null); },
    light(input) { return stage('LIGHT', { completeDialogues: 1, sourceDigest: h(63), publishedRefs: lightRefs,
      receiptDigest: h(64) }, input.reference.referenceDigest, input.reference); },
    dream(input) { return stage('DREAM', { proposalCount: 9, receiptDigest: h(65) }, input.reference.referenceDigest, input.reference); },
  };
  return { owner, stages, refs(refs: NightLightResult['publishedRefs']) { lightRefs = refs; } };
}
async function autoUntil(f: ReturnType<typeof fixture>, expected: NonNullable<NightStatus['automatic']>['phase']) {
  for (let i = 0; i < 32; i++) {
    await tick(); const status = await f.night.advanceAutomatic();
    if (status.automatic?.phase === expected) return status;
  }
  assert.fail('automatic phase not observed: ' + expected + ' ' + JSON.stringify(f.night.status()));
}
const autoInput = (input: NightInput, plan = { light: true, deep: true, dream: true }, finish: 'KEEP_CURRENT' | 'ACTIVATE' = 'KEEP_CURRENT') =>
  ({ requestId: 'synthetic-explicit-sleep-plan', plan, finish, input });

test('OWNER_FINISH holds completed native Light until explicit finish without replay or cancelled outcome', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  await f.night.runAutomatic({ ...autoInput(f.input, { light: true, deep: false, dream: false }), wakePolicy: 'OWNER_FINISH' });
  assert.equal(f.night.status().automatic?.phase, 'FREEZE');
  a.stages[0]!.complete(); a.stages[0]!.settle(); await autoUntil(f, 'LIGHT');
  a.stages[1]!.complete(); await tick();
  assert.deepEqual(await f.night.finish('KEEP_CURRENT'), { kind: 'WAITING', code: 'LOCAL_WORK_PENDING' });
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  a.stages[1]!.settle(); const ready = await autoUntil(f, 'WAKE');
  assert.equal(ready.automatic!.ownerPhysicalPending, false); assert.equal(ready.wake, null);
  for (let i = 0; i < 4; i++) await f.night.advanceAutomatic();
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(a.stages.length, 2);
  assert.equal(f.controls.length, 1); assert.equal(f.stats().submits, 0);
  assert.equal((await f.night.finish('KEEP_CURRENT')).kind, 'KEPT_CURRENT');
  const done = f.night.status(); assert.equal(done.automatic!.phase, 'DONE');
  assert.equal(done.automatic!.finishKind, 'KEPT_CURRENT'); assert.notEqual(done.outcome, 'CANCELLED');
  assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE'); assert.equal(f.controls.length, 2);
  assert(a.stages.every(stage => stage.cancels === 0));
  await f.night.finish('KEEP_CURRENT'); await f.night.advanceAutomatic();
  assert.equal(a.stages.length, 2); assert.equal(f.controls.length, 2);
});

for (const ending of ['failure', 'cancel', 'unknown'] as const)
test('OWNER_FINISH retains original ' + ending + ' settlement semantics', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  await f.night.runAutomatic({ ...autoInput(f.input), wakePolicy: 'OWNER_FINISH' });
  assert.equal(a.stages.length, 1);
  if (ending === 'cancel') assert.equal(f.night.cancelAndWake().kind, 'WAITING');
  a.stages[0]!.complete(undefined, ending === 'failure' ? h(999) : undefined); await tick();
  assert.equal((await f.night.finish('KEEP_CURRENT')).kind, 'WAITING');
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  a.stages[0]!.settle(ending === 'unknown' ? 'unrelated-operation' : undefined);
  const end = await autoUntil(f, ending === 'unknown' ? 'BLOCKED' : 'DONE');
  if (ending === 'unknown') {
    assert.equal(end.automatic!.code, 'OWNER_SETTLEMENT_UNKNOWN');
    assert.equal(f.night.cancelAndWake().kind, 'WAITING');
    assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(f.controls.length, 1);
  } else {
    assert.equal(end.outcome, ending === 'failure' ? 'FAILED' : 'CANCELLED');
    assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE');
  }
  assert.equal(a.stages.length, 1); assert.equal(f.stats().submits, 0);
});

test('automatic original native night requires each owner settlement, publishes LIGHT refs through original material, runs O3 once and wakes confirmed successor', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner, withFactory: true }); a.refs([f.extra.ref]);
  const input = { ...f.input, material: { ...f.input.material, publishedRefs: [f.old.ref, f.recent.ref, f.evaluation.ref] } };
  const first = await f.night.runAutomatic(autoInput(input, undefined, 'ACTIVATE'));
  assert.equal(first.automatic!.phase, 'FREEZE'); assert.equal(a.stages.length, 1); assert.equal(first.localPending, true);
  assert.equal(first.automatic!.ownerPhysicalPending, true); assert.equal(f.stats().submits, 0);
  a.stages[0]!.complete(); await tick(); await f.night.advanceAutomatic();
  assert.equal(a.stages.length, 1, 'freeze result is not physical settlement'); assert.equal(f.controls.length, 1);
  a.stages[0]!.settle(); await autoUntil(f, 'LIGHT');
  assert.equal(a.stages[1]!.reference!.referenceDigest, f.initial.artifactDigest);
  a.stages[1]!.complete(); await tick(); await f.night.advanceAutomatic(); assert.equal(f.stats().submits, 0);
  a.stages[1]!.settle(); await autoUntil(f, 'DEEP'); await tick();
  assert.equal(f.stats().submits, 1); assert.equal(f.stats().tokenizerCalls, 3);
  assert.equal(f.currentTask().replay.kl.referenceVersionDigest, a.stages[1]!.reference!.referenceDigest);
  assert.deepEqual(f.input.material.publishedRefs, [f.old.ref, f.recent.ref, f.extra.ref, f.evaluation.ref]);
  assert.equal(f.night.status().material!.eligibleTrainRows, 3); assert.equal(f.night.status().material!.evalRows, 1);
  assert(!f.tokenized.some(row => row.text === evalText));
  const selectedRows = [...f.currentTask().train]; await f.complete(false);
  await f.night.advanceAutomatic(); assert.equal(a.stages.length, 2, 'DEEP result cannot start DREAM while O3 is held');
  f.settled.resolve({ ...f.identity(), status: 'PHYSICALLY_SETTLED', receiptDigest: h(92) }); await autoUntil(f, 'DREAM');
  assert.equal(a.stages.length, 3); assert.deepEqual(a.stages[2]!.reference, a.stages[1]!.reference);
  assert.deepEqual(await f.night.finish('ACTIVATE'), { kind: 'WAITING', code: 'LOCAL_WORK_PENDING' });
  a.stages[2]!.complete(); a.stages[2]!.settle(); const done = await autoUntil(f, 'DONE');
  assert.equal(done.outcome, 'CANDIDATE'); assert.equal(done.activation, 'CONFIRMED'); assert.equal(done.automatic!.finishKind, 'ACTIVATED');
  assert.equal(done.automatic!.dream!.proposalCount, 9); assert.deepEqual(f.currentTask().train, selectedRows, 'dream proposals never enter same-night training');
  assert.equal(f.stats().submits, 1); assert.equal(f.stats().switches, 1); assert.equal(f.stats().factoryCalls, 1);
  assert.equal(f.host.snapshot().state, 'CLOSED'); assert.equal(f.hosts[1]!.snapshot().bodyMode, 'AWAKE_IDLE');
  assert.equal(f.raw.calls.length, 0); assert.equal(f.controls.length, 2);
  await assert.rejects(f.night.runAutomatic(autoInput(input)), /NIGHT_ONCE/);
  await assert.rejects(f.night.runOnce(input), /NIGHT_ONCE/);
  await f.night.advanceAutomatic(); assert.equal(a.stages.length, 3); assert.equal(f.stats().switches, 1);
});

test('automatic native sleep drains the original held Raw promise before calling the frozen-self owner', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  f.hear('Synthetic current request before explicit sleep plan.');
  const held = f.raw.hold(JSON.stringify({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(option => [option, 0])), payloads: {} }));
  const pending = f.host.considerCognitive({ requestId: 'synthetic-held-before-sleep', selection: f.host.select({ ...emptySlots(), goal: f.old.ref }) });
  await tick(); assert.deepEqual(f.raw.gates, [true]); let released = false;
  try {
    assert.equal(f.host.snapshot().actualPending, true);
    const draining = await f.night.runAutomatic(autoInput(f.input, { light: true, deep: false, dream: false }));
    assert.equal(draining.automatic!.phase, 'DRAIN'); assert.equal(a.stages.length, 0);
    await f.night.advanceAutomatic(); assert.equal(a.stages.length, 0);
    held.release(); released = true; assert.equal((await pending).kind, 'UNKNOWN');
    await autoUntil(f, 'FREEZE'); assert.equal(a.stages.length, 1); assert.equal(f.stats().submits, 0);
    f.night.cancelAndWake(); a.stages[0]!.settle(); await autoUntil(f, 'DONE');
    assert.equal(a.stages[0]!.cancels, 1); assert.equal(a.stages.length, 1);
  } finally { if (!released) held.release(); await pending; }
});

test('automatic cancellation holds until the original owner settles and cannot launch a later phase from its late result', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  await f.night.runAutomatic(autoInput(f.input));
  assert.equal(f.night.cancelAndWake().kind, 'WAITING'); assert.equal(f.night.cancelAndWake().kind, 'WAITING');
  assert.equal(a.stages[0]!.cancels, 1); a.stages[0]!.complete(); await tick();
  const held = await f.night.advanceAutomatic(); assert.equal(held.automatic!.ownerPhysicalPending, true);
  assert.equal(f.controls.length, 1); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  a.stages[0]!.settle(); const done = await autoUntil(f, 'DONE');
  assert.equal(done.outcome, 'CANCELLED'); assert.equal(f.stats().submits, 0); assert.equal(a.stages.length, 1);
  assert.equal(f.controls.length, 2); assert.equal(done.automatic!.finishKind, 'KEPT_CURRENT');
});

test('automatic absent owner and empty plan consume once but never create fake phase execution or enter sleep', async t => {
  const f = fixture(t); const unavailable = await f.night.runAutomatic(autoInput(f.input));
  assert.equal(unavailable.automatic!.phase, 'BLOCKED'); assert.equal(unavailable.automatic!.code, 'AUTOMATIC_OWNER_UNAVAILABLE');
  assert.equal(f.controls.length, 0); assert.equal(f.stats().submits, 0);
  await assert.rejects(f.night.runAutomatic(autoInput(f.input)), /NIGHT_ONCE/);
  const a = automaticPort(), invalid = fixture(t, { automatic: a.owner });
  const rejected = await invalid.night.runAutomatic(autoInput(invalid.input, { light: false, deep: false, dream: false }));
  assert.equal(rejected.code, 'INVALID_INPUT'); assert.equal(a.stages.length, 0); assert.equal(invalid.controls.length, 0);
  await assert.rejects(invalid.night.runOnce(invalid.input), /NIGHT_ONCE/);
});

test('automatic frozen-self digest mismatch cannot supply LIGHT or KL and only wakes after original physical settlement', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  await f.night.runAutomatic(autoInput(f.input)); a.stages[0]!.complete(undefined, h(999)); await tick();
  assert.equal((await f.night.advanceAutomatic()).automatic!.phase, 'FREEZE');
  assert.equal(f.controls.length, 1); a.stages[0]!.settle(); const done = await autoUntil(f, 'DONE');
  assert.equal(done.outcome, 'FAILED'); assert.equal(done.automatic!.code, 'OWNER_RESULT_INVALID');
  assert.equal(done.automatic!.referenceDigest, null); assert.equal(a.stages.length, 1); assert.equal(f.stats().submits, 0);
});

test('automatic unrelated settlement stays UNKNOWN, holds sleep and is never retried', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  await f.night.runAutomatic(autoInput(f.input)); a.stages[0]!.complete(); a.stages[0]!.settle('another-operation');
  const unknown = await autoUntil(f, 'BLOCKED');
  assert.equal(unknown.automatic!.code, 'OWNER_SETTLEMENT_UNKNOWN'); assert.equal(unknown.automatic!.ownerPhysicalPending, true);
  assert.equal(f.night.cancelAndWake().kind, 'WAITING'); await f.night.advanceAutomatic();
  assert.equal(a.stages.length, 1); assert.equal(f.controls.length, 1); assert.equal(f.stats().submits, 0);
});

test('automatic lost freeze acknowledgement retains its original physical uncertainty without retry or wake', async t => {
  let calls = 0;
  const owner: NightAutomaticOwner = { mode: 'OWNER_PORT_FIXTURE', freezeCurrent() { calls++; throw new Error('SYNTHETIC_LOST_ACK'); } };
  const f = fixture(t, { automatic: owner });
  const unknown = await f.night.runAutomatic(autoInput(f.input, { light: false, deep: true, dream: false }));
  assert.equal(unknown.automatic!.code, 'OWNER_SUBMISSION_UNKNOWN'); assert.equal(unknown.automatic!.ownerPhysicalPending, true);
  assert.equal(f.night.cancelAndWake().kind, 'WAITING'); await f.night.advanceAutomatic();
  assert.equal(calls, 1); assert.equal(f.stats().submits, 0); assert.equal(f.controls.length, 1);
});

test('automatic rejected O3 heldout gate keeps current weights and does not turn quality FAIL into activation', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner, withFactory: true }); f.metric(11);
  await f.night.runAutomatic(autoInput(f.input, { light: false, deep: true, dream: false }, 'ACTIVATE'));
  a.stages[0]!.complete(); a.stages[0]!.settle(); await autoUntil(f, 'DEEP'); await tick(); await f.complete();
  const done = await autoUntil(f, 'DONE'); assert.equal(done.outcome, 'NO_CANDIDATE');
  assert.equal(done.training!.state, 'CANCELLED', 'original KEEP_CURRENT cancels the closed rejected attempt; journal FAIL remains below');
  assert.equal(done.automatic!.finishKind, 'KEPT_CURRENT'); assert.equal(f.stats().switches, 0); assert.equal(f.stats().factoryCalls, 0);
  assert.deepEqual(Object.values(f.journal.readAttempt('night-run', 'night-attempt').projection.evaluations), ['FAIL']);
  f.store.validateRun(f.run); assert.equal(f.controls.length, 2);
});

test('automatic wake waits for a fresh real Body observation and does not reset its age or substitute a healthy state', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  await f.night.runAutomatic(autoInput(f.input, { light: false, deep: false, dream: true }));
  a.stages[0]!.complete(); a.stages[0]!.settle(); await autoUntil(f, 'DREAM');
  f.at(5200); a.stages[1]!.complete(); a.stages[1]!.settle(); const waiting = await autoUntil(f, 'WAKE');
  assert.equal(waiting.wake!.kind, 'UNAVAILABLE'); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(f.controls.length, 1); f.sample(0); const done = await autoUntil(f, 'DONE');
  assert.equal(done.wake!.kind, 'AWAKE'); if (done.wake!.kind !== 'AWAKE') assert.fail();
  assert.equal(done.wake!.body.sequence, 2); assert.equal(done.wake!.body.raw, 0); assert.equal(a.stages.length, 2);
});


test('automatic sleep cannot reenter owner submission from the original body-control send callback', async t => {
  const a = automaticPort(); let insideSend = false, reentries = 0;
  let f!: ReturnType<typeof fixture>;
  const owner: NightAutomaticOwner = { ...a.owner, freezeCurrent(input) { assert.equal(insideSend, false); return a.owner.freezeCurrent(input); } };
  f = fixture(t, { automatic: owner, onBodyControl(packet) {
    if (packet.mode !== 'NORMAL_SLEEP') return;
    insideSend = true;
    try { void f.night.advanceAutomatic(); reentries++; assert.equal(a.stages.length, 0); }
    finally { insideSend = false; }
  } });
  const started = await f.night.runAutomatic(autoInput(f.input, { light: false, deep: false, dream: true }));
  assert.equal(started.automatic!.phase, 'FREEZE'); assert.equal(a.stages.length, 1); assert.equal(reentries, 1);
  assert.equal(f.night.cancelAndWake().kind, 'WAITING'); a.stages[0]!.settle(); await autoUntil(f, 'DONE');
  assert.equal(a.stages.length, 1); assert.equal(a.stages[0]!.cancels, 1);
});


test('automatic failed post-training DREAM cannot activate an otherwise registered candidate', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner, withFactory: true });
  await f.night.runAutomatic(autoInput(f.input, { light: false, deep: true, dream: true }, 'ACTIVATE'));
  a.stages[0]!.complete(); a.stages[0]!.settle(); await autoUntil(f, 'DEEP'); await tick(); await f.complete();
  await autoUntil(f, 'DREAM'); assert.equal(f.night.status().outcome, 'CANDIDATE');
  assert.equal(f.night.status().training!.state, 'REGISTERED'); const registered = f.night.status().candidate;
  a.stages[1]!.complete(undefined, h(999)); a.stages[1]!.settle(); const done = await autoUntil(f, 'DONE');
  assert.equal(done.outcome, 'FAILED'); assert.equal(done.automatic!.code, 'OWNER_RESULT_INVALID');
  assert.equal(done.automatic!.finishKind, 'KEPT_CURRENT'); assert.equal(f.stats().switches, 0);
  assert.equal(f.stats().factoryCalls, 0); assert.equal(done.activation, 'NOT_REQUESTED');
  assert.deepEqual(Object.values(f.journal.readAttempt('night-run', 'night-attempt').projection.evaluations), ['PASS']);
  assert.deepEqual(done.candidate, registered, 'candidate evidence survives even though this automatic activation is closed');
  f.store.validateRun(f.run); assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE');
});


// LIGHT_ONLY is a real original Night phase plan without any training dependencies.
// The current-self owner below is explicitly a synthetic, independently settling port.
const lightInput = () => ({ requestId: 'synthetic-light-only', plan: { light: true, deep: false, dream: false },
  finish: 'KEEP_CURRENT' as const, input: { mode: 'LIGHT_ONLY' as const, referenceVersionDigest: h(8) } });
function lightFixture(t: TestContext) {
  const f = fixture(t), a = automaticPort();
  const owner = { ...a.owner, mode: 'NATIVE_OWNER' as const };
  const night = createNightConsolidation({ mode: 'LIGHT_ONLY', run: f.run, host: f.host, automatic: owner });
  t.after(() => { for (const stage of a.stages) { stage.complete(); stage.settle(); } night.cancelAndWake(); });
  return { ...f, night, stages: a.stages, owner };
}
test('physiological phase gates admit each original learning job once without restarting a held job after a phase change', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  await f.night.runAutomatic({ ...autoInput(f.input), wakePolicy: 'OWNER_FINISH', phasePolicy: 'PHYSIOLOGY_OWNER' });
  await f.night.advanceAutomatic('LIGHT');
  a.stages[0]!.complete(); a.stages[0]!.settle(); await tick();
  await f.night.advanceAutomatic(); assert.equal(a.stages.length, 1, 'opt-in admission needs the current phase, not a previous sample');
  await f.night.advanceAutomatic('DEEP'); assert.equal(a.stages.length, 1); assert.equal(f.night.status().automatic!.phase, 'LIGHT');
  await f.night.advanceAutomatic('LIGHT'); assert.equal(a.stages.length, 2);
  a.stages[1]!.complete(); await tick(); await f.night.advanceAutomatic('REPLAY');
  assert.equal(a.stages.length, 2); assert.equal(f.stats().submits, 0); assert.equal(a.stages[1]!.cancels, 0);
  a.stages[1]!.settle(); await tick(); await f.night.advanceAutomatic('LIGHT');
  assert.equal(f.night.status().automatic!.phase, 'DEEP'); assert.equal(f.stats().submits, 0);
  for (let i = 0; i < 12 && f.stats().submits === 0; i++) { await f.night.advanceAutomatic('DEEP'); await tick(); }
  assert.equal(f.stats().submits, 1); await f.night.advanceAutomatic('REPLAY'); assert.equal(a.stages.length, 2);
  await f.complete();
  for (let i = 0; i < 12 && f.night.status().automatic!.phase !== 'DREAM'; i++) { await f.night.advanceAutomatic('LIGHT'); await tick(); }
  assert.equal(f.night.status().automatic!.phase, 'DREAM'); assert.equal(a.stages.length, 2);
  await f.night.advanceAutomatic('REPLAY'); assert.equal(a.stages.length, 3);
  a.stages[2]!.complete(); a.stages[2]!.settle(); await tick(); await f.night.advanceAutomatic('REPLAY');
  assert.equal(f.night.status().automatic!.phase, 'WAKE');
  for (const p of ['LIGHT', 'DEEP', 'REPLAY', 'LIGHT'] as const) await f.night.advanceAutomatic(p);
  assert.deepEqual(a.stages.map(s => s.kind), ['FREEZE', 'LIGHT', 'DREAM']); assert.equal(f.stats().submits, 1);
  assert.deepEqual(f.night.status().automatic!.physiology!.skippedStages, []);
  await f.night.advanceAutomatic('WAKE'); assert.equal((await f.night.finish('KEEP_CURRENT')).kind, 'KEPT_CURRENT');
  assert.equal(f.night.status().automatic!.phase, 'DONE'); assert.notEqual(f.night.status().outcome, 'CANCELLED');
});
test('natural wake retains the held Light result and explicitly skips unstarted deep/replay without later replay', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner });
  assert.equal(f.host.enterNormalSleep().kind, 'SLEEPING'); assert.equal(f.controls.length, 1);
  await f.night.runAutomatic({ ...autoInput(f.input), wakePolicy: 'OWNER_FINISH', phasePolicy: 'PHYSIOLOGY_OWNER' });
  const entered = f.night.status().sleep!;assert.equal(entered.kind, 'SLEEPING');
  assert.equal(entered.kind === 'SLEEPING' && entered.changed, false);
  assert.equal(f.controls.length, 1, 'same original Host entry is idempotent');
  a.stages[0]!.complete(); a.stages[0]!.settle(); await tick(); await f.night.advanceAutomatic('LIGHT');
  a.stages[1]!.complete(); await tick(); await f.night.advanceAutomatic('WAKE');
  assert.equal((await f.night.finish('KEEP_CURRENT')).kind, 'WAITING'); assert.equal(a.stages[1]!.cancels, 0);
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  a.stages[1]!.settle(); await tick(); await f.night.advanceAutomatic('DEEP');
  const ready = f.night.status(); assert.equal(ready.automatic!.phase, 'WAKE'); assert(ready.automatic!.light);
  assert.deepEqual(ready.automatic!.physiology!.skippedStages, ['DEEP', 'DREAM']);
  assert.equal(ready.automatic!.physiology!.wakeRequested, true); assert.equal(f.stats().submits, 0);
  await f.night.finish('KEEP_CURRENT'); await f.night.advanceAutomatic('REPLAY');
  assert.equal(f.night.status().automatic!.phase, 'DONE'); assert.notEqual(f.night.status().outcome, 'CANCELLED');
  assert.equal(a.stages.length, 2); assert.equal(f.controls.length, 2);
});
test('original Host monotonic sleep phases cross a held LIGHT job and natural wake skips unstarted jobs', async t => {
  const a = automaticPort(), f = fixture(t, { automatic: a.owner }); let now = 0, preparations = 0;
  const subject = createSubjectSleep({ physiology: { wakeTauMs: 100000, sleepTauMs: 100000, circadianPeriodMs: 86400000, circadianAmplitude: 0,
    sleepThreshold: .7, wakeThreshold: .1, minimumSleepMs: 100, maximumSleepMs: 1000,
    v2: { profile: 'PHYSIOLOGY_V2', fatigueWorkTauMs: 1000, fatigueIdleTauMs: 2000, fatigueSleepTauMs: 1000,
      criticalPressure: .9, criticalDwellMs: 0, reentryDelayMs: 1000, stages: { lightMs: 100, deepMs: 200, replayMs: 100 },
      recovery: { light: 1, deep: 2, replay: 1 } } }, initial: { pressure: .99, circadianPhase: 0 },
    plans: [{ id: 'sleep', text: 'Sleep now; internal stages are automatic.', stages: { light: true, deep: true, dream: true }, finish: 'KEEP_CURRENT' }],
    intervalMs: 50, opportunityIntervalMs: 1000, maximumOpportunities: 0, clock: () => now, bodyMode: () => f.host.snapshot().bodyMode,
    prepare() { preparations++; return { night: f.night, input: f.input }; },
    v2: { ownerEpoch: 'synthetic-real-host', clockDomain: 'synthetic-owner-ms', host: {
      enterNormalSleep: () => f.host.enterNormalSleep(), wakeFromSleep: () => f.host.wakeFromSleep(),
      isPhysicallySettled: () => !f.host.snapshot().logicalPending && !f.host.snapshot().actualPending && f.commands.length === 0 } } });
  subject.tick(); await tick(); assert.equal(f.controls.length, 1); assert.equal(a.stages.length, 1); assert.equal(preparations, 1);
  a.stages[0]!.complete(); a.stages[0]!.settle();
  for (let i = 0; i < 12 && a.stages.length < 2; i++) { await tick(); subject.tick(); }
  assert.equal(a.stages.length, 2); assert.equal(a.stages[1]!.kind, 'LIGHT');
  a.stages[1]!.complete(); await tick(); // A logical result is not physical settlement.
  for (const [at, phase, elapsed, cycle] of [[150, 'DEEP', 50, 0], [350, 'REPLAY', 50, 0], [850, 'LIGHT', 50, 2]] as const) {
    now = at; subject.tick(); await tick(); const v = subject.snapshot().physiology.v2!;
    assert.equal(v.state, 'ASLEEP'); assert.equal(v.phase, phase); assert.equal(v.phaseElapsedMs, elapsed); assert.equal(v.cycleIndex, cycle);
    assert.equal(v.p16.values[9], 0); assert.equal(v.restorationEligible, false); assert.equal(a.stages.length, 2);
    assert.equal(f.stats().submits, 0); assert.equal(a.stages[1]!.cancels, 0);
  }
  now = 1000; subject.tick(); await tick();
  assert.equal(subject.snapshot().v2!.episode!.wakeReason, 'PHYSIOLOGICAL'); assert.equal(subject.snapshot().physiology.v2!.state, 'WAKING');
  assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP'); assert.equal(f.night.status().automatic!.phase, 'LIGHT');
  now = 1550; subject.tick(); await tick();
  assert.equal(subject.snapshot().physiology.v2!.phase, 'REPLAY'); assert.equal(subject.snapshot().physiology.v2!.phaseElapsedMs, 50);
  assert.equal(subject.snapshot().physiology.v2!.cycleIndex, 3); assert.equal(subject.snapshot().physiology.v2!.p16.values[9], 0); assert.equal(f.controls.length, 1);
  a.stages[1]!.settle();
  for (let i = 0; i < 12 && subject.snapshot().v2!.episode !== null; i++) { await tick(); subject.tick(); }
  assert.equal(subject.snapshot().v2!.episode, null); assert.equal(f.night.status().automatic!.phase, 'DONE');
  assert.equal(f.host.snapshot().bodyMode, 'AWAKE_IDLE'); assert.equal(f.controls.length, 2);
  assert.deepEqual(f.night.status().automatic!.physiology!.skippedStages, ['DEEP', 'DREAM']);
  assert.deepEqual(a.stages.map(s => s.kind), ['FREEZE', 'LIGHT']); assert.equal(f.stats().submits, 0);
  assert.equal(subject.snapshot().physiology.v2!.lastSleep!.quality, null); assert.equal(subject.snapshot().physiology.v2!.lastSleep!.restorationMs, 0);
  assert.equal(subject.snapshot().v2!.lastEpisode!.cause, 'PHYSIOLOGICAL_PRESSURE'); assert.equal(preparations, 1);
  assert.notEqual(f.night.status().outcome, 'CANCELLED'); assert.equal(a.stages[1]!.cancels, 0); assert.equal(f.raw.calls.length, 0); subject.close();
});
test('LIGHT_ONLY constructs without O3/material/tokenizer, advances original freeze/light/wake and keeps the same run', async t => {
  const f = lightFixture(t), before = f.route();
  const started = await f.night.runAutomatic(lightInput());
  assert.equal(started.automatic!.phase, 'FREEZE'); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  assert.equal(started.training, null); assert.equal(started.material, null); assert.equal(started.selection, null);
  f.stages[0]!.complete(); await tick(); await f.night.advanceAutomatic(); assert.equal(f.stages.length, 1);
  f.stages[0]!.settle(); await autoUntil(f, 'LIGHT');
  f.stages[1]!.complete(); await tick(); await f.night.advanceAutomatic(); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  f.stages[1]!.settle(); const done = await autoUntil(f, 'DONE');
  assert.equal(done.automatic!.finishKind, 'KEPT_CURRENT'); assert.equal(done.wake!.kind, 'AWAKE');
  assert.equal(done.activation, 'NOT_REQUESTED'); assert.equal(done.candidate, null); assert.equal(done.training, null);
  assert.deepEqual(f.route(), before); f.store.validateRun(f.run);
  assert.deepEqual(f.stages.map(s => s.kind), ['FREEZE', 'LIGHT']);
  assert.equal(f.stats().tokenizerCalls, 0); assert.equal(f.stats().submits, 0); assert.equal(f.stats().factoryCalls, 0);
  assert.equal(f.raw.calls.length, 0); await assert.rejects(f.night.runAutomatic(lightInput()), /NIGHT_ONCE/);
});
test('LIGHT_ONLY cancellation retains original owner physical hold and never launches the next phase', async t => {
  const f = lightFixture(t); await f.night.runAutomatic(lightInput());
  f.stages[0]!.complete(); await tick();
  assert.equal(f.night.cancelAndWake().kind, 'WAITING'); assert.equal(f.night.cancelAndWake().kind, 'WAITING');
  assert.equal(f.stages[0]!.cancels, 1); assert.equal(f.host.snapshot().bodyMode, 'NORMAL_SLEEP');
  f.stages[0]!.settle(); const done = await autoUntil(f, 'DONE');
  assert.equal(done.outcome, 'CANCELLED'); assert.equal(done.wake!.kind, 'AWAKE'); assert.equal(f.stages.length, 1);
});
test('LIGHT_ONLY rejects training, dream, activation, foreign reference and fixture-owner substitutions before work', async t => {
  const f = lightFixture(t);
  assert.throws(() => createNightConsolidation({ mode: 'LIGHT_ONLY', run: f.run, host: f.host,
    automatic: { ...f.owner, mode: 'OWNER_PORT_FIXTURE' } }), /NIGHT_LIGHT_ONLY_OWNER/);
  const cases = [
    { ...lightInput(), plan: { light: true, deep: true, dream: false } },
    { ...lightInput(), plan: { light: true, deep: false, dream: true } },
    { ...lightInput(), finish: 'ACTIVATE' as const },
    { ...lightInput(), input: f.input },
  ];
  for (const input of cases) {
    const night = createNightConsolidation({ mode: 'LIGHT_ONLY', run: f.run, host: f.host, automatic: f.owner });
    const rejected = await night.runAutomatic(input); assert.equal(rejected.code, 'INVALID_INPUT');
    assert.equal(rejected.sleep, null); assert.equal(f.stages.length, 0);
  }
  const once = await f.night.runOnce(f.input); assert.equal(once.code, 'LIGHT_ONLY_AUTOMATIC_REQUIRED');
  assert.equal(once.sleep, null); assert.equal(f.stages.length, 0);
  const other = createNightConsolidation({ mode: 'LIGHT_ONLY', run: f.run, host: f.host, automatic: f.owner });
  await other.runAutomatic(lightInput()); f.stages[0]!.complete(undefined, h(999)); f.stages[0]!.settle();
  for (let i = 0; i < 3; i++) { await tick(); await other.advanceAutomatic(); }
  assert.equal(other.status().automatic!.code, 'OWNER_RESULT_INVALID'); assert.equal(f.stages.length, 1);
  other.cancelAndWake();
});
