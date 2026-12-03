/** Finite synthetic native Body/memory -> AFFECT -> cognitive selection check.
 * Both artifacts are caller-pinned. Selection is observed, never dispatched.
 * H8 is public synthetic coverage; H576 is byte identity, not quality/permission. */
import { createHash } from 'node:crypto';
import { closeSync, fstatSync, fsyncSync, mkdtempSync, openSync, readSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { BodyStateOwner } from '../src/body-state.ts';
import type { BodyChannel } from '../src/body-state.ts';
import { AFFECT_FEATURE_SCHEMA } from '../src/affect-feature-contract.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import type { AffectShadowSnapshot } from '../src/affect-feature-shadow.ts';
import type { AffectBodyObservation } from '../src/affect-body-source.ts';
import { inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectWeights, AffectWeightsInspection } from '../src/affect-network.ts';
import { AFFECT_OUTPUT_SLEW_POLICY } from '../src/affect-output-dynamics.ts';
import { createCognitiveAffectPolicy } from '../src/cognitive-affect-policy.ts';
import { createCognitiveCycleRuntime } from '../src/cognitive-cycle-runtime.ts';
import type { CognitiveDecisionTrace, CognitiveNativeSources, CognitivePolicyRead } from '../src/cognitive-cycle-runtime.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionV4, DecisionVector } from '../src/cognitive-decision-codec.ts';
import { DECISION_FEATURES, FIXED_DECISION_POLICY, MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask, DecisionModulation, DecisionSelection } from '../src/cognitive-decision-policy.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import type { RunTicket, SourceRef } from '../src/contracts.ts';

const FLAGS = ['--initial-manifest', '--initial-manifest-sha256', '--initial-weights', '--initial-weights-sha256',
  '--trained-manifest', '--trained-manifest-sha256', '--trained-weights', '--trained-weights-sha256',
  '--expected-hidden-size', '--report'] as const;
const BODY = Object.freeze([20, 20, 80, 80, 40, 40, 0, 0, 100, 100, 60, 60, 30, 30, 70, 70]);
const TTL = 60_000, INTERVAL = 2000, THRESHOLD = 1e-12;
const WHO = { tenantId: 'synthetic-cognitive-affect', subjectId: 'subject', personaId: 'persona', relationshipId: 'private' };
const DOMAIN = 'synthetic-cognitive-affect-monotonic';
const MODEL: DecisionV4 = { version: 4,
  z: { THINK: 0.2, RECALL: -0.2, SPEAK: 0.3, ASK: -0.1, ACT: 0.2, REST: 0.1, SILENT: 0 },
  payloads: { THINK: { note: 'Synthetic private candidate.' }, RECALL: { query: 'Synthetic query.' },
    SPEAK: { text: 'Synthetic public candidate.' }, ASK: { text: 'Synthetic question?', purpose: 'clarify_input' },
    ACT: { action: 'READ_MAIL', selectedId: 'current-inbox' } } };
type Arm = 'initial' | 'trained';
type Artifact = Readonly<{ weights: AffectWeights; info: AffectWeightsInspection; manifestSha256: string }>;
type ArtifactAudit = AffectWeightsInspection & Readonly<{ manifestSha256: string; weightsSha256: string }>;
type SelectionAudit = Readonly<Omit<DecisionSelection, 'selected'> & { selectedOption: string | null }>;
type Effect = Readonly<{ maximumAbsoluteDifference: number; tag: 'NOT_OBSERVED' | 'DIFFERENCE_OBSERVED' }>;
type CoordinateDifference = Effect & Readonly<{ delta: Readonly<Record<string, number>> }>;
type AggregateDifference = Effect & Readonly<{ maximumAbsoluteByCoordinate: Readonly<Record<string, number>> }>;
const COMPARISON_KEYS = ['rawPredictions', 'modulation', 'motives', 'utilities', 'nativeProbabilities', 'modelOnlyProbabilities'] as const;
type ComparisonKey = typeof COMPARISON_KEYS[number];
type ParameterEffect = Effect & Readonly<{ direction: 'MODEL_ONLY_MINUS_FIXED'; probabilities: CoordinateDifference;
  biases: CoordinateDifference; temperature: Effect & Readonly<{ delta: number }> }>;
type StepComparison = Readonly<{ step: number; coordinates: Readonly<Record<ComparisonKey, CoordinateDifference>> }>;
type PairComparison = Effect & Readonly<Record<ComparisonKey, AggregateDifference>> & Readonly<{
  direction: 'TRAINED_MINUS_INITIAL'; steps: readonly StepComparison[]; selectedOptionChanges: number;
}>;
export type CognitiveAffectCheckRow = Readonly<{
  step: number; elapsedMs: number; monotonicMs: number; wallMs: number; bodyInput: number;
  selectedCount: number; poolLimit: number; memoryAgeMs: number; memoryExpiresAtWallMs: number;
  consumedRootsAndChannels: number; consumedBodySequence: number; stateGeneration: number;
  source: Readonly<{ run: Readonly<RunTicket>; selectedRefs: readonly Readonly<SourceRef>[]; rootRefs: readonly Readonly<SourceRef>[];
    nativeCapturedAtWallMs: number; body: AffectBodyObservation;
    policy: Readonly<{ sameHostObject: boolean; modelDigest: string; stateGeneration: number; asOfMonotonicMs: number }>;
    affectCurrent: boolean; affectTimeCurrent: boolean }>;
  featureValues: readonly number[]; featureMask: readonly boolean[]; rawPredictions: readonly number[];
  bodyNormalized: Readonly<{ fast: number; slow: number }>;
  seed: number; requestedMask: DecisionMask; actualMask: DecisionMask; modulation: DecisionModulation;
  utilities: DecisionVector; motivesFromUtilities: Readonly<{ affiliation: number; withdrawal: number }>;
  nativeSelection: SelectionAudit; modelOnlySelection: SelectionAudit; parameterEffect: ParameterEffect;
}>;
export type CognitiveAffectCheckReport = {
  format: 'cognitive-affect-check-v1'; qualification: 'SYNTHETIC_NATIVE_MECHANISM_ONLY';
  status: 'PASS' | 'FAIL'; failure: string | null; cleanupFailures: string[]; nodeVersion: string;
  expectedHiddenSize: number; protocol: typeof PROTOCOL;
  artifacts: Record<Arm, ArtifactAudit | null>; rows: Record<Arm, CognitiveAffectCheckRow[]>;
  mechanism: { expectedSteps: 32; completedSteps: number; matchedSeedPairs: number };
  comparison: PairComparison | null;
};
const PROTOCOL = Object.freeze({ baseline: 'f29554e77065700259afe2b8a9fdf868e7584f0f',
  body: BODY, stepsPerArm: 16, intervalMs: INTERVAL, featureTtlMs: TTL, bodyTtlMs: TTL,
  initialStart: { monotonicMs: 1000, wallMs: 100_000 }, trainedStart: { monotonicMs: 33_000, wallMs: 132_000 },
  nativeMemoryValidTo: null, selectedCount: 2, poolLimit: 4, outsidePoolCount: 1, memoryIngestsPerArm: 1,
  configSeed: 17, seedScope: 'PAIRED_WITHIN_SHARED_NATIVE_RUN_NOT_CROSS_RUN_REPRODUCIBILITY',
  sourceAges: 'EACH_ARM_ORIGINAL_CAPTURE_WITH_MONOTONIC_SHARED_CLOCKS',
  modelOnly: 'PARAMETER_ONLY_COMPARISON_RETAINS_ORIGINAL_MOTIVE_UTILITIES_AND_WEIGHT_0_25',
  motives: 'DERIVED_FROM_ORIGINAL_UTILITIES_SPEAK_AND_REST_NOT_A_SECOND_SMOOTHER',
  rawPredictions: 'INGEST_BODY_SNAPSHOT_BEFORE_POLICY_AT_SAME_FROZEN_CLOCK',
  threshold: THRESHOLD, quality: 'NOT_EVALUATED', weightQualification: 'BYTE_IDENTITY_ONLY_NOT_TRAINING_PERMISSION',
  artifactRoles: 'CALLER_LABELS_NOT_PROOF_OF_TRAINING', execution: 'NOT_CONNECTED',
  mask: 'ACT_ALWAYS_FALSE_SPEAK_AND_ASK_FALSE_ON_LAST_FOUR_STEPS',
});
function check(ok: unknown, code: string): asserts ok { if (!ok) throw new Error('COGNITIVE_AFFECT_CHECK_' + code); }
function errorCode(error: unknown): string {
  if (error instanceof Error && /^(COGNITIVE_AFFECT_CHECK_[A-Z0-9_]+|COGNITIVE_CYCLE_UNAVAILABLE|COGNITIVE_AFFECT_UNAVAILABLE:[a-z-]+)$/u.test(error.message)) return error.message;
  return 'COGNITIVE_AFFECT_CHECK_FAILED'; // Never emit paths, source text or OS exception stacks.
}
const sha256 = (bytes: Uint8Array) => createHash('sha256').update(bytes).digest('hex');
function argumentsForCheck(): Map<string, string> {
  const args = process.argv.slice(2), values = new Map<string, string>();
  check(args.length === FLAGS.length * 2, 'ARGUMENTS');
  for (let i = 0; i < args.length; i += 2) {
    const key = args[i]!, value = args[i + 1]!;
    check((FLAGS as readonly string[]).includes(key) && !values.has(key) && value.length > 0 && !value.includes('\0'), 'ARGUMENTS');
    values.set(key, value);
  }
  for (const arm of ['initial', 'trained']) for (const part of ['manifest', 'weights'])
    check(/^[a-f0-9]{64}$/u.test(values.get('--' + arm + '-' + part + '-sha256')!), 'ARGUMENTS');
  check(['8', '576'].includes(values.get('--expected-hidden-size')!), 'ARGUMENTS');
  return values;
}
function inside(root: string, candidate: string): boolean {
  const path = relative(root, candidate);
  return path === '' || (path !== '..' && !path.startsWith('..' + sep) && !isAbsolute(path));
}
function externalPath(declared: string, source: string): string {
  check(isAbsolute(declared), 'ABSOLUTE_EXTERNAL_PATH_REQUIRED');
  const actual = realpathSync(declared);
  for (const path of [declared, actual]) {
    check(!inside(source, path) && !path.toLowerCase().includes('onedrive'), 'EXTERNAL_PATH_REQUIRED');
    if (process.platform === 'win32') {
      const local = path.replaceAll('/', '\\').replace(/^\\\\[?.]\\/u, '');
      check(local.slice(0, 3).toLowerCase() === 'd:\\' && !local.slice(2).includes(':'), 'D_DRIVE_REQUIRED');
    }
  }
  return actual;
}
function directory(path: string, source: string): string {
  const actual = externalPath(path, source); check(statSync(actual).isDirectory(), 'DIRECTORY_REQUIRED'); return actual;
}
function temporaryRoot(source: string): string {
  const roots = ['TEMP', 'TMP', 'TMPDIR'].map(name => directory(process.env[name] ?? '', source));
  const same = (a: string, b: string) => process.platform === 'win32' ? a.toLowerCase() === b.toLowerCase() : a === b;
  check(roots.every(root => same(root, roots[0]!)) && same(realpathSync(tmpdir()), roots[0]!), 'TEMP_BINDINGS_MISMATCH');
  return roots[0]!;
}
function readBounded(path: string, maximum: number): Buffer {
  const fd = openSync(path, 'r');
  try {
    const stat = fstatSync(fd); check(stat.isFile() && stat.size > 0 && stat.size <= maximum, 'FILE_LIMIT');
    const bytes = Buffer.alloc(stat.size + 1); let used = 0;
    while (used < bytes.length) { const count = readSync(fd, bytes, used, bytes.length - used, null); if (!count) break; used += count; }
    check(used === stat.size && fstatSync(fd).size === stat.size, 'FILE_CHANGED');
    return bytes.subarray(0, used);
  } finally { closeSync(fd); }
}
function artifact(args: Map<string, string>, arm: Arm, source: string): Artifact {
  const manifestBytes = readBounded(externalPath(args.get('--' + arm + '-manifest')!, source), 4096);
  const manifestSha256 = sha256(manifestBytes);
  check(manifestSha256 === args.get('--' + arm + '-manifest-sha256'), 'MANIFEST_SHA256_MISMATCH');
  const text = manifestBytes.toString('utf8');
  check(Buffer.from(text, 'utf8').equals(manifestBytes) && !text.includes('\0'), 'MANIFEST_ENCODING');
  const bytes = readBounded(externalPath(args.get('--' + arm + '-weights')!, source), 64 * 1024 * 1024);
  const expected = args.get('--' + arm + '-weights-sha256')!;
  check(sha256(bytes) === expected, 'WEIGHTS_SHA256_MISMATCH');
  const weights = loadAffectWeights(JSON.parse(text) as unknown, bytes, expected), info = inspectAffectWeights(weights);
  const hidden = Number(args.get('--expected-hidden-size'));
  check(info.hiddenSize === hidden && info.parameterCount === 3 * hidden * hidden + 167 * hidden + 16
    && info.featureSchema === AFFECT_FEATURE_SCHEMA && info.sha256 === expected, 'MODEL_SHAPE');
  return { weights, info, manifestSha256 };
}
function closeOwned(owners: (() => void)[], report: CognitiveAffectCheckReport): void {
  for (const close of owners.reverse()) try { close(); } catch { report.cleanupFailures.push('COGNITIVE_AFFECT_CHECK_CLOSE_FAILED'); }
}
function maximumDifference(a: readonly number[], b: readonly number[]): number {
  check(a.length === b.length && a.every(Number.isFinite) && b.every(Number.isFinite), 'COMPARISON_SHAPE');
  return Math.max(0, ...a.map((v, i) => Math.abs(v - b[i]!)));
}
function effect(value: number): Effect {
  check(Number.isFinite(value) && value >= 0, 'COMPARISON_VALUE');
  return { maximumAbsoluteDifference: value, tag: value > THRESHOLD ? 'DIFFERENCE_OBSERVED' : 'NOT_OBSERVED' };
}
function coordinateDifference(keys: readonly string[], left: readonly number[], right: readonly number[]): CoordinateDifference {
  check(keys.length === left.length, 'COMPARISON_COORDINATES');
  const maximum = maximumDifference(left, right);
  return { ...effect(maximum), delta: Object.fromEntries(keys.map((key, i) => [key, right[i]! - left[i]!])) };
}
function parameterEffect(fixed: DecisionSelection, modelOnly: DecisionSelection): ParameterEffect {
  const probabilities = coordinateDifference(DECISION_OPTIONS, DECISION_OPTIONS.map(key => fixed.probabilities[key]),
    DECISION_OPTIONS.map(key => modelOnly.probabilities[key]));
  const biases = coordinateDifference(DECISION_OPTIONS, DECISION_OPTIONS.map(key => fixed.biases[key]),
    DECISION_OPTIONS.map(key => modelOnly.biases[key]));
  const delta = modelOnly.temperature - fixed.temperature;
  return { ...effect(Math.max(probabilities.maximumAbsoluteDifference, biases.maximumAbsoluteDifference, Math.abs(delta))),
    direction: 'MODEL_ONLY_MINUS_FIXED', probabilities, biases, temperature: { ...effect(Math.abs(delta)), delta } };
}
function selectionAudit(selection: DecisionSelection, mask: DecisionMask): SelectionAudit {
  check(selection.status === 'SELECTED' && selection.selected !== null && selection.draw !== null
    && selection.draw >= 0 && selection.draw < 1, 'SELECTION');
  check(Number.isFinite(selection.temperature) && selection.temperature >= 0.7 && selection.temperature <= 1.3, 'TEMPERATURE');
  let sum = 0;
  for (const option of DECISION_OPTIONS) {
    const p = selection.probabilities[option], bias = selection.biases[option];
    check(Number.isFinite(p) && p >= 0 && p <= 1 && Number.isFinite(bias) && Math.abs(bias) <= 0.5, 'DISTRIBUTION_BOUNDS');
    check(selection.effectiveMask[option] === mask[option] && (mask[option] || p === 0), 'HARD_MASK'); sum += p;
  }
  check(Math.abs(sum - 1) <= THRESHOLD && mask[selection.selected.option] && selection.selected.option !== 'ACT', 'SELECTION_MASK');
  return { status: selection.status, selectedOption: selection.selected.option, draw: selection.draw,
    probabilities: selection.probabilities, effectiveMask: selection.effectiveMask, biases: selection.biases, temperature: selection.temperature };
}
const sameRefs = (a: readonly Readonly<SourceRef>[], b: readonly Readonly<SourceRef>[]) => a.length === b.length
  && a.every(ref => b.some(other => other.id === ref.id && other.revision === ref.revision));
function snapshotGate(s: AffectShadowSnapshot, model: Artifact, step: number, startMono: number, startWall: number,
  refs: readonly SourceRef[], roots: readonly SourceRef[], runId: string) {
  check(s.status === 'available' && s.reason === null && s.evidence === 'source-bound'
    && s.visibility === 'PRIVATE_SHADOW_ONLY' && s.schema === AFFECT_FEATURE_SCHEMA
    && s.stateSemantics === 'LEARNED_PREDICTOR_NOT_EMOTION_SEMANTICS' && s.attribution === 'NOT_ESTIMATED', 'PRIVATE_SOURCE_STATE');
  check(s.modelDigest === model.info.sha256 && s.parameterCount === model.info.parameterCount, 'MODEL_BINDING');
  check(s.values.length === 16 && s.mask.length === 16 && s.agesMs.length === 16 && s.provenance.length === 16
    && s.predictions !== null && s.predictions.length === 16, 'FEATURE_SHAPE');
  for (let slot = 0; slot < 16; slot++) {
    check(s.mask[slot] === [0, 1, 4].includes(slot) && Number.isFinite(s.values[slot])
      && s.values[slot]! >= 0 && s.values[slot]! <= 1 && (s.mask[slot] || s.values[slot] === 0), 'FEATURE_MASK');
    check(Number.isFinite(s.predictions[slot]) && s.predictions[slot]! >= (slot === 5 || slot === 11 ? -1 : 0)
      && s.predictions[slot]! <= 1 && Number.isFinite(s.agesMs[slot]) && s.agesMs[slot]! >= 0, 'PREDICTION_BOUNDS');
    if (slot !== 4) check(s.provenance[slot] === null, 'NO_INVENTED_PROVENANCE');
  }
  const memory = s.provenance[4];
  check(memory !== undefined && memory !== null && memory.channel === 'memory' && memory.origin === 'external'
    && memory.private && memory.gain === 1 && memory.scope.id === runId && sameRefs(memory.refs, refs)
    && sameRefs(memory.rootEventRefs, roots), 'MEMORY_PROVENANCE');
  check(s.values[4] === 2 / 4 && s.agesMs[4] === step * INTERVAL && memory.observedAtWallMs === startWall
    && memory.expiresAtWallMs === startWall + TTL && s.consumedRootsAndChannels === 2 && s.contributions.length === 1, 'MEMORY_ONCE');
  const body = s.body;
  check(body !== null && body.origin === 'native-body' && body.visibility === 'PRIVATE_SHADOW_ONLY'
    && body.sequence === step + 1 && s.consumedBodySequence === step + 1
    && body.observedAtMs === startMono + step * INTERVAL && body.capturedAtMonotonicMs === body.observedAtMs
    && s.agesMs[0] === 0 && s.agesMs[1] === 0 && !body.outOfRange
    && s.values[0] === body.normalized.fast && s.values[1] === body.normalized.slow
    && s.bodyContributionsExpireAtMonotonicMs === startMono + TTL, 'NATIVE_BODY_BINDING');
  check(s.asOfMonotonicMs === startMono + step * INTERVAL && s.observedWallMs === startWall + step * INTERVAL, 'CLOCK_BINDING');
  return { predictions: s.predictions, body, memory };
}
function runNativePair(initial: Artifact, trained: Artifact, root: string, report: CognitiveAffectCheckReport): void {
  const owners: (() => void)[] = [];
  try {
    const mono = createManualLiveChoiceClock(1000), wall = createManualLiveChoiceClock(100_000);
    const keys = generateKeySet(); owners.push(() => { keys.storageDEK.fill(0); keys.ingressKey.fill(0); });
    const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'),
      authorityId: 'synthetic-cognitive-affect', custodyDomain: 'synthetic-cognitive-affect-custody' });
    owners.push(() => authority.close());
    const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-cognitive-affect',
      identity: 'synthetic-cognitive-affect', storageDomain: 'synthetic-cognitive-affect-storage', authority, keys,
      schemaVersion: 2 }, 8, { clock: { wall: wall.read, monotonic: mono.read } });
    owners.push(() => vault.close());
    const store = vault.store, scope = store.ensureScope(WHO);
    const published = ['first', 'second', 'outside-pool'].map(name => {
      const accepted = store.acceptEvent(scope, { source: 'synthetic-cognitive-affect', eventKey: name,
        evidence: { speakerId: WHO.subjectId, speakerRole: 'subject', mode: 'self_report',
          selectedText: 'SYNTHETIC_SOURCE_TEXT_' + name, occurredAt: null } });
      const source: SourceRef = { id: accepted.id, revision: accepted.revision };
      const job = store.beginJob(scope, [source]), lease = store.claimLease(scope, job.id, 1000);
      // Native memory has no invented expiry. Feature and Body captures retain their own original TTLs.
      store.propose(scope, job.id, lease.token, { kind: 'claim', basis: 'self_report',
        statement: 'SYNTHETIC_SOURCE_TEXT_' + name, validFrom: null, validTo: null });
      return { root: source, ref: { id: store.publish(scope, job.id, lease.token).id, revision: 1 } };
    });
    const refs = published.slice(0, 2).map(item => item.ref), roots = published.slice(0, 2).map(item => item.root);
    const run = store.beginRun(store.scope(scope.id)); check(run.artifactId === null, 'SOURCE_ONLY_RUN');
    const sceneNow = () => {
      const scene = store.sceneSourceSnapshot(run, refs);
      check(scene.asOf === wall.read() && sameRefs(scene.selected.map(item => item.ref), refs)
        && sameRefs(scene.roots.map(item => item.ref), roots)
        && scene.roots.every(item => item.mode === 'self_report' && item.speakerRole === 'subject')
        && !scene.selected.some(item => item.ref.id === published[2]!.ref.id), 'NATIVE_SELECTED_POOL');
      return scene;
    };
    // E/a3be79 native source closure: actual Store metadata identity and receipt expiry, never () => true.
    const nativeSources = (): CognitiveNativeSources => {
      const scene = sceneNow(), snapshot = store.retrievalSnapshotForRun(run, refs), window = store.receiptSourceWindow(run, refs);
      check(sameRefs(snapshot.selected.map(item => ({ id: item.memory.id, revision: item.memory.revision })), refs), 'NATIVE_RETRIEVAL_POOL');
      return Object.freeze({ run, asOf: snapshot.asOf, refs: Object.freeze([...refs]),
        dependencyRefs: Object.freeze([...refs, ...scene.roots.map(item => item.ref)]),
        memories: Object.freeze(snapshot.selected.map(item => item.memory)),
        current: () => { try { store.validateRun(run); return store.sceneSourceSnapshot(run, refs).metadataIdentity === scene.metadataIdentity; }
          catch { return false; } },
        timeCurrent: () => wall.read() >= window.asOf && (window.expiresAt === null || wall.read() < window.expiresAt),
        complete: () => { throw new Error('SYNTHETIC_RECALL_NOT_CONFIGURED'); } });
    };
    const arm = (name: Arm, model: Artifact, startMono: number, startWall: number) => {
      const owned: (() => void)[] = [];
      try {
        mono.advanceTo(startMono); wall.advanceTo(startWall);
        const channel: BodyChannel = { id: 'synthetic-technical-load', unit: 'fixture-unit', calibrationVersion: 'synthetic-v1',
          low: 0, high: 100, fastTauMs: 10, slowTauMs: 100, maxAgeMs: TTL };
        const owner = new BodyStateOwner({ deviceId: 'synthetic-device', clockDomain: DOMAIN, clock: mono.sample, channels: [channel] });
        owned.push(() => owner.close());
        const binding = { sourceId: 'synthetic-body-source', bootId: 'synthetic-boot' }, publisher = owner.bindSource(binding);
        const publish = (step: number) => check(publisher.ingest({ ...binding, sequence: step + 1, observedAtMs: mono.read(),
          readings: [{ channelId: channel.id, kind: 'value', value: BODY[step]! }] }) === 'accepted', 'BODY_PUBLICATION');
        publish(0);
        const bodyBinding = owner.snapshot(); check(bodyBinding.source !== null, 'BODY_SOURCE');
        const host = createAffectFeatureShadow({ vault, run, identity: WHO, refs, weights: model.weights,
          expectedSha256: model.info.sha256, clock: mono.sample, clockDomain: DOMAIN, maxFeatureAgeMs: TTL,
          body: { purpose: 'BODY_OBSERVATION_FOR_PRIVATE_AFFECT', owner, channel, clock: mono.sample,
            expected: { ownerEpoch: bodyBinding.ownerEpoch, deviceId: bodyBinding.deviceId, clockDomain: bodyBinding.clockDomain,
              sourceId: bodyBinding.source.sourceId, bootId: bodyBinding.source.bootId, sourceEpoch: bodyBinding.source.epoch } } });
        owned.push(() => host.close());
        const consumer = createCognitiveAffectPolicy(host, () => true); owned.push(() => consumer.close());
        const self = createSubjectSelfModelCore({ identity: { coreId: 'synthetic-cognitive-affect-self',
          scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
        const policyReads: CognitivePolicyRead[] = [];
        const runtime = createCognitiveCycleRuntime({
          context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
            tokenizerId: 'synthetic-message-counter-only', countMessages: messages => messages.length },
          self: () => self.context({ kind: 'identity' }),
          decision: { parameters: FIXED_DECISION_POLICY, seed: 17, read: () => {
            const read = consumer.read(); check(read.source?.host === host, 'ORIGINAL_POLICY_HOST');
            policyReads.push(read); return read; // The exact original object; no projection or second read.
          } }, diagnostics: { maxBytes: 65536 } });
        owned.push(() => runtime.invalidate());
        for (let step = 0; step < BODY.length; step++) {
          mono.advanceTo(startMono + step * INTERVAL); wall.advanceTo(startWall + step * INTERVAL);
          if (step > 0) publish(step);
          const scene = sceneNow(); check(scene.selected.length === 2, 'SELECTED_COUNT');
          if (step === 0) {
            const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
            values[4] = scene.selected.length / 4; mask[4] = true;
            const memory = host.ingest({ schema: AFFECT_FEATURE_SCHEMA, channel: 'memory', origin: 'external', private: true,
              refs: scene.selected.map(item => item.ref), observedAtWallMs: scene.asOf, values, mask });
            check(memory.status === 'accepted' && memory.snapshot.consumedRootsAndChannels === 2, 'MEMORY_INGEST');
          }
          const body = host.ingestBody(); check(body.status === 'accepted', 'BODY_INGEST');
          const raw = snapshotGate(body.snapshot, model, step, startMono, startWall, refs, roots, run.id);
          // The snapshot is retained from ingestBody. No extra host read or second smoother for reporting.
          const sources = nativeSources();
          check(policyReads.length === step, 'POLICY_READ_COUNT');
          const prepared = runtime.prepare({ requestId: 'synthetic-cognitive-affect-step-' + step, sources,
            protocolMessages: [{ role: 'system', content: 'Synthetic cognitive decision protocol.' }],
            currentInput: null, think: null, body: null, readMail: false, callsRemaining: 8 });
          const policySource = policyReads[step]?.source;
          check(policyReads.length === step + 1 && policySource !== undefined && policySource.host === host
            && policySource.modelDigest === body.snapshot.modelDigest && policySource.stateGeneration === body.snapshot.stateGeneration
            && policySource.asOfMonotonicMs === body.snapshot.asOfMonotonicMs, 'ORIGINAL_POLICY_SOURCE');
          check(prepared.affectSource !== null, 'PREPARED_AFFECT_SOURCE');
          const affectCurrent = prepared.affectSource.current(), affectTimeCurrent = prepared.affectSource.timeCurrent();
          check(affectCurrent && affectTimeCurrent && prepared.current(), 'PREPARED_SOURCE_CURRENT');
          if (name === 'trained') check(prepared.seed === report.rows.initial[step]?.seed, 'NATIVE_SEED_MISMATCH');
          const requestedMask: DecisionMask = { THINK: true, RECALL: true, SPEAK: step < 12, ASK: step < 12,
            ACT: false, REST: true, SILENT: true };
          const observed: { decision: CognitiveDecisionTrace | null } = { decision: null };
          const selected = runtime.choose(JSON.stringify(MODEL), prepared, requestedMask, false, observed);
          const trace = observed.decision;
          check(selected !== null && trace !== null && trace.selection === selected && trace.seed === prepared.seed
            && trace.modulation === prepared.policy.modulation && trace.opportunityUtilities === prepared.policy.opportunityUtilities
            && prepared.current(), 'NATIVE_DIAGNOSTICS');
          check(DECISION_OPTIONS.every(option => trace.mask[option] === requestedMask[option]), 'NATIVE_MASK');
          const utilities = trace.opportunityUtilities; check(utilities !== null, 'MOTIVES_MISSING');
          check(DECISION_FEATURES.every(key => Number.isFinite(trace.modulation[key]) && trace.modulation[key] >= 0 && trace.modulation[key] <= 1)
            && DECISION_OPTIONS.every(key => Number.isFinite(utilities[key]) && utilities[key] >= -1 && utilities[key] <= 1)
            && utilities.SPEAK === utilities.ASK && utilities.REST === utilities.SILENT
            && utilities.THINK === 0 && utilities.RECALL === 0 && utilities.ACT === 0, 'POLICY_BOUNDS');
          const motives = { affiliation: (utilities.SPEAK + 1) / 2, withdrawal: (utilities.REST + 1) / 2 };
          const previous = report.rows[name][step - 1];
          const numeric = [...DECISION_FEATURES.map(key => trace.modulation[key]), motives.affiliation, motives.withdrawal];
          if (previous) {
            const prior = [...DECISION_FEATURES.map(key => previous.modulation[key]), previous.motivesFromUtilities.affiliation, previous.motivesFromUtilities.withdrawal];
            const allowance = Math.min(INTERVAL / 1000 * AFFECT_OUTPUT_SLEW_POLICY.maxChangePerSecond, AFFECT_OUTPUT_SLEW_POLICY.maxChangePerRead);
            check(body.snapshot.stateGeneration === previous.stateGeneration && maximumDifference(numeric, prior) <= allowance + Number.EPSILON * 4, 'ORIGINAL_SLEW_BOUND');
          } else check(numeric.every(value => value === 0.5), 'FRESH_SMOOTHER_CENTER');
          const modelOnly = selectDecision({ decision: MODEL, ...prepared.policy, mask: trace.mask,
            seed: prepared.seed, parameters: MODEL_ONLY_DECISION_POLICY });
          const nativeSelection = selectionAudit(selected, trace.mask), modelOnlySelection = selectionAudit(modelOnly, trace.mask);
          check(modelOnly.draw === selected.draw, 'PAIRED_DRAW');
          report.rows[name].push({ step, elapsedMs: step * INTERVAL, monotonicMs: mono.read(), wallMs: wall.read(), bodyInput: BODY[step]!,
            selectedCount: scene.selected.length, poolLimit: 4, memoryAgeMs: body.snapshot.agesMs[4]!, memoryExpiresAtWallMs: raw.memory.expiresAtWallMs,
            consumedRootsAndChannels: body.snapshot.consumedRootsAndChannels, consumedBodySequence: body.snapshot.consumedBodySequence!,
            stateGeneration: body.snapshot.stateGeneration, featureValues: body.snapshot.values, featureMask: body.snapshot.mask,
            source: { run: { ...sources.run }, selectedRefs: scene.selected.map(item => ({ ...item.ref })),
              rootRefs: scene.roots.map(item => ({ ...item.ref })), nativeCapturedAtWallMs: sources.asOf, body: raw.body,
              policy: { sameHostObject: policySource.host === host, modelDigest: policySource.modelDigest,
                stateGeneration: policySource.stateGeneration, asOfMonotonicMs: policySource.asOfMonotonicMs }, affectCurrent, affectTimeCurrent },
            rawPredictions: raw.predictions, bodyNormalized: raw.body.normalized, seed: prepared.seed,
            requestedMask, actualMask: trace.mask, modulation: trace.modulation, utilities, motivesFromUtilities: motives,
            nativeSelection, modelOnlySelection, parameterEffect: parameterEffect(selected, modelOnly) });
          report.mechanism.completedSteps++; if (name === 'trained') report.mechanism.matchedSeedPairs++;
        }
      } finally { closeOwned(owned, report); }
    };
    arm('initial', initial, 1000, 100_000);
    check(report.cleanupFailures.length === 0, 'CLOSE_FAILED');
    arm('trained', trained, 33_000, 132_000);
  } finally { closeOwned(owners, report); }
}
function compareArms(report: CognitiveAffectCheckReport): NonNullable<CognitiveAffectCheckReport['comparison']> {
  const initial = report.rows.initial, trained = report.rows.trained;
  check(initial.length === 16 && trained.length === 16 && report.mechanism.completedSteps === 32
    && report.mechanism.matchedSeedPairs === 16, 'STEP_COUNT');
  const steps: StepComparison[] = initial.map((left, step) => {
    const right = trained[step]!;
    const motives = (row: CognitiveAffectCheckRow) => [row.motivesFromUtilities.affiliation, row.motivesFromUtilities.withdrawal];
    return { step, coordinates: {
      rawPredictions: coordinateDifference(Array.from({ length: 16 }, (_, i) => String(i)), left.rawPredictions, right.rawPredictions),
      modulation: coordinateDifference(DECISION_FEATURES, DECISION_FEATURES.map(key => left.modulation[key]), DECISION_FEATURES.map(key => right.modulation[key])),
      motives: coordinateDifference(['affiliation', 'withdrawal'], motives(left), motives(right)),
      utilities: coordinateDifference(DECISION_OPTIONS, DECISION_OPTIONS.map(key => left.utilities[key]), DECISION_OPTIONS.map(key => right.utilities[key])),
      nativeProbabilities: coordinateDifference(DECISION_OPTIONS, DECISION_OPTIONS.map(key => left.nativeSelection.probabilities[key]),
        DECISION_OPTIONS.map(key => right.nativeSelection.probabilities[key])),
      modelOnlyProbabilities: coordinateDifference(DECISION_OPTIONS, DECISION_OPTIONS.map(key => left.modelOnlySelection.probabilities[key]),
        DECISION_OPTIONS.map(key => right.modelOnlySelection.probabilities[key])),
    } };
  });
  const aggregate = (key: ComparisonKey): AggregateDifference => {
    const keys = Object.keys(steps[0]!.coordinates[key].delta);
    const maximumAbsoluteByCoordinate = Object.fromEntries(keys.map(coordinate => [coordinate,
      Math.max(...steps.map(row => Math.abs(row.coordinates[key].delta[coordinate]!)))]));
    return { ...effect(Math.max(...Object.values(maximumAbsoluteByCoordinate))), maximumAbsoluteByCoordinate };
  };
  return {
    ...effect(Math.max(...steps.flatMap(row => COMPARISON_KEYS.map(key => row.coordinates[key].maximumAbsoluteDifference)))),
    direction: 'TRAINED_MINUS_INITIAL', steps,
    rawPredictions: aggregate('rawPredictions'), modulation: aggregate('modulation'), motives: aggregate('motives'),
    utilities: aggregate('utilities'), nativeProbabilities: aggregate('nativeProbabilities'), modelOnlyProbabilities: aggregate('modelOnlyProbabilities'),
    selectedOptionChanges: initial.filter((row, i) => row.nativeSelection.selectedOption !== trained[i]!.nativeSelection.selectedOption).length,
  };
}
function main(): void {
  const args = argumentsForCheck(), source = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const temp = temporaryRoot(source), requested = args.get('--report')!;
  check(isAbsolute(requested) && basename(requested).length > 0 && !basename(requested).includes(':'), 'REPORT_PATH');
  const parent = directory(dirname(requested), source);
  let fd: number;
  try { fd = openSync(join(parent, basename(requested)), 'wx', 0o600); }
  catch { throw new Error('COGNITIVE_AFFECT_CHECK_NEW_REPORT_REQUIRED'); }
  const report: CognitiveAffectCheckReport = {
    format: 'cognitive-affect-check-v1', qualification: 'SYNTHETIC_NATIVE_MECHANISM_ONLY', status: 'FAIL', failure: null,
    cleanupFailures: [], nodeVersion: process.version, expectedHiddenSize: Number(args.get('--expected-hidden-size')), protocol: PROTOCOL,
    artifacts: { initial: null, trained: null }, rows: { initial: [], trained: [] },
    mechanism: { expectedSteps: 32, completedSteps: 0, matchedSeedPairs: 0 }, comparison: null,
  };
  try {
    try {
      check(fstatSync(fd).isFile(), 'REPORT_FILE_REQUIRED');
      const initial = artifact(args, 'initial', source);
      report.artifacts.initial = { ...initial.info, manifestSha256: initial.manifestSha256, weightsSha256: initial.info.sha256 };
      const trained = artifact(args, 'trained', source);
      report.artifacts.trained = { ...trained.info, manifestSha256: trained.manifestSha256, weightsSha256: trained.info.sha256 };
      const root = mkdtempSync(join(temp, 'cognitive-affect-check-'));
      writeFileSync(join(root, 'INDEX.md'), 'Retained synthetic native cognitive/AFFECT check. No action dispatch, network or training.\n', { flag: 'wx', mode: 0o600 });
      runNativePair(initial, trained, root, report);
      check(report.cleanupFailures.length === 0, 'CLOSE_FAILED');
      report.comparison = compareArms(report); report.status = 'PASS';
    } catch (error) { report.failure = errorCode(error); }
    writeFileSync(fd, JSON.stringify(report, null, 2) + '\n', 'utf8'); fsyncSync(fd);
  } finally { closeSync(fd); }
  // Only numeric mechanism observations and bounded metadata; no text, payloads, keys or paths.
  process.stdout.write(JSON.stringify(report) + '\n');
  if (report.status !== 'PASS') process.exitCode = 1;
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  try { main(); } catch (error) { process.stderr.write(errorCode(error) + '\n'); process.exitCode = 1; }
}
