/** Explicit, finite H576 export -> native authority -> private shadow check.
 * Only fresh synthetic sources are created. No network, training, sensor, live
 * Host/action or activation is connected. The caller owns the external test root. */
import { closeSync, fstatSync, mkdtempSync, openSync, readSync, realpathSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AffectFeatureEvent } from '../src/affect-feature-contract.ts';
import { createAffectFeatureShadow } from '../src/affect-feature-shadow.ts';
import type { AffectFeatureShadow, AffectShadowSnapshot } from '../src/affect-feature-shadow.ts';
import { projectAffectModulation } from '../src/affect-modulation-shadow.ts';
import { inspectAffectWeights, loadAffectWeights } from '../src/affect-network.ts';
import type { AffectWeightsInspection } from '../src/affect-network.ts';
import type { SourceRef } from '../src/contracts.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';

const OPTIONS = ['--manifest', '--weights', '--sha256', '--report'] as const;
const HIDDEN_SIZE = 576, PARAMETERS = 1_091_536, SCHEMA = 'affect-feature16-v1';
type Step = Readonly<{ step: string; status: 'PASS' | 'FAIL' }>;
function refuse(code: string): never { throw new Error('AFFECT_SHADOW_CHECK_' + code); }
function check(condition: unknown, code: string): asserts condition { if (!condition) refuse(code); }
function errorCode(error: unknown): string {
  return error instanceof Error && /^AFFECT_SHADOW_CHECK_[A-Z_]+$/u.test(error.message)
    ? error.message : 'AFFECT_SHADOW_CHECK_FAILED';
}

function argumentsForCheck(): Map<string, string> {
  const args = process.argv.slice(2), values = new Map<string, string>();
  check(args.length === OPTIONS.length * 2, 'ARGUMENTS');
  for (let index = 0; index < args.length; index += 2) {
    const key = args[index]!, value = args[index + 1]!;
    check((OPTIONS as readonly string[]).includes(key) && !values.has(key) && value.length > 0
      && !value.includes('\0'), 'ARGUMENTS');
    values.set(key, value);
  }
  check(/^[a-f0-9]{64}$/u.test(values.get('--sha256')!), 'ARGUMENTS');
  return values;
}

function within(root: string, candidate: string): boolean {
  const path = relative(root, candidate);
  return path === '' || (path !== '..' && !path.startsWith('..' + sep) && !isAbsolute(path));
}
const samePath = (left: string, right: string) => process.platform === 'win32'
  ? left.toLowerCase() === right.toLowerCase() : left === right;
function cDrive(path: string): boolean {
  const local = path.replaceAll('/', '\\');
  const normal = local.startsWith('\\\\?\\') || local.startsWith('\\\\.\\') ? local.slice(4) : local;
  return normal.slice(0, 2).toLowerCase() === 'c:';
}
function externalDirectory(path: string, sourceRoot: string): string {
  check(path.length > 0 && isAbsolute(path), 'EXTERNAL_DIRECTORY_REQUIRED');
  const actual = realpathSync(path);
  check(process.platform !== 'win32' || (!cDrive(path) && !cDrive(actual)), 'C_DRIVE_RUNTIME_REFUSED');
  check(statSync(actual).isDirectory() && !path.toLowerCase().includes('onedrive')
    && !actual.toLowerCase().includes('onedrive') && !within(sourceRoot, actual), 'EXTERNAL_DIRECTORY_REQUIRED');
  return actual;
}
function temporaryDirectory(sourceRoot: string): string {
  // All three bindings are mandatory: no platform-specific fallback into a source tree.
  const roots = ['TEMP', 'TMP', 'TMPDIR'].map(name => externalDirectory(process.env[name] ?? '', sourceRoot));
  check(roots.every(path => samePath(path, roots[0]!))
    && samePath(realpathSync(tmpdir()), roots[0]!), 'TEMP_BINDINGS_MISMATCH');
  return roots[0]!;
}

/** Same 4 KiB manifest / 64 MiB weights limits as affect-network-check. Read only
 * the bounded size from this descriptor, rejecting concurrent growth/truncation. */
function bytes(path: string, maximum: number): Buffer {
  const descriptor = openSync(path, 'r');
  try {
    const metadata = fstatSync(descriptor);
    check(metadata.isFile() && metadata.size <= maximum, 'FILE_LIMIT');
    const data = Buffer.alloc(metadata.size + 1);
    let used = 0;
    while (used < data.length) {
      const count = readSync(descriptor, data, used, data.length - used, null);
      if (count === 0) break;
      used += count;
    }
    check(used === metadata.size && fstatSync(descriptor).size === metadata.size, 'FILE_CHANGED');
    return data.subarray(0, used);
  } finally { closeSync(descriptor); }
}

function privateSnapshot(snapshot: AffectShadowSnapshot, expected: string): void {
  check(snapshot.visibility === 'PRIVATE_SHADOW_ONLY' && snapshot.schema === SCHEMA
    && snapshot.modelDigest === expected && snapshot.parameterCount === PARAMETERS, 'PRIVATE_MODEL_BINDING');
  check(snapshot.stateSemantics === 'LEARNED_PREDICTOR_NOT_EMOTION_SEMANTICS'
    && snapshot.attribution === 'NOT_ESTIMATED', 'PRIVATE_SEMANTICS');
  check(snapshot.values.length === 16 && snapshot.mask.length === 16 && snapshot.provenance.length === 16,
    'FEATURE_SHAPE');
  for (const slot of [0, 1]) check(snapshot.values[slot] === 0 && snapshot.mask[slot] === false
    && snapshot.provenance[slot] === null && snapshot.missingReasons[slot] === 'native-body-unbound', 'BODY_MASK');
}
function available(snapshot: AffectShadowSnapshot, expected: string, consumed: number): void {
  privateSnapshot(snapshot, expected);
  check(snapshot.status === 'available' && snapshot.reason === null && snapshot.evidence === 'source-bound'
    && snapshot.consumedRootsAndChannels === consumed, 'SOURCE_BOUND_STATE');
  check(snapshot.predictions !== null && snapshot.predictions.length === 16, 'PREDICTION_SHAPE');
  check(snapshot.predictions.every((value, slot) => Number.isFinite(value)
    && value >= (slot === 5 || slot === 11 ? -1 : 0) && value <= 1), 'PREDICTION_BOUNDS');
}
function cleared(snapshot: AffectShadowSnapshot, expected: string, consumed: number): void {
  privateSnapshot(snapshot, expected);
  check(snapshot.status === 'unavailable' && snapshot.evidence === 'none' && snapshot.predictions === null
    && snapshot.values.every(value => value === 0) && snapshot.mask.every(value => value === false)
    && snapshot.provenance.every(value => value === null) && snapshot.contributions.length === 0
    && snapshot.consumedRootsAndChannels === consumed, 'REVOKED_STATE_NOT_CLEARED');
}
function event(ref: SourceRef, observedAtWallMs: number, channel: 'memory' | 'reasoning'): AffectFeatureEvent {
  const values = Array<number>(16).fill(0), mask = Array<boolean>(16).fill(false);
  const entries = channel === 'memory' ? [[4, 0.5], [5, 0.4], [6, 1]] as const
    : [[11, -0.25], [12, 0.5], [13, 0.75]] as const;
  for (const [slot, value] of entries) { values[slot] = value; mask[slot] = true; }
  return { schema: SCHEMA, channel, origin: channel === 'memory' ? 'external' : 'self-generated',
    private: true, refs: [{ ...ref }], observedAtWallMs, values, mask };
}

function runCheck(values: Map<string, string>, temporaryRoot: string) {
  const steps: Step[] = [{ step: 'external-temporary-directory', status: 'PASS' }];
  let failure: string | null = null, model: AffectWeightsInspection | null = null;
  let ownedHost: AffectFeatureShadow | undefined, ownedVault: AnchoredVault | undefined;
  let ownedAuthority: LocalSqliteAuthority | undefined;
  let beforeDuplicate: number | null = null, afterDuplicate: number | null = null, afterRevocation: number | null = null;
  let sourceRevokedAndCleared: boolean | null = null, recoveryAttemptsBlocked: number | null = null;
  let bodySlotsMasked: boolean | null = null, privateProjectionBounded: boolean | null = null;
  const step = <T>(name: string, action: () => T): T => {
    try { const result = action(); steps.push({ step: name, status: 'PASS' }); return result; }
    catch (error) { steps.push({ step: name, status: 'FAIL' }); throw error; }
  };
  const expected = values.get('--sha256')!;
  try {
    const loaded = step('load-exact-h576-weights', () => {
      const manifest = bytes(resolve(values.get('--manifest')!), 4096);
      const weightBytes = bytes(resolve(values.get('--weights')!), 64 * 1024 * 1024);
      const weights = loadAffectWeights(JSON.parse(manifest.toString('utf8')) as unknown, weightBytes, expected);
      const inspection = inspectAffectWeights(weights);
      check(inspection.sha256 === expected && inspection.featureSchema === SCHEMA
        && inspection.hiddenSize === HIDDEN_SIZE && inspection.parameterCount === PARAMETERS, 'MODEL_SHAPE');
      return { weights, inspection };
    });
    model = loaded.inspection;
    const native = step('publish-two-fresh-native-sources-and-bind-fixed-grant', () => {
      // The randomly named root and all resulting files are deliberately retained.
      const root = mkdtempSync(join(temporaryRoot, 'affect-shadow-check-'));
      const wall = createManualLiveChoiceClock(1_000_000), clock = createManualLiveChoiceClock(10_000);
      ownedAuthority = LocalSqliteAuthority.create({ directory: join(root, 'authority'),
        authorityId: 'synthetic-affect-shadow-authority', custodyDomain: 'synthetic-affect-shadow-custody' });
      ownedVault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'synthetic-affect-shadow-vault',
        identity: 'synthetic-affect-shadow', storageDomain: 'synthetic-affect-shadow-storage',
        authority: ownedAuthority, keys: generateKeySet() }, 8, { clock: { wall: wall.read, monotonic: clock.read } });
      const store = ownedVault.store;
      const identity = { tenantId: 'synthetic-affect-shadow', subjectId: 'synthetic-subject',
        personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
      const scope = store.ensureScope(identity);
      const invented = [
        'Synthetic subject note: I chose the blue card in this invented exercise.',
        'Synthetic subject note: I set the paper marker beside the model garden.',
      ];
      const roots: SourceRef[] = [], refs: SourceRef[] = [];
      for (const [index, selectedText] of invented.entries()) {
        const accepted = store.acceptEvent(scope, { source: 'synthetic-affect-shadow', eventKey: 'fresh-note-' + index,
          evidence: { speakerId: identity.subjectId, speakerRole: 'subject', mode: 'self_report',
            selectedText, occurredAt: wall.read() } });
        const ref = { id: accepted.id, revision: accepted.revision }; roots.push(ref);
        const job = store.beginJob(scope, [ref]), lease = store.claimLease(scope, job.id);
        store.propose(scope, job.id, lease.token, { kind: 'claim', statement: selectedText,
          basis: 'self_report', validFrom: null, validTo: wall.read() + 60_000 });
        refs.push({ id: store.publish(scope, job.id, lease.token).id, revision: 1 });
      }
      const run = store.beginRun(scope);
      check(run.artifactId === null, 'SOURCE_ONLY_RUN');
      const scene = store.sceneSourceSnapshot(run, refs);
      check(scene.selected.length === 2 && scene.roots.length === 2
        && scene.roots.every(item => item.mode === 'self_report' && item.speakerRole === 'subject'
          && roots.some(ref => ref.id === item.ref.id && ref.revision === item.ref.revision)), 'NATIVE_SOURCE_GRANT');
      const host = createAffectFeatureShadow({ vault: ownedVault, run, identity, refs,
        weights: loaded.weights, expectedSha256: expected, clock: clock.read,
        clockDomain: 'synthetic-affect-shadow-monotonic', maxFeatureAgeMs: 10_000 });
      ownedHost = host;
      const initial = host.readPrivate(); privateSnapshot(initial, expected);
      check(initial.status === 'unavailable' && initial.evidence === 'none'
        && initial.consumedRootsAndChannels === 0, 'INITIAL_STATE');
      return { store, scope, roots, refs, host, wall, clock };
    });
    const { host, wall, clock } = native;
    const original = event(native.refs[0]!, wall.read(), 'memory');
    step('accept-explicit-private-memory-features', () => {
      const result = host.ingest(original); check(result.status === 'accepted', 'MEMORY_EVENT');
      available(result.snapshot, expected, 1); bodySlotsMasked = true;
    });
    step('accept-gain-limited-private-self-generated-reasoning', () => {
      const result = host.ingest(event(native.refs[1]!, wall.read(), 'reasoning'));
      check(result.status === 'accepted', 'REASONING_EVENT'); available(result.snapshot, expected, 2);
      for (const slot of [11, 12, 13]) {
        const source = result.snapshot.provenance[slot];
        check(source?.origin === 'self-generated' && source.private && source.gain === 0.1, 'SELF_GENERATED_BOUNDARY');
      }
      check(Math.abs(result.snapshot.values[11]! + 0.025) < 1e-12, 'SELF_GENERATED_GAIN');
    });
    step('tick-and-bound-private-modulation', () => {
      clock.advanceTo(clock.read() + 250); wall.advanceTo(wall.read() + 250);
      const snapshot = host.tick(); available(snapshot, expected, 2);
      check(snapshot.agesMs[4] === 250 && snapshot.agesMs[11] === 250, 'TICK_AGE');
      const projection = projectAffectModulation(host);
      check(projection.status === 'available' && projection.selected === 'affect', 'PRIVATE_PROJECTION');
      check(projection.visibility === 'PRIVATE_SHADOW_ONLY' && projection.modelDigest === expected
        && projection.semantics === 'ENGINEERED_MAPPING_NOT_LEARNED_EMOTION_SEMANTICS'
        && projection.attribution === 'NOT_ESTIMATED', 'PRIVATE_PROJECTION_BOUNDARY');
      const numbers = ['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion'] as const;
      check(numbers.every(key => Number.isFinite(projection.modulation[key])
        && projection.modulation[key] >= 0 && projection.modulation[key] <= 1)
        && Object.values(projection.motives).every(value => Number.isFinite(value) && value >= 0 && value <= 1), 'MODULATION_BOUNDS');
      privateProjectionBounded = true;
    });
    step('duplicate-root-channel-does-not-consume-or-renew', () => {
      beforeDuplicate = host.readPrivate().consumedRootsAndChannels;
      const duplicate = host.ingest({ ...original, observedAtWallMs: wall.read() });
      afterDuplicate = duplicate.snapshot.consumedRootsAndChannels;
      check(duplicate.status === 'duplicate' && beforeDuplicate === 2 && afterDuplicate === beforeDuplicate, 'DUPLICATE_CONSUMPTION');
      available(duplicate.snapshot, expected, 2);
      check(duplicate.snapshot.provenance[4]?.observedAtWallMs === original.observedAtWallMs, 'DUPLICATE_RENEWAL');
    });
    const reason = step('revoke-native-root-and-clear-private-state', () => {
      native.store.revoke(native.scope, native.roots[0]!);
      const snapshot = host.readPrivate(); cleared(snapshot, expected, 2);
      check(snapshot.reason === 'source-unavailable', 'REVOCATION_REASON');
      const projection = projectAffectModulation(host);
      check(projection.status === 'unavailable' && projection.selected === 'none', 'REVOKED_PROJECTION');
      afterRevocation = snapshot.consumedRootsAndChannels; sourceRevokedAndCleared = true;
      return snapshot.reason;
    });
    step('reset-resume-and-weight-replacement-cannot-restore-revoked-binding', () => {
      const recoveries = [() => host.reset(), () => host.resume(),
        () => host.replaceWeights({ weights: loaded.weights, expectedSha256: expected })];
      for (const attempt of recoveries) {
        const snapshot = attempt(); cleared(snapshot, expected, 2);
        check(snapshot.reason === reason, 'FENCE_RESTORED');
      }
      check(host.ingest(original).status === 'unavailable', 'REVOKED_REPLAY');
      cleared(host.readPrivate(), expected, 2); recoveryAttemptsBlocked = recoveries.length;
    });
  } catch (error) { failure = errorCode(error); }
  finally {
    const owners = [ownedHost, ownedVault, ownedAuthority].filter(owner => owner !== undefined);
    let closeFailed = false;
    for (const owner of owners) try { owner.close(); } catch { closeFailed = true; }
    if (owners.length > 0) steps.push({ step: 'close-owned-native-resources', status: closeFailed ? 'FAIL' : 'PASS' });
    if (closeFailed) failure ??= 'AFFECT_SHADOW_CHECK_CLOSE_FAILED';
  }
  return { format: 'affect-native-shadow-check-v1', qualification: 'SYNTHETIC_NATIVE_SHADOW_ONLY',
    status: failure === null ? 'PASS' : 'FAIL', failure, modelDigest: model?.sha256 ?? null,
    hiddenSize: model?.hiddenSize ?? null, parameterCount: model?.parameterCount ?? null,
    weightQualification: 'BYTE_IDENTITY_ONLY_NOT_TRAINING_PERMISSION', nodeVersion: process.version, steps,
    consumed: { beforeDuplicate, afterDuplicate, afterRevocation }, sourceRevokedAndCleared, recoveryAttemptsBlocked,
    privateProperties: { bodySlotsMasked, privateProjectionBounded, publicOutput: 'NOT_CONNECTED',
      liveHostActions: 'NOT_CONNECTED', activation: 'NOT_PERFORMED' } };
}

function main(): void {
  const values = argumentsForCheck(), sourceRoot = realpathSync(fileURLToPath(new URL('../', import.meta.url)));
  const temporaryRoot = temporaryDirectory(sourceRoot), requested = resolve(values.get('--report')!);
  const reportParent = externalDirectory(dirname(requested), sourceRoot);
  // Reserve a new report before creating any native state; never overwrite an old result.
  const descriptor = openSync(join(reportParent, basename(requested)), 'wx', 0o600);
  let report: ReturnType<typeof runCheck> | null = null;
  try {
    check(fstatSync(descriptor).isFile(), 'REPORT_FILE_REQUIRED');
    report = runCheck(values, temporaryRoot);
    writeFileSync(descriptor, JSON.stringify(report, null, 2) + '\n');
  } finally { closeSync(descriptor); }
  check(report !== null, 'REPORT_FAILED');
  // Both destinations contain only bounded audit metadata, never source text, keys or paths.
  process.stdout.write(JSON.stringify(report) + '\n');
  if (report.status !== 'PASS') process.exitCode = 1;
}
try { main(); }
catch (error) { process.stderr.write(errorCode(error) + '\n'); process.exitCode = 1; }
