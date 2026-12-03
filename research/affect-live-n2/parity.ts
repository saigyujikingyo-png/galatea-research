/** Canonical TypeScript side of the n2 cross-runtime oracle. No copied model equations. */
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadLiveNetworkN2, readLiveNetworkN2, startLiveNetworkN2,
  liveNetworkN2TensorLayout } from '../../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event, LiveNetworkN2Session } from '../../src/affect-live-network-n2.ts';

const sha = (b: Uint8Array) => createHash('sha256').update(b).digest('hex');
const sourceRoot = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const MODULATION = ['explorationTemperature', 'proactiveThreshold', 'restBias', 'verbosity', 'riskAversion'] as const;
const args = process.argv.slice(2);
function argument(name: string): string {
  const i = args.indexOf(name);
  if (i < 0 || args[i + 1] === undefined) throw new Error('PARITY_ARGUMENT');
  return args[i + 1]!;
}
function assert(ok: unknown, code: string): asserts ok { if (!ok) throw new Error(code); }
function snapshot(s: LiveNetworkN2Session) {
  assert(s.mode === 'live' && s.fallback === null, 'UNEXPECTED_NATIVE_FALLBACK');
  return { hidden: s.hidden, probabilities: s.predictions, excessRaw: s.excessRaw,
    excess: s.excess, modulation: MODULATION.map(k => s.modulation[k]),
    atMs: s.atMs, lastEventMs: s.lastEventMs, lastExternalMs: s.lastExternalMs };
}

type Call = { label: string; toMs: number; events: LiveNetworkN2Event[] };
type Trace = { id: string; startMs: number; calls: Call[] };
type Artifact = { id: string; manifestPath: string; manifestSha256: string;
  weightsPath: string; weightsSha256: string; traces: Trace[] };
const requestPath = argument('--request');
const requestBytes = readFileSync(requestPath);
assert(sha(requestBytes) === argument('--request-sha256'), 'REQUEST_HASH');
const request = JSON.parse(requestBytes.toString('utf8')) as {
  format: string; nodeVersion: string; sourceSha256: Record<string, string>; artifacts: Artifact[] };
assert(request.format === 'affect-live-n2-parity-request-v1' && request.nodeVersion === process.version, 'REQUEST_RUNTIME');
assert(Array.isArray(request.artifacts) && request.artifacts.length > 0 && request.artifacts.length <= 32, 'ARTIFACT_COUNT');
for (const [path, expected] of Object.entries(request.sourceSha256)) {
  const absolute = resolve(sourceRoot, path);
  assert(absolute.startsWith(sourceRoot + '/') || absolute.startsWith(sourceRoot + '\\'), 'SOURCE_PATH');
  assert(sha(readFileSync(absolute)) === expected, 'SOURCE_HASH');
}
const result: { format: string; pid: number; node: string; requestSha256: string;
  artifacts: unknown[]; gainDiagnostics: string } = {
  format: 'affect-live-n2-native-parity-v1', pid: process.pid, node: process.version,
  requestSha256: sha(requestBytes), artifacts: [], gainDiagnostics: 'NOT_EXPOSED_BY_CANONICAL_TS_API' };
for (const item of request.artifacts) {
  const manifestBytes = readFileSync(item.manifestPath), bytes = readFileSync(item.weightsPath);
  assert(sha(manifestBytes) === item.manifestSha256 && sha(bytes) === item.weightsSha256, 'ARTIFACT_HASH');
  const manifest = JSON.parse(manifestBytes.toString('utf8'));
  const weights = loadLiveNetworkN2(manifest, bytes, item.weightsSha256);
  assert(weights.format === manifest.format, 'ARTIFACT_FORMAT_ROUTING');
  assert(weights.writeProfile === manifest.writeProfile, 'ARTIFACT_WRITE_ROUTING');
  assert(weights.physiologyProfile === manifest.physiologyProfile && weights.ambientProfile === manifest.ambientProfile
    && weights.visualProfile === manifest.visualProfile, 'OWNER_PROFILE_ROUTING');
  const traces = item.traces.map(trace => {
    assert(trace.calls.length > 0 && trace.calls.length <= 64, 'TRACE_CALLS');
    let state = startLiveNetworkN2(weights, trace.startMs);
    let eventsApplied = 0;
    const rows = trace.calls.map(call => {
      assert(call.events.length <= 256, 'CALL_EVENTS');
      state = readLiveNetworkN2(weights, state, call.toMs, call.events).session;
      eventsApplied += call.events.length;
      return { label: call.label, ...snapshot(state) };
    });
    return { id: trace.id, eventsApplied, rows };
  });
  result.artifacts.push({ id: item.id, weightsSha256: item.weightsSha256,
    layout: liveNetworkN2TensorLayout({ hidden: manifest.hidden, projection: manifest.projection,
      layers: manifest.layers, gainMode: manifest.gainMode,
      ...(Object.hasOwn(manifest, 'taskFeedbackProfile') ? { taskFeedbackProfile: manifest.taskFeedbackProfile } : {}),
      ...(Object.hasOwn(manifest, 'physiologyProfile') ? { physiologyProfile: manifest.physiologyProfile } : {}),
      ...(Object.hasOwn(manifest, 'ambientProfile') ? { ambientProfile: manifest.ambientProfile } : {}),
      ...(Object.hasOwn(manifest, 'visualProfile') ? { visualProfile: manifest.visualProfile } : {}) }), traces });
}
for (const [path, expected] of Object.entries(request.sourceSha256)) {
  assert(sha(readFileSync(resolve(sourceRoot, path))) === expected, 'SOURCE_CHANGED');
}
writeFileSync(argument('--output'), JSON.stringify(result) + '\n', { flag: 'wx' });
process.stdout.write(JSON.stringify({ pid: process.pid, artifacts: result.artifacts.length }) + '\n');
