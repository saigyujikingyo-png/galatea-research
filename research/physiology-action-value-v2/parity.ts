/** Numeric-only actual n2 + candidate-value oracle (legacy dual or explicit continuation). No Host, clock, model service or optimizer. */
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve, relative, isAbsolute } from 'node:path';
import { fileURLToPath } from 'node:url';
import { loadLiveNetworkN2, startLiveNetworkN2, readLiveNetworkN2, readLiveNetworkN2Hidden } from '../../src/affect-live-network-n2.ts';
import type { LiveNetworkN2Event } from '../../src/affect-live-network-n2.ts';
import { loadActionValueV2, readActionValuesV2 } from '../../src/cognitive-action-value-v2.ts';
import type { ActionValueV2Context } from '../../src/cognitive-action-value-v2.ts';
const sha = (data: Uint8Array) => createHash('sha256').update(data).digest('hex');
const root = resolve(dirname(fileURLToPath(import.meta.url)), '../..');
const args = process.argv.slice(2);
function arg(name: string) { const i = args.indexOf(name); if (i < 0 || !args[i + 1]) throw new Error('PARITY_ARGUMENT'); return args[i + 1]!; }
function check(ok: unknown, code: string): asserts ok { if (!ok) throw new Error(code); }
type Pin = { manifestPath: string; manifestSha256: string; weightsPath: string; weightsSha256: string };
function artifact(p: Pin) {
  const manifest = readFileSync(p.manifestPath), bytes = readFileSync(p.weightsPath);
  check(sha(manifest) === p.manifestSha256 && sha(bytes) === p.weightsSha256, 'ARTIFACT_HASH');
  return { manifest: JSON.parse(manifest.toString('utf8')), bytes };
}
const requestBytes = readFileSync(arg('--request'));
check(sha(requestBytes) === arg('--request-sha256'), 'REQUEST_HASH');
const r = JSON.parse(requestBytes.toString('utf8')) as {
  format: string; nodeVersion: string; sourceSha256: Record<string, string>;
  backbone: Pin; value: Pin; startMs: number;
  calls: { atMs: number; events: LiveNetworkN2Event[]; context: ActionValueV2Context }[] };
check(r.format === 'physiology-action-value-v2-parity-request-v1' && r.nodeVersion === process.version, 'REQUEST_FORMAT');
check(Array.isArray(r.calls) && r.calls.length > 0 && r.calls.length <= 256, 'CALL_LIMIT');
const required = ['src/affect-live-network-n2.ts', 'src/affect-n2-unit-scaling.ts', 'src/cognitive-action-value-v2.ts',
  'src/cognitive-action-value.ts', 'src/cognitive-decision-codec.ts', 'src/affect-live-state.ts',
  'research/physiology-action-value-v2/parity.ts'];
check(required.every(p => Object.hasOwn(r.sourceSha256, p)), 'SOURCE_CLOSURE');
function sources() {
  for (const [path, expected] of Object.entries(r.sourceSha256)) {
    const absolute = resolve(root, path), rel = relative(root, absolute);
    check(!isAbsolute(rel) && rel !== '..' && !rel.startsWith('../') && !rel.startsWith('..\\'), 'SOURCE_PATH');
    check(sha(readFileSync(absolute)) === expected, 'SOURCE_HASH');
  }
}
sources();
const b = artifact(r.backbone), v = artifact(r.value);
check(v.manifest.backbone.manifestSha256 === r.backbone.manifestSha256
  && v.manifest.backbone.weightsSha256 === r.backbone.weightsSha256
  && v.manifest.backbone.format === b.manifest.format && b.manifest.physiologyProfile === 'P16-v1', 'BACKBONE_BINDING');
const weights = loadLiveNetworkN2(b.manifest, b.bytes, r.backbone.weightsSha256);
const value = loadActionValueV2(v.manifest, v.bytes, r.value.weightsSha256);
let state = startLiveNetworkN2(weights, r.startMs);
const rows = r.calls.map(call => {
  state = readLiveNetworkN2(weights, state, call.atMs, call.events).session;
  check(state.mode === 'live', 'NATIVE_FALLBACK');
  const h = readLiveNetworkN2Hidden(weights, state); check(h !== null, 'HIDDEN_UNAVAILABLE');
  return { atMs: call.atMs, hidden: state.hidden, probabilities: state.predictions,
    lastExternalMs: state.lastExternalMs, value: readActionValuesV2(value, h, call.context) };
});
sources();
writeFileSync(arg('--output'), JSON.stringify({ format: 'physiology-action-value-v2-parity-result-v1',
  pid: process.pid, node: process.version, requestSha256: sha(requestBytes), backbone: r.backbone,
  value: r.value, optimizerUpdates: 0,
  ...(value.manifest.continuationTaskProfile === undefined ? {} : { continuationTaskProfile: value.manifest.continuationTaskProfile }), rows }) + '\n', { flag: 'wx' });
process.stdout.write(JSON.stringify({ pid: process.pid, rows: rows.length }) + '\n');
