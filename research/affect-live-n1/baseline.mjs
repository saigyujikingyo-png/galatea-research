/** Report-only v0 features from the canonical TypeScript implementation.
 * Called by train.py after its strict numeric loader; never opens test scenes. */
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync, realpathSync } from 'node:fs';
import { resolve, sep } from 'node:path';
import { pathToFileURL } from 'node:url';

const [sourceRootArg, manifestArg, expectedManifest, outputArg] = process.argv.slice(2);
const require = (condition, message) => { if (!condition) throw new Error(message); };
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
require(sourceRootArg && manifestArg && outputArg && /^[a-f0-9]{64}$/.test(expectedManifest), 'ARGUMENTS');
const sourceRoot = realpathSync(sourceRootArg), manifestPath = realpathSync(manifestArg);
const manifestBytes = readFileSync(manifestPath);
require(sha(manifestBytes) === expectedManifest, 'MANIFEST_HASH');
const manifest = JSON.parse(manifestBytes.toString('utf8'));
require(manifest.schemaVersion === 'affect-live-n1-numeric-v1' && Array.isArray(manifest.scenes), 'MANIFEST');
const sourceSha256 = {};
for (const path of ['src/affect-live-network.ts', 'src/affect-live-state.ts']) {
  sourceSha256[path] = sha(readFileSync(resolve(sourceRoot, path)));
}
require(sourceSha256['src/affect-live-network.ts'] === manifest.nativeSourceSha256, 'NATIVE_PIN');
const { startLiveAffect, readLiveAffect } = await import(pathToFileURL(resolve(sourceRoot, 'src/affect-live-state.ts')).href);
const { toBaselineEvents } = await import(pathToFileURL(resolve(sourceRoot, 'src/affect-live-network.ts')).href);
const dataRoot = resolve(manifestPath, '..'), scenes = Object.create(null);
let originalEvents = 0, baselineEvents = 0;
for (const entry of manifest.scenes) {
  if (entry.split === 'test') continue; // Do not resolve or stat sealed paths.
  require(entry.split === 'train' || entry.split === 'dev', 'SPLIT');
  const path = realpathSync(resolve(dataRoot, entry.path));
  require(path.startsWith(dataRoot + sep), 'SCENE_PATH');
  const bytes = readFileSync(path);
  require(sha(bytes) === entry.sha256, 'SCENE_HASH');
  const scene = JSON.parse(bytes.toString('utf8'));
  require(scene.sceneId === entry.sceneId && scene.familyId === entry.familyId && !Object.hasOwn(scenes, scene.sceneId), 'SCENE_ID');
  let session = startLiveAffect(scene.startMs), index = 0;
  const rows = [];
  for (const point of scene.points) {
    const pending = [];
    while (index < scene.events.length && scene.events[index].tMs <= point.asOfMs) {
      pending.push(scene.events[index++]);
    }
    originalEvents += pending.length;
    const mapped = toBaselineEvents(pending);
    baselineEvents += mapped.length;
    // An addressed event with arousal may expand to two v0 events.
    for (let begin = 0; begin < mapped.length; begin += 256) {
      const block = mapped.slice(begin, begin + 256);
      session = readLiveAffect(session, block.at(-1).tMs, block).session;
      require(session.mode === 'live', 'V0_FALLBACK');
    }
    session = readLiveAffect(session, point.asOfMs, []).session;
    require(session.mode === 'live', 'V0_FALLBACK');
    rows.push([session.state.arousal, session.state.pressure, session.state.doubt]);
  }
  require(index === scene.events.length, 'UNCONSUMED_EVENTS');
  scenes[scene.sceneId] = rows;
}
const output = { format: 'affect-live-v0-features-v1', manifestSha256: expectedManifest, sourceSha256, scenes };
const outputBytes = Buffer.from(JSON.stringify(output) + '\n');
writeFileSync(outputArg, outputBytes, { flag: 'wx' });
console.log(JSON.stringify({ pid: process.pid, node: process.version, outputSha256: sha(outputBytes),
  scenes: Object.keys(scenes).length, originalEvents, baselineEvents, testOpened: false }));
