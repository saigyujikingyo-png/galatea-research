import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { tmpdir } from 'node:os';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { boot } from '../runtime/formal-teaching/bootstrap.mjs';
import { verifyPins } from '../runtime/formal-teaching/process.mjs';

// Invoke the real pre-import and ongoing source-pin gates. This does not
// initialize a Host, start a worker or execute an archive/provider/tokenizer.
const sourceRoot = fileURLToPath(new URL('../', import.meta.url));
const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const declaration = (file, pattern) => {
  const match = fs.readFileSync(path.join(sourceRoot, file), 'utf8').match(pattern);
  assert.ok(match, file);
  return JSON.parse(match[1]);
};
const teaching = declaration('src/teaching-cycle-build.ts', /TEACHING_CYCLE_BUILD_FILES=(\[[^\r\n]+\]) as const/);
const additional = declaration('runtime/formal-teaching/bindings.mjs', /HOST_ADDITIONAL_FILES=(\[[^\r\n]+\])/);
const sourceFiles = [...new Set([...teaching, ...additional])].sort();
const transitiveDependencies = ['src/cognitive-compact-decision.ts', 'src/memory-trace.ts', 'src/affect-feature-input.ts', 'src/affect-live-network-n2.ts', 'src/affect-voice-readout.ts', 'src/memory-concept-query.ts', 'src/native-memory-concept.ts', 'src/visual-neural-input.ts', 'src/visual-glance-contract.ts', 'src/visual-scene-contract.ts', 'src/visual-semantic-contract.ts', 'src/raw-image-content.ts', 'src/cp1-token-counter.ts', 'workers/cp1/image-token-counter.mjs', 'workers/cp1/image-token-counter.py'];
const pin = name => ({ path: name, sha256: sha(fs.readFileSync(path.join(sourceRoot, name))) });
const nodePin = { nodePath: process.execPath, nodeSha256: sha(fs.readFileSync(process.execPath)) };

function fixture(t, mutate = () => {}) {
  assert.equal(teaching.length, 213);
  assert.equal(sourceFiles.length, 227);
  const config = { sourceRoot, sourcePins: sourceFiles.map(pin), launcher: nodePin };
  mutate(config);
  const directory = fs.mkdtempSync(path.join(tmpdir(), 'formal-source-pins-'));
  t.diagnostic('RETAINED_SYNTHETIC_SOURCE_PINS: ' + directory);
  const configPath = path.join(directory, 'config.json');
  const bytes = Buffer.from(JSON.stringify(config));
  fs.writeFileSync(configPath, bytes, { flag: 'wx' });
  return { config, input: { configPath, configSha256: sha(bytes), action: 'preflight' } };
}
function rejected(t, mutate, bootCode, verifyCode = bootCode) {
  const { config, input } = fixture(t, mutate);
  const exact = code => error => error?.code === code && error.message === code;
  assert.throws(() => boot(input, 'launch.mjs'), exact(bootCode));
  assert.throws(() => verifyPins(config), exact(verifyCode));
}

test('bootstrap accepts the exact 227-file formal source closure', t => {
  const { config, input } = fixture(t);
  assert.deepEqual(boot(input, 'launch.mjs'), config);
});
test('ongoing source verification accepts the exact 227-file closure', t => {
  const { config } = fixture(t);
  assert.equal(verifyPins(config), undefined);
});
test('both source gates reject a missing transitive memory or affect dependency', t => {
  for (const dependency of transitiveDependencies) rejected(t, c => { c.sourcePins = c.sourcePins.filter(p => p.path !== dependency); }, 'FPH_CLOSURE');
});
test('both source gates reject an extra undeclared file', t => {
  rejected(t, c => { c.sourcePins.push(pin('README.md')); }, 'FPH_SOURCE_ROOT', 'FPH_PINS');
});
test('both source gates reject an unlisted replacement even at exactly 227 pins', t => {
  rejected(t, c => { c.sourcePins = c.sourcePins.filter(p => p.path !== 'src/memory-trace.ts'); c.sourcePins.push(pin('README.md')); }, 'FPH_CLOSURE');
});
test('both source gates reject a changed hash for each transitive memory or affect dependency', t => {
  for (const dependency of transitiveDependencies) rejected(t, c => { c.sourcePins.find(p => p.path === dependency).sha256 = '0'.repeat(64); }, 'FPH_SOURCE_PIN');
});
test('both source gates reject duplicate pins without relaxing the exact closure', t => {
  rejected(t, c => { c.sourcePins[c.sourcePins.findIndex(p => p.path === 'src/memory-trace.ts')] = { ...c.sourcePins[0] }; }, 'FPH_PINS');
});
