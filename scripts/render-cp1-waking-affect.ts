/** Offline candidate renderer. No authority, instance, tokenizer or model is opened.
 * node scripts/render-cp1-waking-affect.ts --spec ABS.json --output NEW-ABS.mjs
 * The JSON uses WakingAffectSpec from the example. Supply the original four file
 * pins (two per artifact); never commit private paths or the generated module.
 */
import { readBounded, writeNew } from '../src/anchored-codec.ts';
import { loadWakingAffectProfile } from '../examples/cp1-waking-affect-profile.ts';
import { isAbsolute, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { createHash } from 'node:crypto';

export function renderWakingAffectModule(spec: unknown): string {
  const profile = loadWakingAffectProfile(spec);
  const helper = new URL('../examples/cp1-waking-affect-profile.ts', import.meta.url).href;
  return '// Local candidate only. This module does not start or deploy an instance.\n'
    + '// Keep the original trusted configuration/goal owner; null means no current task.\n'
    + `import { loadWakingAffectProfile, withWakingAffectProfile } from ${JSON.stringify(helper)};\n`
    + `const spec = ${JSON.stringify(profile.spec, null, 2)};\n`
    + `export const neuralCoverage = Object.freeze(${JSON.stringify(profile.coverage)});\n`
    + 'export function applyTo(existingConfig, currentGoal) {\n'
    + '  return withWakingAffectProfile(existingConfig, loadWakingAffectProfile(spec), currentGoal);\n}\n';
}
if (process.argv[1] !== undefined && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const args = process.argv.slice(2);
  if (args.length !== 4 || args[0] !== '--spec' || args[2] !== '--output'
    || !isAbsolute(args[1]!) || !isAbsolute(args[3]!)) throw new Error('WAKING_AFFECT_CLI');
  const spec: unknown = JSON.parse(readBounded(args[1]!, 16384).toString('utf8'));
  const text = renderWakingAffectModule(spec);
  writeNew(args[3]!, Buffer.from(text, 'utf8'));
  process.stdout.write(JSON.stringify({ status: 'PREPARED_NOT_ACTIVATED', output: args[3],
    bytes: Buffer.byteLength(text), sha256: createHash('sha256').update(text).digest('hex') }) + '\n');
}
