import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { selectNaturalMemory, NATURAL_MEMORY_RULE } from './scorer.ts';
import type { NaturalMemoryInput } from './scorer.ts';

const args = process.argv.slice(2);
if (args.length !== 4 || args[0] !== '--input' || args[2] !== '--output') throw new Error('USAGE: cli.ts --input JSON --output NEW_JSON');
const bytes = readFileSync(args[1]!);
if (bytes.length > 1_048_576) throw new Error('INPUT_BYTES');
const parsed = JSON.parse(bytes.toString('utf8')) as NaturalMemoryInput;
if (!parsed || Object.keys(parsed).sort().join(',') !== 'candidates,model,query') throw new Error('INPUT_FIELDS');
const result = selectNaturalMemory(parsed);
const output = { format: NATURAL_MEMORY_RULE.version, inputSha256: createHash('sha256').update(bytes).digest('hex'),
  scorerSha256: createHash('sha256').update(readFileSync(new URL('./scorer.ts', import.meta.url))).digest('hex'),
  runtime: { node: process.version, icu: process.versions.icu }, result };
writeFileSync(args[3]!, JSON.stringify(output, null, 2) + '\n', { flag: 'wx' });
console.log(JSON.stringify({ status: result.status, reason: result.reason, providedVectors: 5, additionalEmbeddings: 0 }));
