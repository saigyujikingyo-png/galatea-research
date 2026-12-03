/** Text-only comparator on the same eligible synthetic reference pool as each vector query. */
import { readFileSync } from 'node:fs';
import { buildMemoryHybridIndex, rankMemoryHybrid } from '../../src/memory-hybrid-retrieval.ts';

const queries = JSON.parse(readFileSync(0, 'utf8'));
const embedding = new Float32Array(384);
embedding[0] = 1;
const scores = queries.map(({ query, documents }) => {
  const index = buildMemoryHybridIndex(documents.map((text, i) => ({
    ref: { id: String(i), revision: 1 }, text, language: 'zh',
    embedding, metadata: { recordedAtMs: null, importance: null, sourceReliability: null },
  })));
  const result = rankMemoryHybrid(index, { text: query, embedding, asOfMs: 0, limit: documents.length },
    { mode: 'lexical', version: 2, poolKind: 'native-4' });
  const values = documents.map(() => 0);
  for (const hit of result.ranked) values[Number(hit.ref.id)] = hit.lexicalScore;
  return values;
});
process.stdout.write(JSON.stringify({ scores, node: process.version, icu: process.versions.icu }));