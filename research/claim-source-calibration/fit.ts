/** Development-only fit. Never reads an independent evaluation set or a user journal. */
import { createHash } from 'node:crypto';
import { strict as assert } from 'node:assert';

const sha = (s: string) => createHash('sha256').update(s, 'utf8').digest('hex');
const byRange = {
  matched: { checked: 0, exact: 0 },
  unmatched: { checked: 0, exact: 0 },
};
const channels = ['heard', 'read', 'said', 'wrote'] as const;
let equalWidthParaphrases = 0;

for (const [index, channel] of channels.entries()) {
  for (let i = 0; i < 10; i++) {
    const code = `station-${index + 1}-${i + 1}`;
    const prefix = `◇ ${channel} ${code}\n`;
    const cited = `${code} switched to blue.`;
    const original = prefix + cited + '\nEnd of synthetic record.';
    const statement = i % 2 === 0 ? cited
      : i % 4 === 1 ? cited.replace('blue', 'cyan')
      : `The reported setting for ${code} was blue.`;
    const start = prefix.length, end = start + cited.length;
    const span = { start, end, digest: sha(cited) };
    // The forecast gets the approved digest, statement and indices before any read of the original.
    const signal = span.end - span.start === statement.length && span.digest === sha(statement);
    const group = signal ? byRange.matched : byRange.unmatched;
    const originallyApprovedBytes = Buffer.from(original.slice(span.start, span.end), 'utf8');
    const exact = originallyApprovedBytes.equals(Buffer.from(statement, 'utf8'));
    group.checked++;
    group.exact += Number(exact);
    if (!exact && span.end - span.start === statement.length) equalWidthParaphrases++;
  }
}
assert.deepEqual(byRange, { matched: { checked: 20, exact: 20 }, unmatched: { checked: 20, exact: 0 } });
assert.ok(equalWidthParaphrases >= 10);
console.log(JSON.stringify({ cohort: 'synthetic-range-dev-40/v1', scope: 'cited-range-if-readable', equalWidthParaphrases,
  matched: { ...byRange.matched, probability: (byRange.matched.exact + 1) / (byRange.matched.checked + 2) },
  unmatched: { ...byRange.unmatched, probability: (byRange.unmatched.exact + 1) / (byRange.unmatched.checked + 2) } }, null, 2));
