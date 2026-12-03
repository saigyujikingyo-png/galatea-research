import { strict as assert } from 'node:assert';
import { createHash } from 'node:crypto';

const sha = (s: string) => createHash('sha256').update(s, 'utf8').digest('hex');
const counts = { full: [0, 0], longer: [0, 0], shorterOrDifferent: [0, 0] };
for (let history = 0; history < 12; history++) {
  const station = `locker-${history + 11}`;
  const statement = `${station} uses amber.`;
  const other = `${station} uses lilac.`;
  for (const layout of ['exact', 'framed', 'paraphrase', 'elsewhere', 'same-size', 'short']) {
    const prefix = `🗂 ${station}\n`;
    const snippet =
      layout === 'exact' ? statement : layout === 'framed' ? 'Verbatim ⟦' + statement + '⟧ End.' :
      layout === 'paraphrase' ? 'A transformed report for ' + station + ' mentioned an amber setting.' :
      layout === 'elsewhere' ? 'The official check concerns a different room and its power supply.' :
      layout === 'same-size' ? other : 'Amber.';
    const original = prefix + snippet + (layout === 'elsewhere' ? '\nOutside the designated range: ' + statement : '');
    const range = { start: prefix.length, end: prefix.length + snippet.length, hash: sha(snippet) };
    // Only approved metadata and the candidate statement reach the forecast.
    const units = range.end - range.start;
    const group = units === statement.length && range.hash === sha(statement) ? 'full'
      : units > statement.length ? 'longer' : 'shorterOrDifferent';
    const counter = counts[group];
    const approved = original.slice(range.start, range.end);
    assert.equal(sha(approved), range.hash);
    counter[0] = counter[0]! + Number(approved.includes(statement));
    counter[1] = counter[1]! + 1;
  }
}
assert.equal(Object.values(counts).reduce((n, c) => n + c[1]!, 0), 72);
console.log(JSON.stringify(Object.fromEntries(Object.entries(counts).map(([name, c]) =>
  [name, { matched: c[0], checked: c[1], estimate: (c[0]! + 1) / (c[1]! + 2) }])), null, 2));
