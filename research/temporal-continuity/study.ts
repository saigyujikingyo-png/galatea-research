import { createReadStream, createWriteStream } from 'node:fs';
import { createInterface } from 'node:readline';
import { Readable } from 'node:stream';
import { pipeline } from 'node:stream/promises';
import { createGunzip, createGzip } from 'node:zlib';
import type { Expectation, Prediction, StudyInput } from './types.ts';

async function* records<T>(path: string): AsyncGenerator<T> {
  const input = createReadStream(path);
  const stream = path.endsWith('.gz') ? input.pipe(createGunzip()) : input;
  const reader = createInterface({input: stream, crlfDelay: Infinity});
  try {
    for await (const line of reader) yield JSON.parse(line) as T;
  } finally {
    reader.close();
    stream.destroy();
    input.destroy();
  }
}
async function write(path: string, source: Iterable<unknown> | AsyncIterable<unknown>) {
  async function* lines() {
    for await (const record of source) yield JSON.stringify(record) + '\n';
  }
  const output = createWriteStream(path, {flags: 'wx'});
  const input = Readable.from(lines());
  if (path.endsWith('.gz')) await pipeline(input, createGzip({level: 1}), output);
  else await pipeline(input, output);
}

const [mode, first, second, extra] = process.argv.slice(2);
if (!first || !second || extra !== undefined) throw Error('usage: study.ts inputs|expectations SEED OUTPUT or predict INPUT OUTPUT or score EXPECTATIONS PREDICTIONS');
if (mode === 'inputs' || mode === 'expectations') {
  const seed = Number(first);
  if (!Number.isSafeInteger(seed)) throw Error('expected integer seed');
  const {generate} = await import('./fixtures.ts');
  function* selectColumn() {
    for (const row of generate(seed)) yield mode === 'inputs' ? row[0] : row[1];
  }
  await write(second, selectColumn());
} else if (mode === 'predict') {
  const {predict} = await import('./predict.ts');
  async function* decide(path: string) {
    for await (const visible of records<StudyInput>(path)) yield predict(visible);
  }
  await write(second, decide(first));
} else if (mode === 'score') {
  const {StudyScore} = await import('./score.ts');
  const totals = new StudyScore();
  const decisions = records<Prediction>(second);
  try {
    for await (const expected of records<Expectation>(first)) {
      const next = await decisions.next();
      if (next.done) throw Error('missing decision for ' + expected.id);
      totals.add(expected, next.value);
    }
    if (!(await decisions.next()).done) throw Error('surplus decision');
    console.log(JSON.stringify(totals.report(), null, 2));
  } finally { await decisions.return(undefined); }
} else throw Error('unknown operation');
