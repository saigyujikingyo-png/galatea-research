// Experiment harness (not project code): synthetic tests for s3_probe_d4915a89.mjs (batch S3-d4915a89-20261101-02).
// No service, no model, no network: every fetch is an in-process fake, and globalThis.fetch is replaced by a fake that
// counts and refuses. The real RawTextHttp port from the given source directory is used except in the three stub
// branches; positives use the observed vLLM 0.31 structure with message.annotations: null, never a variant without it.
// The private cases file is only hash-checked by the probe; no prompt, final or reasoning text is printed.
// usage: node s3_probe_d4915a89_test.mjs <galatea_src_dir> <local_cases.json> <scratch_dir>
import { spawn } from 'node:child_process';
import { appendFileSync, cpSync, existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { BATCH, EXIT, GUARD, main, observedStructureBody, runBatch } from './s3_probe_d4915a89.mjs';

let globalFetchCalls = 0;
globalThis.fetch = async () => {
  globalFetchCalls += 1;
  throw new Error('network is not allowed in these tests');
};

const respond = (body) => new Response(body, { status: 200, headers: { 'content-type': 'application/json' } });
function observed({ finish = 'stop', padBytes = 0, annotations } = {}) {
  const b = JSON.parse(observedStructureBody());
  b.choices[0].finish_reason = finish;
  if (annotations !== undefined) b.choices[0].message.annotations = annotations;
  if (padBytes) b.id = 'x'.repeat(padBytes);
  return JSON.stringify(b);
}
const FAKES = {
  good: () => async () => respond(observed()),
  slowGood: () => async () => { await new Promise((r) => setTimeout(r, 300)); return respond(observed()); },
  lengthOnSecond: () => { let n = 0; return async () => respond(observed({ finish: ++n === 2 ? 'length' : 'stop' })); },
  oversized: () => async () => respond(observed({ padBytes: 70000 })),
  nonEmptyAnnotations: () => async () => respond(observed({ annotations: [{ type: 'url_citation' }] })),
  hang: () => (_url, init) => new Promise((_, reject) => {
    init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true });
  }),
  crashOnFirst: (counter) => async () => { appendFileSync(counter, 'request\n'); process.exit(137); },
};
function prepareGuard(dir, id = GUARD.id) {
  mkdirSync(dir, { recursive: true });
  writeFileSync(join(dir, GUARD.marker), `${JSON.stringify({ guardId: id })}\n`);
  return dir;
}

const isChild = process.argv[2] === '--child';
const [srcDir, casesPath, scratch] = process.argv.slice(isChild ? 4 : 2);
const { createRawTextHttpPort } = await import(pathToFileURL(join(srcDir, 'raw-text-http.ts')).href);
const cases = JSON.parse(readFileSync(casesPath, 'utf8'));
const claimPath = (guard) => join(guard, `${BATCH}.claim`);
const httpCount = (counter) => (existsSync(counter) ? readFileSync(counter, 'utf8').split('\n').filter(Boolean).length : 0);

if (isChild) {
  // child: one full probe run (main) with a fake fetch; every fake call is appended to the counter file before it acts
  const [mode, guard, counter] = [process.argv[3], process.argv[7], process.argv[8]];
  const inner = mode === 'crashOnFirst' ? FAKES.crashOnFirst(counter) : FAKES[mode]();
  const fetchImpl = async (url, init) => { if (mode !== 'crashOnFirst') appendFileSync(counter, 'request\n'); return inner(url, init); };
  process.exitCode = await main([srcDir, casesPath, guard], { fetchImpl, log: () => {} });
} else {
  mkdirSync(scratch, { recursive: true });
  const results = [];
  let n = 0;
  const summarize = (logs) => logs.filter((l) => ['source', 'precheck', 'guard', 'local-checks', 'claim', 'request', 'unknown']
    .includes(l.stage)).map(({ stage, ok, reason, files, accept, negative, code, aborted, requests }) =>
    ({ stage, ok, reason, files, accept, negative, code, aborted, requests }));
  async function scenario(name, opts, expect) {
    const { createPort = createRawTextHttpPort, fake = 'good', casesOverride, guard, viaMain = false, src = srcDir,
      casesFile = casesPath } = opts;
    const g = guard ?? prepareGuard(join(scratch, `guard-${++n}`));
    let http = 0;
    const inner = FAKES[fake]();
    const fetchImpl = async (url, init) => { http += 1; return inner(url, init); };
    const logs = [];
    const log = (o) => logs.push(o);
    const before = globalFetchCalls;
    const t0 = Date.now();
    const code = viaMain
      ? await main([src, casesFile, g], { fetchImpl, log })
      : await runBatch({ createPort, fetchImpl, cases: casesOverride ?? cases, guardDir: g, log });
    const seconds = Math.round((Date.now() - t0) / 100) / 10;
    const claimed = existsSync(claimPath(g));
    const r = { code, http, claimed, logs, seconds, globalFetch: globalFetchCalls - before };
    results.push({ name, pass: r.globalFetch === 0 && expect(r), code, http, claimed, seconds, detail: summarize(logs) });
    return g;
  }
  const local = (r) => r.logs.find((l) => l.stage === 'local-checks');
  const nullAccepted = (r) => local(r)?.accept?.accepted === true && local(r)?.negative?.code === 'RAW_TEXT_SHAPE';

  const g1 = await scenario('main: observed structure with annotations: null accepted, three cases succeed -> exit 0, 3 requests, claimed',
    { viaMain: true }, (r) => r.code === EXIT.ok && r.http === 3 && r.claimed && nullAccepted(r));
  await scenario('main: rerun of the claimed batch -> exit 3, zero requests', { viaMain: true, guard: g1 },
    (r) => r.code === EXIT.claimed && r.http === 0);
  const modified = join(scratch, 'src-one-byte-changed');
  cpSync(srcDir, modified, { recursive: true });
  const raw = readFileSync(join(modified, 'raw-text-http.ts'));
  raw[0] ^= 0x20;
  writeFileSync(join(modified, 'raw-text-http.ts'), raw);
  await scenario('main: product source differs by one byte (same size) -> exit 2 before import, no claim, no HTTP',
    { viaMain: true, src: modified }, (r) => r.code === EXIT.precheck && r.http === 0 && !r.claimed
      && r.logs.some((l) => l.stage === 'source' && l.ok === false));
  await scenario('main: unreadable cases file -> exit 2, no claim, no HTTP',
    { viaMain: true, casesFile: join(scratch, 'no-such-cases.json') }, (r) => r.code === EXIT.precheck && r.http === 0 && !r.claimed);
  await scenario('guard directory missing -> exit 2, no claim, no HTTP', { guard: join(scratch, 'guard-absent') },
    (r) => r.code === EXIT.precheck && r.http === 0 && !r.claimed && r.logs.some((l) => l.reason === 'missing'));
  await scenario('guard marker carries another id -> exit 2, no claim, no HTTP',
    { guard: prepareGuard(join(scratch, 'guard-other-id'), '0'.repeat(32)) },
    (r) => r.code === EXIT.precheck && r.http === 0 && !r.claimed && r.logs.some((l) => l.reason === 'marker-mismatch'));
  await scenario('guard path not absolute -> exit 2, no HTTP', { guard: 'relative-guard' },
    (r) => r.code === EXIT.precheck && r.http === 0 && r.logs.some((l) => l.reason === 'not-absolute'));
  await scenario('second case ends with finish_reason length -> exit 1, stops after 2 requests', { fake: 'lengthOnSecond' },
    (r) => r.code === EXIT.request && r.http === 2 && r.claimed);
  await scenario('oversized response (>65536 bytes) -> exit 1 after 1 request', { fake: 'oversized' },
    (r) => r.code === EXIT.request && r.http === 1 && r.logs.some((l) => l.code === 'RAW_TEXT_RESPONSE_TOO_LARGE'));
  await scenario('response with non-empty annotations -> exit 1 after 1 request (only null is admitted)', { fake: 'nonEmptyAnnotations' },
    (r) => r.code === EXIT.request && r.http === 1 && r.logs.some((l) => l.code === 'RAW_TEXT_RESPONSE_INVALID'));
  await scenario('no response within 30 s -> abort, exit 1 after 1 request', { fake: 'hang' },
    (r) => r.code === EXIT.request && r.http === 1 && r.seconds >= 30 && r.logs.some((l) => l.aborted === true));
  await scenario('stub port accepts the unknown key -> exit 4, no claim, no HTTP',
    { createPort: () => ({ generate: async () => 'ok' }) },
    (r) => r.code === EXIT.local && r.http === 0 && !r.claimed);
  await scenario('stub port rejects the unknown key with the wrong code -> exit 4, no claim, no HTTP', {
    createPort: (_c, deps) => ({ generate: async () => {
      const text = await (await deps.fetch()).text();
      if (text.includes('galatea_unknown_probe_key')) throw Object.assign(new Error('x'), { code: 'RAW_TEXT_RESPONSE_INVALID' });
      return 'ok';
    } }),
  }, (r) => r.code === EXIT.local && r.http === 0 && !r.claimed);
  await scenario('port construction throws -> exit 5, no claim, no HTTP',
    { createPort: () => { throw new Error('construction failed'); } },
    (r) => r.code === EXIT.unknown && r.http === 0 && !r.claimed);
  await scenario('a case hash mismatch -> exit 2, no claim, no HTTP',
    { casesOverride: cases.map((c, i) => (i === 1 ? { ...c, content: `${c.content} ` } : c)) },
    (r) => r.code === EXIT.precheck && r.http === 0 && !r.claimed);

  const self = fileURLToPath(import.meta.url);
  const child = (mode, guard, counter) => new Promise((done) => {
    const p = spawn(process.execPath, [self, '--child', mode, srcDir, casesPath, scratch, guard, counter], { stdio: 'ignore' });
    p.on('exit', (code) => done(code));
  });
  {
    const guard = prepareGuard(join(scratch, 'guard-concurrent'));
    const counter = join(scratch, 'concurrent.count');
    const codes = (await Promise.all([child('slowGood', guard, counter), child('slowGood', guard, counter)])).sort();
    const http = httpCount(counter);
    results.push({ name: 'two concurrent processes on one batch -> one exit 0, one exit 3, 3 requests in total',
      pass: codes[0] === EXIT.ok && codes[1] === EXIT.claimed && http === 3, codes, http });
  }
  {
    const guard = prepareGuard(join(scratch, 'guard-crash'));
    const counter = join(scratch, 'crash.count');
    const first = await child('crashOnFirst', guard, counter);
    const afterCrash = httpCount(counter);
    const second = await child('good', guard, counter);
    const total = httpCount(counter);
    results.push({ name: 'crash during the first request, then restart -> the restart sends nothing (exit 3)',
      pass: first === 137 && afterCrash === 1 && second === EXIT.claimed && total === 1 && existsSync(claimPath(guard)),
      codes: [first, second], http: total });
  }
  for (const r of results) console.log(JSON.stringify(r));
  const failed = results.filter((r) => !r.pass).length;
  console.log(JSON.stringify({ summary: true, scenarios: results.length, passed: results.length - failed, failed,
    globalFetchCalls }));
  process.exitCode = failed ? 1 : 0;
}
