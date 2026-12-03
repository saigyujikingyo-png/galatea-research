// Experiment harness (not project code): synthetic tests for s3_probe.mjs revision 2. No service, no model, no network:
// every fetch is an in-process fake. The real RawTextHttp port at b7b1b412 is used except in the three stub branches.
// The private cases file is only hash-checked by the probe; no prompt, final or reasoning text is printed.
// usage: node s3_probe_test.mjs <galatea_src_dir_at_b7b1b412> <local_cases.json> <scratch_dir>
import { spawn } from 'node:child_process';
import { appendFileSync, existsSync, mkdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { BATCH, EXIT, observedStructureBody, runBatch } from './s3_probe.mjs';

const respond = (body) => new Response(body, { status: 200, headers: { 'content-type': 'application/json' } });
function compliantBody({ finish = 'stop', padBytes = 0 } = {}) {
  const b = JSON.parse(observedStructureBody());
  delete b.choices[0].message.annotations; // the profile accepts an absent or empty annotations field
  b.choices[0].finish_reason = finish;
  if (padBytes) b.id = 'x'.repeat(padBytes);
  return JSON.stringify(b);
}
const FAKES = {
  good: () => async () => respond(compliantBody()),
  slowGood: () => async () => { await new Promise((r) => setTimeout(r, 300)); return respond(compliantBody()); },
  lengthOnSecond: () => { let n = 0; return async () => respond(compliantBody({ finish: ++n === 2 ? 'length' : 'stop' })); },
  oversized: () => async () => respond(compliantBody({ padBytes: 70000 })),
  hang: () => (_url, init) => new Promise((_, reject) => {
    init.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true });
  }),
  crashOnFirst: (counter) => async () => { appendFileSync(counter, 'request\n'); process.exit(137); },
};

const [srcDir, casesPath, scratch] = process.argv.slice(process.argv[2] === '--child' ? 4 : 2);
const { createRawTextHttpPort } = await import(pathToFileURL(join(srcDir, 'raw-text-http.ts')).href);
const cases = JSON.parse(readFileSync(casesPath, 'utf8'));
const claimPath = (guard) => join(guard, `${BATCH}.claim`);
const httpCount = (counter) => (existsSync(counter) ? readFileSync(counter, 'utf8').split('\n').filter(Boolean).length : 0);

if (process.argv[2] === '--child') {
  // child: one probe run with a fake fetch; every fake call is appended to the counter file before it acts
  const [mode, guard, counter] = [process.argv[3], process.argv[7], process.argv[8]];
  const inner = mode === 'crashOnFirst' ? FAKES.crashOnFirst(counter) : FAKES[mode]();
  const fetchImpl = async (url, init) => { if (mode !== 'crashOnFirst') appendFileSync(counter, 'request\n'); return inner(url, init); };
  process.exitCode = await runBatch({ createPort: createRawTextHttpPort, fetchImpl, cases, guardDir: guard, log: () => {},
    localBody: compliantBody() });
} else {
  mkdirSync(scratch, { recursive: true });
  const results = [];
  let n = 0;
  async function scenario(name, { createPort = createRawTextHttpPort, fake = 'good', localBody, casesOverride, guard }, expect) {
    const g = guard ?? join(scratch, `guard-${++n}`);
    let http = 0;
    const inner = FAKES[fake]();
    const fetchImpl = async (url, init) => { http += 1; return inner(url, init); };
    const logs = [];
    const t0 = Date.now();
    const code = await runBatch({ createPort, fetchImpl, cases: casesOverride ?? cases, guardDir: g, log: (o) => logs.push(o),
      ...(localBody ? { localBody } : {}) });
    const seconds = Math.round((Date.now() - t0) / 100) / 10;
    const claimed = existsSync(claimPath(g));
    const pass = expect({ code, http, claimed, logs, seconds });
    results.push({ name, pass, code, http, claimed, seconds,
      detail: logs.filter((l) => ['local-checks', 'request', 'claim', 'unknown'].includes(l.stage)).map((l) => {
        const { stage, ok, accept, negative, code: c, aborted, requests } = l;
        return { stage, ok, accept, negative, code: c, aborted, requests };
      }) });
    return g;
  }
  const compliant = compliantBody();
  await scenario('observed vLLM 0.31 structure is rejected locally (annotations: null) -> exit 4, no claim, no HTTP', {},
    (r) => r.code === EXIT.local && r.http === 0 && !r.claimed);
  const g2 = await scenario('all three cases succeed -> exit 0, 3 requests, claimed', { localBody: compliant },
    (r) => r.code === EXIT.ok && r.http === 3 && r.claimed);
  await scenario('rerun of a claimed batch -> exit 3, zero requests', { localBody: compliant, guard: g2 },
    (r) => r.code === EXIT.claimed && r.http === 0);
  await scenario('second case ends with finish_reason length -> exit 1, stops after 2 requests', { localBody: compliant, fake: 'lengthOnSecond' },
    (r) => r.code === EXIT.request && r.http === 2 && r.claimed);
  await scenario('oversized response (>65536 bytes) -> exit 1 after 1 request', { localBody: compliant, fake: 'oversized' },
    (r) => r.code === EXIT.request && r.http === 1 && r.logs.some((l) => l.code === 'RAW_TEXT_RESPONSE_TOO_LARGE'));
  await scenario('no response within 30 s -> abort, exit 1 after 1 request', { localBody: compliant, fake: 'hang' },
    (r) => r.code === EXIT.request && r.http === 1 && r.seconds >= 30 && r.logs.some((l) => l.aborted === true));
  await scenario('stub port accepts the unknown key -> exit 4, no claim, no HTTP',
    { localBody: compliant, createPort: () => ({ generate: async () => 'ok' }) },
    (r) => r.code === EXIT.local && r.http === 0 && !r.claimed);
  await scenario('stub port rejects the unknown key with the wrong code -> exit 4, no claim, no HTTP', {
    localBody: compliant,
    createPort: (_c, deps) => ({ generate: async () => {
      const text = await (await deps.fetch()).text();
      if (text.includes('galatea_unknown_probe_key')) throw Object.assign(new Error('x'), { code: 'RAW_TEXT_RESPONSE_INVALID' });
      return 'ok';
    } }),
  }, (r) => r.code === EXIT.local && r.http === 0 && !r.claimed);
  await scenario('local checks cannot run (port construction throws) -> nonzero, no claim, no HTTP',
    { localBody: compliant, createPort: () => { throw new Error('construction failed'); } },
    (r) => r.code !== EXIT.ok && r.http === 0 && !r.claimed);
  await scenario('a case hash mismatch -> exit 2, no claim, no HTTP',
    { localBody: compliant, casesOverride: cases.map((c, i) => (i === 1 ? { ...c, content: `${c.content} ` } : c)) },
    (r) => r.code === EXIT.precheck && r.http === 0 && !r.claimed);

  const self = fileURLToPath(import.meta.url);
  const child = (mode, guard, counter) => new Promise((done) => {
    const p = spawn(process.execPath, [self, '--child', mode, srcDir, casesPath, scratch, guard, counter], { stdio: 'ignore' });
    p.on('exit', (code) => done(code));
  });
  {
    const guard = join(scratch, 'guard-concurrent');
    const counter = join(scratch, 'concurrent.count');
    const codes = (await Promise.all([child('slowGood', guard, counter), child('slowGood', guard, counter)])).sort();
    const http = httpCount(counter);
    results.push({ name: 'two concurrent processes on one batch -> one exit 0, one exit 3, 3 requests in total',
      pass: codes[0] === EXIT.ok && codes[1] === EXIT.claimed && http === 3, codes, http });
  }
  {
    const guard = join(scratch, 'guard-crash');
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
  console.log(JSON.stringify({ summary: true, scenarios: results.length, passed: results.length - failed, failed }));
  process.exitCode = failed ? 1 : 0;
}
