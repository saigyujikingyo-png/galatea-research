// Experiment harness (not project code): Core-S3 native acceptance, prospective batch S3-d4915a89-20261101-02, on Spark B.
// Written after INFRA-S3-FREEZE-20261101-02 for the frozen product head d4915a89777a41b6d87842803dccc14b55d2e756.
// Batch S3-b7b1b412-20261101-01 stays NOT_RUN and paused; its probe s3_probe.mjs and test (a6a14633) are kept unchanged.
// Before any HTTP:
//   1. the product source is bound: src/raw-text-http.ts and src/validation.ts must match the frozen bytes and SHA256,
//      otherwise exit 2 without importing them (validation.ts has only type imports, so these are all the code loaded);
//   2. the three original synthetic cases (probe-0..2) are read from a local file and checked against their receipted
//      UTF-8 sha256 (exit 2 on mismatch);
//   3. the guard directory must be an absolute path to an existing directory, prepared in advance with the marker file
//      GALATEA-ONCE-GUARD.json carrying the fixed guard id below (exit 2 otherwise); the probe never creates it;
//   4. two local checks run through the real port with an in-process fake fetch: a synthetic response with the observed
//      vLLM 0.31 structure, including message.annotations: null, must be accepted, and the same body plus one unknown
//      envelope key must be rejected with RAW_TEXT_SHAPE (exit 4 otherwise);
//   5. the batch is claimed once: an exclusive create of <guard_dir>/S3-d4915a89-20261101-02.claim, written and fsynced
//      (file and directory) before the first request and never released, so a restart or a concurrent run sends nothing
//      (exit 3).
// Then at most one request per case through the port with the frozen config; each request has its own AbortController
// and 30 s timer and is awaited directly; the port reads its own stream (bounded by maxResponseBytes) and settles it
// before returning, so the next case starts only after that; the batch stops at the first failure (exit 1).
// Exit 0 only if every check above passed and all three cases returned a non-empty final. Unexpected errors exit 5
// (UNKNOWN; a claim already made stays). Output is structure and counts only.
// usage: node s3_probe_d4915a89.mjs <galatea_src_dir_at_d4915a89> <local_cases.json> <guard_dir>
import { createHash } from 'node:crypto';
import { closeSync, fsyncSync, openSync, readFileSync, statSync, writeSync } from 'node:fs';
import { isAbsolute, join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const BATCH = 'S3-d4915a89-20261101-02';
export const SOURCE = Object.freeze({
  head: 'd4915a89777a41b6d87842803dccc14b55d2e756',
  files: Object.freeze([
    ['raw-text-http.ts', 13896, '5c9a0fec847e1eea8a4d8e37fb33bd3997dde334e5594732861283b39d0e3326'],
    ['validation.ts', 3228, '15dbb78112dfe2924721e974f9ca972a4cbdd9ed50d70cbf2d53f3503d6eec5b'],
  ]),
});
export const GUARD = Object.freeze({ marker: 'GALATEA-ONCE-GUARD.json', id: '84490bb3111f2836338c3378f92b4075' });
export const CASES = Object.freeze([
  ['probe-0', '73edd79f14c1255ac7e177bf6aab4558f4e79628d02ec62656e9da3f6c5ee9fa'],
  ['probe-1', 'b32a96f1c721b7d359f4842efdcd2c993c7da519ac89d27794a7ec0c62b051b4'],
  ['probe-2', 'b533c7a9ae5c67aff064b8eaec778f4447a9d3f105663087ecbc944bb09dcb98'],
]);
export const CONFIG = Object.freeze({
  endpoint: 'http://127.0.0.1:8000/v1/chat/completions',
  model: 'nemotron-3.5-super',
  protocol: 'openai-chat-completions',
  responseProfile: 'vllm-0.31-final-v1',
  maxTokens: 256,
  maxRequestBytes: 131072,
  maxResponseBytes: 65536,
  maxFinalBytes: 16384,
});
const TIMEOUT_MS = 30_000;
export const EXIT = Object.freeze({ ok: 0, request: 1, precheck: 2, claimed: 3, local: 4, unknown: 5 });

// Keys and value types of an existing vLLM 0.31 chat completion from this image and model; all text is synthetic.
export function observedStructureBody({ unknownKey = false } = {}) {
  const body = {
    id: 'chatcmpl-synthetic', object: 'chat.completion', created: 1, model: 'nemotron-3.5-super',
    choices: [{
      index: 0,
      message: { role: 'assistant', content: 'synthetic final', refusal: null, annotations: null, audio: null,
        function_call: null, reasoning: 'synthetic reasoning' },
      logprobs: null, finish_reason: 'stop', stop_reason: null, token_ids: null, routed_experts: null,
    }],
    service_tier: null, system_fingerprint: 'synthetic',
    usage: { prompt_tokens: 1, total_tokens: 2, completion_tokens: 1, prompt_tokens_details: null,
      completion_tokens_details: null },
    prompt_logprobs: null, prompt_token_ids: null, prompt_text: null, kv_transfer_params: null,
    ec_transfer_params: null, metrics: null,
  };
  if (unknownKey) body.galatea_unknown_probe_key = null;
  return JSON.stringify(body);
}

export function verifySource(srcDir) {
  const files = SOURCE.files.map(([name, bytes, sha]) => {
    let buf = null;
    try { buf = readFileSync(join(srcDir, name)); } catch { /* reported as missing */ }
    const ok = buf !== null && buf.length === bytes && createHash('sha256').update(buf).digest('hex') === sha;
    return { name, ok, bytes: buf === null ? null : buf.length };
  });
  return { ok: files.every((f) => f.ok), files };
}

export function checkGuardDir(guardDir) {
  if (typeof guardDir !== 'string' || !isAbsolute(guardDir)) return 'not-absolute';
  try {
    if (!statSync(guardDir).isDirectory()) return 'not-directory';
  } catch {
    return 'missing';
  }
  let marker;
  try {
    marker = JSON.parse(readFileSync(join(guardDir, GUARD.marker), 'utf8'));
  } catch {
    return 'marker-missing';
  }
  return marker?.guardId === GUARD.id ? null : 'marker-mismatch';
}

async function localCheck(createPort, body) {
  const port = createPort(CONFIG, {
    fetch: async () => new Response(body, { status: 200, headers: { 'content-type': 'application/json' } }),
  });
  try {
    const final = await port.generate({ requestId: `${BATCH}:local`, messages: [{ role: 'user', content: 'x' }],
      signal: new AbortController().signal, validateBeforeSend: () => true });
    return { accepted: true, finalBytes: Buffer.byteLength(final, 'utf8') };
  } catch (e) {
    return { accepted: false, code: typeof e?.code === 'string' ? e.code : 'UNCODED' };
  }
}

// The guard directory is checked by checkGuardDir and is never created here.
function claim(guardDir) {
  const path = join(guardDir, `${BATCH}.claim`);
  let fd;
  try {
    fd = openSync(path, 'wx');
  } catch (e) {
    if (e?.code === 'EEXIST') return false;
    throw e;
  }
  try {
    writeSync(fd, `${JSON.stringify({ batch: BATCH, pid: process.pid, claimedAt: new Date().toISOString() })}\n`);
    fsyncSync(fd);
  } finally {
    closeSync(fd);
  }
  try {
    const dir = openSync(guardDir, 'r');
    try { fsyncSync(dir); } finally { closeSync(dir); }
  } catch (e) {
    if (process.platform !== 'win32') throw e; // directory fsync is not available on Windows test hosts
  }
  return true;
}

// deps: createPort (createRawTextHttpPort at d4915a89), fetchImpl, cases, guardDir, log; localBody is the structure
// used by the accept check (the observed structure unless a test passes another).
export async function runBatch({ createPort, fetchImpl, cases, guardDir, log, localBody = observedStructureBody() }) {
  let requests = 0;
  let claimed = false;
  try {
    if (!Array.isArray(cases) || cases.length !== CASES.length) {
      log({ stage: 'precheck', ok: false, reason: 'count' });
      return EXIT.precheck;
    }
    for (const [i, [id, sha]] of CASES.entries()) {
      const c = cases[i];
      const got = typeof c?.content === 'string' ? createHash('sha256').update(c.content, 'utf8').digest('hex') : null;
      if (c?.id !== id || got !== sha) {
        log({ stage: 'precheck', ok: false, i, id });
        return EXIT.precheck;
      }
    }
    log({ stage: 'precheck', ok: true, cases: CASES.length });

    const guardProblem = checkGuardDir(guardDir);
    log({ stage: 'guard', ok: guardProblem === null, ...(guardProblem ? { reason: guardProblem } : {}) });
    if (guardProblem) return EXIT.precheck;

    const accept = await localCheck(createPort, localBody);
    const negative = await localCheck(createPort, JSON.stringify({ ...JSON.parse(localBody), galatea_unknown_probe_key: null }));
    const localOk = accept.accepted === true && negative.accepted === false && negative.code === 'RAW_TEXT_SHAPE';
    log({ stage: 'local-checks', ok: localOk, accept, negative, httpRequests: 0 });
    if (!localOk) return EXIT.local;

    if (!claim(guardDir)) {
      log({ stage: 'claim', ok: false, reason: 'batch already claimed', requests });
      return EXIT.claimed;
    }
    claimed = true;
    log({ stage: 'claim', ok: true });

    const counted = async (url, init) => {
      requests += 1;
      return fetchImpl(url, init);
    };
    const port = createPort(CONFIG, { fetch: counted });
    for (const [i, c] of cases.entries()) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), TIMEOUT_MS);
      const t0 = performance.now();
      try {
        const final = await port.generate({ requestId: `${BATCH}:${c.id}`, messages: [{ role: 'user', content: c.content }],
          signal: controller.signal, validateBeforeSend: () => true });
        const finalBytes = Buffer.byteLength(final, 'utf8');
        log({ stage: 'request', i, id: c.id, ok: finalBytes > 0, ms: Math.round(performance.now() - t0), finalBytes, requests });
        if (finalBytes === 0) return EXIT.request;
      } catch (e) {
        log({ stage: 'request', i, id: c.id, ok: false, ms: Math.round(performance.now() - t0),
          code: typeof e?.code === 'string' ? e.code : 'UNCODED', aborted: controller.signal.aborted, requests });
        return EXIT.request;
      } finally {
        clearTimeout(timer);
      }
    }
    log({ stage: 'end', ok: true, requests });
    return EXIT.ok;
  } catch (e) {
    log({ stage: 'unknown', claimed, requests, error: e?.code ?? e?.name ?? 'UNKNOWN' });
    return EXIT.unknown;
  }
}

export async function main(argv = process.argv.slice(2), {
  fetchImpl = globalThis.fetch,
  log = (o) => console.log(JSON.stringify({ batch: BATCH, ...o })),
} = {}) {
  const [srcDir, casesPath, guardDir] = argv;
  if (!srcDir || !casesPath || !guardDir) {
    console.error('usage: node s3_probe_d4915a89.mjs <galatea_src_dir_at_d4915a89> <local_cases.json> <guard_dir>');
    return 64;
  }
  const source = verifySource(srcDir);
  log({ stage: 'source', ok: source.ok, head: SOURCE.head, files: source.files });
  if (!source.ok) return EXIT.precheck;
  let cases;
  try {
    cases = JSON.parse(readFileSync(casesPath, 'utf8'));
  } catch {
    log({ stage: 'precheck', ok: false, reason: 'cases unreadable' });
    return EXIT.precheck;
  }
  let createRawTextHttpPort;
  try {
    ({ createRawTextHttpPort } = await import(pathToFileURL(join(srcDir, 'raw-text-http.ts')).href));
  } catch (e) {
    log({ stage: 'unknown', claimed: false, requests: 0, error: e?.code ?? e?.name ?? 'UNKNOWN' });
    return EXIT.unknown;
  }
  return runBatch({ createPort: createRawTextHttpPort, fetchImpl, cases, guardDir, log });
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
  const code = await main();
  console.log(JSON.stringify({ batch: BATCH, stage: 'exit', code }));
  process.exitCode = code;
}
