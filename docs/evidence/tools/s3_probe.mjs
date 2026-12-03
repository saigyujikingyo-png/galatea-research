// Experiment harness (not project code): Core-S3 native acceptance, batch S3-b7b1b412-20261101-01, on Spark B.
// Revision 2, after S3-PROBE-REVIEW-20261101-01. The original core_vllm_probe.mjs (sha256 cb6df917…) and revision 1
// (sha256 1d2f996c…) are kept and never run.
// Before any HTTP:
//   1. the three original synthetic cases (probe-0..2) are read from a local file and checked against their receipted
//      UTF-8 sha256 (exit 2 on mismatch);
//   2. two local checks run through the real port with an in-process fake fetch: a synthetic response with the observed
//      vLLM 0.31 structure (keys and value types of an existing response, synthetic text) must be accepted, and the
//      same body plus one unknown envelope key must be rejected with RAW_TEXT_SHAPE (exit 4 otherwise);
//   3. the batch is claimed once: an exclusive create of <guard_dir>/S3-b7b1b412-20261101-01.claim, written and fsynced
//      before the first request and never released, so a restart or a concurrent run sends nothing (exit 3).
// Then at most one request per case through Galatea Core's RawTextHttp port at b7b1b412 with the frozen config; each
// request has its own AbortController and 30 s timer and is awaited directly; the port reads its own stream (bounded by
// maxResponseBytes) and settles it before returning, so the next case starts only after that; the batch stops at the
// first failure (exit 1). Exit 0 only if the local checks passed and all three cases returned a non-empty final.
// Unexpected errors exit 5 (UNKNOWN; a claim already made stays). Output is structure and counts only.
// usage: node s3_probe.mjs <galatea_src_dir_at_b7b1b412> <local_cases.json> <guard_dir>
import { createHash } from 'node:crypto';
import { closeSync, fsyncSync, mkdirSync, openSync, readFileSync, writeSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const BATCH = 'S3-b7b1b412-20261101-01';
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

function claim(guardDir) {
  mkdirSync(guardDir, { recursive: true });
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

// deps: createPort (createRawTextHttpPort at b7b1b412), fetchImpl, cases, guardDir, log; localBody is the structure
// used by the accept check (tests may pass a compliant variant to reach the request path).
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

async function main() {
  const [srcDir, casesPath, guardDir] = process.argv.slice(2);
  if (!srcDir || !casesPath || !guardDir) {
    console.error('usage: node s3_probe.mjs <galatea_src_dir_at_b7b1b412> <local_cases.json> <guard_dir>');
    process.exitCode = 64;
    return;
  }
  const log = (o) => console.log(JSON.stringify({ batch: BATCH, ...o }));
  const { createRawTextHttpPort } = await import(pathToFileURL(join(srcDir, 'raw-text-http.ts')).href);
  const cases = JSON.parse(readFileSync(casesPath, 'utf8'));
  const code = await runBatch({ createPort: createRawTextHttpPort, fetchImpl: fetch, cases, guardDir, log });
  log({ stage: 'exit', code });
  process.exitCode = code;
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) await main();
