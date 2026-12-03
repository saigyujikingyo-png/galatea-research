import assert from 'node:assert/strict';
import test from 'node:test';
import { createNativeBaseNightSource } from '../src/native-base-night-source.ts';
import type { NativeBaseNightProof } from '../src/native-base-night-source.ts';
import { createRawTextHttpPortWithDiagnostics, resolveRawTextHttpConfig } from '../src/raw-text-http.ts';
import { traceDigest } from '../src/memory-trace.ts';

// Synthetic original engine lifecycle protocol. Real busy vLLM/TP2 drain, serving
// argv, local controller and weight proofs require the actual window owner.
const recipe = { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: .6, topP: .95 };
const rawConfig = { endpoint: 'https://synthetic-current.invalid/v1/chat/completions', protocol: 'openai-chat-completions' as const,
  model: 'synthetic-current', maxTokens: 1024, requestRecipe: recipe };
const run = { id: 'synthetic-run', generation: 0, consentRevision: 0, runtimeEpoch: 0, artifactId: null };
const pin = (n: number) => n.toString(16).repeat(64);
function proof(): NativeBaseNightProof {
  return { schema: 'base-window-v1', windowId: 'synthetic-current-window', deadlineMs: Date.now() + 60000,
    api: { pid: 1, birthTicks: '800' }, controller: { pid: 1234, birthTicks: '700' },
    ranks: [0, 1].map(rank => ({ rank: rank as 0 | 1, cid: pin(rank + 1), hostPid: 2000 + rank, birthTicks: String(800 + rank),
      effectiveArgvSha256: pin(3 + rank), imageSha256: pin(5), loaderSha256: pin(6), weightsManifestSha256: pin(7) })),
    middlewareSha256: pin(8), proofReceiptSha256: pin(9), servedModelName: rawConfig.model, requestRecipeSha256: traceDigest(recipe),
    artifactId: null, lora: false, weightUpdates: false };
}
const reply = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status, headers: { 'content-type': 'application/json' } });
const turn = () => new Promise<void>(resolve => setImmediate(resolve));
function deferred() { let resolve!: () => void; const promise = new Promise<void>(r => { resolve = r; }); return { promise, resolve }; }
function fixture(options: { onPause?: (n: number) => Promise<void>; mutate?: (op: string, body: any) => unknown; timeoutMs?: number; generation?: number } = {}) {
  const p = proof(), operations: string[] = [], pauses: number[] = []; let generation = options.generation ?? 2, paused = false, current = true, rawCalls = 0;
  const raw = createRawTextHttpPortWithDiagnostics(rawConfig, { fetch: async () => { rawCalls++;
    return reply({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: 'synthetic complete' } }] }); } });
  const fetch: typeof globalThis.fetch = async (url, init) => {
    const u = new URL(String(url)), op = u.pathname.split('/').at(-1)!;
    assert.equal(u.origin, new URL(rawConfig.endpoint).origin); assert.equal(u.search, '');
    assert.equal(init!.method, op === 'state' ? 'GET' : 'POST'); assert.equal(init!.body, undefined); assert.equal(init!.redirect, 'error');
    operations.push(op);
    if (op === 'pause') { const n = pauses.length + 1; pauses.push(n); await options.onPause?.(n); paused = true; generation++; }
    if (op === 'resume') { paused = false; generation++; }
    const body = { version: 1, identity: { windowId: p.windowId, ...p.api }, generation, operation: op, paused };
    return reply(options.mutate?.(op, body) ?? body);
  };
  const config = { proof: p, rawText: raw.port, rawConfig, current: () => current, timeoutMs: options.timeoutMs ?? 1000, fetch };
  const made = createNativeBaseNightSource(config);
  const freeze = () => made.source.freezeCurrent({ run, requestId: 'synthetic-night', referenceDigest: made.referenceVersionDigest });
  return { ...made, config, proof: p, raw: raw.port, freeze, operations, setCurrent(value: boolean) { current = value; }, rawCalls: () => rawCalls };
}

test('freeze waits for original pause and resumes the same immutable API; binds original native Raw identity', async () => {
  const wait = deferred(), f = fixture({ onPause: () => wait.promise }), stage = f.freeze(); let finished = false;
  void stage.result.then(() => { finished = true; }); await turn();
  assert.deepEqual(f.operations, ['state', 'pause']); assert.equal(finished, false); assert.equal(f.rawCalls(), 0);
  wait.resolve(); const [result, settled] = await Promise.all([stage.result, stage.settled]);
  assert.deepEqual(f.operations, ['state', 'pause', 'resume']); assert.equal(settled.status, 'PHYSICALLY_SETTLED');
  assert.equal(result.value.receiptDigest, settled.receiptDigest); assert.equal(result.value.referenceDigest, f.referenceVersionDigest);
  const binding = f.source.bind(result.value); assert.strictEqual(binding.rawText, f.raw); assert.deepEqual(binding.rawConfig, resolveRawTextHttpConfig(rawConfig));
  assert.equal(binding.current(), true); assert.throws(() => f.freeze(), /ONCE/); assert.throws(() => f.source.bind(result.value), /BINDING/);
});

test('a Raw EOF is insufficient: actual Light settlement independently waits for engine drain and is never retried', async () => {
  const wait = deferred(), f = fixture({ onPause: n => n === 2 ? wait.promise : Promise.resolve() });
  const frozen = await f.freeze().result, binding = f.source.bind(frozen.value);
  assert.equal(await binding.rawText.generate({ requestId: 'synthetic-light-raw', messages: [{ role: 'user', content: 'synthetic evidence' }], signal: new AbortController().signal, validateBeforeSend: binding.current }), 'synthetic complete');
  assert.equal(f.rawCalls(), 1); const settled = binding.settled('light-1'); let done = false; void settled.then(() => { done = true; }); await turn();
  assert.equal(done, false); assert.deepEqual(f.operations, ['state', 'pause', 'resume', 'pause']);
  assert.strictEqual(binding.settled('light-1'), settled); assert.throws(() => binding.settled('different'), /ONCE/);
  wait.resolve(); assert.equal((await settled).status, 'PHYSICALLY_SETTLED');
  assert.deepEqual(f.operations, ['state', 'pause', 'resume', 'pause', 'resume']);
});

test('cancelled Light fences new Raw but retains the independent original wait-pause settlement', async () => {
  const wait = deferred(), f = fixture({ onPause: n => n === 2 ? wait.promise : Promise.resolve() });
  const frozen = await f.freeze().result, binding = f.source.bind(frozen.value); binding.cancel('cancelled-light');
  assert.equal(binding.current(), false); const settled = binding.settled('cancelled-light'); let done = false;
  void settled.then(() => { done = true; }); await turn(); assert.equal(done, false); wait.resolve();
  assert.equal((await settled).status, 'PHYSICALLY_SETTLED'); assert.equal(f.rawCalls(), 0);
});

test('cancelled freeze keeps its independent physical receipt but cannot produce a usable self copy', async () => {
  const wait = deferred(), f = fixture({ onPause: () => wait.promise }), stage = f.freeze();
  const rejected = assert.rejects(stage.result, /CANCELLED/); await turn(); stage.cancel(); wait.resolve();
  await rejected; assert.equal((await stage.settled).status, 'PHYSICALLY_SETTLED'); assert.equal(f.rawCalls(), 0);
});

for (const fault of ['identity', 'generation', 'paused'] as const) test('wrong pause ' + fault + ' is UNKNOWN with no resume or new attempt', async () => {
  const f = fixture({ mutate(op, body) { if (op !== 'pause') return body;
    if (fault === 'identity') return { ...body, identity: { ...body.identity, birthTicks: 'other' } };
    if (fault === 'generation') return { ...body, generation: body.generation + 1 };
    return { ...body, paused: false }; } });
  const stage = f.freeze(); await Promise.all([assert.rejects(stage.result), assert.rejects(stage.settled)]);
  assert.deepEqual(f.operations, ['state', 'pause']); assert.throws(() => f.freeze(), /ONCE/); assert.equal(f.rawCalls(), 0);
});

test('timeout retains UNKNOWN even if an ignored-abort pause later returns; no resume/retry', async () => {
  const wait = deferred(), f = fixture({ timeoutMs: 10, onPause: () => wait.promise }), stage = f.freeze();
  await Promise.all([assert.rejects(stage.result, /UNKNOWN/), assert.rejects(stage.settled, /UNKNOWN/)]);
  wait.resolve(); await turn(); assert.deepEqual(f.operations, ['state', 'pause']); assert.throws(() => f.freeze(), /ONCE/);
});

test('base proof and original request recipe are required; an activated artifact is never replaced by factory base', async () => {
  const f = fixture();
  for (const changed of [{ artifactId: 'active-plastic' }, { lora: true }, { weightUpdates: true }, { requestRecipeSha256: pin(0) }])
    assert.throws(() => createNativeBaseNightSource({ ...f.config, proof: { ...f.proof, ...changed } as NativeBaseNightProof }));
  assert.throws(() => f.source.freezeCurrent({ run: { ...run, artifactId: 'active-plastic' }, requestId: 'wrong', referenceDigest: f.referenceVersionDigest }));
  assert.deepEqual(f.operations, []); assert.equal(f.rawCalls(), 0);
});

test('original local controller revocation fences the current binding and blocks settlement rather than guessing', async () => {
  const f = fixture(), frozen = await f.freeze().result, binding = f.source.bind(frozen.value);
  f.setCurrent(false); assert.equal(binding.current(), false); f.setCurrent(true); assert.equal(binding.current(), false, 'a revoked owner never silently revives');
  await assert.rejects(binding.settled('revoked'), /OWNER_UNAVAILABLE/); assert.deepEqual(f.operations, ['state', 'pause', 'resume']);
});
