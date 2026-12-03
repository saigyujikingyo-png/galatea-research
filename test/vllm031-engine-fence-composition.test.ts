import assert from 'node:assert/strict';
import test from 'node:test';
import { createOwnedRawTextHttpPort, createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig } from '../src/raw-text-http.ts';
import { createUnboundVllm031Transport, refuseUnboundVllm031Write } from '../src/vllm031-engine-fence.ts';

const config:RawTextHttpConfig = {
  endpoint:'https://unbound.invalid/v1/chat/completions', model:'synthetic-unbound',
  protocol:'openai-chat-completions', responseProfile:'vllm-0.31-final-v1',
};
const messages = [{ role:'user' as const, content:'synthetic refusal composition' }];

// These synthetic seams do not import the archived worker/TLS experiment or open a listener.
test('unbound vLLM gate denies the ordinary diagnostic port before injected fetch', async () => {
  let fetchCalls = 0;
  const caller = new AbortController();
  const diagnostic = createRawTextHttpPortWithDiagnostics(config, { fetch:async () => {
    fetchCalls++; throw Error('unexpected fetch');
  } });
  await assert.rejects(diagnostic.port.generate({ requestId:'composition-ordinary', messages,
    signal:caller.signal, validateBeforeSend:refuseUnboundVllm031Write }), { code:'RAW_TEXT_SEND_DENIED' });
  assert.equal(diagnostic.snapshot()?.fetchStarted, false);
  assert.equal(fetchCalls, 0);
  assert.equal(caller.signal.aborted, false);
});

test('unbound vLLM prepare returns no writer before the owned HTTPS final gate or fallback', async t => {
  let prepareCalls = 0, gateCalls = 0, fallbackFetchCalls = 0;
  const preparedWriters:unknown[] = [];
  const caller = new AbortController(), generation = new AbortController();
  const adapter = createUnboundVllm031Transport(generation.signal);
  assert.equal(adapter.generation, generation.signal);
  t.mock.method(globalThis, 'fetch', async () => {
    fallbackFetchCalls++; throw Error('unexpected fallback fetch');
  });
  const owned = createOwnedRawTextHttpPort(config, {
    generation:adapter.generation,
    prepare:route => {
      prepareCalls++;
      const pending = adapter.prepare(route);
      assert.ok(pending instanceof Promise);
      return pending.then(writer => { preparedWriters.push(writer); return writer; });
    },
  });
  await assert.rejects(owned.generate({ requestId:'composition-owned', messages, signal:caller.signal,
    validateBeforeSend:() => { gateCalls++; return true; } }), { code:'RAW_TEXT_SEND_DENIED' });
  assert.equal(prepareCalls, 1);
  assert.deepEqual(preparedWriters, [null]);
  assert.equal(gateCalls, 0);
  assert.equal(fallbackFetchCalls, 0);
  assert.equal(caller.signal.aborted, false);
  assert.equal(generation.signal.aborted, false);
});

test('unbound vLLM owned transport rejects loopback HTTP at construction', () => {
  const generation = new AbortController();
  const adapter = createUnboundVllm031Transport(generation.signal);
  assert.throws(() => createOwnedRawTextHttpPort({ ...config,
    endpoint:'http://127.0.0.1/v1/chat/completions' }, adapter), { code:'RAW_TEXT_ENDPOINT' });
  assert.equal(generation.signal.aborted, false);
});
