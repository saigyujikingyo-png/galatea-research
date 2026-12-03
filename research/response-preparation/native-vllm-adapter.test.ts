import test from 'node:test';
import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { createNativeVllmAdapter, type NativeAdapterOptions } from './native-vllm-adapter.ts';
import type { Proposal, TargetRequest, DraftRequest } from './response-preparation.ts';

const key = 'synthetic-exact-service-model-template-sampling-grammar';
const final: TargetRequest = { requestId: 'turn-1', targetKey: key, input: 'No, coffee, not tea.', context: { activity: 'listening' } };
const draft: DraftRequest = { requestId: 'turn-1', targetKey: key, partialInput: 'I would like...',
  anticipatedInput: 'I would like tea.', intent: 'tea', context: { activity: 'listening' } };
const proposal: Proposal = { version: 1, requestId: 'turn-1', targetKey: key, intent: 'tea',
  anticipatedInput: draft.anticipatedInput, draftTokens: [11, 12, 13, 14, 15, 16],
  dependencyVersions: { activity: 1 }, createdAtMs: 0, expiresAtMs: 100 };
function sse(content = 'Coffee.', ids = [20, 21], done = true) {
  return 'data: ' + JSON.stringify({ choices: [{ index: 0, delta: { content }, token_ids: ids, finish_reason: null }] }) +
    '\n\ndata: ' + JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] }) +
    '\n\ndata: ' + JSON.stringify({ choices: [], usage: { completion_tokens: ids.length },
      metrics: { speculative_decoding: { num_accepted_draft_tokens: 99 } } }) + '\n\n' +
    (done ? 'data: [DONE]\n\n' : '');
}
function response(content = 'Coffee.', ids = [20, 21]) { return new Response(sse(content, ids)); }
type RequestBody = Record<string, unknown>;
function adapter(handle: (body: RequestBody, init?: RequestInit) => Response | Promise<Response> = () => response(),
  extra: Partial<NativeAdapterOptions> = {}) {
  const options: NativeAdapterOptions = {
    endpoint: 'http://127.0.0.1:1/v1/chat/completions', model: 'm', targetKey: key, vocabularySize: 100,
    now: () => 10,
    buildDraft: request => ({ messages: [{ role: 'user', content: request.anticipatedInput }],
      temperature: 0, max_tokens: 8 }),
    buildTarget: request => ({ messages: [{ role: 'user', content: request.input }],
      temperature: 1, top_p: .95, max_tokens: 64 }),
    fetch: async (_url, init) => handle(JSON.parse(String(init?.body)), init),
    ...extra,
  };
  return createNativeVllmAdapter(options);
}

test('off/on preserve final target messages and sampling; draft stays only in extra args', async () => {
  const sent: RequestBody[] = [], visible: string[] = [];
  const a = adapter(body => { sent.push(body); return response(); }, { onTargetContent: text => { visible.push(text); } });
  const off = await a.verify(final, null), on = await a.verify(final, proposal);
  assert.deepEqual(sent[0]!.messages, sent[1]!.messages);
  assert.equal(JSON.stringify(sent[1]!.messages).includes('I would like tea'), false);
  assert.equal(sent[1]!.temperature, 1); assert.equal(sent[1]!.top_p, .95);
  assert.deepEqual(sent[1]!.vllm_xargs, { response_preparation_version: 1,
    response_preparation_tokens: proposal.draftTokens, response_preparation_target_key: key });
  assert.equal(off.acceptedDraftTokens, 0); assert.equal(on.acceptedDraftTokens, null);
  assert.equal(off.output.promptFingerprint, on.output.promptFingerprint);
  assert.deepEqual(visible, ['Coffee.', 'Coffee.']);
  assert.equal(on.output.content, 'Coffee.');
  assert.equal(on.output.physicalCancellation, 'NOT_OBSERVED');
  assert.deepEqual(on.output.serverMetrics, { speculative_decoding: { num_accepted_draft_tokens: 99 } });
});

test('real proposer transport returns raw token IDs, not re-tokenized text, and cannot publish content', async () => {
  const bodies: RequestBody[] = [], visible: string[] = [];
  const a = adapter(body => { bodies.push(body); return response('茶', [71, 3]); },
    { onTargetContent: text => { visible.push(text); } });
  const result = await a.prepareDraft(draft, new AbortController().signal);
  assert.deepEqual(result.tokens, [71, 3]); assert.equal(result.workUnits, undefined);
  assert.deepEqual(visible, []); assert.equal(bodies[0]!.return_token_ids, true);
  assert.equal(bodies[0]!.temperature, 0); assert.match(String(bodies[0]!.request_id), /^turn-1-prepare-/);
  assert.equal(bodies[0]!.vllm_xargs, undefined);
});

test('expired or mismatched proposal follows the unchanged normal target path', async () => {
  for (const bad of [{ ...proposal, expiresAtMs: 10 }, { ...proposal, targetKey: 'other' },
    { ...proposal, requestId: 'other-turn' }, { ...proposal, createdAtMs: 11 }]) {
    let calls = 0;
    const a = adapter(body => { calls++; assert.equal(body.vllm_xargs, undefined); return response(); });
    const result = await a.verify(final, bad);
    assert.equal(result.output.content, 'Coffee.'); assert.equal(result.acceptedDraftTokens, 0); assert.equal(calls, 1);
  }
});

test('arbitrary network chunks and multibyte Unicode preserve streamed content and token IDs', async () => {
  const bytes = new TextEncoder().encode(sse('咖啡🙂', [5, 6]));
  const a = adapter(() => new Response(new ReadableStream<Uint8Array>({
    start(c) { for (const byte of bytes) c.enqueue(new Uint8Array([byte])); c.close(); },
  })));
  assert.equal((await a.verify(final, null)).output.content, '咖啡🙂');
});

test('a truncated stream and HTTP error are retained; neither automatically retries', async () => {
  for (const [bad, pattern] of [[new Response(sse('unfinished', [4], false)), /INCOMPLETE/],
    [new Response('error', { status: 503 }), /HTTP_503/]] as const) {
    let calls = 0;
    await assert.rejects(adapter(() => { calls++; return bad; }).verify(final, proposal), pattern);
    assert.equal(calls, 1);
  }
});

test('foreground abort reaches actual fetch signal and late background text is not published', async () => {
  const controller = new AbortController(); let actualSignal: AbortSignal | undefined, resolve!: (r: Response) => void;
  const pending = new Promise<Response>(yes => { resolve = yes; });
  const a = adapter((_body, init) => { actualSignal = init?.signal ?? undefined; return pending; });
  const preparing = a.prepareDraft(draft, controller.signal);
  controller.abort();
  assert.equal(actualSignal?.aborted, true);
  resolve(response('late guessed answer', [8]));
  await assert.rejects(preparing, /CANCELLED/);
});

test('original target abort is forwarded and no physical-settlement assertion is invented', async () => {
  const controller = new AbortController();
  const a = adapter((_body, init) => {
    assert.equal(init?.signal?.aborted, true);
    return Promise.reject(new DOMException('aborted', 'AbortError'));
  }, { targetSignal: controller.signal });
  controller.abort();
  await assert.rejects(a.verify(final, proposal), { name: 'AbortError' });
});

test('invalid raw token IDs and an oversized proposal are not reported as engine acceptance', async () => {
  await assert.rejects(adapter(() => response('x', [100])).prepareDraft(draft, new AbortController().signal), /TOKEN_IDS/);
  await assert.rejects(adapter().verify(final, { ...proposal, draftTokens: Array(65).fill(1) }), /TOKEN_IDS/);
  await assert.rejects(adapter(() => response('', [])).prepareDraft(draft, new AbortController().signal), /EMPTY_PROPOSAL/);
});

test('only finite greedy draft generations are admitted', async () => {
  for (const overrides of [{ temperature: 1, max_tokens: 8 }, { temperature: 0, max_tokens: 65 }]) {
    let calls = 0;
    const a = adapter(() => { calls++; return response(); },
      { buildDraft: request => ({ messages: [{ role: 'user', content: request.anticipatedInput }], ...overrides }) });
    await assert.rejects(a.prepareDraft(draft, new AbortController().signal), /DRAFT_/);
    assert.equal(calls, 0);
  }
});

test('prompt factory cannot smuggle preparation fields into off mode', async () => {
  const a = adapter(undefined, { buildTarget: request => ({ messages: [{ role: 'user', content: request.input }],
    vllm_xargs: { response_preparation_tokens: [1] } }) });
  await assert.rejects(a.verify(final, null), /RESERVED_ARGS/);
});

test('wire bound closes response instead of accepting an unbounded stream', async () => {
  await assert.rejects(adapter(undefined, { maxWireBytes: 8 }).verify(final, null), /WIRE_LIMIT/);
});

test('actual owned HTTP endpoint receives unchanged final input and three native extension fields', { timeout: 5000 }, async () => {
  const received: RequestBody[] = [];
  const server = createServer(async (req, res) => {
    let body = ''; for await (const chunk of req) body += chunk.toString();
    received.push(JSON.parse(body));
    res.writeHead(200, { 'content-type': 'text/event-stream' }); res.end(sse('Coffee.', [20]));
  });
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  try {
    const address = server.address(); assert.ok(address && typeof address !== 'string');
    const a = adapter(undefined, { endpoint: 'http://127.0.0.1:' + address.port + '/v1/chat/completions',
      fetch: globalThis.fetch });
    const result = await a.verify(final, proposal);
    assert.equal(result.output.content, 'Coffee.'); assert.equal(result.acceptedDraftTokens, null);
    assert.deepEqual(received[0]!.messages, [{ role: 'user', content: final.input }]);
    assert.equal(Object.keys(received[0]!.vllm_xargs as object).length, 3);
  } finally {
    server.closeAllConnections();
    await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
  }
});

test('cancelled target cannot publish a late buffered event when a transport ignores abort', async () => {
  const controller = new AbortController(), visible: string[] = [];
  let release!: (value: Response) => void;
  const a = adapter(() => new Promise<Response>(resolve => { release = resolve; }),
    { targetSignal: controller.signal, onTargetContent: text => visible.push(text) });
  const result = a.verify(final, null); controller.abort(); release(response('late output'));
  await assert.rejects(result, /CANCELLED/);
  assert.deepEqual(visible, []);
});

test('cancellation inside a target content callback suppresses remaining buffered events', async () => {
  const controller = new AbortController(), visible: string[] = [];
  const first = 'data: ' + JSON.stringify({ choices: [{ index: 0, delta: { content: 'first' }, finish_reason: null }] }) + '\n\n';
  const a = adapter(() => new Response(first + sse('late output')),
    { targetSignal: controller.signal, onTargetContent: text => { visible.push(text); controller.abort(); } });
  await assert.rejects(a.verify(final, null), /CANCELLED/);
  assert.deepEqual(visible, ['first']);
});
