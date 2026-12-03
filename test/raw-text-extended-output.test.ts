import assert from 'node:assert/strict';
import test from 'node:test';
import { createRawTextHttpPort, createRawTextHttpPortWithDiagnostics, readRawTextRequestObservation,
  resolveRawTextHttpConfig, serializeRawTextRequest } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig, RawTextPort } from '../src/raw-text-http.ts';

const config: RawTextHttpConfig = {
  endpoint: 'https://formation.invalid/v1/chat/completions', model: 'synthetic-formation', protocol: 'openai-chat-completions',
};
const extended: RawTextHttpConfig = { ...config, maxTokens: 8192, maxFinalBytes: 32768, maxResponseBytes: 131072 };
const input = (): Parameters<RawTextPort['generate']>[0] => ({
  requestId: 'synthetic/formation', messages: [{ role: 'user', content: 'Compare the supplied synthetic relations.' }],
  signal: new AbortController().signal, validateBeforeSend: () => true,
});
const envelope = (content: string, finish = 'stop'): string => JSON.stringify({
  choices: [{ index: 0, finish_reason: finish, message: { role: 'assistant', content } }],
});
const reply = (content: string, finish = 'stop'): Response => new Response(envelope(content, finish), {
  headers: { 'content-type': 'application/json' },
});

// The gap is a valid structured result exceeding the old 16 KiB final ceiling.
const relations = JSON.stringify({ version: 1, dialogueId: 'synthetic', pageId: 0,
  relations: Array.from({ length: 256 }, (_, i) => ({ itemId: i % 16,
    memoryId: 'synthetic-memory-' + i.toString().padStart(3, '0') + '-'.repeat(32), relation: 'contradiction' })),
});

test('larger structured output is explicit; omitted wire and byte defaults remain unchanged', () => {
  const defaults = resolveRawTextHttpConfig(config), chosen = resolveRawTextHttpConfig(extended);
  assert.equal(defaults.maxTokens, 1024); assert.equal(defaults.maxFinalBytes, 16384); assert.equal(defaults.maxResponseBytes, 65536);
  assert.equal(chosen.maxTokens, 8192); assert.equal(chosen.maxFinalBytes, 32768); assert.equal(chosen.maxResponseBytes, 131072);
  const messages = input().messages;
  assert.equal(serializeRawTextRequest({ model: config.model, maxTokens: 1024, messages }),
    JSON.stringify({ model: config.model, stream: false, max_tokens: 1024, messages }));
  assert.equal(JSON.parse(serializeRawTextRequest({ model: config.model, maxTokens: 8192, messages })).max_tokens, 8192);
  for (const [key, cap] of [['maxTokens', 8192], ['maxFinalBytes', 32768], ['maxResponseBytes', 131072]] as const) {
    for (const value of [cap + 1, null, NaN, 0, 1.5])
      assert.throws(() => resolveRawTextHttpConfig({ ...config, [key]: value } as RawTextHttpConfig), /RAW_TEXT_LIMIT/u);
  }
});

test('original HTTP port returns a complete large conflict page and records the actual larger request', async () => {
  assert(Buffer.byteLength(relations) > 16384 && Buffer.byteLength(relations) <= 32768);
  let calls = 0, sent: Record<string, unknown> | null = null;
  const handle = createRawTextHttpPortWithDiagnostics(extended, { fetch: async (_url, init) => {
    calls++; sent = JSON.parse(String(init?.body)); return reply(relations);
  } });
  const pending = handle.port.generate(input());
  assert.equal(await pending, relations); assert.equal(calls, 1);
  assert.equal((sent as unknown as Record<string, unknown>).max_tokens, 8192);
  assert.equal(readRawTextRequestObservation(handle.port, pending)?.actualMaxTokens, 8192);
  const old = createRawTextHttpPort(config, { fetch: async () => reply(relations) });
  await assert.rejects(old.generate(input()), /RAW_TEXT_STRING/u);
});

test('expanded envelope budget carries the full escaped response without clipping', async () => {
  const content = '"'.repeat(32768), wire = envelope(content);
  assert(Buffer.byteLength(wire) > 65536 && Buffer.byteLength(wire) < 131072);
  const handle = createRawTextHttpPortWithDiagnostics(extended, { fetch: async () => reply(content) });
  const pending = handle.port.generate(input());
  assert.equal(await pending, content);
  assert.equal(readRawTextRequestObservation(handle.port, pending)?.responseBodyBytes, Buffer.byteLength(wire));
  const originalEnvelope = createRawTextHttpPort({ ...extended, maxResponseBytes: 65536 }, { fetch: async () => reply(content) });
  await assert.rejects(originalEnvelope.generate(input()), /RAW_TEXT_RESPONSE_TOO_LARGE/u);
});

test('larger output still refuses truncation and respects final and per-call ceilings', async () => {
  let calls = 0;
  const port = createRawTextHttpPort(extended, { fetch: async () => { calls++; return reply(relations, 'length'); } });
  await assert.rejects(port.generate(input()), /RAW_TEXT_RESPONSE_INVALID/u);
  assert.equal(calls, 1);
  await assert.rejects(port.generate({ ...input(), effort: { maxTokens: 8193 } }), /RAW_TEXT_LIMIT/u);
  assert.equal(calls, 1);
  const oversized = createRawTextHttpPort(extended, { fetch: async () => reply('界'.repeat(10923)) });
  await assert.rejects(oversized.generate(input()), /RAW_TEXT_STRING/u);
  const smaller = createRawTextHttpPort({ ...extended, maxTokens: 4096 }, { fetch: async () => { calls++; return reply('unused'); } });
  await assert.rejects(smaller.generate({ ...input(), effort: { maxTokens: 4097 } }), /RAW_TEXT_LIMIT/u);
  assert.equal(calls, 1);
});
