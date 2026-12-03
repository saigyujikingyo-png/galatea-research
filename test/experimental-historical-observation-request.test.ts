import assert from 'node:assert/strict';
import { createHash, generateKeyPairSync, sign, type KeyObject } from 'node:crypto';
import { once } from 'node:events';
import { createServer } from 'node:http';
import type { Socket } from 'node:net';
import { test } from 'node:test';
import { createHistoricalObservationRequestExperiment, createHistoricalObservationRequestSender, type HistoricalObservationBinding } from '../src/experimental-historical-observation-request.ts';
import type { LiveChoiceContext } from '../src/live-choice-codec.ts';
import { buildPublishedMemoryLiveChoiceMessages } from '../src/published-memory-live-choice-codec.ts';
import { createOwnedRawTextHttpPort, createRawTextHttpPort, RAW_TEXT_HTTP_LIMITS, type RawTextMessage } from '../src/raw-text-http.ts';
import type { InboxScope } from '../src/text-instance-inbox-journal-format.ts';

const clock = 1_800_000_000_000;
const maxRequestBytes = RAW_TEXT_HTTP_LIMITS.requestBytes;
const scope: InboxScope = { tenantId: 't-b', subjectId: 's-b', personaId: 'p-b', relationshipId: 'r-b', scopeId: 'scope-b', generation: 2, consentRevision: 3 };
const letter = (currentScope = scope): LiveChoiceContext => ({ cycleId: 'b-synthetic-paired-cycle', mode: 'PARTICIPATING',
  input: { kind: 'DURABLE_INBOX_INPUT', journalId: 'b-inbox', input: { scope: currentScope, clientMessageId: 'b-letter',
    source: { senderId: 'b-sender', channelId: 'b-channel', serverEpoch: 'b-server', sessionRef: 'b-session' },
    receivedAt: clock - 100, expiresAt: clock + 60_000, text: 'Synthetic letter B: same bytes — 同一封信。' } } });
const memory = { nonempty: false, payload: JSON.stringify({ version: 1, purpose: 'published-working-memory-for-live-choice',
  selectedBy: 'host', slots: { goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null } }) };
const sample = { purpose: 'synthetic-historical-withdrawal-observation-v1', source: 'synthetic-background-observer',
  scope, observedAtMs: clock - 1, withdrawal: 0.25 };
function signed(privateKey: KeyObject, changes: Record<string, unknown> = {}) {
  const payload = JSON.stringify({ ...sample, ...changes });
  return JSON.stringify({ payload, signature: sign(null, Buffer.from(payload, 'utf8'), privateKey).toString('base64url') });
}
const sha = (bytes: Buffer) => createHash('sha256').update(bytes).digest('hex');
const answer = '{"version":1,"choice":"SILENT"}';
function textContent(message: RawTextMessage): string {
  assert(typeof message.content === 'string', 'historical observation requests remain text-only');
  return message.content;
}

test('one historical observation changes just one byte of the complete native POST; withheld observations keep baseline bytes', { timeout: 30_000 }, async context => {
  const signer = generateKeyPairSync('ed25519'), stranger = generateKeyPairSync('ed25519');
  const setup = { enabled: true as const, verificationKey: signer.publicKey, scope, nowMs: () => clock, maxRequestBytes };
  const encode = createHistoricalObservationRequestExperiment(setup);
  const input = letter(), baseline = buildPublishedMemoryLiveChoiceMessages(input, memory);
  const low = signed(signer.privateKey), high = signed(signer.privateKey, { withdrawal: 0.75 });
  const controls: [string, readonly RawTextMessage[]][] = [
    ['default with valid evidence', createHistoricalObservationRequestExperiment()(input, memory, low)],
    ['missing', encode(input, memory)], ['expired at boundary', encode(input, memory, signed(signer.privateKey, { observedAtMs: clock - 60_000 }))],
    ['future', encode(input, memory, signed(signer.privateKey, { observedAtMs: clock + 1 }))],
    ['other signer', encode(input, memory, signed(stranger.privateKey))], ['tampered number', encode(input, memory, low.replace('0.25', '0.75'))],
    ['caller object', encode(input, memory, { ...sample, verified: true })],
    ['different scope', encode(input, memory, signed(signer.privateKey, { scope: { ...scope, scopeId: 'other' } }))],
    ['old consent', encode(input, memory, signed(signer.privateKey, { scope: { ...scope, consentRevision: 2 } }))],
    ['unknown source even when signed', encode(input, memory, signed(signer.privateKey, { source: 'unknown' }))],
    ['outside range', encode(input, memory, signed(signer.privateKey, { withdrawal: 1.01 }))],
  ];
  type Capture = { wire: Buffer; body: Buffer; observed: number | null };
  const captures: Capture[] = [], sockets = new WeakMap<Socket, Buffer[]>();
  let receiverRequests = 0, receiverRejected = 0, receiverError: unknown;
  const server = createServer(async (request, response) => {
    receiverRequests++;
    try {
      assert.equal(request.method, 'POST'); assert.equal(request.url, '/v1/chat/completions'); assert.equal(request.headers.authorization, undefined);
      const chunks: Buffer[] = []; for await (const chunk of request) chunks.push(Buffer.from(chunk));
      const body = Buffer.concat(chunks), wire = Buffer.concat(sockets.get(request.socket)!);
      const end = wire.indexOf('\r\n\r\n'); assert(end > 0 && wire.subarray(end + 4).equals(body));
      assert.equal(request.headers['content-length'], String(body.length));
      const parsed = JSON.parse(body.toString('utf8')) as { messages: RawTextMessage[]; [key: string]: unknown };
      const { messages, ...recipe } = parsed;
      assert.deepEqual(recipe, { model: 'synthetic-request-b', stream: false, max_tokens: 48, temperature: 0.6, top_p: 0.95,
        chat_template_kwargs: { enable_thinking: false, medium_effort: false } });
      const envelopes = messages.filter(message => message.role === 'user').map(message => JSON.parse(textContent(message)));
      assert.equal(envelopes[0].mode, 'PARTICIPATING'); assert.deepEqual(envelopes[0].input, input.input);
      const notes = envelopes.filter(value => value.purpose === 'historical-observation-only'); assert(notes.length <= 1);
      if (notes.length) assert.deepEqual(messages, [...baseline, { role: 'user', content: JSON.stringify({
        purpose: 'historical-observation-only', previouslyObservedWithdrawal: notes[0].previouslyObservedWithdrawal,
      }) }]);
      else assert.deepEqual(messages, baseline);
      captures.push({ body, wire, observed: notes.length ? notes[0].previouslyObservedWithdrawal : null });
      response.writeHead(200, { 'content-type': 'application/json', connection: 'close' });
      response.end(JSON.stringify({ choices: [{ index: 0, message: { role: 'assistant', content: answer }, finish_reason: 'stop' }] }));
    } catch (error) { receiverRejected++; receiverError ??= error; response.writeHead(400, { connection: 'close' }); response.end(); }
  });
  server.on('connection', socket => {
    const chunks: Buffer[] = []; sockets.set(socket, chunks); let total = 0;
    socket.prependListener('data', (chunk: Buffer) => {
      total += chunk.length; if (total > RAW_TEXT_HTTP_LIMITS.requestBytes + 16_384) socket.destroy(); else chunks.push(Buffer.from(chunk));
    });
  });
  server.listen(0, '127.0.0.1'); await once(server, 'listening');
  context.after(() => new Promise<void>((resolve, reject) => { server.close(error => error ? reject(error) : resolve()); server.closeAllConnections(); }));
  const address = server.address(); assert(address && typeof address !== 'string');
  const endpoint = `http://127.0.0.1:${address.port}/v1/chat/completions`;
  let outgoing = Buffer.alloc(0), fetchStarts = 0;
  const makePort = (budget: number) => createRawTextHttpPort({ endpoint, model: 'synthetic-request-b', protocol: 'openai-chat-completions', maxTokens: 48, maxRequestBytes: budget,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0.6, topP: 0.95 } }, { fetch: (url, init) => {
    assert.equal(String(url), endpoint); assert.equal(init?.method, 'POST'); assert.equal(typeof init?.body, 'string');
    fetchStarts++; outgoing = Buffer.from(init!.body as string); return fetch(url, init);
  } });
  const port = makePort(setup.maxRequestBytes);
  async function send(messages: readonly RawTextMessage[], selectedPort = port) {
    const before = receiverRequests;
    const result = await selectedPort.generate({ requestId: input.cycleId, messages, signal: AbortSignal.timeout(5_000), validateBeforeSend: () => true })
      .finally(() => assert.ifError(receiverError));
    assert.equal(result, answer); assert.equal(receiverRequests, before + 1); assert.equal(receiverRejected, 0); assert.equal(captures.length, receiverRequests);
    const capture = captures[before]!; assert(capture.body.equals(outgoing)); return capture;
  }
  const original = await send(baseline); assert.equal(original.observed, null);
  assert.equal(sha(original.body), 'c08f44ebf7d61d18f8e4230b446e9e13e09e15e59c1c36919722d840d564ae61', 'current synthetic recipe baseline after 2c80ed0');
  // Reconstruct the old baseline from this actual POST by reinserting only the two
  // sentences removed in 2c80ed0. This is a byte-provenance check, not a historical rerun.
  const legacy = JSON.parse(original.body.toString('utf8')) as { messages: RawTextMessage[]; [key: string]: unknown };
  assert.equal(JSON.stringify(legacy), original.body.toString('utf8'));
  const system = legacy.messages[0]!; assert.equal(system.role, 'system');
  let legacyInstruction = textContent(system);
  for (const [anchor, removed] of [
    ['This is one explicit live-participation cycle on a local text channel. ',
      'It is an opportunity, not a request: no reply, expression or reason is required, and every listed choice is complete and acceptable. '],
    ['else is no accepted choice. ',
      'Transport is not human attention: a delivered message, an open connection or a client-app receipt never shows that anyone read anything, is present or expects a reply. '],
  ] as const) {
    assert.equal(legacyInstruction.split(anchor).length, 2, 'each removed sentence has one insertion point');
    legacyInstruction = legacyInstruction.replace(anchor, anchor + removed);
  }
  legacy.messages[0] = { ...system, content: legacyInstruction };
  assert.equal(sha(Buffer.from(JSON.stringify(legacy))), '4335bcc06b06752665847543802bb1f6fd2eb596bf04438b085d362fe8b30fc3',
    '388cebe3 synthetic recipe baseline reconstructed only from the two removed sentences');
  for (const [name, messages] of controls) {
    const control = await send(messages); assert.equal(control.observed, null, name); assert(control.wire.equals(original.wire), name);
  }
  const tightSetup = { ...setup, maxRequestBytes: original.body.length };
  const tight = await send(createHistoricalObservationRequestExperiment(tightSetup)(input, memory, low), makePort(tightSetup.maxRequestBytes));
  assert.equal(tight.observed, null); assert(tight.wire.equals(original.wire), 'tight transport cap preserves the original POST');
  const first = await send(encode(input, memory, low)), second = await send(encode(input, memory, high));
  assert.equal(first.observed, 0.25); assert.equal(second.observed, 0.75); assert.equal(first.wire.length, second.wire.length);
  const differences: number[] = [];
  for (let index = 0; index < first.wire.length; index++) if (first.wire[index] !== second.wire[index]) differences.push(index);
  assert.equal(differences.length, 1); assert.equal(first.wire[differences[0]!], 0x32); assert.equal(second.wire[differences[0]!], 0x37);
  const baselineEqualControls = controls.length + 1; assert.equal(receiverRequests, baselineEqualControls + 3); assert.equal(receiverRejected, 0);
  context.diagnostic(JSON.stringify({ receiverRequests, receiverRejected, baselineEqualControls, observed: [first.observed, second.observed],
    changedWireBytes: differences.length, baseBodyBytes: original.body.length, pairedBodyBytes: first.body.length,
    bodySha256: [original, first, second].map(capture => sha(capture.body)) }));

  await context.test('explicit sender uses the final raw gate; missing initial evidence preserves the complete baseline, late invalidation sends nothing', async checkpoint => {
    const initial: HistoricalObservationBinding = { requestId: input.cycleId, scope, evidence: low, revision: 4, nowMs: clock };
    let current: unknown = initial, reads = 0, gates = 0, throwOnRead = false;
    const bootstrap = { enabled: true as const, verificationKey: signer.publicKey, scope: { ...scope }, maxRequestBytes, readCurrent(id: string) {
      assert.equal(id, initial.requestId); reads++; if (throwOnRead) throw Error('synthetic unavailable'); return current as HistoricalObservationBinding | null;
    } };
    const enabled = createHistoricalObservationRequestSender(port, bootstrap), disabled = createHistoricalObservationRequestSender(port);
    bootstrap.scope.generation++; bootstrap.readCurrent = () => { throw Error('replacement must not be used'); };
    const call = (gate: () => unknown = () => true) => ({ requestId: input.cycleId, signal: AbortSignal.timeout(5_000), validateBeforeSend() { gates++; return gate(); } });
    const start = receiverRequests, fetchStart = fetchStarts;
    for (const [sender, evidence, binding, expectedReads] of [
      [disabled, low, initial, 0], [enabled, undefined, initial, 0], [enabled, 'invalid', initial, 0],
      [enabled, low, null, 1], [enabled, low, { ...initial, nowMs: sample.observedAtMs + 60_000 }, 1],
      [enabled, low, { ...initial, requestId: 'other-request' }, 1],
    ] as const) {
      const before = receiverRequests, priorReads = reads; current = binding;
      assert.equal(await sender(input, memory, call(), evidence), answer);
      assert.equal(reads - priorReads, expectedReads); assert.equal(receiverRequests, before + 1); assert(captures.at(-1)!.wire.equals(original.wire));
    }
    current = initial; const beforeLive = reads;
    assert.equal(await enabled(input, memory, call(() => { current = { ...initial, nowMs: sample.observedAtMs + 59_999 }; return true; }), low), answer);
    assert.equal(reads - beforeLive, 2); assert(captures.at(-1)!.wire.equals(first.wire));
    const changedScopes = Object.entries(scope).map(([name, value]) => ({ ...initial, scope: { ...scope, [name]: typeof value === 'number' ? value + 1 : 'other' } }));
    let getters = 0;
    const late: unknown[] = [null, { ...initial, nowMs: sample.observedAtMs + 60_000 }, { ...initial, nowMs: clock - 1 },
      { ...initial, nowMs: NaN }, { ...initial, requestId: 'other-request' }, { ...initial, evidence: high },
      { ...initial, evidence: signed(signer.privateKey, { observedAtMs: clock }) }, { ...initial, revision: initial.revision + 1 }, ...changedScopes,
      Object.defineProperty({ ...initial }, 'nowMs', { get() { getters++; return clock; } })];
    const beforeDenials = receiverRequests, beforeFetch = fetchStarts;
    for (const replacement of late) {
      current = initial; const priorReads = reads, priorGates = gates;
      await assert.rejects(enabled(input, memory, call(() => { current = replacement; return true; }), low), {message:'RAW_TEXT_SEND_DENIED'});
      assert.equal(reads - priorReads, 2); assert.equal(gates - priorGates, 1);
    }
    for (const refusal of [() => false, () => { throw Error('host denied'); }, () => Promise.reject(Error('host denied asynchronously'))]) {
      current = initial; const priorReads = reads, priorGates = gates;
      await assert.rejects(enabled(input, memory, call(refusal), low), {message:'RAW_TEXT_SEND_DENIED'});
      assert.equal(reads - priorReads, 1); assert.equal(gates - priorGates, 1);
    }
    current = initial;
    await assert.rejects(enabled(input, memory, call(() => { throwOnRead = true; return true; }), low), {message:'RAW_TEXT_SEND_DENIED'});
    throwOnRead = false; current = initial;
    await assert.rejects(enabled(input, memory, call(() => { current = Promise.reject(Error('invalid asynchronous read')); return true; }), low), {message:'RAW_TEXT_SEND_DENIED'});
    current = { ...initial, nowMs: sample.observedAtMs + 59_999 };
    await assert.rejects(enabled(input, memory, call(() => { current = { ...initial, nowMs: sample.observedAtMs + 60_000 }; return true; }), low), {message:'RAW_TEXT_SEND_DENIED'});
    assert.equal(getters, 0); assert.equal(fetchStarts, beforeFetch); assert.equal(receiverRequests, beforeDenials);
    assert.equal(receiverRequests - start, 7); assert.equal(fetchStarts - fetchStart, 7); assert.equal(receiverRejected, 0); assert.ifError(receiverError);
    checkpoint.diagnostic(JSON.stringify({baselineIdenticalPosts:6, liveIdenticalPosts:1, deniedCases:late.length + 6, deniedFetchStarts:0, deniedReceiverPosts:0}));
  });
});

test('replacing the binding during asynchronous owned preparation refuses the already encoded request without a writer or retry', {timeout:5_000}, async () => {
  const signer = generateKeyPairSync('ed25519'), evidence = signed(signer.privateKey), input = letter();
  const active: HistoricalObservationBinding = { requestId:'owned-local-attempt', scope, evidence, revision:7, nowMs:clock };
  let markPrepared!: () => void, releaseWriter!: () => void;
  const prepared = new Promise<void>(resolve => { markPrepared = resolve; }), release = new Promise<void>(resolve => { releaseWriter = resolve; });
  const events: string[] = [];
  let snapshot = active, writes = 0, captured: AbortSignal | undefined;
  const raw = createOwnedRawTextHttpPort({endpoint:'https://127.0.0.1/unused', model:'synthetic',protocol:'openai-chat-completions'}, {
    generation:new AbortController().signal, async prepare(route) {
      events.push('prepare'); captured = route.signal; assert.equal(route.requestId, active.requestId); markPrepared(); await release;
      return async () => { writes++; throw Error('unexpected writer'); };
    },
  });
  const sender = createHistoricalObservationRequestSender(raw,{enabled:true,verificationKey:signer.publicKey,scope,maxRequestBytes,
    readCurrent(requestId) { assert.equal(requestId, active.requestId); events.push('read'); return snapshot; }});
  const attempt = {requestId:active.requestId, signal:new AbortController().signal, validateBeforeSend() { events.push('host'); return true; }};
  const result = sender(input, memory, attempt, evidence); await prepared;
  attempt.requestId = 'changed-after-preparation'; attempt.validateBeforeSend = () => { throw Error('replacement must not be called'); };
  assert.deepEqual(events,['read','prepare']); snapshot = {...active, revision:8}; releaseWriter();
  await assert.rejects(result,{message:'RAW_TEXT_SEND_DENIED'}); assert.deepEqual(events,['read','prepare','host','read']); assert.equal(writes,0); assert.equal(captured?.aborted,true);
});

test('a pinned full scope, observation window and numeric bounds are checked afresh at encode time', () => {
  const signer = generateKeyPairSync('ed25519'), configuredScope = { ...scope }; let now = clock;
  const encode = createHistoricalObservationRequestExperiment({ enabled: true, verificationKey: signer.publicKey, scope: configuredScope, nowMs: () => now, maxRequestBytes });
  const input = letter(), original = buildPublishedMemoryLiveChoiceMessages(input, memory), proof = signed(signer.privateKey);
  configuredScope.generation++; const other = letter(configuredScope);
  assert.deepEqual(encode(other, memory, proof), buildPublishedMemoryLiveChoiceMessages(other, memory));
  for (const value of [0, 1]) assert.equal(JSON.parse(textContent(encode(input, memory, signed(signer.privateKey, { withdrawal: value })).at(-1)!)).previouslyObservedWithdrawal, value);
  for (const evidence of [null, 'not JSON', 'x'.repeat(4_097), JSON.parse(proof), signed(signer.privateKey, { purpose: 'current-state' }),
    signed(signer.privateKey, { withdrawal: -0.001 }), signed(signer.privateKey, { withdrawal: '0.25' }),
    signed(signer.privateKey, { scope: { ...scope, tenantId: 'other-tenant' } }), signed(signer.privateKey, { extra: 'untrusted' })]) {
    assert.deepEqual(encode(input, memory, evidence), original);
  }
  const away: LiveChoiceContext = { cycleId: input.cycleId, mode: 'AWAY', input: null };
  assert.deepEqual(encode(away, memory, proof), buildPublishedMemoryLiveChoiceMessages(away, memory));
  now = sample.observedAtMs + 59_999; assert.equal(encode(input, memory, proof).length, original.length + 1);
  now++; assert.deepEqual(encode(input, memory, proof), original);
  now = NaN; assert.deepEqual(encode(input, memory, proof), original);
});

test('a bad pin cannot authorize a field; appending a note cannot truncate or replace a previous receipt', () => {
  const signer = generateKeyPairSync('ed25519'), input = letter(), proof = signed(signer.privateKey);
  const setup = { enabled: true as const, verificationKey: signer.publicKey, scope, nowMs: () => clock, maxRequestBytes };
  const invalid = createHistoricalObservationRequestExperiment({ ...setup, verificationKey: { type: 'public', asymmetricKeyType: 'ed25519' } as KeyObject });
  const receipt = '{"purpose":"synthetic-prior-receipt"}', base = buildPublishedMemoryLiveChoiceMessages(input, memory, receipt);
  assert.deepEqual(invalid(input, memory, proof, receipt), base);
  for (const budget of [0, NaN, maxRequestBytes + 1]) {
    assert.deepEqual(createHistoricalObservationRequestExperiment({ ...setup, maxRequestBytes: budget })(input, memory, proof, receipt), base);
  }
  const build = createHistoricalObservationRequestExperiment(setup), extended = build(input, memory, proof, receipt);
  assert.equal(extended.length, base.length + 1); assert.deepEqual(extended.slice(0, -1), base);
  const empty = buildPublishedMemoryLiveChoiceMessages(input, memory, '');
  const full = 'x'.repeat(RAW_TEXT_HTTP_LIMITS.requestBytes - 1_024 - Buffer.byteLength(JSON.stringify(empty)));
  assert.deepEqual(build(input, memory, proof, full), buildPublishedMemoryLiveChoiceMessages(input, memory, full));
});
