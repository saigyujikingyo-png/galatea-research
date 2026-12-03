import assert from 'node:assert/strict';
import { createHash, randomUUID, X509Certificate } from 'node:crypto';
import { lstatSync, mkdirSync, mkdtempSync, readFileSync, realpathSync } from 'node:fs';
import type { ClientRequest } from 'node:http';
import { request } from 'node:https';
import { createServer } from 'node:net';
import type { AddressInfo, Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import type { TLSSocket } from 'node:tls';
import { fileURLToPath } from 'node:url';
import { DEVELOPMENT_OPPORTUNITY_PROTOCOL, DEVELOPMENT_OPPORTUNITY_PROTOCOL_SHA256,
  DEVELOPMENT_OPPORTUNITY_REPORT_MAX_BYTES, DEVELOPMENT_OPPORTUNITY_SOURCE,
  DevelopmentOpportunityInputError, runDevelopmentOpportunityOnce } from '../research/synthetic-cap-feasibility/development-opportunity.ts';
import type { DevelopmentInputClient, DevelopmentInputPost, DevelopmentOpportunityInput,
  DevelopmentOpportunityOwner } from '../research/synthetic-cap-feasibility/development-opportunity.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { readNativeConsiderObservation, readNativeSevenOpportunityObservation } from '../src/text-instance-launcher.ts';
import type { TextInstance } from '../src/text-instance-launcher.ts';
import { createTextInstanceOperator, createTextInstanceOperatorWithDiagnostics, TEXT_INSTANCE_MODEL_BASELINE } from '../src/text-instance-operator.ts';
import type { TextInstanceOperator, TextInstanceOperatorLaunchConfig } from '../src/text-instance-operator.ts';
// Public data-only test material; the development entry imports no fixtures or credential loader.
import { TLS_A } from './fixtures/tier1-generation-tls-material.ts';

const manifestUtf8 = readFileSync(new URL('../research/static-cap-data/manifest.json', import.meta.url), 'utf8');
const promptsUtf8 = readFileSync(new URL('../research/static-cap-data/dev-prompts.jsonl', import.meta.url), 'utf8');
const prompt = JSON.parse(promptsUtf8.split('\n')[0]!) as { promptId: string; languageId: 'en'; prompt: string };
const sha = (text: string) => createHash('sha256').update(text, 'utf8').digest('hex');
const enter = JSON.stringify({ version: 1, choice: 'ENTER' });
const seven = JSON.stringify({ version: 1, option: 'SPEAK', text: 'Synthetic development response.' });
const endpoint = 'http://127.0.0.1:9/v1/chat/completions';
function input(maxTokens: 256 | 512 | 1024 = 256): DevelopmentOpportunityInput {
  return { manifestUtf8, promptsUtf8, promptId: prompt.promptId, maxTokens,
    auxiliaryRequestId: ' aux ordinary ' + randomUUID() + ' ', targetRequestId: 'target-' + randomUUID(),
    clientMessageId: randomUUID() };
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve };
}
function fixtureDirectory(): string {
  const base = realpathSync(tmpdir()), source = realpathSync(fileURLToPath(new URL('..', import.meta.url)));
  const inside = relative(source, base);
  assert(lstatSync(base).isDirectory() && !base.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part))
    && inside !== '' && (inside === '..' || inside.startsWith(`..${sep}`) || isAbsolute(inside)));
  return mkdtempSync(join(base, 'development-opportunity-'));
}
async function freePort(): Promise<number> {
  const server = createServer();
  try {
    await new Promise<void>((done, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', done); });
    return (server.address() as AddressInfo).port;
  } finally { if (server.listening) await new Promise<void>(done => server.close(() => done())); }
}
function model() {
  const steps: Array<() => Response | Promise<Response>> = [], releases: Array<() => void> = [];
  const bodies: string[] = [];
  const response = (content: string, usage: Record<string, number> | null) => new Response(JSON.stringify({
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
    ...(usage === null ? {} : { usage }),
  }), { status: 200, headers: { 'content-type': 'application/json' } });
  const fetcher = (async (url: Parameters<typeof fetch>[0], init?: RequestInit) => {
    assert.equal(String(url), endpoint); assert.equal(init?.method, 'POST'); assert(init && typeof init.body === 'string');
    bodies.push(init.body); assert(bodies.length <= 2, 'NO_THIRD_MODEL_REQUEST');
    const step = steps.shift(); assert(step, 'UNPLANNED_MODEL_REQUEST'); return step();
  }) as typeof fetch;
  return { fetcher, bodies,
    answer(content: string, usage: Record<string, number> | null = { prompt_tokens: 11 }) { steps.push(() => response(content, usage)); },
    hold(content: string) {
      const entered = deferred<void>(), pending = deferred<Response>(); let released = false;
      const release = () => { if (!released) { released = true; pending.resolve(response(content, null)); } };
      releases.push(release); steps.push(() => { entered.resolve(); return pending.promise; });
      return { entered: entered.promise, release };
    },
    releaseAll() { for (const release of releases) release(); },
  };
}
type PairBinding = Parameters<DevelopmentInputClient['pair']>[0];
type Session = { cookie: string; csrf: string; epoch: string };
type ClientHooks = {
  beforePair?: (binding: PairBinding) => Promise<void>;
  postResult?: (actual: DevelopmentInputPost) => DevelopmentInputPost;
  closing?: () => void;
};
/** A real bounded TLS input capability: no raw/model API, redirects or request retries. */
function inputClient(port: number, hooks: ClientHooks) {
  const active = new Map<ClientRequest, Promise<void>>(), origin = `https://${TLS_A.serverName}:${port}`;
  const closedFacts: Array<{ method: string; path: string; requestClosed: boolean; socketClosed: boolean }> = [];
  const fingerprint = new X509Certificate(TLS_A.certificate).fingerprint256;
  let closing: Promise<void> | undefined, session: Session | undefined, binding: PairBinding | undefined;
  const calls: string[] = [], inputs: Parameters<DevelopmentInputClient['postInboxOnce']>[0][] = [];
  let pairCalls = 0, postCalls = 0, closeCalls = 0;
  async function call(method: 'GET' | 'POST', path: string, current?: Session, body?: unknown) {
    assert.equal(closing, undefined); calls.push(method + ' ' + path); assert(calls.length <= 3);
    const payload = Buffer.from(body === undefined ? '' : JSON.stringify(body));
    assert(payload.length <= 65_536);
    const req = request({ hostname: '127.0.0.1', port, servername: TLS_A.serverName, ca: TLS_A.certificate,
      rejectUnauthorized: true, agent: false, method, path, headers: { Host: `${TLS_A.serverName}:${port}`,
        ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': payload.length } : {}),
        ...(current ? { Cookie: current.cookie, 'X-CSRF-Token': current.csrf } : {}),
      } });
    const fact = { method, path, requestClosed: false, socketClosed: false }; closedFacts.push(fact);
    const requestClosed = new Promise<void>(done => req.once('close', () => { fact.requestClosed = true; done(); }));
    const socketClosed = new Promise<void>(done => {
      const watch = (socket: Socket) => socket.once('close', () => { fact.socketClosed = true; done(); });
      if (req.socket) watch(req.socket); else req.once('socket', watch);
    });
    // Neither EOF nor destroy() is the barrier. Retain this entry until BOTH original close events.
    active.set(req, Promise.all([requestClosed, socketClosed]).then(() => { active.delete(req); }));
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await new Promise<{ status: number; cookie: string; bodyUtf8: string }>((done, reject) => {
        timer = setTimeout(() => req.destroy(new Error('SYNTHETIC_TLS_TIMEOUT')), 5000);
        req.once('error', reject);
        req.once('socket', socket => (socket as TLSSocket).once('secureConnect', () => {
          if (!(socket as TLSSocket).authorized || (socket as TLSSocket).getPeerCertificate().fingerprint256 !== fingerprint)
            req.destroy(new Error('SYNTHETIC_TLS_IDENTITY'));
        }));
        req.once('response', res => {
          const parts: Buffer[] = []; let bytes = 0;
          res.once('error', reject);
          res.on('data', (part: Buffer) => {
            bytes += part.length;
            if (bytes > 65_536) req.destroy(new Error('SYNTHETIC_TLS_LIMIT')); else parts.push(part);
          });
          res.once('end', () => done({ status: res.statusCode ?? 0, cookie: res.headers['set-cookie']?.[0]?.split(';')[0] ?? '',
            bodyUtf8: Buffer.concat(parts).toString('utf8') }));
        });
        req.end(payload);
      });
    } finally { clearTimeout(timer); req.destroy(); }
  }
  const capability: DevelopmentInputClient = Object.freeze({
    async pair(value: PairBinding) {
      assert.equal(++pairCalls, 1); binding = value;
      assert.equal(value.origin, origin); assert.equal(value.host, '127.0.0.1'); assert.equal(value.port, port);
      assert.equal(value.certificateSha256, sha(TLS_A.certificate)); assert(Object.isFrozen(value));
      await hooks.beforePair?.(value);
      const anonymous = await call('GET', '/api/session'), before = JSON.parse(anonymous.bodyUtf8);
      assert.equal(anonymous.status, 200); assert(anonymous.cookie);
      const authenticated = await call('POST', '/api/session',
        { cookie: anonymous.cookie, csrf: before.csrfToken, epoch: before.serverEpoch },
        { version: 1, pairingCode: value.issuePairingCode().code });
      assert.equal(authenticated.status, 200); assert(authenticated.cookie);
      const after = JSON.parse(authenticated.bodyUtf8);
      session = { cookie: authenticated.cookie, csrf: after.csrfToken, epoch: after.serverEpoch };
      return Object.freeze({ serverEpoch: session.epoch });
    },
    async postInboxOnce(body: Parameters<DevelopmentInputClient['postInboxOnce']>[0]) {
      assert.equal(++postCalls, 1); assert(session); assert(Object.isFrozen(body)); inputs.push(body);
      const received = await call('POST', '/api/inbox', session, body);
      const result: DevelopmentInputPost = { kind: 'RESPONSE', status: received.status, bodyUtf8: received.bodyUtf8 };
      return hooks.postResult?.(result) ?? result;
    },
    close(): Promise<void> {
      if (closing !== undefined) return closing;
      closeCalls++; hooks.closing?.();
      const owned = [...active];
      closing = Promise.all(owned.map(([, closed]) => closed)).then(() => undefined);
      for (const [req] of owned) { req.destroy(); req.socket?.destroy(); }
      return closing;
    },
  });
  return { capability, calls, inputs, binding: () => binding, pending: () => active.size, closedFacts,
    pendingRequests: () => closedFacts.filter(item => !item.requestClosed).length,
    pendingSockets: () => closedFacts.filter(item => !item.socketClosed).length,
    counts: () => ({ pairCalls, postCalls, closeCalls }) };
}

type NativeInbox = NonNullable<TextInstance['inbox']>;
type FixtureHooks = ClientHooks & {
  launch?: () => void;
  issue?: () => void;
  save?: NativeInbox['save'];
  inspect?: (actual: ReturnType<NativeInbox['inspect']>) => ReturnType<NativeInbox['inspect']>;
  select?: TextInstance['select'];
  target?: TextInstance['considerSevenObserved'];
};
async function fixture(t: TestContext, options: { cap?: 256 | 512 | 1024; maxCalls?: 1 | 2; diagnostics?: boolean } = {}) {
  const directory = fixtureDirectory(); t.diagnostic('SYNTHETIC_ROOT=' + directory);
  const cap = options.cap ?? 256, fake = model(), hooks: FixtureHooks = {};
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  let original: TextInstance | undefined;
  const port = await freePort(), client = inputClient(port, hooks);
  const counts = { launch: 0, issue: 0, received: 0, save: 0, inspect: 0, select: 0, auxiliary: 0, target: 0, close: 0 };
  const order: string[] = [];
  t.after(async () => {
    const closing = original?.close(); fake.releaseAll();
    await client.capability.close(); await closing; memory.close();
    t.diagnostic('TLS_CLEANUP=' + JSON.stringify({ ownedRequestsPending: client.pendingRequests(),
      ownedSocketsPending: client.pendingSockets(), events: client.closedFacts }));
    assert.equal(client.pending(), 0); assert.equal(client.pendingRequests(), 0); assert.equal(client.pendingSockets(), 0);
  });
  const authority = { directory: join(directory, 'authority'), authorityId: 'synthetic-development-authority', custodyDomain: 'synthetic-development-custody' };
  LocalSqliteAuthority.create(authority).close(); mkdirSync(join(directory, 'inbox'), { mode: 0o700 });
  const launchConfig: TextInstanceOperatorLaunchConfig = {
    mode: 'create', authority,
    vault: { directory: join(directory, 'vault'), vaultId: 'synthetic-development-vault', identity: 'synthetic-development-instance',
      storageDomain: 'synthetic-development-storage', keys: generateKeySet(), maxCalls: options.maxCalls ?? 2 },
    scope: { identity: { tenantId: 'synthetic-development', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' }, scopeId: null },
    contact: { publicOrigin: `https://${TLS_A.serverName}:${port}`, sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' }, routeLease: 'synthetic-development-route', takeInput: true },
    tls: { key: TLS_A.key, cert: TLS_A.certificate, host: '127.0.0.1', port },
    quotation: { namespace: 'synthetic-development-quote', speakerId: 'synthetic-speaker',
      permissions: { admit: true, publishQuote: true, recall: true, correct: true, revoke: true } },
    choice: { refs: [], disclosure: 'NONE', timeoutMs: 5000, hourly: 2, daily: 2 }, memory,
    inbox: { mode: 'create', directory: join(directory, 'inbox'), journalId: 'synthetic-development-inbox', ttlMs: 60_000 },
  };
  const makeOperator = options.diagnostics === false ? createTextInstanceOperator : createTextInstanceOperatorWithDiagnostics;
  const nativeOperator = makeOperator({
    model: { repository: TEXT_INSTANCE_MODEL_BASELINE, revision: 'unknown', adapter: { kind: 'unknown' } },
    backend: { kind: 'vllm', version: 'unknown', precision: { weightStorage: 'nvfp4', compute: 'unknown', kvCache: 'unknown', ssmState: 'unknown' } },
    http: { endpoint, model: 'synthetic-development', protocol: 'openai-chat-completions', maxTokens: cap,
      requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 } },
  }, { fetch: fake.fetcher });
  // Instrument only entry boundaries. The original operator launches and retains its own original raw port;
  // no wrapper can mint native observations. Fault hooks below establish orchestration claims only.
  const operator: TextInstanceOperator = Object.freeze({ binding: nativeOperator.binding, async launch(config: TextInstanceOperatorLaunchConfig) {
    counts.launch++; hooks.launch?.(); original = await nativeOperator.launch(config);
    const instance = original, inbox = instance.inbox; assert(inbox);
    return Object.freeze({ ...instance,
      issuePairingCode() { counts.issue++; hooks.issue?.(); return instance.issuePairingCode(); },
      inbox: Object.freeze({ ...inbox,
        received() { counts.received++; order.push('received'); return inbox.received(); },
        save(reference: Parameters<NativeInbox['save']>[0]) { counts.save++; order.push('save'); return hooks.save ? hooks.save(reference) : inbox.save(reference); },
        inspect() { counts.inspect++; order.push('inspect'); const actual = inbox.inspect(); return hooks.inspect?.(actual) ?? actual; },
      }),
      select(slots: Parameters<TextInstance['select']>[0]) { counts.select++; return hooks.select ? hooks.select(slots) : instance.select(slots); },
      considerObserved(request: Parameters<TextInstance['considerObserved']>[0]) { counts.auxiliary++; order.push('auxiliary'); return instance.considerObserved(request); },
      considerSevenObserved(request: Parameters<TextInstance['considerSevenObserved']>[0], intent: Parameters<TextInstance['considerSevenObserved']>[1], selected: Parameters<TextInstance['considerSevenObserved']>[2]) {
        counts.target++; order.push('target'); return hooks.target ? hooks.target(request, intent, selected) : instance.considerSevenObserved(request, intent, selected);
      },
      close() { counts.close++; order.push('native-close'); return instance.close(); },
    } satisfies TextInstance);
  } });
  hooks.closing = () => {
    order.push('client-close');
    if (original) assert.notEqual(original.snapshot().state, 'OPEN', 'NATIVE_FENCE_PRECEDES_CLIENT_CLOSE');
  };
  const owner: DevelopmentOpportunityOwner = { operator, launchConfig, inputClient: client.capability,
    conditions: { model: TEXT_INSTANCE_MODEL_BASELINE, templateSha256: null, operatorBindingSha256: operator.binding.sha256 } };
  return { directory, fake, hooks, counts, order, client, owner, original: () => { assert(original); return original; } };
}

test('closed own-data source/declaration validation precedes every owner access and preserves exact source bytes', async () => {
  let callbacks = 0;
  const trap = () => { callbacks++; throw new Error('MUST_NOT_RUN'); };
  const owner = new Proxy({} as DevelopmentOpportunityOwner, { get: trap, ownKeys: trap, getPrototypeOf: trap });
  const good = input(), accessor = Object.defineProperty({ ...good }, 'manifestUtf8', { enumerable: true, get: trap });
  const proxied = new Proxy(good, { get: trap, ownKeys: trap, getPrototypeOf: trap });
  const bad: unknown[] = [accessor, proxied, { ...good, extra: 1 }, { ...good, manifestUtf8: Buffer.from(manifestUtf8) },
    { ...good, manifestUtf8: manifestUtf8.replace(/\n/gu, '\r\n') }, { ...good, promptsUtf8: '\ufeff' + promptsUtf8 },
    { ...good, promptsUtf8: promptsUtf8.replace('Fictional', 'Synthetic') }, { ...good, promptId: 'missing-prompt' },
    { ...good, maxTokens: 255 }, { ...good, maxTokens: new Number(256) }, { ...good, auxiliaryRequestId: good.targetRequestId },
    { ...good, auxiliaryRequestId: ' ' }, { ...good, targetRequestId: 'x\u0000' }, { ...good, targetRequestId: '\ud800' },
    { ...good, auxiliaryRequestId: '界'.repeat(43) }, { ...good, clientMessageId: 'not-an-http-id' }];
  for (const candidate of bad) await assert.rejects(runDevelopmentOpportunityOnce(candidate as DevelopmentOpportunityInput, owner),
    error => error instanceof DevelopmentOpportunityInputError && error.code === 'DEVELOPMENT_OPPORTUNITY_INPUT'
      && error.message === 'DEVELOPMENT_OPPORTUNITY_INPUT');
  assert.equal(callbacks, 0);
});

test('the new protocol and ordered byte tuples keep N0 on valid declaration even when owner is invalid', async () => {
  assert.equal(Buffer.byteLength(DEVELOPMENT_OPPORTUNITY_PROTOCOL), 189);
  assert.match(DEVELOPMENT_OPPORTUNITY_PROTOCOL, /^[\x00-\x7f]+$/u);
  assert.equal(sha(DEVELOPMENT_OPPORTUNITY_PROTOCOL), DEVELOPMENT_OPPORTUNITY_PROTOCOL_SHA256);
  const declared = input(1024), report = await runDevelopmentOpportunityOnce(declared, {} as DevelopmentOpportunityOwner);
  const pin = DEVELOPMENT_OPPORTUNITY_SOURCE, promptSha256 = sha(prompt.prompt);
  const planId = 'scap-' + sha(JSON.stringify(['DEVELOPMENT_PLAN_V1', DEVELOPMENT_OPPORTUNITY_PROTOCOL_SHA256,
    pin.sourcePlanId, pin.manifestSha256, pin.promptsSha256, prompt.promptId, prompt.languageId, promptSha256,
    'cap1024', 1024, declared.auxiliaryRequestId, declared.targetRequestId, declared.clientMessageId]));
  assert.equal(report.N0, 1); assert.equal(report.Ne, null); assert.equal(report.code, 'INVALID_OWNER');
  assert.deepEqual(report.declaration.targetIntent, { planId, protocolSha256: DEVELOPMENT_OPPORTUNITY_PROTOCOL_SHA256,
    datasetSha256: pin.manifestSha256,
    opportunityId: 'op-' + sha(JSON.stringify(['DEVELOPMENT_OPPORTUNITY_V1', planId, declared.auxiliaryRequestId, declared.targetRequestId, declared.clientMessageId])),
    promptId: prompt.promptId, languageId: 'en', promptSha256, capId: 'cap1024', maxTokens: 1024, nativeRequestId: declared.targetRequestId });
  assert.notEqual(planId, pin.sourcePlanId); assert.equal(report.conditions, null);
  assert.equal(report.cleanup.instanceCloseCode, 'NOT_LAUNCHED'); assert.equal(report.input.postInvoked, false);
  assert.equal(report.usage.promptTokens.knownSubtotal, null); assert.equal(Object.hasOwn(report.declaration, 'prompt'), false);
});

test('one real TLS input is saved then inspected before the original pair; awaiting owner cannot rewrite frozen input', { timeout: 20_000 }, async t => {
  const f = await fixture(t, { cap: 512 }); f.fake.answer(enter); f.fake.answer(seven);
  const pairEntered = deferred<void>(), continuePair = deferred<void>();
  f.hooks.beforePair = async () => { pairEntered.resolve(); await continuePair.promise; };
  // Reenter exactly at the original issuer boundary. The closure is already latched before this callback.
  f.hooks.issue = () => assert.throws(() => f.client.binding()!.issuePairingCode());
  const declared = { ...input(512) };
  // The HTTP predicate does not require UUID version 4. Keep a fresh random identity while exercising version 0.
  declared.clientMessageId = declared.clientMessageId.slice(0, 14) + '0' + declared.clientMessageId.slice(15);
  const expected = { ...declared }, running = runDevelopmentOpportunityOnce(declared, f.owner);
  await pairEntered.promise;
  Object.assign(declared, { manifestUtf8: 'changed', promptsUtf8: 'changed', promptId: 'changed', maxTokens: 1024,
    auxiliaryRequestId: 'changed-auxiliary', targetRequestId: 'changed-target', clientMessageId: randomUUID() });
  assert.equal(Object.isFrozen(declared), false); continuePair.resolve();
  const report = await running;
  t.diagnostic(JSON.stringify(report));
  assert.equal(report.code, 'RECORDED'); assert.equal(report.phase, 'DONE'); assert.equal(report.N0, 1); assert.equal(report.Ne, 1);
  assert.deepEqual(f.client.calls, ['GET /api/session', 'POST /api/session', 'POST /api/inbox']);
  assert.deepEqual(f.client.counts(), { pairCalls: 1, postCalls: 1, closeCalls: 1 });
  assert.equal(f.counts.issue, 1); assert.throws(() => f.client.binding()!.issuePairingCode());
  assert.equal(f.client.inputs[0]?.text, prompt.prompt); assert.equal(f.client.inputs[0]?.clientMessageId, expected.clientMessageId);
  assert.equal(report.declaration.auxiliaryRequestId, expected.auxiliaryRequestId);
  assert.equal(report.declaration.targetIntent.nativeRequestId, expected.targetRequestId);
  assert.equal(report.declaration.targetIntent.promptId, expected.promptId); assert.equal(report.declaration.targetIntent.maxTokens, 512);
  assert.equal(report.declaration.manifestSha256, DEVELOPMENT_OPPORTUNITY_SOURCE.manifestSha256);
  assert.equal(report.declaration.promptsSha256, DEVELOPMENT_OPPORTUNITY_SOURCE.promptsSha256);
  assert.equal(report.input.inspectedTextSha256, sha(prompt.prompt)); assert.equal(report.input.selectedInbox?.clientMessageId, expected.clientMessageId);
  assert.deepEqual(f.order, ['received', 'save', 'inspect', 'auxiliary', 'target', 'native-close', 'client-close']);
  const auxiliary = report.auxiliary.snapshot, target = report.target.snapshot; assert(auxiliary && target && target.intent);
  assert.equal(auxiliary.nativeRequestId, expected.auxiliaryRequestId); assert.equal(target.intent.nativeRequestId, expected.targetRequestId);
  assert.equal(auxiliary.raw?.actualMaxTokens, 512); assert.equal(target.raw?.actualMaxTokens, 512);
  assert.equal(auxiliary.source.instanceId, target.source.instanceId); assert.equal(target.association, 'BOUND');
  assert.deepEqual(target.source.selectedInbox, report.input.selectedInbox);
  assert.equal(auxiliary.nativeResult.kind, 'DECIDED'); assert.equal(target.nativeResult.kind, 'SELECTED');
  assert.equal(auxiliary.asOf, 'HOST_RETURN'); assert.equal(target.asOf, 'HOST_RETURN');
  assert.equal(readNativeConsiderObservation(auxiliary), null); assert.equal(readNativeSevenOpportunityObservation(target), null);
  assert.equal(f.fake.bodies.length, 2); assert(target.raw?.actualBodyUtf8); assert(f.fake.bodies.includes(target.raw.actualBodyUtf8));
  assert.equal(sha(target.raw.actualBodyUtf8), target.raw.actualBodyUtf8Sha256);
  assert(auxiliary.raw?.actualBodyUtf8);
  const auxiliaryCarrier = JSON.parse(JSON.parse(auxiliary.raw.actualBodyUtf8).messages[1].content);
  const targetCarrier = JSON.parse(JSON.parse(target.raw.actualBodyUtf8).messages[1].content);
  assert.equal(auxiliaryCarrier.purpose, 'live-participation-choice'); assert.equal(auxiliaryCarrier.input, null);
  assert.equal(targetCarrier.purpose, 'cognitive-seven-choice'); assert.equal(targetCarrier.input.kind, 'DURABLE_INBOX_INPUT');
  assert.equal(targetCarrier.input.input.text, prompt.prompt); assert.equal(targetCarrier.input.input.clientMessageId, expected.clientMessageId);
  assert.deepEqual(report.usage.promptTokens, { knownSubtotal: 22, totalOverflow: false, coverage: { knownStages: 2, invokedStages: 2 } });
  for (const field of ['completionTokens', 'totalTokens'] as const)
    assert.deepEqual(report.usage[field], { knownSubtotal: null, totalOverflow: false, coverage: { knownStages: 0, invokedStages: 2 } });
  assert.equal(report.conditions?.designConditions, 'NOT_EVALUATED'); assert.equal(report.conditions?.templateSha256, null);
  assert.equal(report.cleanup.instanceCloseCode, 'RETURNED'); assert.equal(report.cleanup.inputClientClose, 'RETURNED');
  assert.equal(report.cleanup.physicalPendingAfterClose, false); assert.equal(f.client.pending(), 0);
  assert(Object.isFrozen(report) && Object.isFrozen(target) && Object.isFrozen(target.intent));
  assert.equal(Object.hasOwn(report.declaration, 'prompt'), false); assert.equal(Object.hasOwn(report.input, 'text'), false);
  assert(Buffer.byteLength(JSON.stringify(report)) < DEVELOPMENT_OPPORTUNITY_REPORT_MAX_BYTES);
});

test('auxiliary ineligibility and an unknown selection outcome stop before target without erasing N0', { timeout: 30_000 }, async t => {
  for (const path of ['REST', 'SELECTION_UNKNOWN'] as const) await t.test(path, async sub => {
    const f = await fixture(sub);
    if (path === 'REST') f.fake.answer(JSON.stringify({ version: 1, choice: 'REST' }));
    else f.hooks.select = () => { throw new Error('PRIVATE_AUXILIARY_SELECTION'); };
    const report = await runDevelopmentOpportunityOnce(input(), f.owner), invoked = path === 'REST';
    assert.equal(report.N0, 1); assert.equal(report.Ne, invoked ? 0 : null);
    assert.equal(report.code, invoked ? 'RECORDED' : 'DRIVER_FAILED');
    assert.equal(report.auxiliary.invoked, invoked); assert.equal(report.auxiliary.errorPhase, invoked ? null : 'SELECTION');
    if (invoked) {
      assert.equal(report.auxiliary.snapshot?.nativeResult.kind, 'DECIDED');
      if (report.auxiliary.snapshot?.nativeResult.kind === 'DECIDED') assert.equal(report.auxiliary.snapshot.nativeResult.choice, 'REST');
    } else assert.equal(report.auxiliary.snapshot, null);
    assert.equal(report.target.invoked, false); assert.equal(report.target.snapshot, null); assert.equal(f.counts.target, 0);
    assert.equal(f.fake.bodies.length, invoked ? 1 : 0);
    assert.deepEqual(report.usage.promptTokens, { knownSubtotal: invoked ? 11 : null, totalOverflow: false,
      coverage: { knownStages: invoked ? 1 : 0, invokedStages: invoked ? 1 : 0 } });
    assert.equal(JSON.stringify(report).includes('PRIVATE_AUXILIARY_SELECTION'), false);
  });
});

test('POST UNKNOWN after the single actual input acceptance retains N0 without received/save/inference or replay', { timeout: 20_000 }, async t => {
  const f = await fixture(t);
  f.hooks.postResult = actual => { assert.equal(actual.kind, 'RESPONSE'); if (actual.kind === 'RESPONSE') assert.equal(actual.status, 202); return { kind: 'UNKNOWN' }; };
  const report = await runDevelopmentOpportunityOnce(input(), f.owner);
  assert.equal(report.N0, 1); assert.equal(report.Ne, null); assert.equal(report.code, 'POST_UNKNOWN');
  assert.equal(report.input.postInvoked, true); assert.equal(report.input.ack, null); assert.equal(report.input.saveInvoked, false);
  assert.equal(f.client.counts().postCalls, 1); assert.equal(f.counts.received, 0); assert.equal(f.counts.save, 0);
  assert.equal(f.counts.auxiliary, 0); assert.equal(f.counts.target, 0); assert.equal(f.fake.bodies.length, 0);
  assert.equal(report.usage.promptTokens.knownSubtotal, null); assert.equal(report.cleanup.instanceCloseCode, 'RETURNED');
});

test('save or post-save inspection failure stops inference and never repeats the save', { timeout: 30_000 }, async t => {
  for (const fault of ['SAVE_THROW', 'SAVE_ALREADY_COMMITTED', 'INSPECT_NOT_COMMITTED', 'INSPECT_EXPIRED', 'INSPECT_TEXT'] as const) {
    await t.test(fault, async sub => {
      const f = await fixture(sub);
      if (fault === 'SAVE_THROW') f.hooks.save = () => { throw new Error('PRIVATE_SAVE_DETAIL'); };
      if (fault === 'SAVE_ALREADY_COMMITTED') f.hooks.save = reference => ({ ...f.original().inbox!.save(reference), result: 'ALREADY_COMMITTED' });
      if (fault.startsWith('INSPECT_')) f.hooks.inspect = actual => ({ ...actual, records: actual.records.map(row => ({ ...row,
        ...(fault === 'INSPECT_NOT_COMMITTED' ? { receipt: { ...row.receipt, state: 'CONSUMED' as const } } : {}),
        ...(fault === 'INSPECT_EXPIRED' ? { expired: true } : {}),
        ...(fault === 'INSPECT_TEXT' && row.input ? { input: { ...row.input, text: 'different synthetic text' } } : {}),
      })) });
      const report = await runDevelopmentOpportunityOnce(input(), f.owner);
      assert.equal(report.N0, 1); assert.equal(report.Ne, null);
      assert.equal(report.code, fault.startsWith('SAVE_') ? 'SAVE_FAILED' : 'INSPECT_MISMATCH');
      assert.equal(report.input.saveInvoked, true); assert.equal(f.counts.save, 1); assert.equal(f.client.counts().postCalls, 1);
      assert.equal(f.counts.inspect, fault.startsWith('SAVE_') ? 0 : 1);
      assert.equal(f.counts.auxiliary, 0); assert.equal(f.counts.target, 0); assert.equal(f.fake.bodies.length, 0);
      assert.equal(JSON.stringify(report).includes('PRIVATE_SAVE_DETAIL'), false);
      assert.equal(report.cleanup.instanceCloseCode, 'RETURNED');
    });
  }
});

test('native target budget refusal and unbound raw observations are collected without a new gate', { timeout: 30_000 }, async t => {
  await t.test('maxCalls=1 still enters the original target budget gate', async sub => {
    const f = await fixture(sub, { maxCalls: 1 }); f.fake.answer(enter);
    const report = await runDevelopmentOpportunityOnce(input(), f.owner), target = report.target.snapshot; assert(target);
    assert.equal(report.N0, 1); assert.equal(report.Ne, 1); assert.equal(report.code, 'RECORDED'); assert.equal(report.target.invoked, true);
    assert.equal(f.fake.bodies.length, 1); assert.equal(target.rawBinding, 'BOUND'); assert.equal(target.raw?.sendGate, 'REJECTED');
    assert.equal(target.raw?.postInvocationCount, 0); assert.equal(target.nativeResult.kind, 'UNKNOWN');
    assert.equal(target.durableReservedForRequest, 'UNKNOWN'); assert.equal(target.callsConsumedBefore, 1); assert.equal(target.callsConsumedAfter, 1);
  });
  await t.test('original plain operator keeps UNBOUND and missing usage without suppressing target', async sub => {
    const f = await fixture(sub, { diagnostics: false }); f.fake.answer(enter, null); f.fake.answer(seven, null);
    const report = await runDevelopmentOpportunityOnce(input(), f.owner);
    assert.equal(report.code, 'RECORDED'); assert.equal(report.Ne, 1); assert.equal(report.target.invoked, true); assert.equal(f.fake.bodies.length, 2);
    assert.equal(report.auxiliary.snapshot?.rawBinding, 'UNBOUND'); assert.equal(report.target.snapshot?.rawBinding, 'UNBOUND');
    assert.equal(report.auxiliary.snapshot?.raw, null); assert.equal(report.target.snapshot?.raw, null);
    assert.deepEqual(report.usage.promptTokens, { knownSubtotal: null, totalOverflow: false, coverage: { knownStages: 0, invokedStages: 2 } });
  });
});

test('target selection and entered-call exceptions retain Ne=1 with distinct invoked facts', { timeout: 30_000 }, async t => {
  for (const fault of ['SELECTION', 'CALL'] as const) await t.test(fault, async sub => {
    const f = await fixture(sub); f.fake.answer(enter);
    if (fault === 'SELECTION') f.hooks.select = slots => {
      if (f.counts.select === 2) throw new Error('PRIVATE_TARGET_SELECTION'); return f.original().select(slots);
    };
    else f.hooks.target = async () => { throw new Error('PRIVATE_TARGET_CALL'); };
    const report = await runDevelopmentOpportunityOnce(input(), f.owner);
    assert.equal(report.N0, 1); assert.equal(report.Ne, 1); assert.equal(report.code, 'DRIVER_FAILED');
    assert.equal(report.target.errorPhase, fault); assert.equal(report.target.invoked, fault === 'CALL');
    assert.equal(report.target.snapshot, null); assert.equal(f.fake.bodies.length, 1); assert.equal(f.counts.auxiliary, 1);
    assert.equal(f.counts.target, fault === 'CALL' ? 1 : 0); assert.equal(JSON.stringify(report).includes('PRIVATE_TARGET_'), false);
  });
});

test('close fences before input cleanup while raw physical pending and original HOST_RETURN remain independent', { timeout: 20_000 }, async t => {
  const f = await fixture(t); f.fake.answer(enter); const held = f.fake.hold(seven);
  const running = runDevelopmentOpportunityOnce(input(), f.owner);
  await held.entered; const nativeClosing = f.original().close();
  const report = await running; await nativeClosing;
  assert.equal(report.code, 'RECORDED'); assert.equal(report.Ne, 1); assert.equal(report.target.invoked, true);
  const target = report.target.snapshot; assert(target);
  assert.equal(target.asOf, 'HOST_RETURN'); assert.equal(target.physicalPendingAtHostReturn, true);
  assert.equal(target.nativeResult.kind, 'UNKNOWN'); if (target.nativeResult.kind === 'UNKNOWN') assert.equal(target.nativeResult.code, 'CLOSED');
  assert.equal(report.cleanup.instanceClose?.physicalPendingAtClose, true); assert.equal(report.cleanup.physicalPendingAfterClose, true);
  assert.equal(report.cleanup.inputClientClose, 'RETURNED'); assert.equal(f.client.pending(), 0);
  const captured = JSON.stringify(report); held.release();
  // One event-loop boundary lets the released fake response settle; this is not a retry/poll or a close proof.
  await new Promise<void>(done => setImmediate(done));
  assert.equal(f.original().snapshot().live.actualPending, false);
  assert.equal(JSON.stringify(report), captured); assert.equal(f.fake.bodies.length, 2); assert.equal(f.counts.launch, 1);
});

test('usage overflow retains both original safe integers with null subtotal and explicit coverage', { timeout: 20_000 }, async t => {
  const f = await fixture(t); f.fake.answer(enter, { prompt_tokens: Number.MAX_SAFE_INTEGER }); f.fake.answer(seven, { prompt_tokens: 1 });
  const report = await runDevelopmentOpportunityOnce(input(), f.owner);
  assert.equal(report.code, 'RECORDED'); assert.equal(report.Ne, 1);
  assert.equal(report.auxiliary.snapshot?.raw?.diagnostic?.promptTokens, Number.MAX_SAFE_INTEGER);
  assert.equal(report.target.snapshot?.raw?.diagnostic?.promptTokens, 1);
  assert.deepEqual(report.usage.promptTokens, { knownSubtotal: null, totalOverflow: true, coverage: { knownStages: 2, invokedStages: 2 } });
});

test('launch failure and independent cleanup rejections preserve a bounded N0 report without private error text', { timeout: 30_000 }, async t => {
  await t.test('launch failure still closes the pre-supplied client', async sub => {
    const f = await fixture(sub); f.hooks.launch = () => { throw new Error('PRIVATE_LAUNCH_DETAIL'); };
    const report = await runDevelopmentOpportunityOnce(input(), f.owner);
    assert.equal(report.N0, 1); assert.equal(report.Ne, null); assert.equal(report.code, 'LAUNCH_FAILED');
    assert.equal(report.cleanup.instanceCloseCode, 'NOT_LAUNCHED'); assert.equal(report.cleanup.inputClientClose, 'RETURNED');
    assert.equal(f.client.counts().pairCalls, 0); assert.equal(f.fake.bodies.length, 0);
    assert.equal(JSON.stringify(report).includes('PRIVATE_LAUNCH_DETAIL'), false);
  });
  await t.test('both close rejections remain independent UNKNOWN fields', async sub => {
    const f = await fixture(sub); f.hooks.postResult = () => ({ kind: 'UNKNOWN' });
    const operator: TextInstanceOperator = { binding: f.owner.operator.binding, async launch(config) {
      const instance = await f.owner.operator.launch(config);
      return Object.freeze({ ...instance, close: () => instance.close().then(() => { throw new Error('PRIVATE_NATIVE_CLOSE'); }) });
    } };
    const owner: DevelopmentOpportunityOwner = { ...f.owner, operator,
      inputClient: { ...f.owner.inputClient, close: async () => { await f.client.capability.close(); throw new Error('PRIVATE_CLIENT_CLOSE'); } } };
    const report = await runDevelopmentOpportunityOnce(input(), owner);
    assert.equal(report.N0, 1); assert.equal(report.Ne, null); assert.equal(report.code, 'POST_UNKNOWN');
    assert.equal(report.cleanup.instanceCloseCode, 'UNKNOWN'); assert.equal(report.cleanup.inputClientClose, 'UNKNOWN');
    assert.equal(report.cleanup.instanceClose, null); assert.equal(report.cleanup.physicalPendingAfterClose, false);
    assert.equal(f.client.pending(), 0); assert.equal(JSON.stringify(report).includes('PRIVATE_'), false);
  });
});
