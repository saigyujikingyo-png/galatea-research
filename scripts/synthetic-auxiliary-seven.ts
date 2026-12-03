/** Explicit synthetic-only executable: --run --cap 256|512|1024 [--max-calls 1|2].
 * One fresh launcher, one pair, one fixed-cap original diagnostic factory, hard-bound fake fetch.
 * No model endpoint, credentials, data path, old plan, warmup, retry or background runner is accepted. */
import { createHash, randomUUID, X509Certificate } from 'node:crypto';
import { lstatSync, mkdirSync, mkdtempSync, realpathSync } from 'node:fs';
import type { ClientRequest } from 'node:http';
import { request } from 'node:https';
import { createServer } from 'node:net';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { dirname, isAbsolute, join, relative, resolve, sep } from 'node:path';
import type { TLSSocket } from 'node:tls';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import type { SevenObservationIntent } from '../src/native-seven-observation-types.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import { launchTextInstance } from '../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceCloseReport } from '../src/text-instance-launcher.ts';
import type { AuxiliarySevenInput, AuxiliarySevenResult } from '../research/synthetic-cap-feasibility/auxiliary-driver.ts';
import { runAuxiliarySevenOnce } from '../research/synthetic-cap-feasibility/auxiliary-driver.ts';
// This module is public synthetic data only; it neither reads private files nor starts a child.
import { TLS_A } from '../test/fixtures/tier1-generation-tls-material.ts';

type Cap = SevenObservationIntent['maxTokens'];
type Configuration = Readonly<{ cap: Cap; maxCalls: 1 | 2 }>;
type Session = Readonly<{ cookie: string; csrf: string; epoch: string }>;
const SOURCE_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const FAKE_ENDPOINT = 'http://127.0.0.1:9/v1/chat/completions';
const OUTPUT_LIMIT = 524_288;
const sha = (value: string) => createHash('sha256').update(value, 'utf8').digest('hex');
const tick = (): Promise<void> => new Promise(done => setImmediate(done));
function ensure(condition: unknown, code: string): asserts condition { if (!condition) throw new Error(code); }
function configuration(cap: unknown, maxCalls: unknown): Configuration {
  ensure(cap === 256 || cap === 512 || cap === 1024, 'INVALID_ARGUMENTS');
  ensure(maxCalls === 1 || maxCalls === 2, 'INVALID_ARGUMENTS');
  return Object.freeze({ cap, maxCalls });
}
function argumentsOf(args: readonly string[]): Configuration {
  let run = false, cap: number | undefined, maxCalls = 2, sawMax = false;
  for (let index = 0; index < args.length; index++) {
    const arg = args[index];
    if (arg === '--run' && !run) run = true;
    else if (arg === '--cap' && cap === undefined && /^(256|512|1024)$/.test(args[index + 1] ?? '')) cap = Number(args[++index]);
    else if (arg === '--max-calls' && !sawMax && /^(1|2)$/.test(args[index + 1] ?? '')) {
      sawMax = true; maxCalls = Number(args[++index]);
    } else throw new Error('INVALID_ARGUMENTS');
  }
  ensure(run, 'RUN_REQUIRED');
  return configuration(cap, maxCalls);
}
function runtimeRoot(): string {
  const base = realpathSync(tmpdir()), source = realpathSync(SOURCE_ROOT), inside = relative(source, base);
  ensure(lstatSync(base).isDirectory() && !base.split(/[/\\]/u).some(part => /^onedrive(?:\s|$)/iu.test(part))
    && inside !== '' && (inside === '..' || inside.startsWith(`..${sep}`) || isAbsolute(inside)), 'RUNTIME_PATH_DENIED');
  return mkdtempSync(join(base, 'synthetic-auxiliary-seven-'));
}
async function freePort(): Promise<number> {
  const server = createServer();
  try {
    await new Promise<void>((done, reject) => { server.once('error', reject); server.listen(0, '127.0.0.1', done); });
    return (server.address() as AddressInfo).port;
  } finally {
    if (server.listening) await new Promise<void>((done, reject) => server.close(error => error ? reject(error) : done()));
  }
}
function syntheticModel(cap: Cap) {
  type Step = () => Response | Promise<Response>;
  const steps: Step[] = [], releases: Array<() => void> = [], bodies: string[] = [];
  let fetchInvocations = 0;
  const response = (content: string) => new Response(JSON.stringify({
    choices: [{ index: 0, message: { role: 'assistant', content }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 11 }, // Missing completion/total remain missing in the original diagnostics.
  }), { status: 200, headers: { 'content-type': 'application/json' } });
  const fetcher = (async (url: Parameters<typeof fetch>[0], init?: RequestInit) => {
    fetchInvocations++;
    ensure(fetchInvocations <= 2 && String(url) === FAKE_ENDPOINT && init?.method === 'POST'
      && typeof init.body === 'string', 'UNPLANNED_SYNTHETIC_FETCH');
    bodies.push(init.body);
    const step = steps.shift(); ensure(step, 'UNPLANNED_SYNTHETIC_FETCH');
    return step();
  }) as typeof fetch;
  const { port } = createRawTextHttpPortWithDiagnostics({
    endpoint: FAKE_ENDPOINT, model: 'synthetic-auxiliary-seven', protocol: 'openai-chat-completions', maxTokens: cap,
    requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: 0, topP: 1 },
  }, { fetch: fetcher });
  return {
    port, bodies, fetchCount: () => fetchInvocations,
    answer(content: string): void { ensure(steps.length < 2, 'SYNTHETIC_STEP_LIMIT'); steps.push(() => response(content)); },
    hold(content: string) {
      ensure(steps.length < 2, 'SYNTHETIC_STEP_LIMIT');
      let enter!: () => void, resolveResponse!: (value: Response) => void, released = false;
      const entered = new Promise<void>(done => { enter = done; });
      const pending = new Promise<Response>(done => { resolveResponse = done; });
      const release = () => { if (!released) { released = true; resolveResponse(response(content)); } };
      releases.push(release); steps.push(() => { enter(); return pending; });
      return { entered, release };
    },
    releaseHeld(): void { for (const release of releases) release(); },
  };
}
/** Own finite TLS requests; no TestContext, SSE reader or old helper with argv dispatch. */
function tlsClient(port: number) {
  const active = new Map<ClientRequest, Promise<void>>(), origin = `https://${TLS_A.serverName}:${port}`;
  const fingerprint = new X509Certificate(TLS_A.certificate).fingerprint256;
  let closing: Promise<void> | undefined;
  async function call(method: 'GET' | 'POST', path: string, session?: Session, body?: unknown) {
    ensure(closing === undefined, 'SYNTHETIC_TLS_CLOSED');
    const payload = Buffer.from(body === undefined ? '' : JSON.stringify(body));
    const req = request({ hostname: '127.0.0.1', port, servername: TLS_A.serverName, ca: TLS_A.certificate,
      rejectUnauthorized: true, agent: false, method, path, headers: {
        Host: `${TLS_A.serverName}:${port}`,
        ...(method === 'POST' ? { Origin: origin, 'Content-Type': 'application/json', 'Content-Length': payload.length } : {}),
        ...(session ? { Cookie: session.cookie, 'X-CSRF-Token': session.csrf } : {}),
      } });
    // Register at creation: neither destroy() nor a later event-loop turn proves this request closed.
    active.set(req, new Promise<void>(done => {
      req.once('close', () => { active.delete(req); done(); });
    }));
    let timer: ReturnType<typeof setTimeout> | undefined;
    try {
      return await new Promise<{ status: number; cookie: string; body: Record<string, unknown> }>((done, reject) => {
        timer = setTimeout(() => req.destroy(new Error('SYNTHETIC_TLS_TIMEOUT')), 5000);
        req.once('error', reject);
        req.once('socket', socket => (socket as TLSSocket).once('secureConnect', () => {
          if (!(socket as TLSSocket).authorized || (socket as TLSSocket).getPeerCertificate().fingerprint256 !== fingerprint)
            req.destroy(new Error('SYNTHETIC_TLS_IDENTITY'));
        }));
        req.once('response', res => {
          const parts: Buffer[] = []; let bytes = 0;
          res.on('error', reject);
          res.on('data', (part: Buffer) => {
            bytes += part.length;
            if (bytes > 65_536) req.destroy(new Error('SYNTHETIC_TLS_LIMIT')); else parts.push(part);
          });
          res.once('end', () => {
            try {
              done({ status: res.statusCode ?? 0, cookie: res.headers['set-cookie']?.[0]?.split(';')[0] ?? '',
                body: JSON.parse(Buffer.concat(parts).toString('utf8')) as Record<string, unknown> });
            } catch { reject(new Error('SYNTHETIC_TLS_JSON')); }
          });
        });
        req.end(payload);
      });
    } finally { clearTimeout(timer); req.destroy(); }
  }
  return { call, close(): Promise<void> {
    if (closing !== undefined) return closing;
    const owned = [...active];
    closing = Promise.all(owned.map(([, closed]) => closed)).then(() => undefined);
    for (const [req] of owned) req.destroy();
    return closing;
  }, pending: () => active.size };
}
export type SyntheticCleanup = Readonly<{
  close: TextInstanceCloseReport | null; closeCode: 'CLOSE_FAILED' | null;
  physicalPendingAfterCleanup: boolean | null; ownedClientRequestsAfterCleanup: number;
}>;
class FixtureSetupError extends Error {
  readonly directory: string;
  constructor(directory: string) { super('FIXTURE_SETUP_FAILED'); this.directory = directory; }
}
/** Shared only by this executable and its new entry tests. All observations still come from the actual launcher. */
export async function createSyntheticAuxiliaryFixture(cap: Cap, maxCalls: 1 | 2 = 2) {
  const fixed = configuration(cap, maxCalls), directory = runtimeRoot();
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const model = syntheticModel(fixed.cap);
  let instance: TextInstance | undefined, client: ReturnType<typeof tlsClient> | undefined;
  let cleaning: Promise<SyntheticCleanup> | undefined;
  const cleanup = (): Promise<SyntheticCleanup> => cleaning ??= (async () => {
    let closing: Promise<TextInstanceCloseReport> | undefined, close: TextInstanceCloseReport | null = null;
    let closeCode: SyntheticCleanup['closeCode'] = null;
    // close() applies native fencing synchronously. Release our fake transport only after that entry.
    try { closing = instance?.close(); } catch { closeCode = 'CLOSE_FAILED'; }
    model.releaseHeld(); const clientClosing = client?.close();
    try { close = await closing ?? null; } catch { closeCode = 'CLOSE_FAILED'; }
    await clientClosing;
    await tick();
    let physicalPendingAfterCleanup: boolean | null = null;
    try { physicalPendingAfterCleanup = instance?.snapshot().live.actualPending ?? null; } catch { /* unavailable */ }
    memory.close();
    return Object.freeze({ close, closeCode, physicalPendingAfterCleanup, ownedClientRequestsAfterCleanup: client?.pending() ?? 0 });
  })();
  try {
    const authority = { directory: join(directory, 'authority'), authorityId: 'synthetic-aux-authority', custodyDomain: 'synthetic-aux-custody' };
    LocalSqliteAuthority.create(authority).close();
    mkdirSync(join(directory, 'inbox'), { mode: 0o700 });
    const port = await freePort();
    instance = await launchTextInstance({
      mode: 'create', authority,
      vault: { directory: join(directory, 'vault'), vaultId: 'synthetic-aux-vault', identity: 'synthetic-aux-instance',
        storageDomain: 'synthetic-aux-storage', keys: generateKeySet(), maxCalls: fixed.maxCalls },
      scope: { identity: { tenantId: 'synthetic-aux', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' }, scopeId: null },
      contact: { publicOrigin: `https://${TLS_A.serverName}:${port}`, sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
        channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' }, routeLease: 'synthetic-aux-route', takeInput: true },
      tls: { key: TLS_A.key, cert: TLS_A.certificate, host: '127.0.0.1', port },
      quotation: { namespace: 'synthetic-aux-quote', speakerId: 'synthetic-speaker',
        permissions: { admit: true, publishQuote: true, recall: true, correct: true, revoke: true } },
      choice: { refs: [], disclosure: 'NONE', timeoutMs: 5000, hourly: 2, daily: 2 },
      raw: model.port, memory,
      inbox: { mode: 'create', directory: join(directory, 'inbox'), journalId: 'synthetic-aux-inbox', ttlMs: 60_000 },
    });
    // This input and both IDs are new for this one opportunity. They never come from old Teaching/dev/gold rows.
    const nonce = randomUUID(), promptId = 'synthetic-aux-' + nonce;
    const prompt = `Fresh synthetic auxiliary-seven input ${nonce}: acknowledge this test sentence.`;
    const targetIntent: SevenObservationIntent = Object.freeze({
      planId: 'scap-' + sha('synthetic-auxiliary-seven-plan:' + nonce), protocolSha256: sha('synthetic-auxiliary-seven-cli-v1'),
      datasetSha256: sha(JSON.stringify({ promptId, languageId: 'en', text: prompt })),
      opportunityId: 'op-' + sha('synthetic-auxiliary-seven-opportunity:' + nonce), promptId, languageId: 'en', promptSha256: sha(prompt),
      capId: fixed.cap === 256 ? 'cap256' : fixed.cap === 512 ? 'cap512' : 'cap1024', maxTokens: fixed.cap,
      nativeRequestId: 'target-' + randomUUID(),
    });
    const auxiliaryRequestId = 'aux-' + randomUUID();
    client = tlsClient(port);
    const anonymous = await client.call('GET', '/api/session');
    ensure(anonymous.status === 200 && anonymous.cookie, 'SYNTHETIC_SESSION');
    const before: Session = { cookie: anonymous.cookie, csrf: String(anonymous.body.csrfToken), epoch: String(anonymous.body.serverEpoch) };
    const authenticated = await client.call('POST', '/api/session', before, { version: 1, pairingCode: instance.issuePairingCode().code });
    ensure(authenticated.status === 200 && authenticated.cookie, 'SYNTHETIC_PAIRING');
    const session: Session = { cookie: authenticated.cookie, csrf: String(authenticated.body.csrfToken), epoch: String(authenticated.body.serverEpoch) };
    const received = await client.call('POST', '/api/inbox', session,
      { version: 1, serverEpoch: session.epoch, clientMessageId: nonce, text: prompt });
    ensure(received.status === 202 && received.body.kind === 'ACCEPTED_VOLATILE', 'SYNTHETIC_RECEIVE');
    ensure(instance.inbox, 'SYNTHETIC_INBOX');
    const waiting = instance.inbox.received(); ensure(waiting.length === 1 && waiting[0], 'SYNTHETIC_INBOX_COUNT');
    const selectedInbox = instance.inbox.save(waiting[0].reference).receipt.identity;
    const input: AuxiliarySevenInput = Object.freeze({ auxiliaryRequestId, targetIntent, selectedInbox });
    return { directory, instance, model, input, prompt, cleanup };
  } catch {
    await cleanup(); // No deletion, repair or new identity after a partially created fixture.
    throw new FixtureSetupError(directory);
  }
}

function usage(result: AuxiliarySevenResult) {
  const stages = [
    ...(result.auxiliaryInvoked ? [result.auxiliarySnapshot?.raw?.diagnostic ?? null] : []),
    ...(result.targetInvoked ? [result.targetSnapshot?.raw?.diagnostic ?? null] : []),
  ];
  const metric = (key: 'promptTokens' | 'completionTokens' | 'totalTokens') => {
    const known = stages.map(stage => stage?.[key] ?? null).filter((value): value is number => value !== null);
    return { knownSubtotal: known.length === 0 ? null : known.reduce((sum, value) => sum + value, 0),
      coverage: { knownStages: known.length, invokedStages: stages.length } };
  };
  return { usageUnverified: true, promptTokens: metric('promptTokens'), completionTokens: metric('completionTokens'), totalTokens: metric('totalTokens') };
}
/** Only original-reader snapshots cross the JSON boundary. Opaque handles stay in the driver result. */
function pairFacts(result: AuxiliarySevenResult) {
  return {
    before: result.before, afterAux: result.afterAux,
    eligible: result.eligible, eligibility: result.eligibility,
    gateFacts: {
      auxiliaryRequestIdentity: result.auxiliaryObservationIssue === 'REQUEST_ID_MISMATCH' ? 'MISMATCH'
        : result.auxiliarySnapshot === null ? 'UNKNOWN' : 'MATCH',
      auxiliaryRawSendGate: result.auxiliarySnapshot?.raw?.sendGate ?? 'UNKNOWN',
      targetRawSendGate: result.targetSnapshot?.raw?.sendGate ?? 'UNKNOWN',
      afterAuxParticipating: result.afterAux === null ? null : result.afterAux.live.state === 'PARTICIPATING',
      afterAuxLogicalPending: result.afterAux?.live.logicalPending ?? null,
      afterAuxActualPending: result.afterAux?.live.actualPending ?? null,
    },
    auxiliary: { invoked: result.auxiliaryInvoked, exception: result.auxiliaryErrorPhase === null ? null : 'ORIGINAL_OPERATION_THROWN',
      exceptionPhase: result.auxiliaryErrorPhase, observationIssue: result.auxiliaryObservationIssue,
      representation: 'ORIGINAL_READER_SNAPSHOT_COPY', snapshot: result.auxiliarySnapshot },
    target: { invoked: result.targetInvoked, exception: result.targetErrorPhase === null ? null : 'ORIGINAL_OPERATION_THROWN',
      exceptionPhase: result.targetErrorPhase, observationIssue: result.targetObservationIssue,
      representation: 'ORIGINAL_READER_SNAPSHOT_COPY', snapshot: result.targetSnapshot,
      // Derived after HOST_RETURN; different layers need not hash to the same value.
      publicTextUtf8Sha256: result.targetSnapshot?.publicText == null ? null : sha(result.targetSnapshot.publicText) },
    usage: usage(result),
  };
}
function emit(value: unknown): void {
  const text = JSON.stringify(value);
  ensure(Buffer.byteLength(text, 'utf8') + 1 <= OUTPUT_LIMIT, 'OUTPUT_LIMIT');
  process.stdout.write(text + '\n');
}
async function main(): Promise<void> {
  let fixed: Configuration;
  try { fixed = argumentsOf(process.argv.slice(2)); }
  catch (error) {
    emit({ kind: 'SYNTHETIC_AUXILIARY_SEVEN', code: error instanceof Error && error.message === 'RUN_REQUIRED' ? 'RUN_REQUIRED' : 'INVALID_ARGUMENTS',
      execution: 'NOT_RUN' });
    process.exitCode = 2; return;
  }
  // Valid arguments declare one planned pair before any runtime admission or setup can fail.
  const opportunityCountN0 = 1;
  let fixture: Awaited<ReturnType<typeof createSyntheticAuxiliaryFixture>> | undefined;
  let result: AuxiliarySevenResult | null = null, cleanup: SyntheticCleanup | null = null;
  let code = 'PAIR_OBSERVED', failedDirectory: string | null = null;
  try {
    fixture = await createSyntheticAuxiliaryFixture(fixed.cap, fixed.maxCalls);
    fixture.model.answer(JSON.stringify({ version: 1, choice: 'ENTER' }));
    fixture.model.answer(JSON.stringify({ version: 1, option: 'SPEAK', text: 'Fresh synthetic target acknowledgement.' }));
    result = await runAuxiliarySevenOnce(fixture.instance, fixture.input);
    if (result.auxiliaryErrorPhase !== null || result.targetErrorPhase !== null
      || result.auxiliaryObservationIssue !== null || result.targetObservationIssue !== null) code = 'PAIR_INCOMPLETE';
  } catch (error) {
    if (error instanceof FixtureSetupError) { failedDirectory = error.directory; code = 'FIXTURE_SETUP_FAILED'; }
    else code = error instanceof Error && error.message === 'RUNTIME_PATH_DENIED' ? 'RUNTIME_PATH_DENIED' : 'RUN_FAILED';
  } finally { if (fixture) cleanup = await fixture.cleanup(); }
  if (cleanup !== null && (cleanup.closeCode !== null || cleanup.physicalPendingAfterCleanup !== false
    || cleanup.ownedClientRequestsAfterCleanup !== 0)) code = 'CLEANUP_INCOMPLETE';
  const output = {
    kind: 'SYNTHETIC_AUXILIARY_SEVEN', code, fixtureDirectory: fixture?.directory ?? failedDirectory,
    configuration: fixed, capApplication: 'SAME_FIXED_CAP_BOTH_PHASES', causalClaim: 'NOT_EVALUATED',
    intentAuthority: 'NEW_SYNTHETIC_DECLARATIONS_ONLY', opportunityCountN0,
    phasesAreSeparateSamples: false, input: fixture?.input ?? null,
    fetchInvocations: fixture?.model.fetchCount() ?? null,
    pair: result === null ? null : pairFacts(result), cleanup,
  };
  try { emit(output); }
  catch { emit({ kind: 'SYNTHETIC_AUXILIARY_SEVEN', code: 'OUTPUT_LIMIT', opportunityCountN0, fixtureDirectory: output.fixtureDirectory }); code = 'OUTPUT_LIMIT'; }
  process.exitCode = code === 'PAIR_OBSERVED' ? 0 : 1;
}
// Importing this file for entry tests never runs main, even if the importing test has its own argv.
if (process.argv[1] !== undefined && pathToFileURL(resolve(process.argv[1])).href === import.meta.url) await main();
