import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';
import { generateKeySet } from '../../src/anchored-codec.ts';
import { AnchoredVault } from '../../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost }
  from '../../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY } from '../../src/cognitive-decision-policy.ts';
import { bindCognitiveCycleHttpBudget } from '../../src/cognitive-cycle-runtime.ts';
import type { CognitiveCycleConfig } from '../../src/cognitive-cycle-runtime.ts';
import { EDGE_IFACE } from '../../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, PlaybackRecord, SayCommand } from '../../src/edge-percept-contract.ts';
import { createLinuxMemoryAdmission } from '../../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../../src/local-sqlite-authority.ts';
import { createManualLiveChoiceClock } from '../../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit, readPerceptualDialogue } from '../../src/perceptual-cycle.ts';
import type { PerceptualCommitObservation } from '../../src/perceptual-cycle-port.ts';
import type { PerceptualDialogue } from '../../src/perceptual-cycle.ts';
import { createRawTextHttpPortWithDiagnostics } from '../../src/raw-text-http.ts';
import type { RawTextHttpConfig } from '../../src/raw-text-http.ts';
import { createSubjectSelfModelCore } from '../../src/subject-self-model-core.ts';
import { REPEAT_SCENARIOS, RECEIPT_TIMING_SCENARIOS, PAIR_DECODE, parseRequest, requestMessages, perceptionProjection,
  pairedRequests, sha256 } from './scenarios.ts';
import type { JsonObject, ScenarioId } from './scenarios.ts';

const SOURCE_ROOT = fileURLToPath(new URL('../../', import.meta.url));
const BODY = 'repeat-synthetic-body', SESSION = 'repeat-synthetic-session', CLOCK = 'repeat-synthetic-clock';
const IDENTITY = Object.freeze({ tenantId: 'repeat-tenant', subjectId: 'repeat-subject',
  personaId: 'repeat-persona', relationshipId: 'repeat-relationship' });
const SLOTS = Object.freeze({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null });
const MODULATION = Object.freeze({ explorationTemperature: .5, proactiveThreshold: .5, restBias: .5,
  verbosity: .5, riskAversion: .5 });
const MAX_CALLS = 32;
export type PromptLayout = 'legacy' | 'stable-prefix';
export type RepeatOptions = Readonly<{ directory: string; scenario: ScenarioId; promptLayout?: PromptLayout }>;
export type RoundEvidence = Readonly<{
  round: number; requestId: string; heard: string; scriptedSay: string | null;
  historyBeforeRequest: number; historyAfterRequest: number;
  commit: PerceptualCommitObservation;
  requestBody: string; requestSha256: string; roles: readonly string[];
  countedSameMessages: boolean; perception: ReturnType<typeof perceptionProjection>;
  pair: ReturnType<typeof pairedRequests>;
  receiptDuringRequest: PlaybackRecord | null;
}>;
export type ReceiptTimingSource = Readonly<{
  command: Readonly<{ action: string; nonce: string; textSha256: string; at: number }>;
  playback: PlaybackRecord;
  source: PerceptualDialogue['turns'][number]['record'];
}>;
export type RepeatReport = Readonly<{
  status: 'MECHANICS_COLLECTED'; scenario: ScenarioId; promptLayout: PromptLayout;
  actualModelRequests: 0; scriptedRequests: number;
  modelRepeatReproduction: 'NOT_RUN'; qualityAcceptance: 'NOT_ASSESSED';
  prospectivePairCount: number; prospectiveRequestCount: number;
  counting: 'synthetic UTF-8 bytes / 4, not the real model tokenizer';
  sourceUnchanged: true; rounds: readonly RoundEvidence[];
  /** Derived from the original issued commands, received wires and committed dialogue rows. */
  timingSources?: readonly ReceiptTimingSource[];
}>;

function writeJson(path: string, value: unknown): void {
  writeFileSync(path, JSON.stringify(value, null, 2) + '\n', { encoding: 'utf8', flag: 'wx' });
}
function sourcePins(): Record<string, string> {
  const pins: Record<string, string> = {};
  function walk(directory: string): void {
    for (const entry of readdirSync(directory, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      if (entry.isSymbolicLink()) throw new Error('SOURCE_SYMLINK');
      const path = join(directory, entry.name);
      if (entry.isDirectory()) walk(path);
      else if (entry.isFile() && entry.name.endsWith('.ts'))
        pins[relative(SOURCE_ROOT, path).replaceAll('\\', '/')] = sha256(readFileSync(path));
    }
  }
  walk(join(SOURCE_ROOT, 'src')); walk(join(SOURCE_ROOT, 'research/cognitive-repeat-diagnosis'));
  return pins;
}
async function settled(done: () => boolean): Promise<void> {
  const deadline = performance.now() + 5000;
  while (!done()) {
    if (performance.now() >= deadline) throw new Error('SYNTHETIC_HOST_SETTLEMENT_TIMEOUT');
    await new Promise<void>(resolveDone => setImmediate(resolveDone));
  }
}

/** Runs only frozen synthetic content against actual native owners; the HTTP fetch is a scripted substitute. */
export async function collectRepeatDiagnosis(options: RepeatOptions): Promise<RepeatReport> {
  const scenario = [...REPEAT_SCENARIOS, ...RECEIPT_TIMING_SCENARIOS].find(row => row.id === options.scenario);
  if (!scenario) throw new Error('FROZEN_SCENARIO_REQUIRED');
  const promptLayout = options.promptLayout ?? 'stable-prefix';
  if (promptLayout !== 'legacy' && promptLayout !== 'stable-prefix') throw new Error('PROMPT_LAYOUT');
  const directory = resolve(options.directory);
  mkdirSync(directory);
  writeFileSync(join(directory, 'INDEX.md'),
    'Synthetic-only native repeat diagnosis. Scripted answers exercise SAY; they are not model-repeat evidence.\n'
    + 'Original complete request bodies, own receipts, cuts and diagnostic-only derived pairs are retained.\n'
    + 'No network, model, media, device, real identity or private dialogue is accessed. No deletion/retry.\n',
    { encoding: 'utf8', flag: 'wx' });
  writeJson(join(directory, 'runtime.json'), { node: process.version, versions: process.versions,
    platform: process.platform, arch: process.arch,
    temporaryPaths: { TEMP: process.env.TEMP ?? null, TMP: process.env.TMP ?? null, TMPDIR: process.env.TMPDIR ?? null },
    network: 'SUBSTITUTED_FETCH_ONLY', media: 'NOT_OPENED', realModel: 'NOT_RUN' });
  const before = sourcePins(); writeJson(join(directory, 'source-before.json'), before);
  writeJson(join(directory, 'scenario.json'), { scenario, promptLayout, pairDecode: PAIR_DECODE,
    nativeSeed: 1701, originalBase: '8441f07238e9b5282a5138d0db3f4dc3d6ed8ce4' });
  const cleanup: Array<() => void> = [];
  let host: ReturnType<typeof createAnchoredPublishedMemoryLiveDeliveryHost> | undefined;
  const wires: unknown[] = [], rounds: RoundEvidence[] = [];
  let failure: string | null = null;
  try {
    const edge = createManualLiveChoiceClock(100), wall = createManualLiveChoiceClock(100000);
    const mono = createManualLiveChoiceClock(1000);
    const advance = (seconds: number) => {
      edge.advanceTo(seconds); wall.advanceTo(seconds * 1000); mono.advanceTo(1000 + (seconds - 100) * 1000);
    };
    let seq = 0, roundIndex = -1, duringRequest: (() => PlaybackRecord) | undefined;
    let receiptDuringRequest: PlaybackRecord | null = null;
    const sent: Array<{ command: EffectorCommand; at: number }> = [], counted: string[] = [], bodies: string[] = [];
    mkdirSync(join(directory, 'perception'));
    const owner = createPerceptualCycle({ instanceDirectory: join(directory, 'perception'), journalId: 'repeat-journal',
      body: { body_id: BODY, label: 'Synthetic body' }, clock: edge.read, monotonic: edge.read, observationVersion: 'V2',
      send(command) { sent.push({ command, at: edge.read() }); return 'handed_over'; } });
    cleanup.push(() => owner.close());
    const echo = { iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: ++seq,
      nonce: owner.probe().nonce, clocks: { [CLOCK]: edge.read() } };
    assert.equal(owner.receive(echo).outcome, 'ADMITTED'); wires.push(echo);
    const historyEnd = () => readPerceptualDialogue(owner, { fromHistoryIndex: 0, untilHistoryIndex: null }).untilHistoryIndex;
    const playback = (command: SayCommand, started: number): PlaybackRecord => {
      const units = [...command.text].length;
      const record: PlaybackRecord = { iface: EDGE_IFACE, kind: 'playback', body_id: BODY, session: SESSION, seq: ++seq,
        action: command.action, nonce: command.nonce, played_units: units, total_units: units, complete: true,
        interrupted_by: null, t_start: started,
        t_end: scenario.fixedPlaybackSeconds === undefined ? edge.read() : started + scenario.fixedPlaybackSeconds, clock: CLOCK };
      assert.equal(owner.receive(record).outcome, 'ADMITTED'); wires.push(record); return record;
    };
    const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'),
      authorityId: 'repeat-authority', custodyDomain: 'synthetic-custody' });
    cleanup.push(() => authority.close());
    const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'repeat-vault',
      identity: 'synthetic', storageDomain: 'synthetic-store', authority, keys: generateKeySet() }, MAX_CALLS,
    { clock: { wall: wall.read, monotonic: mono.read } });
    cleanup.push(() => vault.close());
    const scope = vault.store.ensureScope(IDENTITY), run = vault.store.beginRun(vault.store.scope(scope.id));
    const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
      { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
    cleanup.push(() => memory.close());
    const http: RawTextHttpConfig = { endpoint: 'https://repeat.synthetic.invalid/v1/chat/completions',
      model: 'synthetic-repeat-diagnosis', protocol: 'openai-chat-completions', maxTokens: PAIR_DECODE.max_tokens,
      requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off',
        temperature: PAIR_DECODE.temperature, topP: PAIR_DECODE.top_p } };
    const raw = createRawTextHttpPortWithDiagnostics(http, { fetch: async (_input, init) => {
      const body = init?.body; assert.ok(typeof body === 'string');
      assert.equal(bodies.length, roundIndex, 'one original raw call per synthetic opportunity');
      bodies.push(body);
      const callback = duringRequest; duringRequest = undefined;
      if (callback) receiptDuringRequest = callback();
      const current = scenario.rounds[roundIndex]; assert(current);
      const answer = current.say === null
        ? { version: 6, z: DECISION_OPTIONS.map(option => option === 'SILENT' ? 4 : -4), payloads: {} }
        : { version: 6, z: DECISION_OPTIONS.map(option => option === 'SPEAK' ? 4 : -4),
          payloads: { SPEAK: { mode: 'SAY', say: current.say } } };
      return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop',
        message: { role: 'assistant', content: JSON.stringify(answer) } }] }),
      { headers: { 'content-type': 'application/json' } });
    } });
    const worker = createAnchoredLiveChoiceWorker({ vault, raw: raw.port, memory,
      limits: { total: MAX_CALLS, hourly: MAX_CALLS, daily: MAX_CALLS }, clock: mono.read });
    const service = createChatHttpService({ publicOrigin: 'https://repeat.synthetic.invalid',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
      channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' }, clock: { wall: wall.read, monotonic: mono.read } });
    cleanup.push(() => service.owner.close());
    const self = createSubjectSelfModelCore({ identity: { coreId: 'repeat-self', scopeIdentity: IDENTITY,
      primaryLanguage: 'en', facts: [] } });
    const cognitive: CognitiveCycleConfig = { context: { strategy: 'structured', maxInputTokens: 8192,
      maxMessageBytes: 32768, tokenizerId: 'synthetic-byte-quarter',
      countMessages: messages => { const encoded = JSON.stringify(messages); counted.push(encoded);
        return Math.ceil(Buffer.byteLength(encoded, 'utf8') / 4); },
      ...(promptLayout === 'stable-prefix' ? { promptLayout } : {}) },
      self: () => self.context({ kind: 'identity' }), perception: owner.port, decisionWire: 'compact-v6',
      situated: { version: 'situated-v1', channels: { voice: true, text: false },
        declared: ['This is a synthetic request-assembly diagnosis.'] },
      diagnostics: { version: 'V2', maxBytes: 131072 },
      decision: { parameters: { ...MODEL_ONLY_DECISION_POLICY, selection: 'top' }, seed: 1701,
        read: () => ({ modulation: MODULATION, initiative: false }) } };
    host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: IDENTITY, service,
      route: { lease: 'synthetic-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
        decide: true, takeInput: true, express: true },
      contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true,
        choiceUse: true, disclosure: 'BOUND_ROUTE' }, timeoutMs: 5000, clock: mono.read,
      cognitiveCycle: bindCognitiveCycleHttpBudget(cognitive, http) });
    const nativeHost = host;
    let delayed: { command: SayCommand; at: number } | undefined;
    for (const [index, round] of scenario.rounds.entries()) {
      roundIndex = index; advance(100 + 2 * index); receiptDuringRequest = null;
      const heard: HeardRecord = { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY,
        session: SESSION, seq: ++seq, artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic-labels',
        calib: { asr: 'synthetic-calibration' }, t_start: edge.read() - .5, t_end: edge.read(), clock: CLOCK,
        clock_unc: 0, valid_until: null, stage: 'final', segment: index + 1, content: round.heard,
        confidence: .9, alternatives: [], lang: 'en', affect_other: null, events: [], track_id: null,
        speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text',
        self_output: false, raw_ref: null, turn: { endProbability: .99, backchannel: false, event: 'ended' } };
      assert.equal(owner.receive(heard).outcome, 'ADMITTED'); wires.push(heard);
      if (index === 1 && delayed) {
        const prior = delayed; delayed = undefined;
        duringRequest = () => playback(prior.command, prior.at);
      }
      const historyBeforeRequest = historyEnd(), sentBefore = sent.length, requestId = scenario.id + '-round-' + index;
      const result = await nativeHost.considerCognitive({ requestId, selection: nativeHost.select(SLOTS) });
      await settled(() => !nativeHost.snapshot().actualPending);
      assert.equal(result.kind, 'SELECTED', JSON.stringify(result));
      assert.equal(result.kind === 'SELECTED' && result.option, round.say === null ? 'SILENT' : 'SPEAK');
      const commit = readNativePerceptualCommit(owner.port, requestId); assert(commit);
      assert.equal(commit.covers.history[1], historyBeforeRequest, 'late receipts do not move the captured cut');
      assert.equal(bodies.length, index + 1);
      assert.equal(sent.length, scenario.rounds.slice(0, index + 1).filter(r => r.say !== null).length);
      assert.equal(sent.length, sentBefore + (round.say === null ? 0 : 1));
      const dispatched = round.say === null ? null : sent[sentBefore]!;
      if (dispatched !== null) {
        assert(dispatched.command.kind === 'say'); assert.equal(dispatched.command.text, round.say);
      }
      const requestBody = bodies[index]!, request = parseRequest(requestBody), messages = requestMessages(request);
      assert.equal(request.max_tokens, PAIR_DECODE.max_tokens);
      assert.equal(request.temperature, PAIR_DECODE.temperature); assert.equal(request.top_p, PAIR_DECODE.top_p);
      assert.deepEqual(request.chat_template_kwargs, PAIR_DECODE.chat_template_kwargs);
      const countedSameMessages = counted.includes(JSON.stringify(request.messages)); assert(countedSameMessages);
      const row: RoundEvidence = { round: index, requestId, heard: round.heard, scriptedSay: round.say,
        historyBeforeRequest, historyAfterRequest: historyEnd(), commit, requestBody,
        requestSha256: sha256(requestBody), roles: messages.map(message => message.role), countedSameMessages,
        perception: perceptionProjection(messages), pair: pairedRequests(request), receiptDuringRequest };
      rounds.push(row); writeJson(join(directory, 'round-' + String(index).padStart(2, '0') + '.json'), row);
      if (dispatched !== null) {
        assert(dispatched.command.kind === 'say');
        if (index === 0 && scenario.firstPlayback === 'after-next-snapshot')
          delayed = { command: dispatched.command, at: dispatched.at };
        else { advance(edge.read() + .25); playback(dispatched.command, dispatched.at); }
      }
    }
    assert.equal(delayed, undefined); assert.equal(duringRequest, undefined);
    let timingSources: readonly ReceiptTimingSource[] | undefined;
    if (scenario.fixedPlaybackSeconds !== undefined) {
      const dialogue = readPerceptualDialogue(owner, { fromHistoryIndex: 0, untilHistoryIndex: null });
      timingSources = Object.freeze(wires.filter((wire): wire is PlaybackRecord =>
        typeof wire === 'object' && wire !== null && 'kind' in wire && wire.kind === 'playback').map(record => {
        const issued = sent.find(row => row.command.action === record.action);
        assert(issued?.command.kind === 'say'); assert.equal(issued.command.nonce, record.nonce);
        const native = dialogue.turns.filter(turn => turn.record.action === record.action);
        assert.equal(native.length, 1); const source = native[0]!.record;
        assert.equal(source.percept, 'said'); assert.equal(source.sequence, record.seq);
        assert.equal(source.contentSha256, sha256(issued.command.text));
        return Object.freeze({ command: Object.freeze({ action: issued.command.action, nonce: issued.command.nonce,
          textSha256: sha256(issued.command.text), at: issued.at }), playback: record, source });
      }));
    }
    const report: RepeatReport = { status: 'MECHANICS_COLLECTED', scenario: scenario.id, promptLayout,
      actualModelRequests: 0, scriptedRequests: rounds.length, modelRepeatReproduction: 'NOT_RUN',
      qualityAcceptance: 'NOT_ASSESSED', prospectivePairCount: rounds.length, prospectiveRequestCount: 2 * rounds.length,
      counting: 'synthetic UTF-8 bytes / 4, not the real model tokenizer', sourceUnchanged: true, rounds,
      ...(timingSources === undefined ? {} : { timingSources }) };
    const after = sourcePins(); writeJson(join(directory, 'source-after.json'), after); assert.deepEqual(after, before);
    writeJson(join(directory, 'result.json'), report); return report;
  } catch (error) {
    failure = error instanceof Error ? error.message : String(error);
    writeJson(join(directory, 'failure.json'), { status: 'FAILED', error: failure, completedRounds: rounds.length,
      modelRepeatReproduction: 'NOT_RUN', actualModelRequests: 0 });
    throw error;
  } finally {
    const closeErrors: unknown[] = [];
    try {
      if (host) { const nativeHost = host; nativeHost.close(); await settled(() => !nativeHost.snapshot().actualPending); }
    } catch (error) { closeErrors.push(error); }
    for (const close of cleanup.reverse()) {
      try { close(); } catch (error) { closeErrors.push(error); }
    }
    writeJson(join(directory, 'synthetic-wire.json'), wires);
    writeJson(join(directory, 'close.json'), { closed: closeErrors.length === 0, precedingFailure: failure,
      errors: closeErrors.map(error => error instanceof Error ? error.message : String(error)) });
    if (closeErrors.length) throw new AggregateError(closeErrors, 'SYNTHETIC_CLEANUP_FAILED');
  }
}

async function main(): Promise<void> {
  const { values } = parseArgs({ options: { output: { type: 'string' }, layout: { type: 'string', default: 'stable-prefix' },
    suite: { type: 'string', default: 'repeat' } } });
  if (!values.output || (values.layout !== 'legacy' && values.layout !== 'stable-prefix')
    || (values.suite !== 'repeat' && values.suite !== 'receipt-timing'))
    throw new Error('Usage: collect.ts --output NEW_DIRECTORY [--layout stable-prefix|legacy] [--suite repeat|receipt-timing]');
  const output = resolve(values.output); mkdirSync(output);
  writeFileSync(join(output, 'INDEX.md'), 'Frozen synthetic repeat-request collection; actual model evaluation NOT_RUN.\n', { flag: 'wx' });
  const summaries = [];
  for (const scenario of values.suite === 'receipt-timing' ? RECEIPT_TIMING_SCENARIOS : REPEAT_SCENARIOS) {
    const report = await collectRepeatDiagnosis({ directory: join(output, scenario.id), scenario: scenario.id, promptLayout: values.layout });
    summaries.push({ scenario: report.scenario, scriptedRequests: report.scriptedRequests,
      prospectiveRequestCount: report.prospectiveRequestCount, modelRepeatReproduction: report.modelRepeatReproduction });
  }
  writeJson(join(output, 'summary.json'), { actualModelRequests: 0, summaries });
  process.stdout.write(JSON.stringify({ actualModelRequests: 0, summaries }) + '\n');
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url))
  main().catch(error => { console.error(error); process.exitCode = 1; });
