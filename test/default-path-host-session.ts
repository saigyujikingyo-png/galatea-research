// The fixed scripted session for the Host-layer default-path check. Test-only.
//
// Assembly follows test/perceptual-cognitive-native.test.ts: the real perceptual cycle (closed ingress,
// SQLite journal, effector ledgers), the real input driver and the real native V5 Host. Only the model
// (scripted replies) and the physical body (synthetic records and receipts) are synthetic, and both clocks
// are manual. Every optional feature is left at its default: no continuation switch, no diagnostics, no
// recall, no reconstruction, no body choice. A capture of this session is therefore the default path.
import assert from 'node:assert/strict';
import { createHash, randomUUID } from 'node:crypto';
import { mkdirSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import type { TestContext } from 'node:test';
import { generateKeySet } from '../src/anchored-codec.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from '../src/anchored-published-memory-live-choice-host.ts';
import { createChatHttpService } from '../src/chat-http-service.ts';
import { DECISION_OPTIONS } from '../src/cognitive-decision-codec.ts';
import type { DecisionOption } from '../src/cognitive-decision-codec.ts';
import { MODEL_ONLY_DECISION_POLICY, selectDecision } from '../src/cognitive-decision-policy.ts';
import type { DecisionMask } from '../src/cognitive-decision-policy.ts';
import { projectDecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { DecisionV5 } from '../src/cognitive-effector-decision.ts';
import type { CognitiveCycleConfig } from '../src/cognitive-cycle-runtime.ts';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, ReadCommand, SayCommand, WriteCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/live-choice-host.ts';
import { createLinuxMemoryAdmission } from '../src/linux-memory-admission.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import { createPerceptualDriver } from '../src/perceptual-driver.ts';
import { PERCEPTUAL_JOURNAL_FILE } from '../src/perceptual-journal.ts';
import { serializeRawTextRequest } from '../src/raw-text-http.ts';
import type { RawTextPort } from '../src/raw-text-http.ts';
import type { IngressResult } from '../src/sensory-ingress.ts';
import { createSubjectSelfModelCore } from '../src/subject-self-model-core.ts';
import { toPlain } from './default-path-compare.ts';
import type { DefaultPathCapture } from './default-path-compare.ts';
import { emptySlots, scriptedRaw, until, WHO } from './fixtures/text-instance-launcher-child.ts';

export const DEFAULT_PATH_HOST_SESSION = 'default-path-host-session/v1';
/** `sayText` exists only so the test can prove that a one-field change is caught. */
export type DefaultPathHostSessionOptions = Readonly<{ sayText?: string }>;

type RawRequest = Parameters<RawTextPort['generate']>[0];
type Planned = Readonly<{
  label: string; reply: DecisionV5 | null; expected: DecisionOption | null;
  child?: Readonly<{ reply: DecisionV5; expected: DecisionOption }>;
}>;

const modulation = { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 };
const everyOption = Object.fromEntries(DECISION_OPTIONS.map(option => [option, true])) as DecisionMask;
const wire = (option: DecisionOption, payloads: DecisionV5['payloads'] = {}): DecisionV5 => ({
  version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])) as DecisionV5['z'], payloads,
});
const sha256 = (text: string) => createHash('sha256').update(text).digest('hex');
const readChildId = (id: string) => 'read-' + sha256(id).slice(0, 48);
// A fixed serialization of each request, so a change in the wire encoding of a default request is seen
// even though no HTTP is involved at this layer. Model name, limit and recipe are synthetic constants.
const HTTP_SHAPE = Object.freeze({ model: 'default-path-synthetic', maxTokens: 256,
  requestRecipe: Object.freeze({ kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: 0.6, topP: 0.95 }) });

export async function runDefaultPathHostSession(t: TestContext,
  options: DefaultPathHostSessionOptions = {}): Promise<DefaultPathCapture> {
  const root = mkdtempSync(join(tmpdir(), 'default-path-host-'));
  assert(!root.toLowerCase().includes('onedrive'), 'RUNTIME_DATA_MUST_STAY_OUTSIDE_ONEDRIVE');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const model: unknown[] = [], edge: unknown[] = [], sent: EffectorCommand[] = [];

  // Body and perceptual journal: seconds, one manual clock for wall and monotonic time.
  const time = createManualLiveChoiceClock(1000);
  const body = 'default-path-body', session = 'default-path-session', clock = 'default-path-clock';
  const journalDirectory = join(root, 'journal');
  mkdirSync(journalDirectory);
  const perception = createPerceptualCycle({ instanceDirectory: journalDirectory, journalId: 'default-path-journal',
    body: { body_id: body, label: 'synthetic body' }, clock: time.read, monotonic: time.read,
    send: (command: EffectorCommand) => {
      edge.push(toPlain({ frame: 'command', command })); sent.push(command); return 'handed_over' as const;
    } });

  // Native Host, as in the existing Host-layer tests. Milliseconds, separate manual wall and monotonic clocks.
  const wall = createManualLiveChoiceClock(100_000), mono = createManualLiveChoiceClock(1000), maxCalls = 16;
  const authority = LocalSqliteAuthority.create({ directory: join(root, 'authority'),
    authorityId: 'default-path-authority', custodyDomain: 'default-path-custody' });
  const vault = AnchoredVault.create({ directory: join(root, 'vault'), vaultId: 'default-path-vault', identity: 'default-path-instance',
    storageDomain: 'default-path-payload', authority, keys: generateKeySet() }, maxCalls, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(WHO), run = store.beginRun(store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n' });
  const script = scriptedRaw();
  const raw: RawTextPort = Object.freeze({
    generate(request: RawRequest): Promise<string> {
      const httpBody = serializeRawTextRequest({ ...HTTP_SHAPE, messages: request.messages,
        ...(request.responseFormat === undefined ? {} : { responseFormat: request.responseFormat }) });
      model.push(toPlain({ fields: Object.keys(request).sort(), requestId: request.requestId, messages: request.messages,
        responseFormat: request.responseFormat ?? null, effort: request.effort ?? null,
        httpBody: { bytes: Buffer.byteLength(httpBody, 'utf8'), sha256: sha256(httpBody) } }));
      return script.raw.generate(request); // the original synthetic promise
    },
  });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory,
    limits: { total: maxCalls, hourly: maxCalls, daily: maxCalls }, clock: mono.read });
  const service = createChatHttpService({ publicOrigin: 'https://default-path.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'default-path-self', scopeIdentity: WHO, primaryLanguage: 'en', facts: [] } });
  const config: CognitiveCycleConfig = {
    context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-message-counter-only', countMessages: messages => messages.length },
    self: () => self.context({ kind: 'identity' }), perception: perception.port,
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, read: () => ({ modulation, initiative: false }) } };
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity: WHO, service,
    route: { lease: 'default-path-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
      decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 5000, clock: mono.read, cognitiveCycle: config });

  // The native policy samples from a seed derived from the request id, so a random id occasionally picks
  // REST or SILENT instead of the scripted option (about 7 in 10,000). The driver's own UUID is kept when
  // it follows the script and is redrawn otherwise; the selected option is asserted after every opportunity.
  const pick = (id: string, decision: DecisionV5): DecisionOption | null => {
    const seed = createHash('sha256').update(JSON.stringify([11, run, id])).digest().readUInt32BE(0);
    return selectDecision({ decision: projectDecisionV5(decision), mask: everyOption, modulation, initiative: false,
      seed, parameters: MODEL_ONLY_DECISION_POLICY }).selected?.option ?? null;
  };
  const follows = (id: string, planned: Planned): boolean => planned.reply === null
    || (pick(id, planned.reply) === planned.expected
      && (planned.child === undefined || pick(readChildId(id), planned.child.reply) === planned.child.expected));
  const plan: Planned[] = [], rootIds: string[] = [];
  const results: Awaited<ReturnType<typeof host.considerCognitive>>[] = [], errors: unknown[] = [];
  let hostCalls = 0;
  const driver = createPerceptualDriver({ perception,
    host: { considerCognitive: request => {
      const planned = plan[hostCalls++];
      assert(planned, 'UNPLANNED_OPPORTUNITY');
      let requestId = request.requestId;
      for (let attempt = 0; !follows(requestId, planned); attempt++) {
        assert(attempt < 4096, 'SCRIPTED_OPTION_NOT_REACHABLE: ' + planned.label);
        requestId = randomUUID();
      }
      rootIds.push(requestId);
      return host.considerCognitive({ ...request, requestId });
    } },
    select: () => host.select(emptySlots()), close: () => host.close() },
    { onResult: (_id, result) => { results.push(result); }, onError: error => { errors.push(error); } });
  let closed = false;
  const closeAll = async () => {
    if (closed) return; closed = true;
    await driver.close(); service.owner.close(); memory.close(); vault.close(); authority.close();
  };
  t.after(closeAll);

  // Synthetic body records, shaped as in the contract examples used by the existing Host-layer tests.
  let sequence = 0;
  const ref = () => ({ iface: EDGE_IFACE, body_id: body, session, seq: ++sequence });
  const admit = (record: unknown, salient: IngressResult['salient'] = null): void => {
    const result = driver.receive(record);
    assert.equal(result.outcome, 'ADMITTED', 'SYNTHETIC_RECORD_REFUSED: ' + result.code);
    assert.equal(result.salient, salient);
  };
  const heard = (content: string, segment: number): HeardRecord => ({ ...ref(), kind: 'observed', sense: 'mic',
    artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic-labels', calib: { asr: 'synthetic-calibration' },
    t_start: 99, t_end: 100, clock, clock_unc: 0, valid_until: null, stage: 'final', segment,
    content, confidence: .7, alternatives: [{ content: 'blue trial', confidence: .2 }],
    lang: 'en', affect_other: null, events: [], track_id: 'opaque-speaker-track',
    speaker_hyp: { label: 'not-an-identity', confidence: .6 }, addressed: { value: 'to_her', confidence: .9 },
    retain: 'text', self_output: false, raw_ref: null,
    turn: { endProbability: .8, backchannel: false, event: 'ended' } });
  const settle = async (): Promise<void> => { await driver.idle(); await until(() => !host.snapshot().actualPending); };
  const opportunity = (planned: Planned): void => { plan.push(planned); };
  const selected = (index: number, option: DecisionOption): typeof results[number] => {
    const result = results[index];
    assert(result, 'OPPORTUNITY_DID_NOT_RETURN: ' + index);
    assert.equal(result.kind, 'SELECTED', 'OPPORTUNITY_NOT_SELECTED: ' + index);
    assert.equal(result.kind === 'SELECTED' && result.option, option, 'SCRIPTED_OPTION_NOT_SELECTED: ' + index);
    return result;
  };

  try {
    // 0. Link: the probe is a frame to the body; its echo admits the session.
    const probe = driver.probe();
    edge.push(toPlain({ frame: 'probe', probe }));
    admit({ ...ref(), kind: 'link_echo', nonce: probe.nonce, clocks: { [clock]: 100 } });

    // 1. Speech heard; she stays silent.
    const silent = wire('SILENT');
    opportunity({ label: 'heard-silent', reply: silent, expected: 'SILENT' });
    script.answer(JSON.stringify(silent));
    admit(heard('blue triangle', 1), 'heard');
    await settle();
    selected(0, 'SILENT'); assert.equal(sent.length, 0);

    // 2. A text arrives; she reads it, then says and writes different things in the same opportunity.
    const read = wire('ACT', { ACT: { action: 'READ', item: '1' } });
    const speak = wire('SPEAK', { SPEAK: { mode: 'BOTH', say: options.sayText ?? 'Hi there', write: 'The answer is seven.',
      prosody: { rate: -.2, energy: .3 }, priority: 'normal' } });
    opportunity({ label: 'arrival-read-speak', reply: read, expected: 'ACT', child: { reply: speak, expected: 'SPEAK' } });
    script.answer(JSON.stringify(read)); script.answer(JSON.stringify(speak));
    admit({ ...ref(), kind: 'text_arrival', device: 'chat', item: 'opaque-message-id',
      sender_label: 'Reader', t_arrival: 100, clock, size: 'short' }, 'arrival');
    await until(() => sent.length === 1);
    const reading = sent[0] as ReadCommand;
    assert.equal(reading.kind, 'read');
    time.advanceTo(1001);
    admit({ ...ref(), kind: 'read_result', action: reading.action, nonce: reading.nonce,
      device: reading.device, item: reading.item, sender_label: 'Reader', text: 'violet-read-seven',
      from: reading.from, upto: reading.from + 17, total: reading.from + 17, complete: true, read_s: 1,
      interrupted_by: null, t_start: 100, t_end: 101, clock }, 'read');
    await settle();
    const second = selected(1, 'ACT');
    assert.equal(second.readContinuation?.status, 'COMPLETED');
    const continued = second.readContinuation?.result;
    assert.equal(continued?.kind === 'SELECTED' && continued.option, 'SPEAK');
    assert.deepEqual(sent.map(command => command.kind), ['read', 'say', 'write']);
    const say = sent[1] as SayCommand, write = sent[2] as WriteCommand;
    // The body reports what really happened: speech interrupted after two units, the text delivered.
    admit({ ...ref(), kind: 'playback', action: say.action, nonce: say.nonce, played_units: 2,
      total_units: [...say.text].length, complete: false, interrupted_by: 'speech_to_her', t_start: 100, t_end: 101, clock });
    for (const [state, delivery] of [['handed_over', 'UNKNOWN'], ['sent', 'UNKNOWN'], ['sent', 'CLIENT_REPORTED_RECEIVED']] as const) {
      admit({ ...ref(), kind: 'write_receipt', action: write.action, nonce: write.nonce,
        state, delivery, why: null, typing_s: 1, t: 101, clock });
    }

    // 3. More speech; she rests. Her own actual output is part of this moment.
    const rest = wire('REST');
    opportunity({ label: 'heard-rest', reply: rest, expected: 'REST' });
    script.answer(JSON.stringify(rest));
    admit(heard('SYNTHETIC_INPUT_B', 2), 'heard');
    await settle();
    selected(2, 'REST');

    // 4. While one opportunity is still open, two more inputs arrive. They become exactly one later
    //    opportunity, in which she asks a spoken question.
    const ask = wire('ASK', { ASK: { mode: 'SAY', say: 'Is the synthetic triangle blue?', purpose: 'clarify_input' } });
    opportunity({ label: 'heard-held-silent', reply: silent, expected: 'SILENT' });
    opportunity({ label: 'merged-ask', reply: ask, expected: 'ASK' });
    const calls = script.calls.length, hold = script.hold(JSON.stringify(silent));
    script.answer(JSON.stringify(ask));
    admit(heard('SYNTHETIC_INPUT_C', 3), 'heard');
    await until(() => script.calls.length === calls + 1);
    admit(heard('SYNTHETIC_INPUT_D', 4), 'heard'); admit(heard('SYNTHETIC_INPUT_E', 5), 'heard');
    hold.release();
    await settle();
    selected(3, 'SILENT'); selected(4, 'ASK');
    assert.equal(results.length, 5, 'INPUTS_WHILE_BUSY_MUST_MERGE_INTO_ONE_OPPORTUNITY');
    assert.deepEqual(sent.map(command => command.kind), ['read', 'say', 'write', 'say']);
    const question = sent[3] as SayCommand;
    admit({ ...ref(), kind: 'playback', action: question.action, nonce: question.nonce,
      played_units: [...question.text].length, total_units: [...question.text].length, complete: true,
      interrupted_by: null, t_start: 101, t_end: 102, clock });

    // 5. A reply that is not a valid decision: one request, no retry, nothing sent to the body.
    opportunity({ label: 'invalid-reply', reply: null, expected: null });
    script.answer(JSON.stringify(silent).slice(0, -1) + ',"payloads":{}}');
    admit(heard('SYNTHETIC_INPUT_F', 6), 'heard');
    await settle();
    assert.equal(results[5]?.kind, 'UNKNOWN'); assert.equal(sent.length, 4);

    // 6. A private note with the continuation switch at its default.
    const think = wire('THINK', { THINK: { note: 'synthetic default-path note' } });
    opportunity({ label: 'heard-think', reply: think, expected: 'THINK' });
    script.answer(JSON.stringify(think));
    admit(heard('SYNTHETIC_INPUT_G', 7), 'heard');
    await settle();
    selected(6, 'THINK');

    assert.deepEqual(errors, []); assert.equal(hostCalls, plan.length); assert.equal(sent.length, 4);
    assert.equal(model.length, 8, 'EIGHT_MODEL_REQUESTS_EXPECTED');

    // Persistent side effects. Receipts are read before the vault closes, the journal after its owner closed.
    const receipts: unknown[] = [toPlain({ reserved: vault.reserved })];
    rootIds.forEach((id, index) => {
      receipts.push(toPlain({ requestId: id, receipt: vault.requestReceipt(id) }));
      if (plan[index]!.child !== undefined) {
        receipts.push(toPlain({ requestId: readChildId(id), receipt: vault.requestReceipt(readChildId(id)) }));
      }
    });
    await closeAll();
    const journal: unknown[] = [];
    const database = new DatabaseSync(join(journalDirectory, PERCEPTUAL_JOURNAL_FILE), { readOnly: true });
    try {
      journal.push(toPlain({ table: 'perceptual_metadata',
        rows: database.prepare('SELECT id, version, journal_id, body_id, event_count, payload_bytes, head FROM perceptual_metadata ORDER BY id').all() }));
      for (const row of database.prepare('SELECT sequence, stream, payload, previous_digest, digest FROM perceptual_events ORDER BY sequence').all()) {
        journal.push(toPlain(row));
      }
    } finally { database.close(); }
    return Object.freeze({ model, edge, journal, receipts });
  } finally { await closeAll(); }
}
