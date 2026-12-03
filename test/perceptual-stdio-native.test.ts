import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { StringDecoder } from 'node:string_decoder';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EdgeRecord, EffectorCommand, HeardRecord, LinkProbe, ReadCommand } from '../src/edge-percept-contract.ts';
import type { PerceptualDispatch } from '../src/perceptual-cycle-port.ts';
import type { RawTextMessage } from '../src/raw-text-http.ts';

// Real cold Node CLI -> runPerceptualStdio -> driver -> original anchored Host/PWS/Store,
// cognitive runtime/V5 and the same original perception. Only RawText and the physical
// edge are synthetic. No fake considerCognitive, legacy ENTER, model or device evidence.
const BODY = 'native-stdio-body', SESSION = 'native-stdio-session', CLOCK = 'native-stdio-clock';
const ITEM = 'opaque-native-stdio-item', READ_BODY = 'violet-stdio-read-once';
const SAY = 'Hi there', WRITE = 'Different written text.';
// Frozen before execution: legal native REST/SILENT stays in the evidence. At most
// seven new heard opportunities seek coverage; the eighth is reserved for its context.
// Missing coverage at this bound FAILS. Never change RNG/policy/IDs or replay UNKNOWN.
const MAX_HEARD = 8;
type Result = {
  kind?: string; code?: string | null; option?: string | null; outcome?: string; salient?: string | null;
  perception?: PerceptualDispatch | null; readContinuation?: { status: string; result: Result | null } | null;
};
type Wire = { type: string; requestId?: string; result?: Result; probe?: LinkProbe; command?: EffectorCommand;
  code?: string | null; reason?: string };
type Audit = {
  initialState: string; selections: number; reserved: number;
  calls: Array<{ requestId: string; messages: RawTextMessage[]; gate: boolean; phase: string }>;
  commands: Array<{ requestId: string; kind: string; action: string; handover: string }>;
  receipts: Array<{ requestId: string; receipt: { state: string; reserved: boolean; deliveryId: string | null } | null }>;
  beforeClose: { state: string; actualPending: boolean; logicalPending: boolean };
  afterClose: { state: string; actualPending: boolean; logicalPending: boolean };
};
type Percept = { now: { heard?: Array<{ heard: string }>; unread?: Array<{ item: string }>;
  read?: Array<{ read: string; complete: boolean }>; your_output?: Array<{ you_said?: string;
    unsaid?: string; you_wrote?: string; state?: string; delivery?: string }> }; earlier: unknown[] };
const childId = (id: string) => 'read-' + createHash('sha256').update(id).digest('hex').slice(0, 48);

function heard(seq: number, number: number, edgeNow: number): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic-asr' }, label_ns: 'synthetic', calib: { asr: 'synthetic' },
    t_start: edgeNow - 1, t_end: edgeNow, clock: CLOCK, clock_unc: 0, valid_until: null,
    stage: 'final', segment: seq, content: 'fresh synthetic hearing ' + number, confidence: .8, alternatives: [],
    lang: 'en', affect_other: null, events: [], track_id: null, speaker_hyp: null,
    addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null };
}
function arrival(seq: number): EdgeRecord {
  return { iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY, session: SESSION, seq,
    device: 'chat', item: ITEM, sender_label: 'Reader', t_arrival: 100, clock: CLOCK, size: 'short' };
}
function readResult(command: ReadCommand, seq: number): EdgeRecord {
  const units = Array.from(READ_BODY).length;
  return { iface: EDGE_IFACE, kind: 'read_result', body_id: BODY, session: SESSION, seq,
    action: command.action, nonce: command.nonce, device: command.device, item: command.item, sender_label: 'Reader',
    text: READ_BODY, from: command.from, upto: command.from + units, total: command.from + units, complete: true,
    read_s: 1, interrupted_by: null, t_start: 100, t_end: 101, clock: CLOCK };
}
function percept(call: Audit['calls'][number]): Percept {
  for (const message of call.messages) {
    if (message.role !== 'user') continue;
    assert.ok(typeof message.content === 'string');
    let value: unknown;
    try { value = JSON.parse(message.content); } catch { continue; }
    if (value !== null && typeof value === 'object' && 'now' in value && 'earlier' in value) return value as Percept;
  }
  assert.fail('ORIGINAL_PERCEPTUAL_CONTEXT_NOT_FOUND');
}
function selected(result: Result | undefined): asserts result is Result & { kind: 'SELECTED'; option: string } {
  assert(result); assert.equal(result.kind, 'SELECTED', 'NATIVE_FAILURE_IS_NOT_REPLAYABLE: ' + JSON.stringify(result));
  assert.equal(typeof result.option, 'string');
  for (const command of result.perception?.commands ?? []) assert.equal(command.state, 'HANDED_OVER');
}
function quiet(result: Result | undefined) {
  selected(result); assert(['REST', 'SILENT'].includes(result.option));
  assert.equal(result.perception?.commands.length ?? 0, 0);
  assert.equal(result.readContinuation ?? null, null);
}
async function within<T>(pending: Promise<T>, label: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([pending, new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error(label)), 20_000);
    })]);
  } finally { if (timer !== undefined) clearTimeout(timer); }
}

function peer(t: TestContext) {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-stdio-native-'));
  assert(!directory.toLowerCase().includes('onedrive'), 'RUNTIME_DATA_MUST_STAY_OUTSIDE_ONEDRIVE');
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  mkdirSync(join(directory, 'journal'), { mode: 0o700 });
  const config = join(directory, 'synthetic-native-bindings.mjs');
  const source = (name: string) => JSON.stringify(new URL('../src/' + name + '.ts', import.meta.url).href);
  // This trusted, operator-selected factory owns every native object and original
  // permission. Its keys are generated in child RAM, never in edge JSON or evidence.
  writeFileSync(config, `
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { generateKeySet } from ${source('anchored-codec')};
import { AnchoredVault } from ${source('anchored-vault')};
import { createAnchoredLiveChoiceWorker, createAnchoredPublishedMemoryLiveDeliveryHost } from ${source('anchored-published-memory-live-choice-host')};
import { createChatHttpService } from ${source('chat-http-service')};
import { DECISION_OPTIONS } from ${source('cognitive-decision-codec')};
import { MODEL_ONLY_DECISION_POLICY } from ${source('cognitive-decision-policy')};
import { createPerceptualCycle } from ${source('perceptual-cycle')};
import { createManualLiveChoiceClock } from ${source('passive-time')};
import { createSubjectSelfModelCore } from ${source('subject-self-model-core')};
import { createLinuxMemoryAdmission } from ${source('linux-memory-admission')};
import { LocalSqliteAuthority } from ${source('local-sqlite-authority')};
export function createBindings({ send }) {
  const directory = fileURLToPath(new URL('.', import.meta.url));
  const identity = { tenantId: 'synthetic-native-stdio', subjectId: 'synthetic-subject',
    personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' };
  const wall = createManualLiveChoiceClock(100000), mono = createManualLiveChoiceClock(1000);
  const authority = LocalSqliteAuthority.create({ directory: join(directory, 'authority'),
    authorityId: 'native-stdio-authority', custodyDomain: 'native-stdio-custody' });
  const vault = AnchoredVault.create({ directory: join(directory, 'vault'), vaultId: 'native-stdio-vault',
    identity: 'synthetic-native-stdio', storageDomain: 'native-stdio-payload', authority, keys: generateKeySet() },
    16, { clock: { wall: wall.read, monotonic: mono.read } });
  const store = vault.store, scope = store.ensureScope(identity), run = store.beginRun(store.scope(scope.id));
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 },
    { platform: 'linux', clock: mono.read, readMeminfo: () => 'MemTotal: 8388608 kB\\nMemAvailable: 4194304 kB\\n' });
  const calls = [], commands = [];
  let selections = 0, currentRawId = '', phase = 'read';
  const wire = option => ({ version: 5, z: Object.fromEntries(DECISION_OPTIONS.map(o => [o, o === option ? 4 : -4])),
    payloads: option === 'ACT' ? { ACT: { action: 'READ', item: '1' } }
      : option === 'SPEAK' ? { SPEAK: { mode: 'BOTH', say: ${JSON.stringify(SAY)}, write: ${JSON.stringify(WRITE)},
        lang: 'en', prosody: { rate: -.2, energy: .3 }, priority: 'normal' } } : {} });
  const raw = Object.freeze({ generate(request) {
    const gate = request.validateBeforeSend() === true;
    calls.push({ requestId: request.requestId, messages: request.messages, gate, phase });
    currentRawId = request.requestId;
    if (!gate) return Object.freeze(Promise.reject(new Error('SYNTHETIC_SEND_REFUSED')));
    return Object.freeze(Promise.resolve(JSON.stringify(wire(phase === 'read' ? 'ACT' : phase === 'speak' ? 'SPEAK' : 'SILENT'))));
  } });
  const worker = createAnchoredLiveChoiceWorker({ vault, raw, memory,
    limits: { total: 16, hourly: 16, daily: 16 }, clock: mono.read });
  // Seconds for the edge; Host/vault clocks above are milliseconds. These original
  // registered manual readers only advance as the synthetic edge performs work.
  const edgeTime = createManualLiveChoiceClock(1000);
  const perception = createPerceptualCycle({ instanceDirectory: join(directory, 'journal'), journalId: 'native-stdio-journal',
    body: { body_id: ${JSON.stringify(BODY)}, label: 'Synthetic body' }, clock: edgeTime.read, monotonic: edgeTime.read,
    send(command) {
      const handover = send(command);
      commands.push({ requestId: currentRawId, kind: command.kind, action: command.action, handover });
      if (handover === 'handed_over') {
        if (command.kind === 'read') { phase = 'speak'; edgeTime.advanceTo(1001); }
        else { phase = 'quiet'; edgeTime.advanceTo(1002); }
      }
      return handover;
    } });
  const service = createChatHttpService({ publicOrigin: 'https://native-stdio.synthetic.invalid',
    sender: { id: 'synthetic-sender', displayName: 'Synthetic sender' },
    channel: { id: 'synthetic-channel', displayName: 'Synthetic channel' },
    clock: { wall: wall.read, monotonic: mono.read } });
  const self = createSubjectSelfModelCore({ identity: { coreId: 'native-stdio-self', scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
  const host = createAnchoredPublishedMemoryLiveDeliveryHost({ worker, run, identity, service,
    route: { lease: 'native-stdio-route', senderId: 'synthetic-sender', channelId: 'synthetic-channel',
      decide: true, takeInput: true, express: true },
    contextGrant: { purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE', refs: [], read: true, choiceUse: true, disclosure: 'BOUND_ROUTE' },
    timeoutMs: 15000, clock: mono.read,
    cognitiveCycle: { context: { strategy: 'structured', maxInputTokens: 8192, maxMessageBytes: 32768,
      tokenizerId: 'synthetic-message-counter-only', countMessages: messages => messages.length },
      self: () => self.context({ kind: 'identity' }), perception: perception.port,
      decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11,
        read: () => ({ modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 }, initiative: false }) } } });
  const initialState = host.snapshot().state;
  return { perception, host,
    select() { selections++; return host.select({ goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null }); },
    close() {
      const beforeClose = host.snapshot(), reserved = vault.reserved;
      const receipts = calls.map(call => ({ requestId: call.requestId, receipt: vault.requestReceipt(call.requestId) }));
      host.close();
      writeFileSync(join(directory, 'native-audit.json'), JSON.stringify({ initialState, selections, calls, commands,
        reserved, receipts, beforeClose, afterClose: host.snapshot() }) + '\\n', 'utf8');
      service.owner.close(); memory.close(); vault.close(); authority.close();
    } };
}
`, 'utf8');
  const child = spawn(process.execPath, [fileURLToPath(new URL('../scripts/perceptual-stdio.ts', import.meta.url)), '--config', config],
    { cwd: directory, env: { ...process.env, TEMP: directory, TMP: directory, TMPDIR: directory },
      stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
  const messages: Wire[] = [], inputs: EdgeRecord[] = [], listeners = new Set<() => void>(), decoder = new StringDecoder('utf8');
  let stdout = '', stderr = '', pending = '', parseFailure = false, closed = false;
  child.stdin.on('error', () => { /* retained exit/stderr is authoritative for child failure */ });
  child.stdout.on('data', (bytes: Buffer) => {
    const decoded = decoder.write(bytes); stdout += decoded; pending += decoded;
    for (;;) {
      const end = pending.indexOf('\n'); if (end < 0) break;
      const line = pending.slice(0, end); pending = pending.slice(end + 1);
      try { messages.push(JSON.parse(line) as Wire); } catch { parseFailure = true; }
    }
    for (const notify of listeners) notify();
  });
  child.stderr.on('data', (bytes: Buffer) => { stderr += bytes.toString('utf8'); });
  const exited = new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolve, reject) => {
    child.once('error', reject);
    child.once('close', (code, signal) => {
      closed = true;
      try {
        const tail = decoder.end(); stdout += tail; pending += tail;
        writeFileSync(join(directory, 'child-input.ndjson'), inputs.map(value => JSON.stringify(value) + '\n').join(''), 'utf8');
        writeFileSync(join(directory, 'child-stdout.ndjson'), stdout, 'utf8');
        writeFileSync(join(directory, 'child-stderr.txt'), stderr, 'utf8');
        writeFileSync(join(directory, 'child-exit.json'), JSON.stringify({ pid: child.pid ?? null, code, signal }) + '\n', 'utf8');
        resolve({ code, signal });
      } catch (error) { reject(error); }
      for (const notify of listeners) notify();
    });
  });
  function waitFor(predicate: (message: Wire) => boolean, from = 0): Promise<Wire> {
    let inspect!: () => void;
    const promise = new Promise<Wire>((resolve, reject) => {
      inspect = () => {
        const fault = messages.find(m => m.type === 'error');
        const found = messages.slice(from).find(predicate);
        if (fault) reject(new Error('NATIVE_STDIO_ERROR: ' + JSON.stringify(fault)));
        else if (parseFailure) reject(new Error('NON_JSON_STDOUT'));
        else if (found) resolve(found);
        else if (closed) reject(new Error('CHILD_CLOSED_WITHOUT_EXPECTED_RECEIPT: ' + directory));
      };
      listeners.add(inspect); inspect();
    });
    return within(promise, 'NATIVE_STDIO_RECEIPT_TIMEOUT: ' + directory).finally(() => listeners.delete(inspect));
  }
  t.after(async () => {
    // Only this spawned child's stdin is closed, with no PID or process-tree kill.
    if (!closed) child.stdin.end();
    await within(exited, 'OWNED_NATIVE_CHILD_DID_NOT_CLOSE: ' + directory);
    assert.equal(parseFailure, false); assert.equal(pending, '');
  });
  return { directory, messages, inputs, waitFor,
    send(record: EdgeRecord) { inputs.push(record); child.stdin.write(JSON.stringify(record) + '\n'); },
    async end() { child.stdin.end(); return within(exited, 'NATIVE_CHILD_EOF_TIMEOUT'); },
    audit: () => JSON.parse(readFileSync(join(directory, 'native-audit.json'), 'utf8')) as Audit,
  };
}
type Peer = ReturnType<typeof peer>;
async function connect(p: Peer) {
  const probe = (await p.waitFor(m => m.type === 'probe')).probe!;
  const from = p.messages.length;
  p.send({ iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 0,
    nonce: probe.nonce, clocks: { [CLOCK]: 100 } });
  const ingress = await p.waitFor(m => m.type === 'ingress', from);
  assert.equal(ingress.result?.outcome, 'ADMITTED'); assert.equal(ingress.result?.salient, null);
  assert.equal(p.messages.filter(m => m.type === 'result').length, 0);
}
function checkAudit(p: Peer, ids: string[]) {
  const audit = p.audit();
  assert.equal(audit.initialState, 'AWAY'); assert.equal(audit.afterClose.state, 'CLOSED');
  assert.equal(audit.beforeClose.actualPending, false); assert.equal(audit.beforeClose.logicalPending, false);
  assert.equal(audit.reserved, ids.length); assert.equal(audit.calls.length, ids.length);
  assert.equal(new Set(ids).size, ids.length); assert.deepEqual(audit.calls.map(c => c.requestId).sort(), [...ids].sort());
  assert.equal(audit.selections, p.messages.filter(m => m.type === 'result').length);
  assert(audit.calls.every(c => c.gate)); assert.equal(audit.receipts.length, ids.length);
  assert(audit.commands.every(c => c.handover === 'handed_over'));
  for (const { requestId, receipt } of audit.receipts) {
    assert(receipt); assert.equal(receipt.reserved, true);
    // Original request once and physical edge delivery remain different protocols.
    const output = audit.commands.some(c => c.requestId === requestId);
    assert.equal(receipt.state, output ? 'unknown' : 'completed_no_output');
    if (output) assert.equal(typeof receipt.deliveryId, 'string'); else assert.equal(receipt.deliveryId, null);
  }
  assert(p.messages.some(m => m.type === 'closed' && m.reason === 'EOF' && m.code === null));
  assert(p.messages.filter(m => m.type === 'ingress').every(m => m.result?.outcome === 'ADMITTED'));
  return audit;
}

test('cold native CLI performs one READ continuation and carries actual SAY/WRITE receipts into fresh hearing', { timeout: 60_000 }, async t => {
  const p = peer(t); await connect(p);
  let seq = 1, heardCount = 0, edgeNow = 100, readReceipts = 0;
  let readParent: string | null = null;
  const outerIds: string[] = [];
  async function opportunity(input: EdgeRecord) {
    const from = p.messages.length; p.send(input);
    const first = await p.waitFor(m => m.type === 'result' || m.command?.kind === 'read', from);
    if (first.command?.kind === 'read') {
      assert.equal(readReceipts, 0, 'A_SECOND_READ_IS_NOT_AN_AUTOMATIC_RETRY');
      const command = first.command;
      assert.equal(command.body_id, BODY); assert.equal(command.session, SESSION); assert.equal(command.item, ITEM);
      assert.equal(command.from, 0);
      readReceipts++; edgeNow = 101; p.send(readResult(command, seq++));
    }
    const frame = first.type === 'result' ? first : await p.waitFor(m => m.type === 'result', from);
    selected(frame.result); assert(frame.requestId); outerIds.push(frame.requestId);
    const continuation = frame.result.readContinuation;
    if (continuation) {
      assert.equal(readParent, null); assert.equal(frame.result.option, 'ACT');
      assert.equal(continuation.status, 'COMPLETED'); selected(continuation.result ?? undefined);
      assert(['SPEAK', 'REST', 'SILENT'].includes(continuation.result!.option!));
      assert.equal(continuation.result!.readContinuation ?? null, null);
      readParent = frame.requestId;
    } else assert(['SPEAK', 'REST', 'SILENT'].includes(frame.result.option));
    return frame;
  }
  await opportunity(arrival(seq++));
  const outputs = () => p.messages.flatMap(m => m.command?.kind === 'say' || m.command?.kind === 'write' ? [m.command] : []);
  while (outputs().length === 0 && heardCount < MAX_HEARD - 1) {
    heardCount++; await opportunity(heard(seq++, heardCount, edgeNow));
  }
  assert.equal(readReceipts, 1, 'READ_NOT_COVERED_WITHIN_FROZEN_EXTERNAL_OPPORTUNITIES'); assert(readParent);
  const commands = outputs(), say = commands.find(c => c.kind === 'say'), write = commands.find(c => c.kind === 'write');
  assert(say && write, 'BOTH_NOT_COVERED_WITHIN_FROZEN_EXTERNAL_OPPORTUNITIES'); assert.equal(commands.length, 2);
  assert.equal(say.text, SAY); assert.equal(write.text, WRITE); assert.notEqual(say.action, write.action); assert.notEqual(say.nonce, write.nonce);
  assert.equal(say.lang, 'en'); assert.deepEqual(say.prosody, { rate: -.2, energy: .3 }); assert.equal(say.priority, 'normal');
  for (const command of commands) { assert.equal(command.body_id, BODY); assert.equal(command.session, SESSION); }
  const receiptStart = p.messages.length;
  p.send({ iface: EDGE_IFACE, kind: 'playback', body_id: BODY, session: SESSION, seq: seq++,
    action: say.action, nonce: say.nonce, played_units: 2, total_units: Array.from(SAY).length,
    complete: false, interrupted_by: 'speech_to_her', t_start: 101, t_end: 102, clock: CLOCK });
  for (const [state, delivery] of [['handed_over', 'UNKNOWN'], ['sent', 'UNKNOWN'], ['sent', 'CLIENT_REPORTED_RECEIVED']] as const)
    p.send({ iface: EDGE_IFACE, kind: 'write_receipt', body_id: BODY, session: SESSION, seq: seq++,
      action: write.action, nonce: write.nonce, state, delivery, why: null, typing_s: 1, t: 102, clock: CLOCK });
  await p.waitFor(m => m.type === 'ingress' && p.messages.slice(receiptStart).filter(row => row.type === 'ingress').length === 4, receiptStart);
  assert.equal(p.messages.filter(m => m.type === 'result').length, outerIds.length, 'RECEIPTS_ARE_NOT_NEW_OPPORTUNITIES');
  heardCount++; assert(heardCount <= MAX_HEARD); edgeNow = 102;
  const final = await opportunity(heard(seq++, heardCount, edgeNow)); quiet(final.result);
  assert.deepEqual(await p.end(), { code: 0, signal: null });
  const expectedChild = childId(readParent), audit = checkAudit(p, [...outerIds, expectedChild]);
  assert.equal(audit.beforeClose.state, 'PARTICIPATING');
  assert.equal(audit.commands.length, 3); assert.deepEqual(audit.commands.map(c => c.kind), ['read', 'say', 'write']);
  assert.equal(audit.commands[0]!.requestId, readParent);
  assert.equal(audit.commands[1]!.requestId, audit.commands[2]!.requestId);
  assert.equal(p.messages.filter(m => m.type === 'result').length, outerIds.length);
  assert.equal(p.messages.filter(m => m.result?.readContinuation).length, 1);
  const beforeRead = audit.calls.find(c => c.requestId === readParent)!, continuation = audit.calls.find(c => c.requestId === expectedChild)!;
  assert.equal(audit.calls.indexOf(continuation), audit.calls.indexOf(beforeRead) + 1);
  assert.equal(beforeRead.phase, 'read'); assert.equal(continuation.phase, 'speak');
  assert.deepEqual(percept(beforeRead).now.unread?.map(item => item.item), ['1']);
  assert(!JSON.stringify(beforeRead.messages).includes(READ_BODY));
  assert.deepEqual(percept(continuation).now.read?.map(item => [item.read, item.complete]), [[READ_BODY, true]]);
  assert.equal(percept(continuation).now.your_output, undefined, 'READ_CONTINUATION_PRECEDES_OUTPUT_RECEIPTS');
  assert.equal(audit.calls.filter(c => c.requestId === expectedChild).length, 1);
  const next = percept(audit.calls.find(c => c.requestId === final.requestId)!);
  assert(next.now.heard?.some(item => item.heard === 'fresh synthetic hearing ' + heardCount));
  assert.deepEqual(next.now.your_output?.map(item => item.you_said !== undefined
    ? { said: item.you_said, unsaid: item.unsaid }
    : { wrote: item.you_wrote, state: item.state, delivery: item.delivery }),
  [{ said: 'Hi', unsaid: ' there' }, { wrote: WRITE, state: 'sent', delivery: 'received' }]);
  for (const call of audit.calls) {
    const context = JSON.stringify(call.messages); assert(!context.includes(ITEM)); assert(!context.includes(SESSION));
  }
  assert.equal(p.inputs.filter(r => r.kind === 'read_result').length, 1);
  assert.equal(p.inputs.filter(r => r.kind === 'playback').length, 1);
  assert.equal(p.inputs.filter(r => r.kind === 'write_receipt').length, 3);
  assert.equal(p.inputs.filter(r => r.kind === 'observed').length, heardCount);
  assert.equal(audit.reserved, 1 + heardCount + 1, 'ONE_ARRIVAL_PLUS_FRESH_HEARING_PLUS_ONE_READ_CHILD');
  t.diagnostic(JSON.stringify({ heard: heardCount, outerOpportunities: outerIds.length, raw: audit.calls.length,
    reserved: audit.reserved, readContinuations: 1, readReceipts, playbackReceipts: 1, writeReceipts: 3,
    nativeSelections: p.messages.filter(m => m.type === 'result').map(m => ({ option: m.result?.option,
      readContinuation: m.result?.readContinuation?.result?.option ?? null })) }));
});
