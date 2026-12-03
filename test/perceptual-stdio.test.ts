import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PassThrough, Writable } from 'node:stream';
import { StringDecoder } from 'node:string_decoder';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { fileURLToPath } from 'node:url';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, HeardRecord, LinkProbe, ReadCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock } from '../src/passive-time.ts';
import { createPerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualDispatch } from '../src/perceptual-cycle-port.ts';
import { PERCEPTUAL_STDIO_LIMITS, runPerceptualStdio } from '../src/perceptual-stdio.ts';

// Real Node stdin/stdout and real perception/journal; every considerCognitive below
// is explicitly fake. These are transport/driver tests, not native Host/model acceptance.
const BODY = 'synthetic-stdio-body', SESSION = 'synthetic-stdio-session', CLOCK = 'synthetic-clock';
const tick = () => new Promise<void>(resolve => setImmediate(resolve));
type Wire = {
  type: string; requestId?: string; probe?: LinkProbe; command?: EffectorCommand; code?: string; reason?: string;
  result?: { outcome?: string; salient?: string | null; kind?: string; code?: string | null; option?: string | null;
    perception?: PerceptualDispatch | null; readContinuation?: { status: string; result: unknown } | null; thinkContinuation?: { status: string; result: unknown } | null };
};
function heard(seq: number): HeardRecord {
  return { iface: EDGE_IFACE, kind: 'observed', sense: 'mic', body_id: BODY, session: SESSION, seq,
    artifact: { asr: 'synthetic' }, label_ns: 'synthetic', calib: { asr: 'synthetic' }, t_start: 99, t_end: 100,
    clock: CLOCK, clock_unc: 0, valid_until: null, stage: 'final', segment: seq, content: '分块你好',
    confidence: .8, alternatives: [], lang: 'zh', affect_other: null, events: [], track_id: null,
    speaker_hyp: null, addressed: { value: 'to_her', confidence: .9 }, retain: 'text', self_output: false, raw_ref: null };
}
function arrival(seq: number) {
  return { iface: EDGE_IFACE, kind: 'text_arrival', body_id: BODY, session: SESSION, seq,
    device: 'chat', item: 'synthetic-item-' + seq, sender_label: 'Synthetic', t_arrival: 100, clock: CLOCK, size: 'short' };
}
function echo(probe: LinkProbe) {
  return { iface: EDGE_IFACE, kind: 'link_echo', body_id: BODY, session: SESSION, seq: 0,
    nonce: probe.nonce, clocks: { [CLOCK]: 100 } };
}
function readResult(command: ReadCommand, seq: number) {
  return { iface: EDGE_IFACE, kind: 'read_result', body_id: BODY, session: SESSION, seq,
    action: command.action, nonce: command.nonce, device: command.device, item: command.item, sender_label: 'Synthetic',
    text: 'ABC', from: command.from, upto: command.from + 3, total: command.from + 3, complete: true, read_s: 1,
    interrupted_by: null, t_start: 100, t_end: 101, clock: CLOCK };
}
async function within<T>(promise: Promise<T>, label: string): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    return await Promise.race([promise, new Promise<never>((_resolve, reject) => {
      timer = setTimeout(() => reject(new Error(label)), 5000);
    })]);
  } finally { if (timer !== undefined) clearTimeout(timer); }
}
function peer(t: TestContext, mode: 'say' | 'read' | 'held' | 'think' | 'hearing' = 'say') {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-stdio-child-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  mkdirSync(join(directory, 'journal'), { mode: 0o700 });
  const config = join(directory, 'synthetic-bindings.mjs'), statePath = join(directory, 'state.json');
  // The runner owns TEMP/TMP/TMPDIR. The public fixture has no machine-specific runtime path.
  writeFileSync(config, `
import assert from 'node:assert/strict';
import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { createPerceptualCycle } from ${JSON.stringify(new URL('../src/perceptual-cycle.ts', import.meta.url).href)};
import { createManualLiveChoiceClock } from ${JSON.stringify(new URL('../src/passive-time.ts', import.meta.url).href)};
// Synthetic FAKE Host: no capability, real model or output authorization is certified here.
export function createBindings({ send }) {
  const state = { calls: 0, selections: 0, continuations: 0, closed: 0, readStatus: null, requestIds: [], requestKeys: [] };
  const save = () => writeFileSync(new URL('./state.json', import.meta.url), JSON.stringify(state));
  const clock = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000);
  const perception = createPerceptualCycle({ instanceDirectory: fileURLToPath(new URL('./journal', import.meta.url)),
    journalId: 'synthetic-stdio-journal', body: { body_id: ${JSON.stringify(BODY)}, label: 'Synthetic' },
    clock: clock.sample, monotonic: mono.sample, send });
  let selected;
  const silent = id => ({ kind: 'SELECTED', cycleId: id, option: 'SILENT', delivery: null });
  const host = { async considerCognitive(request) {
    assert.deepEqual(Object.keys(request).sort(), ['requestId', 'selection']);
    assert.equal(request.selection, selected);
    state.calls++; state.requestIds.push(request.requestId); state.requestKeys.push(Object.keys(request).sort()); save();
    if (${JSON.stringify(mode)} === 'held') return new Promise(() => {});
    const snapshot = perception.port.capture();
    if (${JSON.stringify(mode)} === 'hearing') {
      const refusal = { kind: 'REFUSED', cycleId: request.requestId, option: 'SPEAK', code: 'SUPERSEDED_BY_HEARING' };
      if (state.calls === 1) return refusal;
      if (state.calls === 2) return { kind: 'SELECTED', cycleId: request.requestId, option: 'THINK',
        delivery: null, thinkContinuation: { status: 'RETURNED', result: refusal } };
      return { ...refusal, code: 'PRIVATE_SYNTHETIC_REASON' };
    }
    if (${JSON.stringify(mode)} === 'think') {
      const child = { ...silent('synthetic-child-' + request.requestId),
        note: { private: 'PRIVATE_CHILD_NOTE_SENTINEL' },
        observation: { diagnostic: { rawFinal: 'PRIVATE_CHILD_RAW_SENTINEL' } },
        thinkContinuation: { status: 'RETURNED', result: silent('nested-hidden') } };
      return { kind: 'SELECTED', cycleId: request.requestId, option: 'THINK', delivery: null,
        note: { private: 'PRIVATE_PARENT_NOTE_SENTINEL' }, thinkContinuation: { status: 'RETURNED', result: child } };
    }
    if (${JSON.stringify(mode)} === 'read' && state.calls === 1) {
      const dispatch = perception.port.commit({ requestId: request.requestId, snapshot,
        action: { kind: 'read', item: snapshot.readableItems[0] }, validateBeforeSend: () => true });
      const status = await perception.port.waitRead(dispatch.readActionId, new AbortController().signal);
      state.readStatus = status;
      let result;
      if (status !== 'UNKNOWN') {
        state.continuations++;
        const id = 'synthetic-child-' + request.requestId;
        perception.port.commit({ requestId: id, snapshot: perception.port.capture(), action: null, validateBeforeSend: () => true });
        result = silent(id);
      }
      save();
      return { kind: 'SELECTED', cycleId: request.requestId, option: 'ACT', delivery: null, perception: dispatch,
        readContinuation: { status, ...(result === undefined ? {} : { result }) } };
    }
    if (${JSON.stringify(mode)} === 'say') {
      const dispatch = perception.port.commit({ requestId: request.requestId, snapshot,
        action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'synthetic spoken words' } }, validateBeforeSend: () => true });
      return { kind: 'SELECTED', cycleId: request.requestId, option: 'SPEAK', delivery: null, perception: dispatch,
        observation: { diagnostic: { rawFinal: 'PRIVATE_RAW_SENTINEL', context: 'PRIVATE_CONTEXT_SENTINEL' } },
        note: { private: 'PRIVATE_NOTE_SENTINEL' } };
    }
    perception.port.commit({ requestId: request.requestId, snapshot, action: null, validateBeforeSend: () => true });
    return silent(request.requestId);
  } };
  save();
  return { perception, host, select() { state.selections++; selected = Object.freeze({ version: 1 }); save(); return selected; },
    close() { state.closed++; save(); } };
}
`, 'utf8');
  const child = spawn(process.execPath, [fileURLToPath(new URL('../scripts/perceptual-stdio.ts', import.meta.url)), '--config', config],
    { cwd: directory, env: { ...process.env, TEMP: directory, TMP: directory, TMPDIR: directory }, stdio: ['pipe', 'pipe', 'pipe'], windowsHide: true });
  const messages: Wire[] = [], listeners = new Set<() => void>();
  const decoder = new StringDecoder('utf8');
  let text = '', stdout = '', stderr = '', parseFailure = false, closed = false;
  child.stdin.on('error', () => { /* child failure is reported by its exit receipt */ });
  child.stdout.on('data', (bytes: Buffer) => {
    const next = decoder.write(bytes); stdout += next; text += next;
    for (;;) {
      const newline = text.indexOf('\n'); if (newline < 0) break;
      const line = text.slice(0, newline); text = text.slice(newline + 1);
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
        writeFileSync(join(directory, 'child-stdout.ndjson'), stdout, 'utf8');
        writeFileSync(join(directory, 'child-stderr.txt'), stderr, 'utf8');
        writeFileSync(join(directory, 'child-exit.json'), JSON.stringify({ pid: child.pid ?? null, code, signal }) + '\n', 'utf8');
        resolve({ code, signal });
      } catch (error) { reject(error); }
      for (const notify of listeners) notify();
    });
  });
  function waitFor(predicate: (message: Wire) => boolean): Promise<Wire> {
    const first = messages.find(predicate); if (first !== undefined) return Promise.resolve(first);
    return within(new Promise<Wire>((resolve, reject) => {
      const inspect = () => {
        const found = messages.find(predicate);
        if (found !== undefined) { listeners.delete(inspect); resolve(found); }
        else if (closed) { listeners.delete(inspect); reject(new Error('CHILD_CLOSED_WITHOUT_EXPECTED_RECEIPT')); }
      };
      listeners.add(inspect); inspect();
    }), 'CHILD_RECEIPT_TIMEOUT');
  }
  t.after(async () => {
    // Only this spawned child's stdin is closed. No PID lookup or process-tree termination.
    if (!closed) child.stdin.end();
    await within(exited, 'OWNED_SYNTHETIC_CHILD_DID_NOT_CLOSE');
    assert.equal(parseFailure, false); assert.equal(text, '');
  });
  return { directory, messages, child, exited, waitFor,
    send: (value: unknown) => child.stdin.write(JSON.stringify(value) + '\n'),
    async end() { child.stdin.end(); return within(exited, 'CHILD_EOF_TIMEOUT'); },
    state: () => JSON.parse(readFileSync(statePath, 'utf8')) as {
      calls: number; selections: number; continuations: number; closed: number; readStatus: string | null;
      requestIds: string[]; requestKeys: string[][];
    },
    get stdout() { return stdout; }, get stderr() { return stderr; },
  };
}

test('real Node CLI handshake and empty EOF perform no fake model call', async t => {
  const p = peer(t), first = await p.waitFor(m => m.type === 'probe');
  p.send({ kind: 'probe' }); await p.waitFor(m => m.type === 'probe' && m.probe?.nonce !== first.probe?.nonce);
  assert.equal(p.state().calls, 0);
  assert.deepEqual(await p.end(), { code: 0, signal: null });
  assert.equal(p.state().calls, 0); assert.equal(p.state().closed, 1);
  assert.equal(p.messages.some(m => m.type === 'closed' && m.reason === 'EOF'), true);
});

test('real Node CLI accepts fragmented UTF-8 and duplicates while refusing edge authority fields', async t => {
  const p = peer(t), probe = (await p.waitFor(m => m.type === 'probe')).probe!;
  p.send(echo(probe)); await p.waitFor(m => m.type === 'ingress');
  const bytes = Buffer.from(JSON.stringify(heard(1)) + '\r\n'), split = bytes.indexOf(Buffer.from('你')) + 1;
  p.child.stdin.write(bytes.subarray(0, split)); await tick(); p.child.stdin.write(bytes.subarray(split));
  const result = await p.waitFor(m => m.type === 'result');
  assert.equal(result.result?.perception?.commands[0]?.state, 'HANDED_OVER');
  assert.equal(p.messages.filter(m => m.type === 'command').length, 1);
  p.send(heard(1)); await p.waitFor(m => m.result?.outcome === 'DUPLICATE');
  p.send({ ...heard(2), selection: { version: 1 }, config: './untrusted-edge-module.mjs', grant: 'BOUND_ROUTE' });
  await p.waitFor(m => m.result?.outcome === 'REFUSED');
  assert.deepEqual(await p.end(), { code: 0, signal: null });
  assert.equal(p.state().calls, 1); assert.deepEqual(p.state().requestKeys, [['requestId', 'selection']]);
  for (const marker of ['PRIVATE_RAW_SENTINEL', 'PRIVATE_CONTEXT_SENTINEL', 'PRIVATE_NOTE_SENTINEL', 'diagnostic', 'observation'])
    assert.equal(p.stdout.includes(marker), false);
});

test('real Node READ receipt allows exactly the fake Host-owned continuation', async t => {
  const p = peer(t, 'read'), probe = (await p.waitFor(m => m.type === 'probe')).probe!;
  p.send(echo(probe)); p.send(arrival(1));
  const command = (await p.waitFor(m => m.type === 'command')).command as ReadCommand;
  assert.equal(command.kind, 'read'); p.send(readResult(command, 2));
  const result = await p.waitFor(m => m.type === 'result');
  assert.equal(result.result?.readContinuation?.status, 'COMPLETED');
  p.send(readResult(command, 2)); await p.waitFor(m => m.result?.outcome === 'DUPLICATE');
  assert.deepEqual(await p.end(), { code: 0, signal: null });
  assert.equal(p.state().calls, 1); assert.equal(p.state().continuations, 1); assert.equal(p.state().selections, 1);
});

test('real Node busy input burst schedules only one fresh follow-up beyond the READ continuation', async t => {
  const p = peer(t, 'read'), probe = (await p.waitFor(m => m.type === 'probe')).probe!;
  p.send(echo(probe)); p.send(arrival(1));
  const command = (await p.waitFor(m => m.type === 'command')).command as ReadCommand;
  p.send(heard(2)); p.send(heard(3)); p.send(arrival(4));
  p.send(readResult(command, 5));
  await p.waitFor(m => m.type === 'result' && m.result?.option === 'SILENT');
  assert.deepEqual(await p.end(), { code: 0, signal: null });
  const state = p.state();
  assert.equal(state.calls, 2); assert.equal(state.continuations, 1); assert.equal(state.selections, 2);
  assert.equal(new Set(state.requestIds).size, 2); assert.equal(p.messages.filter(m => m.type === 'result').length, 2);
});

test('real Node EOF during READ preserves UNKNOWN, and EOF does not await an unresolved fake model promise', async t => {
  const reading = peer(t, 'read'), probe = (await reading.waitFor(m => m.type === 'probe')).probe!;
  reading.send(echo(probe)); reading.send(arrival(1)); await reading.waitFor(m => m.type === 'command');
  assert.deepEqual(await reading.end(), { code: 0, signal: null });
  assert.equal(reading.state().readStatus, 'UNKNOWN'); assert.equal(reading.state().continuations, 0);
  assert.equal(reading.state().calls, 1);
  const held = peer(t, 'held'), second = (await held.waitFor(m => m.type === 'probe')).probe!;
  held.send(echo(second)); held.send(heard(1)); await held.waitFor(m => m.result?.salient === 'heard');
  // Ingress was processed before the result frame; a fresh engine may already be pending.
  await tick();
  assert.deepEqual(await held.end(), { code: 0, signal: null });
  assert.equal(held.state().calls, 1); assert.equal(held.state().closed, 1);
  assert.equal(held.messages.filter(m => m.type === 'result').length, 0);
});

test('write(false) queues a command once; close/reopen leaves it UNKNOWN without replay or fabricated playback', async t => {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-stdio-backpressure-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const input = new PassThrough(), frames: Wire[] = [], callbacks: Array<() => void> = [];
  const output = new Writable({ highWaterMark: 1, write(chunk: Buffer, _encoding, callback) {
    frames.push(JSON.parse(chunk.toString('utf8')) as Wire); callbacks.push(() => callback());
  } });
  const wall = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000);
  let owner: PerceptualCycle | null = null, dispatch: PerceptualDispatch | null = null, requestId = '', calls = 0;
  const options = { instanceDirectory: directory, journalId: 'synthetic-backpressure',
    body: { body_id: BODY, label: 'Synthetic' }, clock: wall.sample, monotonic: mono.sample };
  const completion = runPerceptualStdio({ input, output, createBindings({ send }) {
    const perception = createPerceptualCycle({ ...options, send }); owner = perception;
    return { perception, select: () => ({ version: 1 }), close() {}, host: { async considerCognitive(request) {
      calls++; requestId = request.requestId;
      dispatch = perception.port.commit({ requestId, snapshot: perception.port.capture(),
        action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'synthetic backpressure' } }, validateBeforeSend: () => true });
      return { kind: 'SELECTED', cycleId: requestId, option: 'SPEAK', delivery: null, perception: dispatch };
    } } };
  } });
  t.after(() => { input.destroy(); output.destroy(); owner?.close(); });
  await tick(); assert.equal(frames[0]!.type, 'probe'); assert.equal(output.writableNeedDrain, true);
  input.write(JSON.stringify(echo(frames[0]!.probe!)) + '\n'); input.write(JSON.stringify(heard(1)) + '\n');
  assert.equal(calls, 0);
  for (let n = 0; n < 12; n++) { callbacks.shift()?.(); await tick(); }
  assert.equal(calls, 1);
  assert.deepEqual((dispatch as PerceptualDispatch | null)?.commands.map(c => c.state), ['HANDED_OVER']);
  assert.equal(frames.filter(m => m.type === 'command').length, 1);
  const before = JSON.parse((owner as PerceptualCycle | null)!.port.capture().text) as { now: { your_output?: unknown } };
  assert.equal(before.now.your_output, undefined);
  input.end(); assert.equal((await within(completion, 'STDIO_CLOSE_TIMEOUT')).reason, 'EOF');
  for (let n = 0; n < 4; n++) { callbacks.shift()?.(); await tick(); }
  let replayed = 0;
  const reopened = createPerceptualCycle({ ...options, send: () => { replayed++; return 'handed_over'; } });
  t.after(() => reopened.close());
  const previous = reopened.port.commit({ requestId, snapshot: reopened.port.capture(), action: null, validateBeforeSend: () => true });
  assert.deepEqual(previous.commands.map(c => c.state), ['UNKNOWN']); assert.equal(replayed, 0);
});

test('synchronous and asynchronous output failures never turn uncertain sends into NOT_SENT', async t => {
  for (const failure of ['throw', 'callback'] as const) {
    const directory = mkdtempSync(join(tmpdir(), 'perceptual-stdio-output-fault-'));
    t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
    const input = new PassThrough(), frames: Wire[] = [];
    const output = new Writable({ write(chunk: Buffer, _encoding, callback) {
      const message = JSON.parse(chunk.toString('utf8')) as Wire; frames.push(message);
      if (message.type === 'command') {
        if (failure === 'throw') throw new Error('PRIVATE_SYNTHETIC_WRITE_FAILURE');
        callback(new Error('PRIVATE_SYNTHETIC_WRITE_FAILURE')); return;
      }
      callback();
    } });
    const wall = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000);
    const options = { instanceDirectory: directory, journalId: 'synthetic-output-fault',
      body: { body_id: BODY, label: 'Synthetic' }, clock: wall.sample, monotonic: mono.sample };
    let requestId = '', dispatch: PerceptualDispatch | null = null;
    const completion = runPerceptualStdio({ input, output, createBindings({ send }) {
      const perception = createPerceptualCycle({ ...options, send });
      return { perception, select: () => ({ version: 1 }), close() {}, host: { async considerCognitive(request) {
        requestId = request.requestId;
        dispatch = perception.port.commit({ requestId, snapshot: perception.port.capture(),
          action: { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'synthetic uncertain send' } },
          validateBeforeSend: () => true });
        return { kind: 'SELECTED', cycleId: requestId, option: 'SPEAK', delivery: null, perception: dispatch };
      } } };
    } });
    t.after(() => { input.destroy(); output.destroy(); });
    await tick(); input.write(JSON.stringify(echo(frames[0]!.probe!)) + '\n'); input.write(JSON.stringify(heard(1)) + '\n');
    assert.equal((await within(completion, 'WRITE_FAILURE_DID_NOT_CLOSE')).reason, 'ERROR');
    assert.deepEqual((dispatch as PerceptualDispatch | null)?.commands.map(c => c.state),
      [failure === 'throw' ? 'UNKNOWN' : 'HANDED_OVER']);
    let replayed = 0;
    const reopened = createPerceptualCycle({ ...options, send: () => { replayed++; return 'handed_over'; } });
    t.after(() => reopened.close());
    const prior = reopened.port.commit({ requestId, snapshot: reopened.port.capture(), action: null, validateBeforeSend: () => true });
    assert.deepEqual(prior.commands.map(c => c.state), ['UNKNOWN']); assert.equal(replayed, 0);
    assert.equal(JSON.stringify(frames).includes('PRIVATE_SYNTHETIC_WRITE_FAILURE'), false);
  }
});

test('terminal parsing error fences an already queued opportunity before it starts', async t => {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-stdio-queued-close-'));
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + directory);
  const input = new PassThrough(), frames: Wire[] = [];
  const output = new Writable({ write(chunk: Buffer, _encoding, callback) {
    frames.push(JSON.parse(chunk.toString('utf8')) as Wire); callback();
  } });
  const wall = createManualLiveChoiceClock(1000), mono = createManualLiveChoiceClock(1000);
  let calls = 0, closed = 0;
  const completion = runPerceptualStdio({ input, output, createBindings({ send }) {
    const perception = createPerceptualCycle({ instanceDirectory: directory, journalId: 'synthetic-queued-close',
      body: { body_id: BODY, label: 'Synthetic' }, clock: wall.sample, monotonic: mono.sample, send });
    return { perception, select: () => ({ version: 1 }), close() { closed++; }, host: { async considerCognitive(request) {
      calls++; return { kind: 'SELECTED', cycleId: request.requestId, option: 'SILENT', delivery: null };
    } } };
  } });
  t.after(() => { input.destroy(); output.destroy(); });
  await tick();
  input.write(JSON.stringify(echo(frames[0]!.probe!)) + '\n' + JSON.stringify(heard(1)) + '\n{invalid}\n');
  assert.equal((await within(completion, 'PARSE_FAILURE_DID_NOT_CLOSE')).code, 'INVALID_JSON');
  await tick(); assert.equal(calls, 0); assert.equal(closed, 1);
});

test('malformed, oversized and control-injection input closes without model calls or contentful errors', async t => {
  for (const raw of ['{"kind":"probe","config":"PRIVATE_PATH_SENTINEL"}\n', '{invalid PRIVATE_JSON_SENTINEL\n',
    'x'.repeat(PERCEPTUAL_STDIO_LIMITS.lineBytes + 1)]) {
    const p = peer(t); await p.waitFor(m => m.type === 'probe'); p.child.stdin.write(raw);
    const exit = await within(p.exited, 'INVALID_INPUT_CHILD_TIMEOUT');
    assert.equal(exit.code, 1); assert.equal(p.state().calls, 0); assert.equal(p.state().closed, 1);
    assert.equal(p.messages.some(m => m.type === 'error'), true);
    assert.equal(p.stdout.includes('PRIVATE_PATH_SENTINEL'), false); assert.equal(p.stdout.includes('PRIVATE_JSON_SENTINEL'), false);
  }
});


test('real Node stdio projects the fixed hearing reason for roots and children and withholds unknown reasons', async t => {
  const p = peer(t, 'hearing'), probe = (await p.waitFor(m => m.type === 'probe')).probe!;
  p.send(echo(probe)); await p.waitFor(m => m.type === 'ingress');
  p.send(heard(1));
  const root = await p.waitFor(m => m.type === 'result' && m.result?.kind === 'REFUSED');
  assert.equal(root.result?.code, 'SUPERSEDED_BY_HEARING');
  p.send(heard(2));
  const child = await p.waitFor(m => m.type === 'result' && m.result?.option === 'THINK');
  assert.deepEqual(child.result?.thinkContinuation?.result, { kind: 'REFUSED', code: 'SUPERSEDED_BY_HEARING',
    option: 'SPEAK', perception: null, readContinuation: null, thinkContinuation: null });
  p.send(heard(3));
  await p.waitFor(m => m.type === 'result' && m.result?.kind === 'REFUSED' && m.result.code === null);
  assert.equal(p.stdout.includes('PRIVATE_SYNTHETIC_REASON'), false);
  assert.deepEqual(await p.end(), { code: 0, signal: null });
});

test('real Node stdio exposes one THINK child status without note, raw text or nested continuations', async t => {
  const p = peer(t, 'think'), probe = (await p.waitFor(m => m.type === 'probe')).probe!;
  p.send(echo(probe)); p.send(heard(1));
  const wire = await p.waitFor(m => m.type === 'result');
  assert.equal(wire.result?.option, 'THINK'); assert.equal(wire.result?.readContinuation, null);
  assert.deepEqual(wire.result?.thinkContinuation, { status: 'RETURNED', result: {
    kind: 'SELECTED', code: null, option: 'SILENT', perception: null, readContinuation: null, thinkContinuation: null } });
  assert.deepEqual(await p.end(), { code: 0, signal: null });
  for (const marker of ['PRIVATE_CHILD_NOTE_SENTINEL', 'PRIVATE_CHILD_RAW_SENTINEL', 'PRIVATE_PARENT_NOTE_SENTINEL', 'nested-hidden'])
    assert.equal(p.stdout.includes(marker), false);
});
