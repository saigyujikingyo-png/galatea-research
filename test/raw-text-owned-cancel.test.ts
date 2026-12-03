import assert from 'node:assert/strict';
import test from 'node:test';
import { createOwnedRawTextHttpPort } from '../src/raw-text-http.ts';

const config = { endpoint:'https://offline.invalid/unused', model:'fixture', protocol:'openai-chat-completions' as const };
const input = (signal:AbortSignal, validateBeforeSend:() => boolean) => ({
  requestId:'memory-only', messages:[{ role:'user' as const, content:'fixture' }], signal, validateBeforeSend,
});
const checkpoint = Reflect.get(process, '_tickCallback') as () => void;
function nativeTurn(action:() => Promise<void>):Promise<void> {
  return new Promise((resolve, reject) => setImmediate(() => { try { resolve(action()); } catch (error) { reject(error); } }));
}

for (const role of ['caller', 'generation'] as const) for (const composite of [false, true]) {
  test(`owned ${role} cancellation precedes dependent event delivery (${composite ? 'composite' : 'direct'})`, () => nativeTurn(async () => {
    const source = new AbortController(), other = new AbortController();
    const selected = composite ? AbortSignal.any([source.signal]) : source.signal;
    const caller = role === 'caller' ? selected : other.signal, generation = role === 'generation' ? selected : other.signal;
    let gates = 0, writes = 0, prepareCalls = 0, attempt!:AbortSignal, window:boolean[] = [];
    const port = createOwnedRawTextHttpPort(config, { generation, prepare:async route => {
      prepareCalls++; attempt = route.signal;
      return () => { writes++; return Promise.reject(new Error('counted only')); };
    } });
    source.signal.addEventListener('abort', () => { window = [source.signal.aborted, attempt.aborted]; checkpoint(); }, { once:true });
    const result = port.generate(input(caller, () => { gates++; return true; })).catch(error => error.code as string);
    source.abort();
    const code = await result;
    assert.deepEqual({ window, prepareCalls, gates, writes, code }, { window:[true, false], prepareCalls:1, gates:0, writes:0,
      code:role === 'caller' ? 'RAW_TEXT_ABORTED' : 'RAW_TEXT_SEND_DENIED' });
  }));
}

for (const role of ['caller', 'generation'] as const) {
  test(`owned ${role} cancellation classifies an already-entered rejecting writer during source dispatch`, () => nativeTurn(async () => {
    const caller = new AbortController(), generation = new AbortController(), source = role === 'caller' ? caller : generation;
    let gates = 0, writes = 0, failWrite!:() => void, window:boolean[] = [], attempt!:AbortSignal;
    const port = createOwnedRawTextHttpPort(config, { generation:generation.signal, prepare:async route => {
      attempt = route.signal;
      return () => { writes++; return new Promise<Response>((_resolve, reject) => { failWrite = () => reject(new Error('counted only')); }); };
    } });
    const result = port.generate(input(caller.signal, () => { gates++; return true; })).catch(error => error.code as string);
    checkpoint();
    assert.deepEqual([gates, writes], [1, 1]);
    source.signal.addEventListener('abort', () => { window = [source.signal.aborted, attempt.aborted]; failWrite(); checkpoint(); }, { once:true });
    source.abort();
    assert.deepEqual([window, await result, writes], [[true, false], role === 'caller' ? 'RAW_TEXT_ABORTED' : 'RAW_TEXT_NETWORK', 1]);
  }));
}

for (const role of ['caller', 'generation'] as const) {
  test(`a natively retired composite ${role} cannot enter the writer after a successful gate`, async () => {
    const parent = new AbortController(), other = new AbortController(), selected = AbortSignal.any([parent.signal]);
    let insideGate = false, retiredAtGate = false, gates = 0, writes = 0, attempt!:AbortSignal, eventAtGate = true;
    Object.defineProperty(parent.signal, 'aborted', { get() { return insideGate; } });
    const port = createOwnedRawTextHttpPort(config, { generation:role === 'generation' ? selected : other.signal, prepare:async route => {
      attempt = route.signal; return () => { writes++; return Promise.reject(new Error('counted only')); };
    } });
    const result = port.generate(input(role === 'caller' ? selected : other.signal, () => {
      gates++; insideGate = true; retiredAtGate = selected.aborted; insideGate = false; eventAtGate = attempt.aborted; return true;
    })).catch(error => error.code as string);
    assert.deepEqual([await result, retiredAtGate, eventAtGate, gates, writes],
      [role === 'caller' ? 'RAW_TEXT_ABORTED' : 'RAW_TEXT_SEND_DENIED', true, false, 1, 0]);
  });
}

test('a gate that refuses or throws keeps its denial even if it also aborts the caller', async () => {
  for (const outcome of ['refuse', 'throw'] as const) for (const retireGeneration of [false, true]) {
    const caller = new AbortController(), generation = new AbortController();
    let prepares = 0, gates = 0, writes = 0;
    const port = createOwnedRawTextHttpPort(config, { generation:generation.signal, prepare:async () => {
      prepares++; return () => { writes++; return Promise.reject(new Error('counted only')); };
    } });
    const result = port.generate(input(caller.signal, () => {
      gates++; caller.abort(); if (retireGeneration) generation.abort();
      if (outcome === 'throw') throw new Error('refuse');
      return false;
    })).catch(error => error.code as string);
    assert.deepEqual([await result, prepares, gates, writes], ['RAW_TEXT_SEND_DENIED', 1, 1, 0]);
  }
});

test('the final gate reads no public or transitive getter and preserves caller precedence', async () => {
  for (const retire of ['neither', 'generation', 'both']) {
    const parent = new AbortController(), generation = new AbortController(), caller = AbortSignal.any([parent.signal]);
    let armed = false, reads = 0, gates = 0, writes = 0;
    const native = Object.getOwnPropertyDescriptor(AbortSignal.prototype, 'aborted')!.get!;
    Object.defineProperty(parent.signal, 'aborted', { get() {
      if (armed) { reads++; throw new Error('getter must not run'); } return Reflect.apply(native, parent.signal, []);
    } });
    const port = createOwnedRawTextHttpPort(config, { generation:generation.signal, prepare:async () => () => {
      writes++; return Promise.reject(new Error('counted only'));
    } });
    const result = port.generate(input(caller, () => {
      gates++;
      if (retire !== 'neither') generation.abort();
      if (retire === 'both') parent.abort();
      Object.defineProperty(generation.signal, 'aborted', { get() { reads++; throw new Error('getter must not run'); } });
      armed = true; return true;
    }));
    await assert.rejects(result, { message:retire === 'both' ? 'RAW_TEXT_ABORTED' : retire === 'generation' ? 'RAW_TEXT_SEND_DENIED' : 'RAW_TEXT_NETWORK' });
    assert.deepEqual([gates, writes, reads], [1, Number(retire === 'neither'), 0]);
  }
});
