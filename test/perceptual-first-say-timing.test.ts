import assert from 'node:assert/strict';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { EDGE_IFACE } from '../src/edge-percept-contract.ts';
import type { EffectorCommand, SayCommand } from '../src/edge-percept-contract.ts';
import { createManualLiveChoiceClock, processClock } from '../src/passive-time.ts';
import { createPerceptualCycle, readNativePerceptualCommit } from '../src/perceptual-cycle.ts';
import type { PerceptualCycle } from '../src/perceptual-cycle.ts';
import type { PerceptualAction, PerceptualCommitObservation } from '../src/perceptual-cycle-port.ts';
import { PerceptualJournal } from '../src/perceptual-journal.ts';

const speech = { kind: 'output', option: 'SPEAK', utterance: { mode: 'SAY', say: 'First.' } } as const;
const both = { kind: 'output', option: 'SPEAK', utterance: { mode: 'BOTH', say: 'First.', write: 'Writing.' } } as const;
const write = { kind: 'output', option: 'SPEAK', utterance: { mode: 'WRITE', write: 'Writing.' } } as const;
type Sender = (command: EffectorCommand, owner: PerceptualCycle) => 'handed_over' | 'not_sent';

function session(t: TestContext, send: Sender, observe = true) {
  const directory = mkdtempSync(join(tmpdir(), 'perceptual-first-say-'));
  const clock = createManualLiveChoiceClock(100);
  const sent: EffectorCommand[] = [];
  const options = { instanceDirectory: directory, journalId: 'timing', body: { body_id: 'body', label: 'Synthetic' },
    clock: clock.read, monotonic: clock.read, ...(observe ? { observationVersion: 'V2' as const } : {}),
    send(command: EffectorCommand) { sent.push(command); return send(command, owner); } };
  const owner: PerceptualCycle = createPerceptualCycle(options);
  t.after(() => owner.close());
  assert.equal(owner.receive({ iface: EDGE_IFACE, kind: 'link_echo', body_id: 'body', session: 'session', seq: 1,
    nonce: owner.probe().nonce, clocks: { edge: 100 } }).outcome, 'ADMITTED');
  function commit(requestId: string, action: PerceptualAction = speech, firstClause = false, guard = true) {
    return owner.port.commit({ requestId, snapshot: owner.port.capture(), action, validateBeforeSend: () => guard,
      ...(firstClause ? { firstClause: true as const } : {}) });
  }
  return { owner, options, sent, commit };
}

function playback(owner: PerceptualCycle, command: SayCommand) {
  return owner.receive({ iface: EDGE_IFACE, kind: 'playback', body_id: 'body', session: command.session, seq: 2,
    action: command.action, nonce: command.nonce, played_units: command.text.length, total_units: command.text.length,
    complete: true, interrupted_by: null, t_start: 100, t_end: 100, clock: 'edge' });
}

test('BOTH exposes the SAY return before WRITE starts, independent of its synchronous playback receipt', t => {
  const cuts: (PerceptualCommitObservation | null)[] = [];
  const ticks: number[] = [];
  let receipt: string | undefined;
  const f = session(t, (command, owner) => {
    if (command.kind === 'say') {
      receipt = playback(owner, command).outcome;
      cuts.push(readNativePerceptualCommit(owner.port, 'both'));
      ticks.push(processClock());
      return 'handed_over';
    }
    ticks.push(processClock());
    cuts.push(readNativePerceptualCommit(owner.port, 'both'));
    return 'not_sent';
  });
  const result = f.commit('both', both);
  assert.equal(receipt, 'ADMITTED');
  assert.deepEqual(result.commands.map(c => c.state), ['HANDED_OVER', 'NOT_SENT']);
  assert(cuts[0] && !Object.hasOwn(cuts[0], 'firstSayHandover'));
  const point = cuts[1]?.firstSayHandover;
  assert(point);
  assert.equal(point.actionId, result.commands[0]!.actionId);
  assert.deepEqual(Object.keys(point).sort(), ['actionId', 'atMs']);
  assert(Object.isFrozen(point));
  assert(ticks[0]! <= point.atMs && point.atMs <= ticks[1]!);
  assert.deepEqual(readNativePerceptualCommit(f.owner.port, 'both'), cuts[1]);
});

test('head handover stays with the original action across tail, repeat and cold reopen', t => {
  const f = session(t, () => 'handed_over');
  const head = f.commit('head', speech, true);
  const point = readNativePerceptualCommit(f.owner.port, 'head')?.firstSayHandover;
  assert(point && head.sayContinuation);
  const command = f.sent[0]!;
  assert.equal(command.kind, 'say');
  assert.equal(point.actionId, command.action);
  assert.equal(playback(f.owner, command).outcome, 'ADMITTED');
  const tailInput = { continuation: head.sayContinuation, text: ' Tail.', validateBeforeSend: () => true };
  const tail = f.owner.port.appendSay!(tailInput);
  assert.deepEqual(tail.commands.map(c => c.state), ['HANDED_OVER', 'HANDED_OVER']);
  assert.notEqual(tail.commands[1]!.actionId, point.actionId);
  assert.deepEqual(f.owner.port.appendSay!(tailInput), tail);
  assert.deepEqual(f.commit('head', speech, true), tail);
  assert.deepEqual(readNativePerceptualCommit(f.owner.port, 'head')?.firstSayHandover, point);
  assert.equal(f.sent.length, 2);
  f.owner.close();
  const journal = PerceptualJournal.open({ instanceDirectory: f.options.instanceDirectory, journalId: 'timing', bodyId: 'body' });
  try { assert(!JSON.stringify(journal.recover().records).includes('firstSayHandover')); }
  finally { journal.close(); }
  const cold = createPerceptualCycle(f.options);
  t.after(() => cold.close());
  const historical = readNativePerceptualCommit(cold.port, 'head');
  assert(historical && !Object.hasOwn(historical, 'firstSayHandover'));
  cold.port.commit({ requestId: 'head', snapshot: cold.port.capture(), action: speech, validateBeforeSend: () => true });
  assert.deepEqual(readNativePerceptualCommit(cold.port, 'head'), historical);
  assert.equal(f.sent.length, 2);
});

test('only a positive original SAY return creates a time, even if a later tail is handed over', async t => {
  for (const mode of ['not_sent', 'throw', 'receipt_then_not_sent', 'receipt_then_throw', 'guard', 'write'] as const) {
    await t.test(mode, st => {
      let receipt: string | undefined;
      let calls = 0;
      const f = session(st, (command, owner) => {
        calls++;
        if (mode === 'write' || calls > 1) return 'handed_over';
        if (command.kind === 'say' && (mode === 'receipt_then_not_sent' || mode === 'receipt_then_throw'))
          receipt = playback(owner, command).outcome;
        if (mode === 'throw' || mode === 'receipt_then_throw') throw new Error('synthetic unknown handover');
        return 'not_sent';
      });
      const hasReceipt = mode === 'receipt_then_not_sent' || mode === 'receipt_then_throw';
      const result = f.commit('test', mode === 'write' ? write : speech, hasReceipt, mode !== 'guard');
      assert.equal(result.commands[0]?.state, mode === 'write' ? 'HANDED_OVER'
        : mode === 'throw' || hasReceipt ? 'UNKNOWN' : 'NOT_SENT');
      assert.equal(calls, mode === 'guard' ? 0 : 1);
      const cut = readNativePerceptualCommit(f.owner.port, 'test');
      assert(cut && !Object.hasOwn(cut, 'firstSayHandover'));
      if (hasReceipt) {
        assert.equal(receipt, 'ADMITTED');
        assert(result.sayContinuation);
        const tail = f.owner.port.appendSay!({ continuation: result.sayContinuation, text: ' Tail.', validateBeforeSend: () => true });
        assert.equal(tail.commands[1]?.state, 'HANDED_OVER');
        assert.deepEqual(readNativePerceptualCommit(f.owner.port, 'test'), cut);
      }
    });
  }
});

test('without V2 a successful foreground SAY keeps the default observation disabled', t => {
  const f = session(t, () => 'handed_over', false);
  assert.equal(f.commit('default').commands[0]?.state, 'HANDED_OVER');
  assert.equal(readNativePerceptualCommit(f.owner.port, 'default'), null);
});
