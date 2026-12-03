/** Synthetic timing study using the same link-echo projection used by sensory ingestion. */
import assert from 'node:assert/strict';
import { mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PerceptualJournal } from '../../src/perceptual-journal.ts';
import type { EventEntry, HistoryEntry } from '../../src/percept-history.ts';
import { createEffectorLedgers } from '../../src/effector-ledger.ts';
import type { SaidRow, WrittenRow, ReadingRow } from '../../src/effector-ledger.ts';
import { createSensoryIngress } from '../../src/sensory-ingress.ts';
import type { DevFault, IngressSeen } from '../../src/sensory-ingress.ts';

const instanceDirectory = mkdtempSync(join(tmpdir(), 'world-time-'));
writeFileSync(join(instanceDirectory, 'INDEX.md'), 'Synthetic camera/mic clocks and delayed arrivals; no media.\n');
const journal = PerceptualJournal.create({ instanceDirectory, journalId: 'paired-clock', bodyId: 'synthetic' });
const ledgers = createEffectorLedgers({ said: journal.stream<SaidRow>('said'), written: journal.stream<WrittenRow>('written'),
  reading: journal.stream<ReadingRow>('reading') });
let mono = 1000;
const ingress = createSensoryIngress({ body: { body_id: 'synthetic' }, clock: () => mono + 700, monotonic: () => mono,
  stores: { history: journal.stream<HistoryEntry>('history'), events: journal.stream<EventEntry>('events'),
    seen: journal.stream<IngressSeen>('ingress') }, faults: journal.stream<DevFault>('faults'), ledgers });
const camera = (t: number) => t - 927, audio = (t: number) => t + 116;
let rng = 451782; const uniform = () => { rng = (Math.imul(1664525, rng) + 1013904223) >>> 0; return rng / 2 ** 32; };
try {
  const probe = ingress.probe(); mono += .04;
  const link = journal.transaction(() => ingress.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', body_id: 'synthetic',
    session: 'day-a', seq: 1, nonce: probe.nonce, clocks: { camera: camera(1000.013), mic: audio(1000.024) } }));
  assert.equal(link.outcome, 'ADMITTED');
  mono = 1002; // Retrospective read after all simulated arrival times; decision cuts below remain historical.
  const stats = [0, .008, .032, .10].map(gap => {
    let arrivalWrong = 0, midpointWrong = 0, certain = 0, wrongCertain = 0, overlap = 0, delayedPastDecision = 0;
    for (let i = 0; i < 240; i++) {
      const t = 1000.3 + i * .004, actualA = t, actualB = t + (i % 2 ? -gap : gap);
      const arrivalA = actualA + .008 + .160 * uniform(), arrivalB = actualB + .010 + .130 * uniform();
      const truth = Math.sign(actualB - actualA);
      if (Math.sign(arrivalB - arrivalA) !== truth) arrivalWrong++;
      const a = ingress.clockBounds('day-a', 'camera', camera(actualA))!;
      const b = ingress.clockBounds('day-a', 'mic', audio(actualB))!;
      assert(a.lo <= actualA && a.hi >= actualA && b.lo <= actualB && b.hi >= actualB);
      if (Math.sign((b.lo + b.hi) - (a.lo + a.hi)) !== truth) midpointWrong++;
      const order = a.hi < b.lo ? 1 : b.hi < a.lo ? -1 : 0;
      if (order === 0) overlap++; else { certain++; if (order !== truth) wrongCertain++; }
      // One perception has arrived at the decision while the other physically already occurred.
      const cut = Math.min(arrivalA, arrivalB) + .025;
      if (Math.max(arrivalA, arrivalB) > cut && Math.max(actualA, actualB) <= cut) delayedPastDecision++;
    }
    return { gapMs: gap * 1000, pairs: 240, arrivalWrong, midpointWrong, certain, wrongCertain, overlap, delayedPastDecision };
  });
  mono = 1002; const renewed = ingress.probe(); mono += .01;
  assert.equal(journal.transaction(() => ingress.receive({ iface: 'edge-perception/0.3', kind: 'link_echo', body_id: 'synthetic',
    session: 'day-b', seq: 1, nonce: renewed.nonce, clocks: { camera: camera(mono) } })).outcome, 'ADMITTED');
  assert.equal(ingress.clockBounds('day-a', 'camera', camera(1001)), null);
  assert.equal(ingress.clockBounds('day-b', 'mic', audio(1001)), null);
  console.log(JSON.stringify({ synthetic: true, linkRttMs: 40, stats, previousSessionUnavailable: true, unboundMicUnavailable: true }, null, 2));
} finally { journal.close(); }
