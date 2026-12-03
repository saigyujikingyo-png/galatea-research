// Stdio is a local CPU fixture. Production installs createTurnOutput on the registered cycle.
import { createInterface } from 'node:readline';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createPerceptualCycle } from '../../src/perceptual-cycle.ts';
import { createManualLiveChoiceClock } from '../../src/passive-time.ts';
import { createTurnOutput } from './core_host.ts';

const directory = mkdtempSync(join(tmpdir(), 'synthetic-turn-'));
const body = 'fixture-body', session = 'conversation-1', clock = 'edge-mono';
const manual = createManualLiveChoiceClock(100);
let commands = [], sequence = 0;
const output = createTurnOutput((scope, command) => {
  commands.push({ requestId: scope.requestId, command });
  return 'handed_over';
}, command => {
  commands.push({ command });
  return 'handed_over';
});
const config = { instanceDirectory: directory, journalId: 'synthetic-live-turn',
  body: { body_id: body, label: 'Synthetic' }, clock: manual.sample, monotonic: manual.sample,
  observationVersion: 'V2', eyes: { clock, motion_threshold: { value: .15, source: 'synthetic-calibration' } },
  visualGlance: { version: 'visual-glance/2', reflex: 'ORIENT_AND_SEE' }, send: output.send };
let cycle = createPerceptualCycle(config);
function receive(fields) {
  const record = { ...fields, body_id: body, session, seq: ++sequence };
  return { record, ingress: cycle.receive(record) };
}
function connect() {
  const probe = cycle.probe();
  return receive({ iface: 'edge-perception/0.3', kind: 'link_echo', nonce: probe.nonce, clocks: { [clock]: 100 } });
}
function run(m) {
  commands = [];
  switch (m.op) {
    case 'open': return connect().ingress;
    case 'hear': case 'playback': return receive({ iface: 'edge-perception/0.3', ...m.record });
    case 'look': {
      receive({ iface: 'edge-perception/0.4', kind: 'sensory_status', sense: 'camera', state: 'open',
        frame_ready: true, action: null, nonce: null, why: null, t: 100, clock });
      cycle.port.commit({ requestId: m.id, snapshot: cycle.port.capture(), action: {
        kind: 'visual', action: { action: 'LOOK', gaze: m.gaze } }, validateBeforeSend: () => true });
      return commands[0].command;
    }
    case 'seen': return receive(m.envelope);
    case 'commit': {
      const dispatch = output.commit(cycle.port, m.scope, cycle.port.capture(), m.selected, () => m.allowed === true);
      return { dispatch, commands };
    }
    case 'snapshot': return JSON.parse(cycle.port.capture().text);
    case 'cold': cycle.close(); cycle = createPerceptualCycle(config); return connect().ingress;
    default: throw new Error('unrecognised fixture request');
  }
}
try {
  for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
    try { process.stdout.write(JSON.stringify({ ok: run(JSON.parse(line)) }) + '\n'); }
    catch (error) { process.stdout.write(JSON.stringify({ error: String(error) }) + '\n'); }
  }
} finally { cycle.close(); }
