import type { Evidence, SourceRef } from '../../src/contracts.ts';
import { frozenCopy } from '../../src/curation-types.ts';
import { MemoryStore } from '../../src/store.ts';

export type Material = 'tool' | 'reply' | 'unknown' | 'expression' | 'cue' | 'dream';
export type SleepCase = Readonly<{
  id: string; material: Material; use: 'sleep-plan' | 'contact-only'; rights: 'cleared' | 'unverified';
  retainUntil: number; action: SourceRef | null; outcome: SourceRef | null;
}>;

export function nativeKey(episode: string, side: 'action' | 'tool' | 'reply' | 'expression') {
  return { source: `synthetic-sleep/${side}`, eventKey: episode };
}

export function openSleepFixture() {
  let wall = 10_000;
  const store = new MemoryStore(':memory:', { clock: { wall: () => wall, monotonic: () => 0 } });
  try {
    const identity = { tenantId: 'synthetic-sleep', subjectId: 'fixture-user', personaId: 'fixture', relationshipId: 'fixture' };
    const scope = store.setLearningConsent(store.ensureScope(identity), true);
    const record = (id: string, side: 'action' | 'tool' | 'reply' | 'expression', speakerRole: Evidence['speakerRole'], mode: Evidence['mode'], text?: string) => {
      const event = store.acceptEvent(scope, { ...nativeKey(id, side), evidence: {
        speakerId: `fixture-${speakerRole}`, speakerRole, mode, occurredAt: wall,
        selectedText: `SYNTHETIC BODY: ${text ?? `${id} ${side}`}`,
      } });
      return { id: event.id, revision: event.revision };
    };
    const entry = (id: string, material: Material): SleepCase => ({ id, material, use: 'sleep-plan', rights: 'cleared',
      retainUntil: 20_000, action: null, outcome: null });
    const pair = (id: string, material: 'tool' | 'reply') => ({ ...entry(id, material),
      action: record(id, 'action', 'assistant', 'observation', material === 'tool' ? 'Read the fixture gauge.' : 'Ask the visitor for a reading.'),
      outcome: material === 'tool' ? record(id, 'tool', 'sensor', 'observation', 'The fixture gauge reads 7.')
        : record(id, 'reply', 'third_party', 'quotation', 'The fixture visitor says it reads 9.') });

    const meter = { ...pair('meter-reading', 'tool'), retainUntil: 12_000 };
    const witness = { ...meter, material: 'reply' as const,
      outcome: record(meter.id, 'reply', 'third_party', 'quotation', 'I saw 9 on that gauge.') };
    const reply = pair('visitor-reply', 'reply');
    const withdrawn = pair('withdrawn-reading', 'tool');
    store.revoke(scope, withdrawn.outcome);
    const misbound = pair('misbound-result', 'tool');
    const missing = { ...entry('missing-result', 'tool'), action: record('missing-result', 'action', 'assistant', 'observation'), outcome: meter.outcome };
    const inputs = frozenCopy([meter, witness, reply,
      { ...pair('contact-use-only', 'tool'), use: 'contact-only' as const },
      { ...pair('unlicensed-reply', 'reply'), rights: 'unverified' as const },
      { ...pair('expired-reading', 'tool'), retainUntil: wall }, withdrawn,
      { ...entry('standalone-expression', 'expression'), outcome: record('standalone-expression', 'expression', 'assistant', 'inference') },
      entry('unpulled-cue', 'cue'), entry('dream-fragment', 'dream'),
      { ...entry('unsettled-action', 'unknown'), action: record('unsettled-action', 'action', 'assistant', 'observation') },
      { ...misbound, outcome: meter.outcome }, missing,
      { ...entry('predicted-result', 'tool'), action: record('predicted-result', 'action', 'assistant', 'observation'),
        outcome: record('predicted-result', 'tool', 'assistant', 'inference') },
      { ...entry('draft-not-issued', 'tool'), action: record('draft-not-issued', 'action', 'assistant', 'inference'),
        outcome: record('draft-not-issued', 'tool', 'sensor', 'observation') },
      { ...entry('unattributed-reply', 'reply'), action: record('unattributed-reply', 'action', 'assistant', 'observation'),
        outcome: record('unattributed-reply', 'reply', 'assistant', 'inference') }, meter]);

    return Object.freeze({ store, scope: Object.freeze(scope), inputs,
      advance(ms: number) {
        if (!Number.isSafeInteger(ms) || ms < 0 || !Number.isSafeInteger(wall + ms)) throw new Error('INVALID_FIXTURE_TIME');
        wall += ms;
      } });
  } catch (error) { store.close(); throw error; }
}
