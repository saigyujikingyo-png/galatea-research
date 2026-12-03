/** S2-4: development ground truth (what a synthetic fixture actually said, who said it) is kept apart from her
 * percepts. DEV_BYPASS: written by fixtures and dev checks only; no Core cycle, history or memory function takes
 * this ledger as input, and G-2 checks that truth she did not perceive never reaches a prompt.
 *
 * Third-party speech keeps no words even here: for a percept that arrived event_only the truth row may record the
 * role and the fixture name, never the text. */
import type { RecordRef } from './edge-percept-contract.ts';
import type { RecordStore } from './jsonl-store.ts';
import { fail, label, text } from './sensory-validation.ts';

export const DEV_BYPASS = 'DEV_BYPASS';
export type DevTruthEntry = Readonly<{
  marker: typeof DEV_BYPASS; ref: RecordRef; role: 'user' | 'party' | 'unknown';
  fixture: string; truth_text: string | null; percept_retained: boolean;
}>;
export type DevTruthLedger = Readonly<{ record(entry: Omit<DevTruthEntry, 'marker'>): void; all(): readonly DevTruthEntry[] }>;

export function createDevTruthLedger(store: RecordStore<DevTruthEntry>): DevTruthLedger {
  return Object.freeze({
    record: (entry: Omit<DevTruthEntry, 'marker'>) => {
      if (!entry.percept_retained && entry.truth_text !== null) fail('DEV_TRUTH_THIRD_PARTY_TEXT');
      if (entry.role === 'party' && entry.truth_text !== null) fail('DEV_TRUTH_THIRD_PARTY_TEXT');
      store.append(Object.freeze({ marker: DEV_BYPASS, ref: Object.freeze({ ...entry.ref }), role: entry.role,
        fixture: label(entry.fixture, 256), truth_text: entry.truth_text === null ? null : text(entry.truth_text, 4096),
        percept_retained: entry.percept_retained }));
    },
    all: () => store.all(),
  });
}
