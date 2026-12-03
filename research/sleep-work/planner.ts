import type { RunTicket, SourceRef } from '../../src/contracts.ts';
import { frozenCopy } from '../../src/curation-types.ts';
import type { MemoryStore } from '../../src/store.ts';
import { CoreError } from '../../src/validation.ts';
import { nativeKey, openSleepFixture, type SleepCase } from './fixture.ts';

const rulesVersion = 'synthetic-action-outcome-v1';
type Candidate = { episode: string; basis: 'OBSERVED_TOOL_RESULT' | 'ATTRIBUTED_REPLY'; action: SourceRef; outcome: SourceRef };
type Exclusion = 'PURPOSE_NOT_ALLOWED' | 'RIGHTS_NOT_CLEARED' | 'RETENTION_EXPIRED' | 'SELF_EXPRESSION_ONLY' |
  'UNPULLED_CUE_ONLY' | 'DREAM_NOT_OBSERVED' | 'OUTCOME_UNKNOWN' | 'UNSUPPORTED_MATERIAL' | 'MISSING_SOURCE' |
  'SOURCE_BINDING_CHANGED' | 'ACTION_NOT_OBSERVED' | 'RESULT_NOT_OBSERVED' | 'REPLY_NOT_ATTRIBUTED' | 'STALE_SOURCE';

function select(store: MemoryStore, ticket: RunTicket, entry: SleepCase, asOf: number): Candidate | Exclusion {
  if (entry.use !== 'sleep-plan') return 'PURPOSE_NOT_ALLOWED';
  if (entry.rights !== 'cleared') return 'RIGHTS_NOT_CLEARED';
  if (!Number.isSafeInteger(entry.retainUntil) || asOf >= entry.retainUntil) return 'RETENTION_EXPIRED';
  switch (entry.material) {
    case 'expression': return 'SELF_EXPRESSION_ONLY';
    case 'cue': return 'UNPULLED_CUE_ONLY';
    case 'dream': return 'DREAM_NOT_OBSERVED';
    case 'unknown': return 'OUTCOME_UNKNOWN';
    case 'reply': case 'tool': break;
    default: return 'UNSUPPORTED_MATERIAL';
  }
  if (!entry.action || !entry.outcome) return 'MISSING_SOURCE';
  try {
    const action = store.selectedEventForRun(ticket, nativeKey(entry.id, 'action'));
    if (!action) return 'MISSING_SOURCE';
    if (action.ref.id !== entry.action.id || action.ref.revision !== entry.action.revision) return 'SOURCE_BINDING_CHANGED';
    if (action.evidence.speakerRole !== 'assistant' || action.evidence.mode !== 'observation') return 'ACTION_NOT_OBSERVED';
    const outcome = store.selectedEventForRun(ticket, nativeKey(entry.id, entry.material));
    if (!outcome) return 'MISSING_SOURCE';
    if (outcome.ref.id !== entry.outcome.id || outcome.ref.revision !== entry.outcome.revision) return 'SOURCE_BINDING_CHANGED';
    if (entry.material === 'tool' && (outcome.evidence.speakerRole !== 'sensor' || outcome.evidence.mode !== 'observation')) return 'RESULT_NOT_OBSERVED';
    if (entry.material === 'reply' && (outcome.evidence.speakerRole !== 'third_party' || outcome.evidence.mode !== 'quotation')) return 'REPLY_NOT_ATTRIBUTED';
    return { episode: entry.id, basis: entry.material === 'tool' ? 'OBSERVED_TOOL_RESULT' : 'ATTRIBUTED_REPLY', action: action.ref, outcome: outcome.ref };
  } catch (error) {
    if (error instanceof CoreError && error.code === 'STALE_SOURCE') return 'STALE_SOURCE';
    throw error;
  }
}

export function openSyntheticSleepWork() {
  const fixture = openSleepFixture();
  const { store, scope, inputs } = fixture;
  let previous = new Set<string>();
  function bindPlan() {
    if (!store.scope(scope.id).learningAllowed) throw new CoreError('LEARNING_NOT_ALLOWED');
    const ticket = store.beginRun(scope);
    return function plan() {
      store.validateRun(ticket);
      const { asOf } = store.curationSnapshot(ticket, []);
      const current = new Map<string, Candidate>();
      const decisions = inputs.map(entry => {
        const selected = select(store, ticket, entry, asOf);
        if (typeof selected === 'string') return { episode: entry.id, reason: selected };
        const key = JSON.stringify([selected.action.id, selected.action.revision, selected.outcome.id, selected.outcome.revision]);
        if (current.has(key)) return { episode: entry.id, reason: 'DUPLICATE_SOURCE_PAIR' };
        current.set(key, selected);
        return { episode: entry.id, reason: selected.basis };
      });
      store.validateRun(ticket);
      const result = frozenCopy({ stage: 'PLAN_ONLY' as const, rulesVersion, candidates: [...current.values()], decisions,
        added: [...current.keys()].filter(key => !previous.has(key)).length,
        removed: [...previous].filter(key => !current.has(key)).length });
      previous = new Set(current.keys());
      return result;
    };
  }
  return { fixture, bindPlan, close: () => store.close() };
}
