import { isDeepStrictEqual } from 'node:util';
import { captureToolRecordRef } from '../src/memory-trace.ts';
import type { DayRecallConfig } from '../src/perceptual-day-memory.ts';
import type { WakingMemoryPorts } from './cp1-waking-memory-ports.ts';

/** Enable one original check per claim question. A separate owner-provided list names
 * records whose originals may be opened. Choosing an item for recall does not add it. */
export function withWakingClaimAccess(ports: WakingMemoryPorts, permittedRecords: readonly unknown[], current: () => boolean): WakingMemoryPorts {
  if (!Array.isArray(permittedRecords) || typeof current !== 'function') throw new Error('WAKING_CLAIM_ACCESS');
  const allowed = Object.freeze(permittedRecords.map(captureToolRecordRef));
  const dayRecall = ports.perceptualMemory.dayRecall;
  const prior = dayRecall?.authorizeOriginal;
  const authorizeOriginal: NonNullable<DayRecallConfig['authorizeOriginal']> = (...args) => {
    if (!allowed.some(record => isDeepStrictEqual(record, args[0])) || current() !== true) return false;
    return prior === undefined || (prior(...args) === true && current() === true);
  };
  return Object.freeze({ ...ports, perceptualMemory: Object.freeze({ ...ports.perceptualMemory,
    dayRecall: Object.freeze({ ...dayRecall, claimLookupBudget: dayRecall?.claimLookupBudget ?? 1,
      ...(ports.perceptualMemory.permissions.transientRawText ? { authorizeOriginal } : {}) }),
  }) });
}
