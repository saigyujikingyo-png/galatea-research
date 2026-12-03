import { BodyStateOwner } from './body-state.ts';
import type { BodySnapshot } from './body-state.ts';
import { CoreError } from './validation.ts';
import type {
  CognitiveModulationInput,
  ModulationBodyBinding,
  ModulationSnapshotFreshness,
} from './cognitive-modulation.ts';

const snapshotBody = BodyStateOwner.prototype.snapshot;

export type ModulationSourceRead<Snapshot> = Readonly<{ status: 'available'; snapshot: Snapshot }>
  | Readonly<{ status: 'unavailable'; reason: 'missing' | 'unknown'; reportedCode?: string }>;

export function readCognitiveModulationBodySnapshot(owner: BodyStateOwner | null | undefined): ModulationSourceRead<BodySnapshot> {
  if (owner === null || owner === undefined) return Object.freeze({ status: 'unavailable', reason: 'missing' });
  try { return Object.freeze({ status: 'available', snapshot: snapshotBody.call(owner) }); }
  catch (error) {
    if (error instanceof CoreError) return Object.freeze({ status: 'unavailable', reason: 'unknown', reportedCode: error.code });
    return Object.freeze({ status: 'unavailable', reason: 'unknown' });
  }
}

export function readCognitiveModulationBodyInput(
  owner: BodyStateOwner | null | undefined,
  binding: ModulationBodyBinding,
  snapshotClock: ModulationSnapshotFreshness['snapshotClock'],
  validUntilMs: number,
): CognitiveModulationInput['body'] {
  const read = readCognitiveModulationBodySnapshot(owner);
  if (read.status === 'unavailable') return Object.freeze({ status: read.status, reason: read.reason });
  return Object.freeze({ ...read, binding,
    freshness: Object.freeze({ snapshotClock, observedAtMs: read.snapshot.asOfMonotonicMs, validUntilMs }),
  });
}
