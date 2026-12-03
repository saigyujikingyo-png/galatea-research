import { createHash } from 'node:crypto';
import type { TraceProducer } from '../../src/perceptual-memory-formation.ts';

export const syntheticTraceReference = createHash('sha256').update('synthetic memory formation weights').digest('hex');

export function bindSyntheticTraceProducer(): TraceProducer {
  return { referenceDigest: syntheticTraceReference, current: () => true };
}
