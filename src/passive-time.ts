import { performance } from 'node:perf_hooks';

/** Only these original readers can be sampled after the last authority I/O without calling user code. */
export const processClock = performance.now.bind(performance);
export const systemWall = Date.now;
type Read = () => number;
const readers = new WeakMap<Read, Read>([[processClock, processClock], [systemWall, systemWall]]);
export const passiveTimeReader = (sample: Read): Read | null => readers.get(sample) ?? null;

/** The optional observer runs only during ordinary sampling. Both reads return the same clock's
 * value; the terminal read is always passive. Useful for deterministic embedded hosts. */
export function createManualLiveChoiceClock(initialMs = 0, onSample?: () => void) {
  const valid = (value: number) => Number.isFinite(value) && value >= 0 && value <= Number.MAX_SAFE_INTEGER;
  if (!valid(initialMs)) throw new RangeError('INVALID_CONFIG');
  let at = initialMs;
  const read = () => at, sample = onSample === undefined ? read : () => { onSample(); return at; };
  readers.set(read, read); readers.set(sample, read);
  return Object.freeze({ read, sample, advanceTo(nextMs: number) {
    if (!valid(nextMs) || nextMs < at) throw new RangeError('INVALID_CONFIG');
    at = nextMs;
  } });
}
