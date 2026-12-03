/** One RAM integral of observed native foreground intervals. No CPU-utilization or energy inference. */
export function createCoreActivityObservation(startMs: number) {
  let at = startMs, running = false, area = 0, cut = startMs, cutArea = 0, uncertain = false;
  const finite = (n: number) => { if (!Number.isFinite(n) || n < 0) throw new Error('ACTIVITY_TIME'); };
  finite(at);
  function advance(next: number) {
    finite(next); if (next < at) throw new Error('ACTIVITY_CLOCK');
    if (running) area += next - at;
    at = next;
  }
  return Object.freeze({
    active: () => running,
    markUnknown() { uncertain = true; },
    align(next: number) { if (running || area !== 0) throw new Error('ACTIVITY_STARTED'); advance(next); cut = next; },
    begin(next: number) { advance(next); if (running) uncertain = true; running = true; },
    end(next: number) { advance(next); if (!running) uncertain = true; running = false; },
    read(from: number, to: number, unobservedPhysicalWork: boolean): number | null {
      finite(from); advance(to);
      const known = from === cut && !uncertain && !unobservedPhysicalWork && to >= from;
      const result = known ? to === from ? 0 : (area - cutArea) / (to - from) : null;
      cut = to; cutArea = area; uncertain = unobservedPhysicalWork;
      return result === null || result < 0 || result > 1 ? null : result;
    },
  });
}
