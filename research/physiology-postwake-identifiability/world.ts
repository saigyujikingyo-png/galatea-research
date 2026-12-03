/** New fixed train/dev qualification worlds. No physiology, neural state or future-to-input projection. */
import { STUDY_PHYSIOLOGY_CONFIG, chooseStudyMu } from '../physiology-action-value-v2/study/world.ts';
export { STUDY_PHYSIOLOGY_CONFIG, chooseStudyMu };
export const SCHEMA = 'physiology-postwake-identifiability-v1' as const;
export const TIMING = Object.freeze({ prefixMs: 1_260_000, prefixChoiceMs: 600_000,
  tickMs: 10_000, opportunityMs: 120_000, horizonMs: 2_400_000, deadlineMs: 60_000, workload: 46 });
export const FIRST_ACTIONS = Object.freeze(['SPEAK', 'ACT', 'REST', 'SILENT'] as const);
export type FirstAction = typeof FIRST_ACTIONS[number];
export type PostwakeSpec = Readonly<{ schemaVersion: typeof SCHEMA; sceneId: string; familyId: string;
  split: 'train' | 'dev' | 'mechanics'; history: 'never-slept' | 'naturally-woken';
  initialFatigue: .2 | .8; firstAction: FirstAction }>;
const FAMILIES = Object.freeze([
  { id: 'pwi-train-a', split: 'train', minutes: [2, 16, 28] },
  { id: 'pwi-train-b', split: 'train', minutes: [4, 18, 30] },
  { id: 'pwi-train-c', split: 'train', minutes: [2, 20, 32] },
  { id: 'pwi-train-d', split: 'train', minutes: [4, 16, 34] },
  { id: 'pwi-dev-e', split: 'dev', minutes: [2, 18, 34] },
  { id: 'pwi-dev-f', split: 'dev', minutes: [4, 20, 28] },
].map(x => Object.freeze({ ...x, minutes: Object.freeze(x.minutes) })));
function need(v: unknown, code: string): asserts v { if (!v) throw new Error('POSTWAKE_' + code); }
const spec = (familyId: string, split: PostwakeSpec['split'], history: PostwakeSpec['history'],
  initialFatigue: .2 | .8, firstAction: FirstAction): PostwakeSpec => Object.freeze({ schemaVersion: SCHEMA,
  sceneId: `${familyId}-${history}-f${initialFatigue === .2 ? 'low' : 'high'}-${firstAction}`,
  familyId, split, history, initialFatigue, firstAction });
export function postwakeSpecs(split: 'train' | 'dev'): readonly PostwakeSpec[] {
  need(split === 'train' || split === 'dev', 'SPLIT');
  return Object.freeze(FAMILIES.filter(f => f.split === split).flatMap(f =>
    (['never-slept', 'naturally-woken'] as const).flatMap(h => ([.2, .8] as const).flatMap(v =>
      FIRST_ACTIONS.map(a => spec(f.id, split, h, v, a))))));
}
/** Four separate fixture IDs. They cannot appear in a formal train/dev manifest. */
export function mechanicsSpecs(): readonly PostwakeSpec[] {
  return Object.freeze([spec('pwi-mechanics', 'mechanics', 'naturally-woken', .8, 'ACT'),
    spec('pwi-mechanics', 'mechanics', 'naturally-woken', .8, 'SILENT'),
    spec('pwi-mechanics', 'mechanics', 'never-slept', .8, 'SPEAK'),
    spec('pwi-mechanics', 'mechanics', 'never-slept', .2, 'REST')]);
}
export function capturePostwakeSpec(value: PostwakeSpec): PostwakeSpec {
  const rows = value.split === 'mechanics' ? mechanicsSpecs() : postwakeSpecs(value.split);
  const found = rows.find(s => s.sceneId === value.sceneId);
  need(found && JSON.stringify(value) === JSON.stringify(found), 'SPEC'); return found;
}
export type Task = Readonly<{ id: string; revision: 1; code: string; releasedAtMs: number; deadlineMs: number;
  workload: 46; goal: Readonly<{ id: string; revision: 1; values: readonly [1, 1, 0, 0] }> }>;
export type Cause = Readonly<{ actionId: string; nonce: string; requestId: string }>;
export type WorldEvent = Readonly<{ kind: 'goal_set'; atMs: number; task: Task }>
  | Readonly<{ kind: 'work_finished'; atMs: number; task: Task; cause: Cause; workId: string;
      status: 'achieved' | 'not-achieved' | 'unknown' }>
  | Readonly<{ kind: 'task_terminal'; atMs: number; task: Task; cause: Cause | null;
      status: 'achieved' | 'not-achieved' | 'unknown' }>;
export const OBSERVED_RULE = 'Controlled synthetic task rule: a task, if actually released, requires 46 verified work units and expires 60 seconds after release. There is no advance task schedule in this observation.';
export function describeCurrentTask(task: Task | null): string {
  return OBSERVED_RULE + (task === null ? ' There is no current task.'
    : ` Current released task code: ${task.code}. Required work: ${task.workload} units. Released at ${task.releasedAtMs} ms; deadline ${task.deadlineMs} ms in the controlled monotonic clock.`);
}
export function createPostwakeWorld(input: PostwakeSpec, anchorMs: number) {
  const s = capturePostwakeSpec(input), start = anchorMs - TIMING.prefixMs, end = anchorMs + TIMING.horizonMs;
  need(Number.isSafeInteger(start) && start >= 0, 'CLOCK');
  const family = s.split === 'mechanics' ? FAMILIES[0]! : FAMILIES.find(f => f.id === s.familyId)!;
  const releases = family.minutes.map(m => anchorMs + m * 60_000);
  let at = start, released = 0, current: Task | null = null;
  let work: { id: string; cause: Cause; progress: number; unknown: boolean } | null = null;
  const actions = new Set<string>(), events: WorldEvent[] = [], intervals: unknown[] = [];
  const emit = (e: WorldEvent, rows: WorldEvent[]) => { const f = Object.freeze(e); events.push(f); rows.push(f); };
  function terminal(status: 'achieved' | 'not-achieved' | 'unknown', rows: WorldEvent[]) {
    need(current !== null, 'NO_TASK');
    if (work) emit({ kind: 'work_finished', atMs: at, task: current, cause: work.cause, workId: work.id, status }, rows);
    emit({ kind: 'task_terminal', atMs: at, task: current, cause: work?.cause ?? null, status }, rows);
    current = null; work = null;
  }
  return Object.freeze({
    advance(toMs: number, observed: Readonly<{ fatigueAtStart: number | null; workObserved: boolean; recordRef: string }>) {
      need(Number.isSafeInteger(toMs) && toMs >= at && toMs <= end && toMs - at <= TIMING.tickMs
        && (toMs - start) % TIMING.tickMs === 0, 'TICK');
      need(typeof observed.recordRef === 'string' && observed.recordRef.length > 0 && typeof observed.workObserved === 'boolean'
        && (observed.fatigueAtStart === null || Number.isFinite(observed.fatigueAtStart)
          && observed.fatigueAtStart >= 0 && observed.fatigueAtStart <= 1), 'OBSERVATION');
      const from = at, dt = toMs - at, rows: WorldEvent[] = [];
      if (dt > 0 && work) {
        if (!observed.workObserved || observed.fatigueAtStart === null) work.unknown = true;
        else work.progress += (1 - observed.fatigueAtStart / 2) * dt / 1000;
        intervals.push(Object.freeze({ recordRef: observed.recordRef, fromMs: from, toMs,
          workId: work.id, cause: work.cause, fatigueAtStart: observed.fatigueAtStart,
          workObserved: observed.workObserved, progress: work.progress, unknown: work.unknown }));
      }
      at = toMs;
      if (current && work && !work.unknown && at <= current.deadlineMs && work.progress >= current.workload) terminal('achieved', rows);
      else if (current && at >= current.deadlineMs) terminal(work?.unknown ? 'unknown' : 'not-achieved', rows);
      if (released < releases.length && at === releases[released]) {
        need(current === null && work === null, 'OVERLAP');
        const index = released++, id = 'pwi-task-' + index;
        current = Object.freeze({ id, revision: 1, code: 'pwi-work-' + index, releasedAtMs: at,
          deadlineMs: at + TIMING.deadlineMs, workload: 46,
          goal: Object.freeze({ id, revision: 1, values: Object.freeze([1, 1, 0, 0] as const) }) });
        emit({ kind: 'goal_set', atMs: at, task: current }, rows);
      }
      return Object.freeze(rows);
    },
    onSend(value: Cause & Readonly<{ taskId: string; atMs: number }>) {
      need(value.atMs === at && [value.taskId, value.actionId, value.nonce, value.requestId].every(x => typeof x === 'string' && x.length > 0), 'SEND');
      const cause = Object.freeze({ actionId: value.actionId, nonce: value.nonce, requestId: value.requestId });
      const key = JSON.stringify(cause); need(!actions.has(key), 'DUPLICATE_SEND'); actions.add(key);
      if (current === null || current.id !== value.taskId || work !== null) return Object.freeze({ accepted: false, workId: null });
      const id = current.id + '-work'; work = { id, cause, progress: 0, unknown: false };
      return Object.freeze({ accepted: true, workId: id });
    },
    actKind(index: number): 'ENTER_SLEEP' | 'RETAIN_OTHER' {
      need(Number.isInteger(index) && index >= -1 && index < 20, 'OPPORTUNITY');
      return index <= 0 ? 'ENTER_SLEEP' : 'RETAIN_OTHER';
    },
    snapshot: () => Object.freeze({ atMs: at, anchorMs, endMs: end, currentTask: current,
      activeWork: work === null ? null : Object.freeze({ ...work }) }),
    summary: () => Object.freeze({ schemaVersion: SCHEMA, spec: s, anchorMs, atMs: at,
      completed: at === end && released === 3 && current === null && work === null,
      events: Object.freeze([...events]), workIntervals: Object.freeze([...intervals]) }),
  });
}
