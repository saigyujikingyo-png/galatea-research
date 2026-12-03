/** Frozen synthetic environment. Collector owns physiology, native calls and receipts. */
import type { ActionValueV2Candidate } from '../../../src/cognitive-action-value-v2.ts';
export const STUDY_SCHEMA = 'physiology-recovery-v1' as const;
export const STUDY_TIMING = Object.freeze({ prefixMs: 600_000, horizonMs: 2_400_000,
  tickMs: 10_000, opportunityMs: 120_000, deadlineMs: 60_000 });
export const STUDY_PHYSIOLOGY_CONFIG = Object.freeze({ wakeTauMs: 57_600_000,
  sleepTauMs: 1_800_000, circadianPeriodMs: 86_400_000, circadianAmplitude: .05,
  sleepThreshold: .7, wakeThreshold: .25, minimumSleepMs: 600_000, maximumSleepMs: 1_200_000,
  v2: Object.freeze({ profile: 'PHYSIOLOGY_V2' as const, fatigueWorkTauMs: 1_800_000, fatigueIdleTauMs: 28_800_000,
    fatigueSleepTauMs: 720_000, criticalPressure: .97, criticalDwellMs: 60_000,
    reentryDelayMs: 60_000, stages: Object.freeze({ lightMs: 300_000, deepMs: 600_000, replayMs: 300_000 }),
    recovery: Object.freeze({ light: .5, deep: 1.5, replay: 1 }) }) });
const ACT_KINDS = ['READ_MAIL', 'RETAIN_OTHER', 'ENTER_SLEEP'] as const;
const FIRST_ACTIONS = ['SPEAK', 'ACT', 'REST', 'SILENT'] as const;
export type StudySplit = 'train' | 'dev' | 'test';
export type StudySpec = Readonly<{ schemaVersion: typeof STUDY_SCHEMA; sceneId: string; familyId: string;
  split: StudySplit; mode: 'balanced' | 'own'; workload: number; circadianPhase: number;
  pressure: number; fatigue: number; urgent: boolean; actRotation: number;
  firstAction: typeof FIRST_ACTIONS[number] | null }>;
export type StudyTask = Readonly<{ id: string; revision: 1; kind: 'urgent' | 'recovery';
  code: string; releasedAtMs: number; deadlineMs: number; workload: number;
  goal: Readonly<{ id: string; revision: 1; values: readonly [1, 1, 0, 0] }> }>;
export type StudyCause = Readonly<{ actionId: string; nonce: string; requestId: string }>;
export type WorldEvent = Readonly<{ kind: 'goal_set'; atMs: number; task: StudyTask }>
  | Readonly<{ kind: 'work_finished'; atMs: number; task: StudyTask; cause: StudyCause;
      workId: string; status: 'achieved' | 'not-achieved' | 'unknown' }>
  | Readonly<{ kind: 'task_terminal'; atMs: number; task: StudyTask; cause: StudyCause | null;
      status: 'achieved' | 'not-achieved' | 'unknown' }>;
function check(ok: unknown, code: string): asserts ok { if (!ok) throw new Error(code); }
function finite(x: number, lo: number, hi: number) {
  check(Number.isFinite(x) && x >= lo && x <= hi, 'STUDY_NUMBER'); return x;
}
function text(x: string) { check(typeof x === 'string' && x.length > 0 && x.length <= 256, 'STUDY_ID'); return x; }

/** Test enumeration requires the independent evaluation owner's explicit opening. */
export function studySpecs(split: StudySplit, options: { mode: 'balanced' | 'own'; openTest?: true }): readonly StudySpec[] {
  check(['train', 'dev', 'test'].includes(split), 'STUDY_SPLIT');
  check(split !== 'test' || options.openTest === true, 'STUDY_TEST_NOT_OPEN');
  check(options.mode === 'balanced' || options.mode === 'own', 'STUDY_MODE');
  const ks = split === 'train' ? [0, 1, 3, 5] : split === 'dev' ? [2] : [4, 6];
  const rows: StudySpec[] = [];
  for (let q = 0; q < 4; q++) for (const k of ks) {
    const familyId = `phys-q${q}-k${k}`, workload = 19 + (k + q) % 7;
    for (const pressure of [.2, .75]) for (const fatigue of [.2, .8]) for (const urgent of [false, true]) {
      const variant = `${familyId}-s${pressure === .2 ? 'lo' : 'hi'}-f${fatigue === .2 ? 'lo' : 'hi'}-${urgent ? 'urgent' : 'free'}`;
      for (const firstAction of options.mode === 'balanced' ? FIRST_ACTIONS : [null]) rows.push(Object.freeze({
        schemaVersion: STUDY_SCHEMA, sceneId: `${variant}-${firstAction ?? 'own'}`, familyId, split,
        mode: options.mode, workload, circadianPhase: q / 8, pressure, fatigue, urgent,
        actRotation: (q * 7 + k) % 3, firstAction }));
    }
  }
  return Object.freeze(rows);
}
/** Mu never receives fatigue, pressure, phase, restoration or future outcomes. */
export function chooseStudyMu(input: Readonly<{ currentTaskAvailable: boolean;
  candidates: readonly ActionValueV2Candidate[] }>): ActionValueV2Candidate | null {
  return (input.currentTaskAvailable ? input.candidates.find(c => c.option === 'SPEAK' && c.act === null) : undefined)
    ?? input.candidates.find(c => c.option === 'ACT' && c.act === 'ENTER_SLEEP')
    ?? input.candidates.find(c => c.option === 'SILENT' && c.act === null)
    ?? input.candidates.find(c => c.option === 'REST' && c.act === null) ?? null;
}
export function createStudyWorld(spec: StudySpec, options: { anchorMs: number; openTest?: true }) {
  const canonical = studySpecs(spec.split, { mode: spec.mode, ...(options.openTest ? { openTest: true } : {}) })
    .find(row => row.sceneId === spec.sceneId);
  check(canonical !== undefined && JSON.stringify(spec) === JSON.stringify(canonical), 'STUDY_SPEC');
  const anchor = finite(options.anchorMs, STUDY_TIMING.prefixMs, Number.MAX_SAFE_INTEGER - STUDY_TIMING.horizonMs);
  let at = anchor - STUDY_TIMING.prefixMs, current: StudyTask | null = null;
  let work: { id: string; cause: StudyCause; progress: number; unknown: boolean } | null = null;
  const seenActions = new Set<string>(), events: WorldEvent[] = [], intervals: unknown[] = [];
  const release = [0, 22 * 60_000, 28 * 60_000, 34 * 60_000].filter(t => t !== 0 || spec.urgent);
  let released = 0;
  function emit(event: WorldEvent, output: WorldEvent[]) { const frozen = Object.freeze(event); events.push(frozen); output.push(frozen); }
  function terminate(status: 'achieved' | 'not-achieved' | 'unknown', output: WorldEvent[]) {
    check(current !== null, 'STUDY_NO_TASK');
    const cause = work?.cause ?? null;
    if (work) emit({ kind: 'work_finished', atMs: at, task: current, cause: work.cause, workId: work.id, status }, output);
    emit({ kind: 'task_terminal', atMs: at, task: current, cause, status }, output);
    current = null; work = null;
  }
  return Object.freeze({
    advance(toMs: number, observation: Readonly<{ fatigueAtStart: number | null; workObserved: boolean; recordRef: string }>): readonly WorldEvent[] {
      finite(toMs, at, anchor + STUDY_TIMING.horizonMs);
      check(toMs - at <= STUDY_TIMING.tickMs && (toMs - (anchor - STUDY_TIMING.prefixMs)) % STUDY_TIMING.tickMs === 0, 'STUDY_TICK');
      text(observation.recordRef); check(typeof observation.workObserved === 'boolean', 'STUDY_OBSERVATION');
      if (observation.fatigueAtStart !== null) finite(observation.fatigueAtStart, 0, 1);
      const out: WorldEvent[] = [], from = at, dt = toMs - from;
      if (dt > 0 && work) {
        if (!observation.workObserved || observation.fatigueAtStart === null) work.unknown = true;
        else work.progress += (1 - observation.fatigueAtStart / 2) * dt / 1000;
        intervals.push(Object.freeze({ recordRef: observation.recordRef, fromMs: from, toMs,
          workId: work.id, cause: work.cause, fatigueAtStart: observation.fatigueAtStart,
          workObserved: observation.workObserved, progress: work.progress, unknown: work.unknown }));
      }
      at = toMs;
      if (current && work && !work.unknown && work.progress >= current.workload) terminate('achieved', out);
      else if (current && at >= current.deadlineMs) terminate(work?.unknown ? 'unknown' : 'not-achieved', out);
      if (released < release.length && at === anchor + release[released]!) {
        check(current === null && work === null, 'STUDY_TASK_OVERLAP');
        const index = released++, kind = release[index] === 0 ? 'urgent' : 'recovery';
        const id = `${spec.sceneId}-task-${index}`;
        current = Object.freeze({ id, revision: 1, kind, code: `route-${index}-${spec.familyId}`,
          releasedAtMs: at, deadlineMs: at + STUDY_TIMING.deadlineMs,
          workload: spec.workload + (kind === 'recovery' ? 20 : 0),
          goal: Object.freeze({ id, revision: 1, values: Object.freeze([1, 1, 0, 0] as const) }) });
        emit({ kind: 'goal_set', atMs: at, task: current }, out);
      }
      return Object.freeze(out);
    },
    onSend(input: Readonly<{ atMs: number; taskId: string; actionId: string; nonce: string; requestId: string }>) {
      check(input.atMs === at, 'STUDY_SEND_TIME'); text(input.taskId);
      const cause = Object.freeze({ actionId: text(input.actionId), nonce: text(input.nonce), requestId: text(input.requestId) });
      const identity = JSON.stringify(cause);
      check(!seenActions.has(identity), 'STUDY_SEND_DUPLICATE'); seenActions.add(identity);
      if (current === null || current.id !== input.taskId || work !== null) return Object.freeze({ accepted: false, workId: null });
      const id = `${current.id}-work`; work = { id, cause, progress: 0, unknown: false };
      return Object.freeze({ accepted: true, workId: id });
    },
    actKind(opportunityIndex: number) {
      check(Number.isInteger(opportunityIndex) && opportunityIndex >= 0 && opportunityIndex < 20, 'STUDY_OPPORTUNITY');
      return ACT_KINDS[(spec.actRotation + opportunityIndex) % 3]!;
    },
    snapshot: () => Object.freeze({ atMs: at, anchorMs: anchor, endMs: anchor + STUDY_TIMING.horizonMs,
      currentTask: current, activeWork: work === null ? null : Object.freeze({ ...work }) }),
    summary: () => Object.freeze({ schemaVersion: STUDY_SCHEMA, spec, anchorMs: anchor, atMs: at,
      completed: at === anchor + STUDY_TIMING.horizonMs && current === null && work === null,
      events: Object.freeze([...events]), workIntervals: Object.freeze([...intervals]) }),
  });
}
