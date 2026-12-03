import { samePointer } from './resume.ts';
import { active, attentionArms, recallArms, SCALE } from './types.ts';
import type { Expectation, FlowExpectation, Prediction, Probe, ResponseWindow } from './types.ts';

type FocusPrediction = Extract<Prediction, {type: 'focus'}>;
type Scores = { hits: number; misses: number; elapsed: number };
function emptyWindows(): Scores { return {hits: 0, misses: 0, elapsed: 0}; }
function ratio(sum: number, count: number): number | null {
  return count ? Number((sum / count).toFixed(5)) : null;
}
function distance(first: readonly number[], second: readonly number[]): number {
  if (first.length !== second.length) throw Error('incompatible distributions');
  return first.reduce((sum, value, i) => sum + Math.abs(value - second[i]!), 0) / 2;
}

function measureWindow(probes: Probe[], choices: (number | null)[], window: ResponseWindow, scores: Scores) {
  let previousMatch = false;
  for (let i = 0; i < probes.length; i++) {
    const {t} = probes[i]!;
    if (t < window.start) continue;
    if (t >= window.end) break;
    const match = choices[i] === window.target;
    if (match && previousMatch) {
      scores.hits++;
      scores.elapsed += t - window.start;
      return;
    }
    previousMatch = match;
  }
  scores.misses++;
  scores.elapsed += window.end - window.start;
}

class FocusTotals {
  scenes = 0;
  probes = 0;
  orientError = 0;
  situationError = 0;
  quietMs = 0;
  fluctuation = 0;
  interrupted = 0;
  wrong = 0;
  undecided = 0;
  windows = {orient: emptyWindows(), situation: emptyWindows()};

  add(expected: FlowExpectation, rows: number[][][]) {
    if (rows.length !== expected.probes.length) throw Error('missing readout');
    const choices: {orient: (number|null)[]; situation: (number|null)[]} = {orient: [], situation: []};
    let last: number[] | undefined;
    this.scenes++;
    for (let i = 0; i < rows.length; i++) {
      const probe = expected.probes[i]!, row = rows[i]!;
      if (row.length !== 2) throw Error('missing attention layer');
      const decoded = row.map(vector => {
        if (!vector.every(n => Number.isInteger(n) && n >= 0 && n <= SCALE)) throw Error('invalid prediction');
        return vector.map(n => n / SCALE);
      });
      const orient = decoded[0]!, situation = decoded[1]!;
      const selected = active(situation);
      choices.orient.push(active(orient));
      choices.situation.push(selected);
      this.probes++;
      this.orientError += distance(orient, probe.orient);
      this.situationError += distance(situation, probe.situation);
      const previous = expected.probes[i-1];
      if (last && previous?.quiet && probe.quiet) {
        if (probe.t <= previous.t) throw Error('non-increasing probe time');
        this.quietMs += probe.t - previous.t;
        this.fluctuation += distance(situation, last);
      }
      if (probe.interrupt) {
        this.interrupted++;
        if (selected === null) this.undecided++;
        else if (selected !== active(probe.situation)) this.wrong++;
      }
      last = situation;
    }
    for (const window of expected.windows) measureWindow(expected.probes, choices[window.layer], window, this.windows[window.layer]);
  }

  report() {
    const describe = (value: Scores) => ({
      hits: value.hits, misses: value.misses, cappedMeanMs: ratio(value.elapsed, value.hits + value.misses)
    });
    return {scenes: this.scenes, probes: this.probes,
      orientError: ratio(this.orientError, this.probes), situationError: ratio(this.situationError, this.probes),
      quietVariationPerSecond: ratio(1000 * this.fluctuation, this.quietMs),
      interruption: {probes: this.interrupted, wrong: this.wrong, abstained: this.undecided},
      windows: {orient: describe(this.windows.orient), situation: describe(this.windows.situation)}};
  }
}

class RecallTotals {
  correctReturn = 0;
  wrongReturn = 0;
  abstainOnMatch = 0;
  correctAbstain = 0;
  falseReturn = 0;
  add(expected: Extract<Expectation,{type: 'recall'}>, actual: Extract<Prediction,{type: 'recall'}>['arms'][string]) {
    if (expected.target === null) {
      if (actual === null) this.correctAbstain++;
      else this.falseReturn++;
    } else if (actual === null) this.abstainOnMatch++;
    else if (samePointer(expected.target, actual)) this.correctReturn++;
    else this.wrongReturn++;
  }
  report() {
    const {correctReturn, wrongReturn, abstainOnMatch, correctAbstain, falseReturn} = this;
    return {cases: correctReturn + wrongReturn + abstainOnMatch + correctAbstain + falseReturn,
      correctReturn, wrongReturn, abstainOnMatch, correctAbstain, falseReturn};
  }
}

function bucket<T>(groups: Map<string, Map<string,T>>, key: string, arm: string, make: () => T): T {
  let group = groups.get(key);
  if (!group) { group = new Map(); groups.set(key, group); }
  let entry = group.get(arm);
  if (entry === undefined) { entry = make(); group.set(arm, entry); }
  return entry;
}
function report<T extends {report(): unknown}>(groups: Map<string, Map<string,T>>) {
  return Object.fromEntries(Array.from(groups, ([key, group]) => [
    key, Object.fromEntries(Array.from(group, ([arm, value]) => [arm, value.report()]))
  ]));
}

export class StudyScore {
  private readonly focus = new Map<string, Map<string,FocusTotals>>();
  private readonly recall = new Map<string, Map<string,RecallTotals>>();
  private readonly seen = new Set<string>();

  add(expected: Expectation, actual: Prediction) {
    if (expected.id !== actual.id || expected.type !== actual.type || this.seen.has(actual.id))
      throw Error('duplicate, missing or misaligned case');
    this.seen.add(actual.id);
    const required = expected.type === 'focus' ? attentionArms : recallArms;
    if (Object.keys(actual.arms).length !== required.length || !required.every(arm => Object.hasOwn(actual.arms, arm)))
      throw Error('decision arms do not match the experiment');
    if (expected.type === 'focus' && actual.type === 'focus') {
      for (const arm of attentionArms) {
        const rows: FocusPrediction['arms'][string] = actual.arms[arm]!;
        for (const label of ['all', expected.family]) bucket(this.focus, label, arm, () => new FocusTotals()).add(expected, rows);
      }
    } else if (expected.type === 'recall' && actual.type === 'recall') {
      for (const arm of recallArms) {
        const chosen = actual.arms[arm];
        if (chosen === undefined) throw Error('missing source decision');
        for (const label of ['all', expected.family, 'gapMs-' + expected.gapMs])
          bucket(this.recall, label, arm, () => new RecallTotals()).add(expected, chosen);
      }
    }
  }
  report() { return {cases: this.seen.size, focus: report(this.focus), recall: report(this.recall)}; }
}
