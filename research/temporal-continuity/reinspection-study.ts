import { closeSync, openSync, readFileSync, writeSync } from 'node:fs';
import { arms } from './reinspection-cases.ts';
import type { Answer, Arm, CaseDecisions, Decision, Feedback, View } from './reinspection-cases.ts';
import { samePointer } from './resume.ts';

function* read<T>(path: string): Generator<T> {
  const data = readFileSync(path, 'utf8').trimEnd();
  if (data) for (const line of data.split(/\r?\n/)) yield JSON.parse(line) as T;
}
function write(path: string, values: Iterable<unknown>) {
  const fd = openSync(path, 'wx');
  try { for (const value of values) writeSync(fd, JSON.stringify(value)+'\n'); }
  finally { closeSync(fd); }
}
function* paired<A extends {id:string},B extends {id:string}>(a: string, b: string): Generator<[A,B]> {
  const second = read<B>(b), seen = new Set<string>();
  for (const first of read<A>(a)) {
    const next = second.next();
    if (next.done || first.id !== next.value.id || seen.has(first.id)) throw Error('mismatched paired inputs');
    seen.add(first.id);
    yield [first,next.value];
  }
  if (!second.next().done) throw Error('unpaired input');
}

class Counts {
  cases = 0; correct = 0; wrong = 0; missed = 0; correctAbstain = 0; falseReturn = 0;
  checks = 0; used = 0; totalWaitMs = 0; waitMs: number[] = [];
  add(truth: Answer, chosen: Decision) {
    this.cases++;
    if (truth.target && chosen.pointer) {
      if (samePointer(truth.target,chosen.pointer)) this.correct++;
      else this.wrong++;
    } else if (truth.target) this.missed++;
    else if (chosen.pointer) this.falseReturn++;
    else this.correctAbstain++;
    if (chosen.feature !== null) this.checks++;
    if (chosen.usedReading) this.used++;
    this.totalWaitMs += chosen.waitMs;
    this.waitMs.push(chosen.waitMs);
  }
  summary() {
    const {waitMs, ...numbers} = this;
    const ordered = [...waitMs].sort((a,b)=>a-b);
    return {...numbers, meanWaitMs:Number((this.totalWaitMs/this.cases).toFixed(2)),
      p95WaitMs:ordered[Math.ceil(.95*ordered.length)-1]};
  }
}

const [mode, ...args] = process.argv.slice(2);
if (mode === 'views' || mode === 'feedback' || mode === 'expectations') {
  if (args.length!==2) throw Error('supply seed and new output file');
  const {cases} = await import('./reinspection-fixtures.ts');
  function* project() {
    for (const columns of cases(Number(args[0]))) yield columns[mode==='views'?0:mode==='feedback'?1:2];
  }
  write(args[1]!,project());
} else if (mode === 'predict') {
  if (args.length!==3) throw Error('supply views, feedback and new predictions file');
  const {replayCase} = await import('./reinspection-replay.ts');
  function* predictions() {
    for (const [view,feedback] of paired<View,Feedback>(args[0]!,args[1]!)) yield replayCase(view,feedback);
  }
  write(args[2]!,predictions());
} else if (mode === 'score') {
  if (args.length!==2) throw Error('supply expectations and predictions');
  const groups = new Map<string, Map<Arm,Counts>>();
  for (const [truth,pred] of paired<Answer,CaseDecisions>(args[0]!,args[1]!)) {
    for (const label of ['all',truth.family,'gapMs-'+truth.gapMs]) {
      let group = groups.get(label);
      if (!group) { group = new Map(); groups.set(label,group); }
      for (const arm of arms) {
        let counts = group.get(arm);
        if (!counts) { counts = new Counts(); group.set(arm,counts); }
        counts.add(truth,pred.arms[arm]);
      }
    }
  }
  const report = Object.fromEntries(Array.from(groups, ([label,group]) =>
    [label,Object.fromEntries(Array.from(group, ([arm,counts])=>[arm,counts.summary()]))]));
  console.log(JSON.stringify(report,null,2));
} else throw Error('expected views, feedback, expectations, predict or score');
