import { randomStream } from '../attention-cone/allocation.ts';
import type { Rng } from '../attention-cone/allocation.ts';
import type { Answer, Feedback, View } from './reinspection-cases.ts';
import type { ClaimPointer, Mark } from './resume.ts';
import type { Exposure } from './flow.ts';

const families = ['aligned','misleading','noContext','distinct','identical','noMatch','dropout','late','corrected','sensorDrift'] as const;
type Family = typeof families[number];
function permute<T>(values: readonly T[], rng: Rng): T[] {
  const out = [...values];
  for (let i=out.length-1; i>0; i--) {
    const j = Math.floor(rng()*(i+1));
    [out[i],out[j]] = [out[j]!,out[i]!];
  }
  return out;
}
function source(id: string, n: number, generation: number): ClaimPointer {
  return {ref:{id:id+'-'+n+'-'+generation, revision:1}, itemId:0, sourceKey:id+'-record-'+n+'-'+generation};
}

function episode(id: string, family: Family, caseIndex: number, rng: Rng): [View, Feedback, Answer] {
  const winner = rng()<.5 ? 0 : 1;
  const gapMs = [120000,2700000,14400000][caseIndex%3]!;
  const at = 13000 + gapMs;
  const original = [source(id,0,1),source(id,1,1)];
  const coordinates = permute([0,1,2,3],rng);
  const coordinate = (items: number[]) => coordinates.map(index => items[index]!);
  const cues = [coordinate([1,1,1,0]),coordinate(family==='identical'?[1,1,1,0]:[1,1,0,1])];
  const marks: Mark[] = original.map((pointer,i) => ({
    key:id+'-activity-'+i, order:1, at:4200+5600*i, cues:cues[i]!, pointer
  }));
  const situationIds = permute([0,1,2],rng);
  const samples: Exposure[] = [];
  function sense(from: number, until: number, scene: number) {
    for (let t=from; t<until; t+=148+Math.floor(rng()*117)) {
      if (rng()<.055) continue;
      const support = [0,1,2,3].map(index => .015+.085*rng() + Number(index===scene)*(.78+.12*rng()));
      if (rng()<.075) support[(scene+1)%3]! += 1.1;
      samples.push({sequence:samples.length+1, measuredAt:t, receivedAt:t+Math.floor(45*rng()), support});
    }
  }
  sense(0,4150,situationIds[0]!);
  sense(5600,9750,situationIds[family==='identical'?0:1]!);
  const hasContext = !['noContext','identical','dropout','late','corrected'].includes(family);
  if (hasContext) {
    const rival = family==='misleading' || (family==='distinct' && rng()<.45) || (family==='noMatch' && rng()<.5);
    sense(at-2900,at-50,situationIds[rival?1-winner:winner]!);
  }
  const weakDetail = ['dropout','late','corrected'].includes(family) ? .05+.09*rng() : .08+.24*rng();
  const detail = family==='distinct' ? .70+.25*rng() : family==='identical' ? 0 : weakDetail;
  const queryCues = coordinate(winner===0?[1,1,detail,0]:[1,1,0,detail]);

  // Hypotheses carry attribute estimates and detector error rates, never a response identifying the answer.
  const high = .88+.06*rng(), low = .06+.07*rng();
  const design = permute([
    {id:'surface-mark', rates:[high,low,.35]}, {id:'companion-sound', rates:[low,high,.35]},
    {id:'background-colour', rates:[.52,.52,.52]}, {id:'empty-place',rates:[low,low,high]}
  ],rng);
  if (family==='identical') for (const entry of design) entry.rates=[.50,.50,.50];
  const features = design.map(entry => ({id:entry.id,
    positive:original.map((pointer,i) => ({pointer,probability:entry.rates[i]!})),
    noMatchPositive:entry.rates[2]!}));
  const truth = family==='noMatch' ? 2 : winner;
  const measuredAt = at + 85 + Math.floor(95*rng());
  const latency = family==='late' ? 1250+Math.floor(380*rng()) : 190+Math.floor(490*rng());
  const responses = family==='dropout' ? [] : design.map(entry => {
    const expectedRate = entry.rates[truth]!;
    // Detector calibration reversal represents a real failure mode for confident single measurements.
    const actualRate = family==='sensorDrift' ? 1-expectedRate : expectedRate;
    return {feature:entry.id, positive:rng()<actualRate, measuredAt, receivedAt:at+latency};
  });
  const revisions: Feedback['revisions'] = [];
  let target = family==='noMatch' || family==='identical' ? null : original[winner]!;
  if (family==='corrected') {
    const previous = marks[winner]!, t=at+60;
    const replacement: Mark|null = caseIndex%2===0 ? {...previous, at:t, order:2, pointer:source(id,winner,2), replaces:previous.pointer} : null;
    revisions.push({at:t, key:previous.key, order:2, prior:previous.pointer, replacement});
    target = replacement?.pointer ?? null;
  }
  return [{id, marks, samples, at, cues:queryCues, offered:permute(original,rng), features},
    {id, responses, revisions}, {id, family, gapMs, target}];
}

export function* cases(seed: number): Generator<[View,Feedback,Answer]> {
  if (!Number.isSafeInteger(seed)) throw Error('integer seed required');
  const order = randomStream(seed+1);
  let n = 0;
  for (let i=0; i<96; i++) {
    for (const family of permute(families,order)) {
      const k = families.indexOf(family);
      yield episode('r'+seed+'-'+(++n).toString(36),family,i,randomStream(seed+65537*i+10009*k));
    }
  }
}
