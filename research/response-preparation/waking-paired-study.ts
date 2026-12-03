/** Deterministic paired virtual-time experiment. It never opens a model, audio device or network. */
import { pathToFileURL } from 'node:url';
import { createPreparationTurn, createSelfProjection, IntentForecast } from './response-preparation.ts';
import type { DraftResult } from './response-preparation.ts';
import { BoundedTiming, CategoricalCue, EvidenceGains, WakingHypotheses } from './waking-hypotheses.ts';

const labels = ['greeting','question','farewell'] as const;
type Intent = typeof labels[number];
const templates = { greeting: 'hello friend', question: 'what happened', farewell: 'goodbye now' };
const fixed = { greeting: 46, question: 38, farewell: 35 };
const branches = labels.map(intent => ({ intent, anticipatedInput: templates[intent], estimatedSavedMs: 55,
  estimatedPreparationMs: fixed[intent], dependencies: ['auditory'] }));
const forecast = new IntentForecast(labels);
for (const label of labels) for (let i = 0; i < 3; i++) forecast.learn(label, [label]);
function random(seed: number) {
  return () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
}
function makeScenes(seed: number, count: number) {
  const rand = random(seed);
  return Array.from({ length: count }, () => {
    const ti = Math.floor(rand() * 3), truth = labels[ti]!;
    const other = () => labels[(ti + 1 + Math.floor(rand() * 2)) % 3]!;
    const initial = rand() < .56 ? truth : other();
    const revision = rand() < .81 ? truth : other(), eye = rand() < .73 ? truth : other();
    const finalAt = 62 + Math.floor(rand() * 91), revisedAt = 14 + Math.floor(rand() * 85);
    const costs = { greeting: 43 + Math.floor(rand() * 34), question: 31 + Math.floor(rand() * 29), farewell: 37 + Math.floor(rand() * 35) };
    return { truth, initial, revision, eye, finalAt, revisedAt, costs, variant: rand() < .22,
      drain: 3 + Math.floor(rand() * 16), rawNullEye: labels[Math.floor(rand() * 3)]! };
  });
}
type Scene = ReturnType<typeof makeScenes>[number];
type Arm = 'cue-model' | 'switch' | 'shuffled-switch' | 'no-preparation' | 'existing' | 'time-only' | 'revised' | 'calibrated' | 'shuffled-revision';
const arms: Arm[] = ['no-preparation','existing','time-only','revised','calibrated','shuffled-revision'];
function timing() {
  return { final: new BoundedTiming(112, .4), costs: Object.fromEntries(labels.map(k => [k, new BoundedTiming(fixed[k], .4)])) as Record<Intent,BoundedTiming> };
}
function distribution(label: Intent, mass: number) {
  return labels.map(intent => ({ intent, mass: intent === label ? mass : (1 - mass) / 2 }));
}
const tokens = (intent: Intent, variation = false) => [labels.indexOf(intent) + 1, 7, 11, variation ? 15 : 13];
type Job = { start: number; end: number; intent: Intent; cancelled: boolean; resolve(result: DraftResult): void; reject(error: Error): void };
type AuditoryCues = Readonly<{ first: CategoricalCue; revision: CategoricalCue }>;
async function simulate(s: Scene, arm: Arm, timer: ReturnType<typeof timing>, learn: boolean, shuffled: Intent, cues?: AuditoryCues) {
  let now = 0, active: Job | null = null, started = 0, workMs = 0;
  const prepared: Intent[] = [];
  const getJob = (): Job | null => active;
  const dynamic = arm !== 'existing' && arm !== 'no-preparation';
  const switching = arm === 'switch' || arm === 'shuffled-switch', model = switching || arm === 'cue-model';
  const plastic = model || arm === 'calibrated' || arm === 'shuffled-revision';
  let switches = 0;
  const cutoff = dynamic ? (plastic ? timer.final.estimateMs : 112) - 12 : Infinity;
  let latest = s.initial;
  const h = new WakingHypotheses(forecast.baseRates());
  const update = (label: Intent, revision: number) => {
    latest = label;
    const p = forecast.probabilities([label]);
    const observations = model && cues ? cues[revision === 1 ? 'first' : 'revision'].alternatives(label, forecast.baseRates())
      : labels.map(intent => ({ intent, mass: p[intent]! }));
    h.observe('auditory', revision, now, observations);
  };
  update(latest, 1);
  const projection = createSelfProjection(); projection.setExternal('auditory','same-turn', { addressed: 'unknown' });
  const owner = createPreparationTurn({ requestId: 'paired', targetKey: 'fixed-target', forecast, readState: projection.read,
    now: () => now, ttlMs: 8000, maxDraftTokens: 4, budgetMs: 115, computePrice: .01,
    ...(dynamic ? { listening: { cutoffMs: cutoff, ...(switching ? { switchDrainMs: 18 } : {}),
      current: (at: number) => ({ text: templates[latest], probabilities: h.probabilities(at) }),
      estimatedMs: (b: typeof branches[number]) => plastic ? timer.costs[b.intent].estimateMs : fixed[b.intent],
      recordCost: (intent: string, elapsed: number, completed: boolean) => { if (learn) timer.costs[intent as Intent].observe(elapsed, completed); },
    } } : {}),
    prepareDraft(req, signal) {
      const intent = req.intent as Intent;
      const promise = new Promise<DraftResult>((resolve, reject) => {
        active = { start: now, end: now + s.costs[intent], intent, cancelled: false, resolve, reject };
        const job = active;
        signal.addEventListener('abort', () => { if (active === job) cancel(job); }, { once: true });
        started++;
      });
      return promise;
    },
  });
  // Settle continuations without a real timer; all latency in this study is on the virtual clock.
  const flush = async () => { await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); };
  let inPrepare = false;
  function prepare() {
    if (arm === 'no-preparation' || inPrepare || now >= cutoff) return;
    inPrepare = true;
    void owner.prepare({ text: templates[latest], features: [latest], observedAtMs: now }, branches).finally(() => { inPrepare = false; });
  }
  function cancel(job: Job) {
    if (!job.cancelled) { job.cancelled = true; job.end = Math.min(job.end, now + s.drain); }
  }
  async function finish(job: Job) {
    active = null; workMs += now - job.start;
    if (job.cancelled) job.reject(new Error('modelled cancellation'));
    else { prepared.push(job.intent); job.resolve({ targetKey:'fixed-target', tokens:tokens(job.intent), workUnits:4 }); }
    await flush();
  }
  prepare(); await flush();
  let revisionAt = s.revisedAt, stopAt = cutoff;
  while (true) {
    const job = getJob();
    now = Math.min(s.finalAt, job?.end ?? Infinity, revisionAt, stopAt);
    if (now === s.finalAt) break; // Foreground wins ties.
    if (now === stopAt) { stopAt = Infinity; if (job) cancel(job); }
    if (now === revisionAt) {
      revisionAt = Infinity;
      if (dynamic && arm !== 'time-only' && now < cutoff) {
        update(arm === 'shuffled-revision' || arm === 'shuffled-switch' ? shuffled : s.revision, 2);
        if (switching && owner.reconsider(branches)) switches++;
        prepare();
      }
    }
    if (job && now === job.end) await finish(job);
    await flush();
  }
  const hint = owner.take({ text:templates[s.truth], features:[s.truth], dependencies:['auditory'] });
  const target = tokens(s.truth, s.variant);
  const verified = hint !== null && target.every((v,i) => hint.draftTokens[i] === v);
  const job = getJob();
  let interference = 0;
  if (job) { cancel(job); interference = job.end - now; now = job.end; await finish(job); }
  if (learn) timer.final.observe(s.finalAt, true);
  if (started > 2) throw new Error('branch cap');
  const output = verified ? [...hint!.draftTokens] : target;
  if (JSON.stringify(output) !== JSON.stringify(target)) throw new Error('foreground result');
  return { started, workMs, interference, verified, switches, latency: 180 + interference - (verified ? 55 : 0),
    initialWrong: s.initial !== s.truth, recovered: s.initial !== s.truth && verified, prepared: prepared.length };
}

function summarize(rows: Awaited<ReturnType<typeof simulate>>[]) {
  const sum = (f: (r: typeof rows[number]) => number) => rows.reduce((s,r) => s + f(r),0);
  const latencies = rows.map(r => r.latency).sort((a,b) => a-b);
  return { turns: rows.length, verified: sum(r => +r.verified), recovered: sum(r => +r.recovered), wrongInitial: sum(r => +r.initialWrong),
    drafts: sum(r => r.started), switches: sum(r => r.switches), draftMs: sum(r => r.workMs), interferenceTurns: sum(r => +(r.interference > 0)),
    meanInterferenceMs: sum(r => r.interference) / rows.length, meanOnsetMs: sum(r => r.latency)/rows.length,
    p95OnsetMs: latencies[Math.ceil(.95 * rows.length) - 1]!, unchangedFormalOutputs: rows.length };
}
function sensory(train: readonly Scene[], test: readonly Scene[]) {
  const base = forecast.baseRates();
  function cell(s: Scene, visual: Intent, w = { auditory: 1, visual: 1, body: 1 }) {
    const h = new WakingHypotheses(base,1000,w);
    h.observe('auditory',1,0,distribution(s.initial,.82));
    h.observe('visual',1,0,distribution(visual,.94));
    return h;
  }
  return [false,true].map(nullCue => {
    const learned = new EvidenceGains(.4);
    for (const s of train) {
      const h = cell(s,nullCue ? s.rawNullEye : s.eye,learned.snapshot());
      learned.update(h.scoreGradient(s.truth,0),.035);
    }
    const evaluate = (mode: 'auditory'|'fixed'|'learned') => {
      let correct = 0, nll = 0;
      for (const s of test) {
        const h = mode === 'auditory' ? new WakingHypotheses(base) : cell(s,nullCue ? s.rawNullEye : s.eye,
          mode === 'learned' ? learned.snapshot() : undefined);
        if (mode === 'auditory') h.observe('auditory',1,0,distribution(s.initial,.82));
        const p = h.probabilities(0);
        correct += +(labels.reduce((a,b) => p[a]! >= p[b]! ? a : b) === s.truth);
        nll -= Math.log(p[s.truth]!);
      }
      return {correct,meanLogLoss:nll/test.length};
    };
    return {scene: nullCue ? 'independent-null-eye' : 'aligned-eye', gains:learned.snapshot(),
      auditory:evaluate('auditory'), fixed:evaluate('fixed'), calibrated:evaluate('learned')};
  });
}
export async function pairedStudy() {
  const train = makeScenes(641297,80), test = makeScenes(3917301,240);
  const timer = timing();
  for (const s of train) await simulate(s,'calibrated',timer,true,s.revision);
  const outcomes: Partial<Record<Arm,ReturnType<typeof summarize>>> = {};
  for (const arm of arms) {
    const rows = [];
    for (const [i,s] of test.entries()) rows.push(await simulate(s,arm,timer,false,test[(i+79)%test.length]!.revision));
    outcomes[arm] = summarize(rows);
  }
  return { clock:'synthetic virtual ms', train:train.length, eval:test.length, calibration: { finalMs:timer.final.estimateMs,
    costs:Object.fromEntries(labels.map(k => [k,timer.costs[k].estimateMs])) }, outcomes, channelControls:sensory(train,test) };
}
export async function confirmatoryStudy() {
  const train = makeScenes(1723907,160), test = makeScenes(9268731,360);
  const timer = timing(), cues = { first:new CategoricalCue(labels), revision:new CategoricalCue(labels) };
  const eyes = { aligned:new CategoricalCue(labels), null:new CategoricalCue(labels) };
  for (const s of train) {
    cues.first.observeConfirmed(s.truth,s.initial); cues.revision.observeConfirmed(s.truth,s.revision);
    eyes.aligned.observeConfirmed(s.truth,s.eye); eyes.null.observeConfirmed(s.truth,s.rawNullEye);
    await simulate(s,'calibrated',timer,true,s.revision);
  }
  const outcomes: Partial<Record<Arm,ReturnType<typeof summarize>>> = {};
  for (const arm of ['no-preparation','existing','calibrated','cue-model','switch','shuffled-switch'] as const) {
    const rows = [];
    for (const [i,s] of test.entries()) rows.push(await simulate(s,arm,timer,false,test[(i+79)%test.length]!.revision,cues));
    outcomes[arm]=summarize(rows);
  }
  const prior = forecast.baseRates();
  const sensoryResults = (['aligned','null'] as const).map(kind => {
    const scores = (mode: 'audio'|'raw'|'calibrated') => {
      let correct = 0, loss = 0;
      for (const s of test) {
        const h = new WakingHypotheses(prior), cue = kind === 'aligned' ? s.eye : s.rawNullEye;
        h.observe('auditory',1,0,cues.first.alternatives(s.initial,prior));
        if (mode !== 'audio') h.observe('visual',1,0,mode === 'raw' ? distribution(cue,.94) : eyes[kind].alternatives(cue,prior));
        const p = h.probabilities(0);
        correct += +(labels.reduce((a,b) => p[a]! >= p[b]! ? a : b) === s.truth);
        loss -= Math.log(p[s.truth]!);
      }
      return {correct,meanLogLoss:loss/test.length};
    };
    return {kind,associationProbability:eyes[kind].associationProbability,audio:scores('audio'),raw:scores('raw'),calibrated:scores('calibrated')};
  });
  return {clock:'synthetic virtual ms', train:train.length, eval:test.length, outcomes, sensoryResults};
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  console.log(JSON.stringify(await (process.argv.includes('--confirm') ? confirmatoryStudy() : pairedStudy()),null,2));
}
