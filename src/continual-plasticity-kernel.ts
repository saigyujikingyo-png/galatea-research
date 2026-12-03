/** Bounded Float64 synthetic classifier. No runtime/model/device integration. */
import { createHash } from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { computeReplayKL } from './sleep-replay-core.ts';
import { canonical } from './curation-types.ts';

export const CP = Object.freeze({ parameters: 147, inputs: 5, hidden: 16, classes: 3,
  seeds: Object.freeze([17, 29, 43]), steps: Object.freeze([400, 200, 200]),
  gamma: .95, beta1: .9, beta2: .999, epsilon: 1e-8, learningRate: .01,
  lrDenominator: 800, kl: .1, temperature: 1, arms: Object.freeze([0, 10] as const) });
export type Arm = 0 | 10;
export type Example = Readonly<{ context: number; i: number; j: number; x: number; y: number; target: number }>;
export type Packet = Readonly<{ schema: 'continual-plasticity-block/v1'; family: string; block: readonly number[];
  rows: readonly Readonly<{ tokenIds: readonly number[]; attentionMask: readonly number[]; lossMask: readonly number[] }>[] }>;
export type Cut = { theta: Float64Array; m: Float64Array; v: Float64Array; fisher: Float64Array; anchor: Float64Array;
  globalStep: number; seed: number; rng: number; cycle: number; cursor: number; configDigest: string };
export function requireCP(ok: unknown, code: string): asserts ok { if (!ok) throw new Error('CP_' + code); }
export function cpHash(value: unknown): string { return createHash('sha256').update(canonical(value)).digest('hex'); }
export const CP_CONFIG_DIGEST = cpHash(CP);
export const CP_TOKENIZER = cpHash('synthetic-grid-prefix-c-i-j-label/v1');
export const CP_LAYOUT = cpHash(['Float64LE', ['inputWeight', 16, 5], ['hiddenBias', 16], ['outputWeight', 3, 16], ['outputBias', 3]]);
function integer(n: number, lo: number, hi: number): void { requireCP(Number.isSafeInteger(n) && n >= lo && n <= hi, 'INTEGER'); }
function vector(a: Float64Array, positive = false): void {
  requireCP(a instanceof Float64Array && a.length === CP.parameters && a.every(n => Number.isFinite(n) && (!positive || n >= 0)), 'VECTOR');
}
export function label(x: number, y: number, context: number): number {
  const scores = [x, y, -x-y]; let best = 0;
  for (let k = 1; k < 3; k++) if (scores[k]! > scores[best]!) best = k;
  return (best + context) % 3;
}
export function grid(context: number, development = false): Example[] {
  integer(context, 0, 2); const rows: Example[] = [];
  for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
    const x = (2*i-7)/8 + (development ? 1/32 : 0), y = (2*j-7)/8 - (development ? 1/32 : 0);
    rows.push(Object.freeze({ context, i, j, x, y, target: label(x, y, context) }));
  }
  return rows;
}
export function packet(context: number, a: number, b: number): string {
  integer(context, 0, 2); integer(a, 0, 3); integer(b, 0, 3);
  const rows = grid(context).filter(r => Math.floor(r.i/2) === a && Math.floor(r.j/2) === b)
    .map(r => ({ tokenIds: [context, 3+r.i, 11+r.j, 19+r.target], attentionMask: [1,1,1,1], lossMask: [0,0,0,1] }));
  return JSON.stringify({ schema: 'continual-plasticity-block/v1', family: 'context-' + context, block: [a,b], rows });
}
export function decodePacket(bytes: string): Example[] {
  requireCP(typeof bytes === 'string' && bytes.length <= 4096, 'PACKET');
  const p = JSON.parse(bytes) as Packet;
  requireCP(p?.schema === 'continual-plasticity-block/v1' && Array.isArray(p.block) && p.block.length === 2 &&
    Array.isArray(p.rows) && p.rows.length === 4, 'PACKET');
  const c = p.rows[0]?.tokenIds[0]; requireCP(typeof c === 'number', 'PACKET');
  // Reconstructing the frozen grammar binds all targets, masks, order and family metadata.
  requireCP(bytes === packet(c, p.block[0]!, p.block[1]!), 'PACKET_BYTES');
  return p.rows.map(row => { const i = row.tokenIds[1]!-3, j = row.tokenIds[2]!-11;
    return { context: c, i, j, x: (2*i-7)/8, y: (2*j-7)/8, target: row.tokenIds[3]!-19 }; });
}
export function createCut(seed: number): Cut {
  integer(seed, 1, 0xffff_ffff); let rng = seed >>> 0;
  const random = () => { rng ^= rng << 13; rng ^= rng >>> 17; rng ^= rng << 5; rng >>>= 0; return rng / 0x1_0000_0000; };
  const theta = new Float64Array(147);
  for (let i = 0; i < 80; i++) theta[i] = (2*random()-1)*Math.sqrt(6/21);
  for (let i = 96; i < 144; i++) theta[i] = (2*random()-1)*Math.sqrt(6/19);
  return { theta, m: new Float64Array(147), v: new Float64Array(147), fisher: new Float64Array(147), anchor: theta.slice(),
    globalStep: 0, seed, rng, cycle: -1, cursor: 0, configDigest: CP_CONFIG_DIGEST };
}
export function validateCut(s: Cut): void {
  vector(s.theta); vector(s.m); vector(s.v, true); vector(s.fisher, true); vector(s.anchor);
  integer(s.globalStep, 0, 800); integer(s.seed, 1, 0xffff_ffff); integer(s.rng, 1, 0xffff_ffff);
  integer(s.cycle, -1, 2); integer(s.cursor, 0, 400); requireCP(s.configDigest === CP_CONFIG_DIGEST, 'CONFIG');
  const arrays = [s.theta,s.m,s.v,s.fisher,s.anchor];
  requireCP(new Set(arrays.map(a => a.buffer)).size === arrays.length, 'CUT_ALIAS');
}
export function copyCut(s: Cut): Cut {
  validateCut(s); return { ...s, theta: s.theta.slice(), m: s.m.slice(), v: s.v.slice(), fisher: s.fisher.slice(), anchor: s.anchor.slice() };
}
function tensor(a: Float64Array) {
  const bytes = Buffer.alloc(a.length*8); a.forEach((v,i) => bytes.writeDoubleLE(v,i*8));
  return { dtype: 'Float64LE', shape: [a.length], hex: bytes.toString('hex'), sha256: createHash('sha256').update(bytes).digest('hex') };
}
export function cutEvidence(s: Cut) {
  validateCut(s); const tensors = { theta: tensor(s.theta), m: tensor(s.m), v: tensor(s.v), fisher: tensor(s.fisher), anchor: tensor(s.anchor) };
  const optimizer = { m: tensors.m.sha256, v: tensors.v.sha256, fisher: tensors.fisher.sha256, anchor: tensors.anchor.sha256,
    globalStep: s.globalStep, config: CP, configDigest: s.configDigest };
  const metadata = { seed: s.seed, rng: s.rng, cycle: s.cycle, cursor: s.cursor, globalStep: s.globalStep, configDigest: s.configDigest };
  const weightsDigest = tensors.theta.sha256, optimizerDigest = cpHash(optimizer), rngDigest = cpHash([s.seed,s.rng]),
    dataPositionDigest = cpHash([s.cycle,s.cursor,s.globalStep]);
  return { tensors, metadata, optimizer, weightsDigest, optimizerDigest, rngDigest, dataPositionDigest,
    fullCutDigest: cpHash({ weightsDigest, optimizerDigest, rngDigest, dataPositionDigest }) };
}
export type WorkCounts = { updatesStarted: number; updatesCompleted: number; studentForwards: number; studentBackwards: number;
  teacherForwards: number; fisherForwards: number; fisherClassGradients: number; evaluationForwards: number; finiteDifferenceObjectives: number };
export class PlasticityBudget {
  readonly mode: 'MECHANISM' | 'FORMAL'; readonly updateLimit: number; readonly wallLimitMs: number;
  #start = performance.now(); #counts: WorkCounts = { updatesStarted:0, updatesCompleted:0, studentForwards:0, studentBackwards:0,
    teacherForwards:0, fisherForwards:0, fisherClassGradients:0, evaluationForwards:0, finiteDifferenceObjectives:0 };
  #event: (event: unknown) => void;
  constructor(mode: 'MECHANISM' | 'FORMAL', event: (event: unknown) => void = () => {}) {
    requireCP(mode === 'MECHANISM' || mode === 'FORMAL', 'MODE'); this.mode = mode;
    this.updateLimit = mode === 'FORMAL' ? 4800 : 64; this.wallLimitMs = mode === 'FORMAL' ? 300000 : 120000; this.#event = event;
  }
  check(): void { requireCP(performance.now()-this.#start < this.wallLimitMs, 'WALL_LIMIT'); }
  work(key: Exclude<keyof WorkCounts,'updatesStarted'|'updatesCompleted'>, n: number): void {
    this.check(); integer(n,0,1_000_000);
    if (key === 'finiteDifferenceObjectives') requireCP(this.mode === 'MECHANISM' && this.#counts[key]+n <= 1200, 'FINITE_DIFFERENCE_LIMIT');
    this.#counts[key] += n;
  }
  beginUpdate(): void { this.check(); requireCP(this.#counts.updatesStarted < this.updateLimit, 'UPDATE_LIMIT');
    this.#counts.updatesStarted++; this.#event({ event:'UPDATE_STARTED', ...this.report() }); }
  completeUpdate(): void { this.#counts.updatesCompleted++; this.#event({ event:'UPDATE_COMPLETED', ...this.report() }); }
  report() { return { mode:this.mode, ...this.#counts, elapsedMs:performance.now()-this.#start, updateLimit:this.updateLimit, wallLimitMs:this.wallLimitMs }; }
}
type Cache = { input: number[]; hidden: Float64Array; logits: number[]; probabilities: number[]; logProbabilities: number[] };
function forward(theta: Float64Array, row: Example): Cache {
  const input = [row.x,row.y,Number(row.context===0),Number(row.context===1),Number(row.context===2)], hidden = new Float64Array(16);
  for (let h=0;h<16;h++) { let z=theta[80+h]!; for(let k=0;k<5;k++) z+=theta[h*5+k]!*input[k]!; hidden[h]=Math.tanh(z); }
  const logits = Array.from({length:3},(_,c) => { let z=theta[144+c]!; for(let h=0;h<16;h++) z+=theta[96+c*16+h]!*hidden[h]!; return z; });
  const max=Math.max(...logits), norm=Math.log(logits.reduce((s,z)=>s+Math.exp(z-max),0));
  const logProbabilities=logits.map(z=>(z-max)-norm), probabilities=logProbabilities.map(Math.exp);
  requireCP(logProbabilities.every(Number.isFinite), 'NONFINITE_FORWARD');
  return {input,hidden,logits,probabilities,logProbabilities};
}
function backward(theta: Float64Array, cache: Cache, dz: readonly number[], out: Float64Array): void {
  const dh=new Float64Array(16);
  for(let c=0;c<3;c++) { out[144+c]=out[144+c]!+dz[c]!;
    for(let h=0;h<16;h++) { const p=96+c*16+h; out[p]=out[p]!+dz[c]!*cache.hidden[h]!; dh[h]=dh[h]!+theta[p]!*dz[c]!; } }
  for(let h=0;h<16;h++) { const d=dh[h]!*(1-cache.hidden[h]!**2); out[80+h]=out[80+h]!+d;
    for(let k=0;k<5;k++) { const p=h*5+k; out[p]=out[p]!+d*cache.input[k]!; } }
}
export function predictLogits(theta: Float64Array, rows: readonly Example[]): number[][] { vector(theta); return rows.map(r=>forward(theta,r).logits); }
export function objective(theta: Float64Array, rows: readonly Example[], oldIndices: readonly number[], teacher: readonly (readonly number[])[],
  fisher: Float64Array, anchor: Float64Array, lambda: Arm, referenceVersionDigest = cpHash(teacher)) {
  vector(theta); vector(fisher,true); vector(anchor); requireCP(rows.length>0 && rows.length<=72 && (lambda===0 || lambda===10), 'OBJECTIVE');
  requireCP(oldIndices.length===teacher.length && new Set(oldIndices).size===oldIndices.length, 'KL_SUPPORT');
  oldIndices.forEach(i=>integer(i,0,rows.length-1)); const caches=rows.map(r=>forward(theta,r)), grad=new Float64Array(147);
  const dz=caches.map((c,i)=>c.probabilities.map((p,y)=>(p-Number(y===rows[i]!.target))/rows.length));
  const ce=-caches.reduce((s,c,i)=>s+c.logProbabilities[rows[i]!.target]!,0)/rows.length;
  let kl=0;
  if(oldIndices.length) {
    for(let j=0;j<oldIndices.length;j++) {
      const result=computeReplayKL({versionDigest:referenceVersionDigest,logits:teacher[j]!}, caches[oldIndices[j]!]!.logits,
        {direction:'PRE_SLEEP_TO_CANDIDATE',referenceVersionDigest,temperature:1,coefficient:CP.kl});
      kl+=result.loss/oldIndices.length;
      for(let c=0;c<3;c++) dz[oldIndices[j]!]![c]=dz[oldIndices[j]!]![c]!+result.candidateGradient[c]!/oldIndices.length;
    }
  }
  rows.forEach((_,i)=>backward(theta,caches[i]!,dz[i]!,grad)); let ewc=0;
  for(let i=0;i<147;i++) { const delta=theta[i]!-anchor[i]!, p=lambda*CP.gamma*fisher[i]!; ewc+=p*delta*delta/2; grad[i]=grad[i]!+p*delta; }
  const loss=ce+kl+ewc; requireCP(Number.isFinite(loss) && grad.every(Number.isFinite),'NONFINITE_GRADIENT');
  return {loss,ce,kl,ewc,gradient:grad};
}
/** The only caller that performs training is the original adapter's submit closure. */
export function advancePlasticity(s: Cut, rows: readonly Example[], oldIndices: readonly number[], teacher: readonly (readonly number[])[],
  lambda: Arm, budget: PlasticityBudget, referenceVersionDigest = cpHash(teacher)) {
  validateCut(s); budget.beginUpdate(); budget.work('studentForwards',rows.length); budget.work('studentBackwards',rows.length);
  const result=objective(s.theta,rows,oldIndices,teacher,s.fisher,s.anchor,lambda,referenceVersionDigest), t=s.globalStep+1, lr=CP.learningRate/(1+s.globalStep/800);
  requireCP(t<=800,'STEP'); const theta=s.theta.slice(),m=s.m.slice(),v=s.v.slice();
  for(let i=0;i<147;i++) { const g=result.gradient[i]!; m[i]=.9*m[i]!+.1*g; v[i]=.999*v[i]!+.001*g*g;
    theta[i]=theta[i]!-lr*(m[i]!/(1-.9**t))/(Math.sqrt(v[i]!/(1-.999**t))+1e-8); }
  vector(theta); vector(m); vector(v,true); s.theta=theta; s.m=m; s.v=v; s.globalStep=t; s.cursor++; budget.completeUpdate();
  return {loss:result.loss,ce:result.ce,kl:result.kl,ewc:result.ewc,learningRate:lr,globalStep:t,fullCutDigest:cutEvidence(s).fullCutDigest};
}
export function predictiveFisher(theta: Float64Array, rows: readonly Example[], budget?: PlasticityBudget): Float64Array {
  vector(theta); requireCP(rows.length>0 && rows.length<=64,'FISHER_ROWS'); const f=new Float64Array(147);
  for(const row of rows) { budget?.work('fisherForwards',1); const c=forward(theta,row);
    for(let y=0;y<3;y++) { budget?.work('fisherClassGradients',1); const g=new Float64Array(147);
      backward(theta,c,c.probabilities.map((p,k)=>Number(k===y)-p),g);
      for(let i=0;i<147;i++) f[i]=f[i]!+c.probabilities[y]!*g[i]!**2/rows.length; }
  }
  vector(f,true); return f;
}
export function consolidate(s: Cut, cycle: number, fresh: readonly Example[], budget: PlasticityBudget): void {
  requireCP(cycle===s.cycle+1 && fresh.length===64,'CONSOLIDATION'); const f=predictiveFisher(s.theta,fresh,budget);
  for(let i=0;i<147;i++) f[i]=CP.gamma*s.fisher[i]!+f[i]!;
  s.fisher=f; s.anchor=s.theta.slice(); s.cycle=cycle; validateCut(s);
}
export function evaluate(theta: Float64Array, budget: PlasticityBudget): number[] {
  return [0,1,2].map(c=> { const rows=grid(c,true); budget.work('evaluationForwards',rows.length);
    const logits=predictLogits(theta,rows); return logits.filter((z,i)=> { let best=0; for(let j=1;j<3;j++) if(z[j]!>z[best]!) best=j; return best===rows[i]!.target; }).length/64; });
}
// CP_PROJECTION_V2
/** Additive v2: the complete v1 region above remains byte-identical. */
export type ProjectionCounts = {referenceForwards:number;referenceBackwards:number;auditForwards:number;
  projectedSteps:number;zeroReferenceSteps:number;emptyReferenceSteps:number;constraintChecks:number;constraintFailures:number};
export class ProjectionBudget extends PlasticityBudget {
  override readonly updateLimit:number=16;
  #projection:ProjectionCounts={referenceForwards:0,referenceBackwards:0,auditForwards:0,projectedSteps:0,
    zeroReferenceSteps:0,emptyReferenceSteps:0,constraintChecks:0,constraintFailures:0};
  constructor(mode:'MECHANISM'|'FORMAL',event:(event:unknown)=>void=()=>{}) {super(mode,event);this.updateLimit=mode==='FORMAL'?2400:16;}
  override work(key:Exclude<keyof WorkCounts,'updatesStarted'|'updatesCompleted'>,n:number):void {
    if(key==='finiteDifferenceObjectives') requireCP(this.report().finiteDifferenceObjectives+n<=64,'PROJECTION_FD_LIMIT');
    super.work(key,n);
  }
  projectionWork(key:keyof ProjectionCounts,n=1):void {this.check();integer(n,0,1_000_000);this.#projection[key]+=n;}
  override report(){return {...super.report(),...this.#projection,mechanism:'ACTUAL_ADAM_STEP_PROJECTION_V2'};}
}
export function projectActualAdamDelta(theta:Float64Array,d0:Float64Array,r:Float64Array,rawNext?:Float64Array) {
  vector(theta);vector(d0);vector(r);if(rawNext)vector(rawNext);
  const s=r.reduce((a,x)=>Math.max(a,Math.abs(x)),0),n=new Float64Array(147);
  let z=0,norm=0;
  if(s!==0) {for(let i=0;i<147;i++){n[i]=r[i]!/s;norm+=n[i]!**2;}norm=Math.sqrt(norm);
    for(let i=0;i<147;i++){n[i]=n[i]!/norm;z+=n[i]!*d0[i]!;}}
  requireCP(Number.isFinite(norm)&&Number.isFinite(z),'PROJECTION_NONFINITE');
  const projected=s!==0&&z>0,thetaNext=new Float64Array(147),delta=new Float64Array(147);let q=0,scale=0;
  for(let i=0;i<147;i++) {
    thetaNext[i]=projected?theta[i]!+(d0[i]!-z*n[i]!):(rawNext?rawNext[i]!:theta[i]!+d0[i]!);
    delta[i]=thetaNext[i]!-theta[i]!;q+=n[i]!*delta[i]!;
    scale+=Math.abs(n[i]!)*(Math.abs(theta[i]!)+Math.abs(thetaNext[i]!)+Math.abs(d0[i]!));
  }
  const tau=512*Number.EPSILON*Math.max(1,scale);
  requireCP(thetaNext.every(Number.isFinite)&&delta.every(Number.isFinite)&&Number.isFinite(q)&&Number.isFinite(tau),'PROJECTION_NONFINITE');
  return {thetaNext,delta,normal:n,referenceMaxAbs:s,proposalDot:z,q,tau,projected,
    status:s===0?'ZERO_REFERENCE':projected?'PROJECTED':'SAFE',valid:q<=tau};
}
export function projectionReferenceGradient(theta:Float64Array,rows:readonly Example[],budget:ProjectionBudget) {
  vector(theta);requireCP(rows.length<=8,'REFERENCE_ROWS');const gradient=new Float64Array(147),contexts=new Map<number,{count:number;sum:number}>();
  for(const row of rows) {
    budget.projectionWork('referenceForwards');const c=forward(theta,row);budget.projectionWork('referenceBackwards');
    backward(theta,c,c.probabilities.map((p,k)=>(p-Number(k===row.target))/rows.length),gradient);
    const group=contexts.get(row.context)??{count:0,sum:0};group.count++;group.sum-=c.logProbabilities[row.target]!;contexts.set(row.context,group);
  }
  vector(gradient);return {gradient,contexts:Array.from(contexts,([context,g])=>({context,count:g.count,ce:g.sum/g.count}))};
}
/** One original lambda=0 proposal, then a parameter-only projection; never rewrites moments. */
export function advanceProjectedPlasticity(s:Cut,rows:readonly Example[],oldIndices:readonly number[],teacher:readonly (readonly number[])[],
  budget:ProjectionBudget,referenceVersionDigest=cpHash(teacher)) {
  validateCut(s);const oldRows=oldIndices.map(i=>rows[i]!),reference=projectionReferenceGradient(s.theta,oldRows,budget),proposal=copyCut(s);
  // This call preserves the exact v1 CE/KL/Adam/LR operation and summation order.
  // Its actual numerical proposal is charged even if the later constraint fails.
  const legacy=advancePlasticity(proposal,rows,oldIndices,teacher,0,budget,referenceVersionDigest),d0=new Float64Array(147);
  for(let i=0;i<147;i++) d0[i]=-(legacy.learningRate*(proposal.m[i]!/(1-.9**proposal.globalStep))/
    (Math.sqrt(proposal.v[i]!/(1-.999**proposal.globalStep))+1e-8));
  const projected=projectActualAdamDelta(s.theta,d0,reference.gradient,proposal.theta);
  if(oldRows.length===0)budget.projectionWork('emptyReferenceSteps');
  else if(projected.referenceMaxAbs===0)budget.projectionWork('zeroReferenceSteps');
  else budget.projectionWork('constraintChecks');
  if(projected.projected)budget.projectionWork('projectedSteps');
  if(!projected.valid){budget.projectionWork('constraintFailures');requireCP(false,
    `PROJECTION_RESIDUAL q=${projected.q} tau=${projected.tau} proposalDot=${projected.proposalDot}`);}
  const momentsBefore=cpHash([tensor(proposal.m).sha256,tensor(proposal.v).sha256,proposal.globalStep]);
  proposal.theta=projected.thetaNext;
  const after=new Map<number,{count:number;sum:number}>();
  for(const row of oldRows){budget.projectionWork('auditForwards');const c=forward(proposal.theta,row),g=after.get(row.context)??{count:0,sum:0};
    g.count++;g.sum-=c.logProbabilities[row.target]!;after.set(row.context,g);}
  const audit=reference.contexts.map(g=>({...g,beforeCE:g.ce,afterCE:after.get(g.context)!.sum/g.count}));
  requireCP(momentsBefore===cpHash([tensor(proposal.m).sha256,tensor(proposal.v).sha256,proposal.globalStep]),'PROJECTOR_CHANGED_MOMENTS');
  Object.assign(s,proposal);
  return {...legacy,fullCutDigest:cutEvidence(s).fullCutDigest,projection:{status:oldRows.length?projected.status:'NO_REPLAY',
    referenceMaxAbs:projected.referenceMaxAbs,proposalDot:projected.proposalDot,storedDeltaDot:projected.q,tau:projected.tau,
    projected:projected.projected,adamMomentsDigest:momentsBefore,audit,lossTiming:'PRE_STEP',cutTiming:'POST_PROJECTED_STEP'}};
}
// CP_ROUTED_V3
export const RR=Object.freeze({schema:'routed-representation/v3',parameters:141,inputs:2,hidden:11,classes:3,heads:3,
  seeds:CP.seeds,steps:CP.steps,beta1:.9,beta2:.999,epsilon:1e-8,learningRate:.01,lrDenominator:800,kl:.1,temperature:1});
export const RR_CONFIG=cpHash(RR),RR_LAYOUT=cpHash(['Float64LE','encoder:11x2+11','heads:3x(3x11+3)','block-clock:4']);
export type RoutedArm='CONTROL'|'STABLE';
type Four<T>=[T,T,T,T];
export type RoutedCut={schema:'routed-cut/v3';configDigest:string;layoutDigest:string;arm:RoutedArm;theta:Float64Array;m:Float64Array;v:Float64Array;
  clocks:Four<number>;frozen:Four<boolean>;seed:number;rng:number;globalStep:number;cycle:number;cursor:number};
type RoutedWorkKind='STUDENT'|'TEACHER'|'DEV'|'TRAIN_DIAGNOSTIC'|'MECHANISM'|'FD';
export class RoutedBudget extends PlasticityBudget {
  override readonly updateLimit:number=8;
  #blocks={encoderForwards:0,headForwards:[0,0,0],encoderBackwards:0,headBackwards:[0,0,0],
    diagnosticTrainForwards:0,mechanismForwards:0,mechanismBackwards:0,finiteDifferenceForwards:0};
  constructor(mode:'MECHANISM'|'FORMAL',event:(event:unknown)=>void=()=>{}){super(mode,event);this.updateLimit=mode==='FORMAL'?4800:8;}
  override work(key:Exclude<keyof WorkCounts,'updatesStarted'|'updatesCompleted'>,n:number):void{
    if(key==='finiteDifferenceObjectives')requireCP(this.report().finiteDifferenceObjectives+n<=32,'ROUTED_FD_LIMIT');super.work(key,n);
  }
  forward(kind:RoutedWorkKind,context:number):void{
    this.check();integer(context,0,2);this.#blocks.encoderForwards++;this.#blocks.headForwards[context]!++;
    if(kind==='STUDENT')this.work('studentForwards',1);else if(kind==='TEACHER')this.work('teacherForwards',1);
    else if(kind==='DEV')this.work('evaluationForwards',1);else if(kind==='TRAIN_DIAGNOSTIC')this.#blocks.diagnosticTrainForwards++;
    else if(kind==='FD')this.#blocks.finiteDifferenceForwards++;else this.#blocks.mechanismForwards++;
  }
  backward(kind:RoutedWorkKind,context:number):void{
    this.check();this.#blocks.encoderBackwards++;this.#blocks.headBackwards[context]!++;
    if(kind==='STUDENT')this.work('studentBackwards',1);else this.#blocks.mechanismBackwards++;
  }
  override report(){return {...super.report(),...this.#blocks,headForwards:[...this.#blocks.headForwards],headBackwards:[...this.#blocks.headBackwards],
    schema:'routed-work/v3',fisherPerformed:false,projectionPerformed:false};}
}
function routedVector(a:Float64Array,positive=false){requireCP(a instanceof Float64Array&&a.length===141&&a.every(x=>Number.isFinite(x)&&(!positive||x>=0)),'ROUTED_VECTOR');}
const routedSpan=(b:number):readonly [number,number]=>b===0?[0,33]:[33+(b-1)*36,33+b*36];
export function validateRoutedCut(s:RoutedCut):void{
  requireCP(s.schema==='routed-cut/v3'&&s.configDigest===RR_CONFIG&&s.layoutDigest===RR_LAYOUT&&(s.arm==='CONTROL'||s.arm==='STABLE'),'ROUTED_IDENTITY');
  routedVector(s.theta);routedVector(s.m);routedVector(s.v,true);requireCP(new Set([s.theta.buffer,s.m.buffer,s.v.buffer]).size===3,'ROUTED_ALIAS');
  integer(s.seed,1,0xffff_ffff);integer(s.rng,1,0xffff_ffff);integer(s.globalStep,0,800);integer(s.cycle,-1,2);integer(s.cursor,0,400);
  requireCP(Array.isArray(s.clocks)&&s.clocks.length===4&&Array.isArray(s.frozen)&&s.frozen.length===4,'ROUTED_BLOCK_STATE');
  for(let b=0;b<4;b++){integer(s.clocks[b]!,0,s.globalStep);requireCP(typeof s.frozen[b]==='boolean','ROUTED_FROZEN');
    requireCP(s.frozen[b]===(b===0?s.arm==='STABLE'&&s.cycle>=0:b-1<=s.cycle),'ROUTED_BOUNDARY');
    if(s.clocks[b]===0){const [lo,hi]=routedSpan(b);requireCP(s.m.slice(lo,hi).every(x=>x===0)&&s.v.slice(lo,hi).every(x=>x===0),'ROUTED_UNUSED_MOMENTS');}}
}
export function createRoutedCut(seed:number,arm:RoutedArm):RoutedCut{
  integer(seed,1,0xffff_ffff);let rng=seed>>>0;const random=()=>{rng^=rng<<13;rng^=rng>>>17;rng^=rng<<5;rng>>>=0;return rng/0x1_0000_0000;};
  const theta=new Float64Array(141);for(let i=0;i<22;i++)theta[i]=(2*random()-1)*Math.sqrt(6/13);
  for(let c=0;c<3;c++)for(let i=0;i<33;i++)theta[33+c*36+i]=(2*random()-1)*Math.sqrt(6/14);
  const cut:RoutedCut={schema:'routed-cut/v3',configDigest:RR_CONFIG,layoutDigest:RR_LAYOUT,arm,theta,m:new Float64Array(141),v:new Float64Array(141),
    clocks:[0,0,0,0],frozen:[false,false,false,false],seed,rng,globalStep:0,cycle:-1,cursor:0};validateRoutedCut(cut);return cut;
}
export function copyRoutedCut(s:RoutedCut):RoutedCut{validateRoutedCut(s);return {...s,theta:s.theta.slice(),m:s.m.slice(),v:s.v.slice(),clocks:[...s.clocks],frozen:[...s.frozen]};}
export function routedBlocks(s:RoutedCut){validateRoutedCut(s);return [0,1,2,3].map(b=>{const [lo,hi]=routedSpan(b);
  return {block:b,theta:tensor(s.theta.slice(lo,hi)).sha256,m:tensor(s.m.slice(lo,hi)).sha256,v:tensor(s.v.slice(lo,hi)).sha256,clock:s.clocks[b],frozen:s.frozen[b]};});}
export function routedEvidence(s:RoutedCut){
  validateRoutedCut(s);const tensors={theta:tensor(s.theta),m:tensor(s.m),v:tensor(s.v)},
    metadata={schema:s.schema,configDigest:s.configDigest,layoutDigest:s.layoutDigest,arm:s.arm,seed:s.seed,rng:s.rng,globalStep:s.globalStep,cycle:s.cycle,cursor:s.cursor,clocks:[...s.clocks],frozen:[...s.frozen]};
  const weightsDigest=tensors.theta.sha256,optimizerDigest=cpHash({m:tensors.m.sha256,v:tensors.v.sha256,clocks:metadata.clocks,frozen:metadata.frozen,arm:s.arm,config:RR_CONFIG}),
    rngDigest=cpHash([s.seed,s.rng]),dataPositionDigest=cpHash([s.cycle,s.cursor,s.globalStep]),
    fullCutDigest=cpHash({schema:'routed-cut/v3',layout:RR_LAYOUT,weightsDigest,optimizerDigest,rngDigest,dataPositionDigest});
  return {schema:'routed-numeric-checkpoint/v3',metadata,tensors,weightsDigest,optimizerDigest,rngDigest,dataPositionDigest,fullCutDigest};
}
/** Numerical decoding only. No owner/lease/resume authority is reconstructed. */
export function restoreRoutedCut(value:unknown,expectedDigest:string):RoutedCut{
  requireCP(value!==null&&typeof value==='object'&&!Array.isArray(value)&&/^[a-f0-9]{64}$/.test(expectedDigest),'ROUTED_RELOAD');
  const e=value as ReturnType<typeof routedEvidence>;requireCP(e.schema==='routed-numeric-checkpoint/v3'&&e.metadata&&e.tensors,'ROUTED_RELOAD_SCHEMA');
  const arrays=([ 'theta','m','v'] as const).map(key=>{const t=e.tensors[key];requireCP(t&&t.dtype==='Float64LE'&&t.shape.length===1&&t.shape[0]===141&&
    typeof t.hex==='string'&&t.hex.length===2256&&/^[0-9a-f]+$/.test(t.hex),'ROUTED_RELOAD_TENSOR');
    const bytes=Buffer.from(t.hex,'hex');requireCP(createHash('sha256').update(bytes).digest('hex')===t.sha256,'ROUTED_RELOAD_SHA');
    return Float64Array.from({length:141},(_,i)=>bytes.readDoubleLE(i*8));});
  const m=e.metadata,s:RoutedCut={schema:m.schema,configDigest:m.configDigest,layoutDigest:m.layoutDigest,arm:m.arm,seed:m.seed,rng:m.rng,
    globalStep:m.globalStep,cycle:m.cycle,cursor:m.cursor,clocks:[m.clocks[0]!,m.clocks[1]!,m.clocks[2]!,m.clocks[3]!],
    frozen:[m.frozen[0]!,m.frozen[1]!,m.frozen[2]!,m.frozen[3]!],theta:arrays[0]!,m:arrays[1]!,v:arrays[2]!};
  validateRoutedCut(s);const actual=routedEvidence(s);requireCP(actual.fullCutDigest===expectedDigest&&cpHash(actual)===cpHash(e),'ROUTED_RELOAD_BINDING');return s;
}
function routedForward(theta:Float64Array,row:Example,budget:RoutedBudget,kind:RoutedWorkKind){
  integer(row.context,0,2);integer(row.target,0,2);requireCP(Number.isFinite(row.x)&&Number.isFinite(row.y),'ROUTED_INPUT');budget.forward(kind,row.context);
  const hidden=new Float64Array(11),offset=33+row.context*36;
  for(let h=0;h<11;h++)hidden[h]=Math.tanh(theta[22+h]!+theta[2*h]!*row.x+theta[2*h+1]!*row.y);
  const logits=Array.from({length:3},(_,c)=>{let z=theta[offset+33+c]!;for(let h=0;h<11;h++)z+=theta[offset+c*11+h]!*hidden[h]!;return z;});
  const max=Math.max(...logits),norm=Math.log(logits.reduce((s,z)=>s+Math.exp(z-max),0)),logp=logits.map(z=>z-max-norm);
  requireCP(hidden.every(Number.isFinite)&&logp.every(Number.isFinite),'ROUTED_FORWARD');return {hidden,logits,logp,p:logp.map(Math.exp),offset};
}
export function observeRouted(theta:Float64Array,rows:readonly Example[],budget:RoutedBudget,kind:RoutedWorkKind='MECHANISM'){
  routedVector(theta);requireCP(rows.length<=192,'ROUTED_OBSERVATION_ROWS');return rows.map(row=>routedForward(theta,row,budget,kind));
}
export function routedObjective(theta:Float64Array,rows:readonly Example[],oldIndices:readonly number[],teacher:readonly (readonly number[])[],
  budget:RoutedBudget,kind:'STUDENT'|'MECHANISM'|'FD'='MECHANISM',referenceVersionDigest=cpHash(teacher)){
  routedVector(theta);requireCP(rows.length>0&&rows.length<=72&&oldIndices.length===teacher.length&&new Set(oldIndices).size===oldIndices.length,'ROUTED_OBJECTIVE');
  oldIndices.forEach(i=>integer(i,0,rows.length-1));if(kind==='FD')budget.work('finiteDifferenceObjectives',1);
  const caches=observeRouted(theta,rows,budget,kind),gradient=new Float64Array(141),dz=caches.map((c,i)=>c.p.map((p,k)=>(p-Number(k===rows[i]!.target))/rows.length));
  const ce=-caches.reduce((sum,c,i)=>sum+c.logp[rows[i]!.target]!,0)/rows.length;let kl=0;
  for(let j=0;j<oldIndices.length;j++){const k=oldIndices[j]!,r=computeReplayKL({versionDigest:referenceVersionDigest,logits:teacher[j]!},caches[k]!.logits,
    {direction:'PRE_SLEEP_TO_CANDIDATE',referenceVersionDigest,temperature:1,coefficient:.1});kl+=r.loss/oldIndices.length;
    for(let c=0;c<3;c++)dz[k]![c]=dz[k]![c]!+r.candidateGradient[c]!/oldIndices.length;}
  if(kind!=='FD')for(let i=0;i<rows.length;i++){
    const row=rows[i]!,cache=caches[i]!,d=dz[i]!,dh=new Float64Array(11);budget.backward(kind,row.context);
    for(let c=0;c<3;c++){gradient[cache.offset+33+c]=gradient[cache.offset+33+c]!+d[c]!;
      for(let h=0;h<11;h++){const k=cache.offset+c*11+h;gradient[k]=gradient[k]!+d[c]!*cache.hidden[h]!;dh[h]=dh[h]!+theta[k]!*d[c]!;}}
    for(let h=0;h<11;h++){const g=dh[h]!*(1-cache.hidden[h]!**2);gradient[22+h]=gradient[22+h]!+g;
      gradient[h*2]=gradient[h*2]!+g*row.x;gradient[h*2+1]=gradient[h*2+1]!+g*row.y;}
  }
  requireCP(Number.isFinite(ce+kl)&&gradient.every(Number.isFinite),'ROUTED_GRADIENT');return {loss:ce+kl,ce,kl,gradient};
}
/** Called by the v3 original-adapter submit consumer only, including diagnostics. */
export function advanceRouted(s:RoutedCut,cycle:number,rows:readonly Example[],old:readonly number[],teacher:readonly (readonly number[])[],budget:RoutedBudget,ref:string){
  validateRoutedCut(s);requireCP(cycle===s.cycle+1&&cycle>=0&&cycle<=2,'ROUTED_UPDATE_STAGE');budget.beginUpdate();
  const result=routedObjective(s.theta,rows,old,teacher,budget,'STUDENT',ref),before=routedBlocks(s),next=copyRoutedCut(s),lr=.01/(1+s.globalStep/800),active=[!s.frozen[0],cycle===0,cycle===1,cycle===2];
  for(let b=0;b<4;b++)if(active[b]){requireCP(!s.frozen[b],'ROUTED_FROZEN_UPDATE');next.clocks[b]!++;const age=next.clocks[b]!;const [lo,hi]=routedSpan(b);
    for(let k=lo;k<hi;k++){const g=result.gradient[k]!;next.m[k]=.9*next.m[k]!+.1*g;next.v[k]=.999*next.v[k]!+.001*g*g;
      next.theta[k]=next.theta[k]!-lr*(next.m[k]!/(1-.9**age))/(Math.sqrt(next.v[k]!/(1-.999**age))+1e-8);}}
  next.globalStep++;next.cursor++;validateRoutedCut(next);Object.assign(s,next);budget.completeUpdate();const after=routedBlocks(s);
  for(let b=0;b<4;b++)if(!active[b])requireCP(cpHash(before[b])===cpHash(after[b]),'ROUTED_INACTIVE_DRIFT');
  return {loss:result.loss,ce:result.ce,kl:result.kl,learningRate:lr,globalStep:s.globalStep,activeBlocks:active,
    gradientBlockMaxAbs:[0,1,2,3].map(b=>{const [lo,hi]=routedSpan(b);return result.gradient.slice(lo,hi).reduce((m,x)=>Math.max(m,Math.abs(x)),0);}),
    beforeBlocks:before,afterBlocks:after,fullCutDigest:routedEvidence(s).fullCutDigest,lossTiming:'PRE_STEP'};
}
export function finishRoutedCycle(s:RoutedCut,cycle:number):void{
  validateRoutedCut(s);requireCP(cycle===s.cycle+1&&cycle>=0&&cycle<=2,'ROUTED_FINISH');s.cycle=cycle;s.frozen[cycle+1]=true;
  if(s.arm==='STABLE'&&cycle===0)s.frozen[0]=true;validateRoutedCut(s);
}
export function evaluateRouted(s:RoutedCut,replay:readonly Example[],budget:RoutedBudget){
  validateRoutedCut(s);const selected=new Set(replay.map(r=>`${r.context}/${r.i}/${r.j}`));
  function stats(rows:readonly Example[],caches:ReturnType<typeof observeRouted>,indices:readonly number[]){
    if(indices.length===0)return null;let ce=0,correct=0;for(const i of indices){const c=caches[i]!,row=rows[i]!;ce-=c.logp[row.target]!;
      let best=0;for(let k=1;k<3;k++)if(c.logits[k]!>c.logits[best]!)best=k;if(best===row.target)correct++;}
    return {count:indices.length,ce:ce/indices.length,accuracy:correct/indices.length};
  }
  const dev=[0,1,2].map(context=>{const rows=grid(context,true),caches=observeRouted(s.theta,rows,budget,'DEV');
    return {context,...stats(rows,caches,rows.map((_,i)=>i))!,featureDigest:tensor(Float64Array.from(caches.flatMap(c=>Array.from(c.hidden)))).sha256};});
  const train=Array.from({length:s.cycle+1},(_,context)=>{const rows=grid(context),caches=observeRouted(s.theta,rows,budget,'TRAIN_DIAGNOSTIC'),
    yes=rows.flatMap((r,i)=>selected.has(`${context}/${r.i}/${r.j}`)?[i]:[]),no=rows.flatMap((r,i)=>selected.has(`${context}/${r.i}/${r.j}`)?[]:[i]);
    return {context,all:stats(rows,caches,rows.map((_,i)=>i))!,replaySelected:stats(rows,caches,yes),replayUnselected:stats(rows,caches,no),
      featureDigest:tensor(Float64Array.from(caches.flatMap(c=>Array.from(c.hidden)))).sha256};});
  return {accuracy:dev.map(d=>d.accuracy),dev,train,headDigests:routedBlocks(s).slice(1).map(b=>b.theta),
    selectionMeaning:'OLD_REPLAY_ROWS_IN_THIS_COMPLETED_CYCLE',cutDigest:routedEvidence(s).fullCutDigest};
}
