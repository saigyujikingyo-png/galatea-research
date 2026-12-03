import { VISUAL_GLANCE_LIMITS } from '../../src/visual-glance-contract.ts';
import { allocate, coneShares, randomStream } from './allocation.ts';
import { clamp, readRegulator, regulate } from './orient-regulator.ts';
import type { Controls, InternalState, Regulator } from './orient-regulator.ts';
import { planReturn } from '../temporal-continuity/reinspection.ts';
import { samePointer } from '../temporal-continuity/resume.ts';
import type { ClaimPointer, PendingEpisodes } from '../temporal-continuity/resume.ts';

export type Point = Readonly<{ x: number; y: number }>;
export type Side = Point & Readonly<{ id: string; salience: number }>;
export type Opportunity = Readonly<{ seq: number; t: number; home: Point; sides: readonly Side[]; state: InternalState|null }>;
export type Look = Readonly<{ id: string; target: string|null; point: Point; search: Point; at: number;
  exploratoryStep: boolean; controls: Controls; tiltedCandidates?:number }>;
export type Reading = Readonly<{ lookId: string; target: string|null; seq: number; measuredAt: number; receivedAt: number; support: number }>;
export type SwitchRequest = Readonly<{ target: string; at: number; lookId: string }>;
type Config = Readonly<{ episode: string; anchor: ClaimPointer; beganAt: number; seed: number; regulator: Regulator;
  mode: 'fixed'|'learned'; gate?: 'dual'|'fast'|'fresh-two'; kelly?: boolean; cadence?: 'stream'|'native-look' }>;
type ReturnInput = Readonly<{ completed: string; at: number; pending: PendingEpisodes; cues: readonly number[];
  situation: readonly number[]; offered: readonly ClaimPointer[] }>;
type Average = { t: number; fast: number; slow: number; positive: number };
const frameLife = 650;
const trackLife = 1800;
const onPlane = (v: number) => Number.isFinite(v) && Math.abs(v) <= 1;
const copyPoint = (p: Point): Point => Object.freeze({x: p.x, y: p.y});
const copyClaim = (p: ClaimPointer): ClaimPointer => Object.freeze({ref:Object.freeze({...p.ref}), itemId:p.itemId, sourceKey:p.sourceKey});

function cosine(a: Point, b: Point): number {
  return clamp((1 + a.x*b.x + a.y*b.y) / (Math.hypot(1,a.x,a.y) * Math.hypot(1,b.x,b.y)), -1, 1);
}

/** Each exposure covers at most 180 ms. Gaps leak to neutral and cannot manufacture sustained support. */
function average(previous: Average|undefined, at: number, value: number, confirmationGap = .8): Average {
  const gap = previous ? (at - previous.t)/1000 : .18;
  const span = Math.min(gap, .18);
  const update = (last: number, tau: number) => last * Math.exp(-gap/tau) + value * -Math.expm1(-span/tau);
  return {t:at, fast:update(previous?.fast ?? 0,.11), slow:update(previous?.slow ?? 0,.64),
    positive:value > .25 ? (gap < confirmationGap ? (previous?.positive ?? 0) : 0) + 1 : 0};
}

export class OrientReturn {
  private readonly config: Config;
  private readonly rng: () => number;
  private readonly peripheral = new Map<string, Average>();
  private readonly sampled = new Map<string, Average>();
  private lastSlot = -1;
  private lastExposure = -1;
  private measured = -Infinity;
  private clock: number;
  private lastOpportunity: number;
  private lastIssued = -Infinity;
  private offset = {x:0, y:0};
  private credit = .5;
  private awaiting: Look|null = null;
  private proposed: SwitchRequest|null = null;
  private active: string|null = null;

  constructor(config: Config) {
    if (!config.episode || !Number.isFinite(config.beganAt) || !Number.isSafeInteger(config.seed)
      || !['fixed','learned'].includes(config.mode) || (config.gate && !['dual','fast','fresh-two'].includes(config.gate)))
      throw Error('invalid orient configuration');
    this.config = {...config, anchor:copyClaim(config.anchor), regulator:readRegulator(config.regulator)};
    this.rng = randomStream(config.seed);
    this.clock = this.lastOpportunity = config.beganAt;
  }
  get foreground(): string|null { return this.active; }

  /** One owner slot buys one original-size look. At most one exposure can settle it. */
  look(input: Opportunity): Look|null {
    const {seq,t,home,sides,state} = input;
    if (!Number.isSafeInteger(seq) || seq < 0 || !Number.isFinite(t)) throw Error('invalid opportunity clock');
    if (t < this.clock || seq <= this.lastSlot || (this.lastSlot >= 0 && t <= this.lastOpportunity)) return null;
    if (this.config.cadence==='native-look' && t-this.lastIssued < VISUAL_GLANCE_LIMITS.minLookIntervalMs) return null;
    if (!onPlane(home.x) || !onPlane(home.y) || sides.length > 7 || new Set(sides.map(s=>s.id)).size !== sides.length
      || sides.some(s=>!s.id || !onPlane(s.x) || !onPlane(s.y) || !Number.isFinite(s.salience) || s.salience < 0 || s.salience > 1))
      throw Error('invalid peripheral tracks');
    const controls = regulate(this.config.regulator,state,this.config.mode);
    const dt = (t-this.lastOpportunity)/1000;
    this.lastIssued = this.lastOpportunity = this.clock = t; this.lastSlot = seq;
    this.awaiting = null; this.proposed = null;
    for (const bank of [this.peripheral,this.sampled]) {
      for (const [key,last] of bank) if (t-last.t >= trackLife) bank.delete(key);
    }
    let onset = false;
    const strengths = sides.map(s=>{
      const prior = this.peripheral.get(s.id);
      const next = average(prior,t,s.salience);
      this.peripheral.set(s.id,next);
      if (next.fast > .65 && (prior?.fast ?? 0) < .48) onset = true;
      return Math.max(.001,next.fast);
    });
    // Fixed draws per opportunity pair ordinary sampling noise across policies.
    const angle = 2*Math.PI*this.rng(), quantile = this.rng();
    this.credit += controls.frequency*dt;
    const step = this.credit >= 1;
    if (step) this.credit %= 1; // Missed opportunities are never replayed in a burst.
    const keep = Math.exp(-controls.pull*dt);
    const length = step ? Math.sqrt(controls.diffusion/controls.frequency) : 0;
    this.offset = {x:clamp(this.offset.x*keep+length*Math.cos(angle),-1,1),
      y:clamp(this.offset.y*keep+length*Math.sin(angle),-1,1)};
    const incumbent = sides.findIndex(s=>s.id===this.active);
    const anchor = incumbent < 0 ? home : sides[incumbent]!;
    const search = copyPoint({x:clamp(anchor.x+this.offset.x,-1,1), y:clamp(anchor.y+this.offset.y,-1,1)});
    const points = [home,...sides];
    let selected = incumbent + 1, tiltedCandidates = 0;
    if (sides.length && (step || onset)) {
      const mass = [.22,...strengths];
      const calibration = this.config.regulator.success;
      const values = [1,...sides.map(s=>{
        if (!calibration || this.config.kelly===false) return 1;
        const previous = this.sampled.get(s.id);
        const gapMs = this.config.cadence==='native-look' ? trackLife : 800;
        const recentPositive = this.active===null && previous && previous.positive>0 && t-previous.t<gapMs;
        const table = recentPositive ? this.config.regulator.afterPositive ?? calibration : calibration;
        const p = table[s.salience < .40 ? 0 : s.salience < .70 ? 1 : 2]!;
        if (p>1/3) tiltedCandidates++;
        // One shared slot. Marginal net payoff 2 to 1; shrink positive allocation by a quarter.
        return 1 + .25*Math.max(0,p - (1-p)/2);
      })];
      const shares = coneShares(mass,points.map(p=>cosine(search,p)),.69,values);
      selected = allocate(shares,1,'residual',()=>quantile).indexOf(1);
    }
    const look = Object.freeze({id:this.config.episode+'/'+seq, target:selected===0 ? null : sides[selected-1]!.id,
      point:copyPoint(points[selected]!), search, at:t, exploratoryStep:step, controls:Object.freeze(controls), ...(tiltedCandidates ? {tiltedCandidates} : {})});
    this.awaiting = look;
    return look;
  }

  expose(input: Reading): SwitchRequest|null {
    const pending = this.awaiting;
    if (!pending || input.lookId!==pending.id || input.target!==pending.target) return null;
    if (!Number.isFinite(input.measuredAt) || !Number.isFinite(input.receivedAt) || !Number.isFinite(input.support)
      || Math.abs(input.support)>1 || !Number.isSafeInteger(input.seq) || input.seq < 0) return null;
    if (input.seq<=this.lastExposure || input.measuredAt<=this.measured || input.measuredAt<=pending.at
      || input.receivedAt<input.measuredAt || input.receivedAt<this.clock || input.receivedAt-pending.at>frameLife) return null;
    this.awaiting=null; this.clock=input.receivedAt; this.measured=input.measuredAt; this.lastExposure=input.seq;
    if (input.target===null || this.active!==null) return null;
    const gap = this.config.cadence==='native-look' ? trackLife/1000 : .8;
    const a = average(this.sampled.get(input.target),input.measuredAt,input.support,gap);
    this.sampled.set(input.target,a);
    const margin = .50 + .052*pending.controls.pull;
    const decision = .31*input.support + .28*a.fast + .41*a.slow;
    const assessed = this.config.gate==='fresh-two' ? input.support : decision;
    const wins = this.config.gate==='fast' ? a.fast > margin : a.positive>=2 && assessed>margin;
    if (!wins) return null;
    this.proposed=Object.freeze({target:input.target,at:this.clock,lookId:pending.id});
    return this.proposed;
  }

  accept(request: SwitchRequest, at: number): boolean {
    if (!this.proposed || request!==this.proposed || !Number.isFinite(at) || at<this.clock || at-request.at>frameLife) return false;
    this.active=request.target; this.proposed=null; this.lastOpportunity=this.clock=at; this.credit=.5; this.offset={x:0,y:0};
    return true;
  }

  /** The owner calls this only after its own accepted return, with its current source page. */
  commitReturn(input: ReturnInput, consumed: ClaimPointer): boolean {
    const wanted = this.resume(input);
    if (!wanted || !samePointer(wanted,consumed)) return false;
    this.active=null; this.awaiting=null; this.proposed=null; this.clock=input.at;
    this.sampled.clear(); this.peripheral.clear(); this.lastOpportunity=this.clock; this.credit=.5; this.offset={x:0,y:0};
    return true;
  }

  /** Explicit owner completion. The old task and the current cue/page must agree. Binding and consumption stay with CP1. */
  resume(input: ReturnInput): ClaimPointer|null {
    if (this.active===null || this.active!==input.completed || !Number.isFinite(input.at) || input.at<this.clock) return null;
    const pick=planReturn(input.pending,{id:this.config.episode+'/return',at:input.at,cues:input.cues,
      situation:input.situation,offered:input.offered,features:[]},'passive');
    const result=pick.kind==='ready' ? pick.pointer : null;
    return result && samePointer(result,this.config.anchor) ? result : null;
  }
}
