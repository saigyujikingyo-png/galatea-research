import { OrientReturn } from './orient-return.ts';
import type { InternalState, Regulator } from './orient-regulator.ts';
import type { Scene, Truth } from './orient-scenes.ts';
import { PendingEpisodes, samePointer } from '../temporal-continuity/resume.ts';

export type Arm = 'fixed'|'learned'|'shuffled'|'fast-only'|'kelly-off';
export type StudyArm = Arm|'fresh-two';
export const arms:readonly Arm[]=['fixed','learned','shuffled','fast-only','kelly-off'];
export type Visit = {at:number; target:string|null; read:number|null; step:boolean; switched:boolean; returned:boolean; tiltedCandidates?:number};
export type Trace = { id:string; visits:Visit[]; returnIds:string[]; returnAttempts:number; endingForeground:string|null };

/** Only the reading for the actual chosen target is delivered. No labels, unchosen readings or scene family enter the policy. */
export function replay(scene:Scene, net:Regulator, arm:StudyArm, state:InternalState|null, examine?: (v:Visit)=>void,
  trajectory?:readonly InternalState[]):Trace {
  if (trajectory && trajectory.length!==scene.slots.length) throw Error('state trajectory length differs from the owner clock');
  const orient=new OrientReturn({episode:scene.id,anchor:scene.original,beganAt:0,seed:scene.seed,regulator:net,
    mode:arm==='fixed'?'fixed':'learned',gate:arm==='fast-only'?'fast':arm==='fresh-two'?'fresh-two':'dual',kelly:arm!=='kelly-off'});
  const memory=new PendingEpisodes();
  memory.mark({key:'unfinished',order:1,at:0,cues:[1,0],pointer:scene.original},[1,0,0]);
  memory.mark({key:'other',order:1,at:0,cues:[0,1],pointer:scene.other},[0,1,0]);
  const visits:Visit[]=[], returnIds:string[]=[];
  let returnAttempts=0;
  for (const [seq,slot] of scene.slots.entries()) {
    // Owner's independent completion notification is delivered for both tracks, including non-events.
    let returned=false;
    if (slot.clear.length) {
      if(scene.returnKind==='withdrawn') memory.close('unfinished',2,scene.original);
      const completed=orient.foreground;
      if(completed!==null && slot.clear.includes(completed)) {
        const input={completed,at:slot.at-1,pending:memory,cues:scene.returnKind==='ambiguous'?[1,1]:[1,0],
          situation:[0,0,1],offered:[scene.other,scene.original]};
        const pointer=orient.resume(input);
        returnAttempts++;
        if(pointer) {
          returnIds.push(pointer.sourceKey);
          // This is a synthetic owner receipt; a native CP1 test separately consumes the same kind of pointer.
          returned=orient.commitReturn(input,pointer);
          if (!samePointer(pointer,scene.original)) throw Error('unrelated return');
        }
      }
    }
    const look=orient.look({seq,t:slot.at,home:scene.home,sides:slot.sides,state:trajectory?.[seq] ?? state});
    if(!look) throw Error('missed paid slot');
    const target=look.target, read=slot.readings[target??'home'] ?? null;
    const request=read===null?null:orient.expose({lookId:look.id,target,seq,measuredAt:slot.at+12,receivedAt:slot.at+24,support:read});
    const switched=request!==null && orient.accept(request,slot.at+25);
    const v={at:slot.at,target,read,step:look.exploratoryStep,switched,returned,
      ...(look.tiltedCandidates ? {tiltedCandidates:look.tiltedCandidates} : {})};
    visits.push(v); examine?.(v);
  }
  return {id:scene.id,visits,returnIds,returnAttempts,endingForeground:orient.foreground};
}

export function metrics(t:Trace,truth:Truth,scene:Pick<Scene,'returnKind'|'original'>) {
  if (t.id!==truth.id) throw Error('misaligned episode');
  const real=truth.real!==null, inTime=(v:Visit)=>real && v.target===truth.real && v.at>=truth.start && v.at<truth.end;
  const right=t.visits.find(v=>v.switched && inTime(v));
  const wrong=t.visits.filter(v=>v.switched && !inTime(v)).length;
  const before=right?.at ?? Infinity;
  const returned=t.visits.some(v=>v.returned && v.at>before);
  const eligible=scene.returnKind==='valid', limit=truth.end-truth.start;
  const glance=t.visits.some(v=>inTime(v) && v.read!==null);
  const extra=t.visits.filter(v=>v.target!==null && !inTime(v)).length;
  return {real:+real, eligible:+(real&&eligible), timely:+!!right, captured:+glance, wrong,
    ignored:+(!real&&wrong===0), noiseGlanced:+(!real&&extra>0), resumes:+(returned&&eligible),
    unsafe:t.returnIds.filter(id=>!eligible || id!==scene.original.sourceKey).length,
    wait:real?(right?right.at+25-truth.start:limit):0, visits:t.visits.length, readings:t.visits.filter(v=>v.read!==null).length,
    peripheral:t.visits.filter(v=>v.target!==null).length, exploration:t.visits.filter(v=>v.step).length, extra,
    attempts:t.returnAttempts, decodedTokens:0};
}

export function utility(m:ReturnType<typeof metrics>,truth:Truth):number {
  const latency = m.real ? m.wait/(truth.end-truth.start) : 0;
  return 3*m.timely + 1.5*m.resumes - 3*m.wrong - 3*m.unsafe - .65*latency - .025*m.extra;
}
