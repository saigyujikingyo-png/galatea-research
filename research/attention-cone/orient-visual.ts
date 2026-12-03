import type { VisualCommand, VisualCrop, VisualResultRecord } from '../../src/visual-glance-contract.ts';
import type { Look, Reading } from './orient-return.ts';

type FrameKey = Readonly<{ source:string; epoch:string; sampleSeq:number; clock:string; frameTime:number }>;
export type FrameWindow = FrameKey & Readonly<{ earliestMs:number; latestMs:number }>;
export type BoundSupport = FrameKey & Readonly<{ action:string; nonce:string; target:string|null; crop:VisualCrop; value:number }>;
type Binding = Readonly<{
  confirm(command:VisualCommand, handedAtMs:number):boolean;
  project(record:VisualResultRecord, score:BoundSupport, frame:FrameWindow, receivedMs:number):Reading|null;
}>;

function sameCrop(a:VisualCrop,b:VisualCrop):boolean {
  return a.x===b.x && a.y===b.y && a.width===b.width && a.height===b.height;
}

/** One owner and camera epoch per episode. Begin before calling the Host. Its own dispatch
 * callback confirms the ordinary command. Receipts cannot create or replace that binding. */
export class NativeLookPort {
  private readonly body:string;
  private readonly session:string;
  private readonly epoch:string;
  private current:object|null=null;
  private lastAt=-Infinity;
  private readonly actions=new Set<string>();
  private readonly nonces=new Set<string>();
  constructor(body:string,session:string,epoch:string) {
    this.body=body;this.session=session;this.epoch=epoch;
  }

  begin(look:Look,zoom:number):Binding {
    if(!Number.isFinite(look.at)||look.at<=this.lastAt)throw Error('original look must advance');
    this.lastAt=look.at;
    const key={};this.current=key;
    let command:Readonly<{action:string;nonce:string;handedAt:number}>|null=null;
    const x=(look.point.x+1)/2,y=(look.point.y+1)/2;
    return {
      confirm:(cmd,handedAt)=>{
        if(this.current!==key||command||cmd.kind!=='look'||cmd.event!==null||cmd.body_id!==this.body
          ||cmd.session!==this.session||cmd.gaze.x!==x||cmd.gaze.y!==y||cmd.gaze.zoom!==zoom
          ||!Number.isFinite(handedAt)||handedAt<look.at||this.actions.has(cmd.action)||this.nonces.has(cmd.nonce))return false;
        this.actions.add(cmd.action);this.nonces.add(cmd.nonce);
        command={action:cmd.action,nonce:cmd.nonce,handedAt};return true;
      },
      project:(record,score,window,receivedMs)=>{
        const f=record.frame;
        if(this.current!==key||!command||record.status!=='seen'||!f||!record.features||!record.crop
          ||record.body_id!==this.body||record.session!==this.session||f.sourceEpoch!==this.epoch
          ||record.action!==command.action||record.nonce!==command.nonce||score.action!==command.action||score.nonce!==command.nonce
          ||record.gaze.x!==x||record.gaze.y!==y||record.gaze.zoom!==zoom||!sameCrop(score.crop,record.crop)
          ||record.features.sourceEpoch!==f.sourceEpoch||record.features.sampleSeq!==f.sampleSeq
          ||score.target!==look.target||!Number.isFinite(score.value)||Math.abs(score.value)>1)return null;
        for(const reading of [window,score]){
          if(reading.source!==f.source||reading.epoch!==f.sourceEpoch||reading.sampleSeq!==f.sampleSeq
            ||reading.clock!==f.clock||reading.frameTime!==f.t)return null;
        }
        if(![window.earliestMs,window.latestMs,receivedMs].every(Number.isFinite)
          ||window.earliestMs<=command.handedAt||window.latestMs<window.earliestMs||receivedMs<window.latestMs)return null;
        this.current=null;
        return {lookId:look.id,target:look.target,seq:f.sampleSeq,measuredAt:window.earliestMs,receivedAt:receivedMs,support:score.value};
      }
    };
  }
}
