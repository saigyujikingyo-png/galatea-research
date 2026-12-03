import { types } from 'node:util';
import { createThalamusReceiver, CHANNELS, AVAILABILITY, encodeThalamus } from './thalamus-bus.ts';
import type { Channel } from './thalamus-bus.ts';
import { withLatentClauseHandover } from './latent-speech.ts';
import type { FirstSayPlayback, LatentFrame, LatentSpeechSource } from './latent-speech.ts';
import type { PlaybackRecord, SayCommand } from './edge-percept-contract.ts';

export type VectorTurn = Readonly<{ turn:bigint; revision:bigint }>;
export type Projection = Readonly<{channel: Exclude<Channel,'fovea'|'intent'|'tool'|'execution'|'execution_ref'>; maxAgeMs:number;
  /** Ten rows. Source features followed by four availability flags. */ weight:readonly (readonly number[])[] }>;
const bad = ():never=>{ throw new Error('THALAMIC_CONFIGURATION'); };
type Receiver = ReturnType<typeof createThalamusReceiver>;
type NativeSession = Readonly<Pick<PlaybackRecord,'body_id'|'session'>>;
type NativeReceipt = Readonly<Pick<PlaybackRecord,'seq'|'played_units'|'complete'>>;
const zeroFeedback = () => Array<number>(10).fill(0);
const sameTurn = (a:VectorTurn|null, b:VectorTurn) => a?.turn === b.turn && a.revision === b.revision;
const maxId = (1n << 64n) - 1n;
const validId = (id:bigint, min:bigint) => typeof id === 'bigint' && id >= min && id <= maxId;

/** One attended request at a time. The original native ingress owns the physical
 * acknowledgement. A numerical projection is optional and may be lost. */
export function createThalamicSpeech(options:Readonly<{
  edge: Receiver; coreDomain:bigint; adapter:number; projections:readonly Projection[];
  /** L2 budget for the additive feedback on this readout only. */
  feedbackNormLimit?: number;
  /** Original native session uniquely associated with this edge receiver's clock domain. */
  executionSource?: NativeSession;
  turnFor:(requestId:string)=>VectorTurn|null; sendVector:(bytes:Uint8Array)=>void;
}>) {
  const feedbackLimit = options.feedbackNormLimit ?? 4;
  if (!Number.isFinite(feedbackLimit) || feedbackLimit <= 0 || feedbackLimit > 1e4 ||
      !validId(options.coreDomain,1n) || !Number.isInteger(options.adapter) || options.adapter <= 0 || options.adapter > 0xffffffff) return bad();
  const session=options.executionSource ? {...options.executionSource} : null;
  if (session && (!session.body_id || !session.session)) return bad();
  const projections=options.projections.map(p=>{
    if (!Number.isFinite(p.maxAgeMs)||p.maxAgeMs<0||p.weight.length!==10) return bad();
    const width=CHANNELS[p.channel].width+4;
    const weight=p.weight.map(row=>{if(row.length!==width||row.some(v=>!Number.isFinite(v)))return bad();return [...row];});
    return {channel:p.channel,maxAgeMs:p.maxAgeMs,weight};
  });
  let seq=0n;
  type Flight={requestId:string;turn:VectorTurn;signal:AbortSignal};
  type Offer={flight:Flight;row:Float32Array;text:string;used:boolean};
  let active:Flight|null=null, publishing:Offer|null=null;
  type Issued={nonce:string;turn:VectorTurn;units:number;receipt?:NativeReceipt};
  const issued=new Map<string,Issued>();

  function project(turn:VectorTurn):number[] {
    const result=zeroFeedback();
    for(const p of projections) {
      const sample=options.edge.read(p.channel);
      if(!sample)continue;
      const {packet,ageLowerBoundMs,ageUpperBoundMs}=sample;
      if(packet.turn!==0n && !sameTurn(packet,turn))continue;
      let status=packet.status;
      if (status==='fresh' || status==='empty') {
        if (ageLowerBoundMs!==null && ageLowerBoundMs>p.maxAgeMs) status='stale';
        else if (ageUpperBoundMs===null || ageUpperBoundMs>p.maxAgeMs) continue;
      }
      for(let k=0;k<10;k++) {
        const weights=p.weight[k]!;
        let delta=weights[packet.values.length+AVAILABILITY[status]]!;
        if(status==='fresh')for(let i=0;i<packet.values.length;i++)delta+=weights[i]!*packet.values[i]!;
        result[k]=result[k]!+delta;
      }
    }
    const norm = Math.hypot(...result);
    if (!Number.isFinite(norm)) return zeroFeedback();
    const scale = norm > feedbackLimit ? feedbackLimit / norm : 1;
    return result.map(value=>Math.fround(value*scale));
  }

  function retainReceipt(record:FirstSayPlayback):boolean {
    const entry=issued.get(record.action);
    if(!entry || !session || record.body_id!==session.body_id || record.session!==session.session ||
        entry.nonce!==record.nonce || record.total_units!==entry.units ||
        !Number.isSafeInteger(record.seq) || record.seq<0) return false;
    const prior=entry.receipt;
    if (prior && (prior.seq!==record.seq || prior.played_units!==record.played_units || prior.complete!==record.complete)) return false;
    entry.receipt={seq:record.seq,played_units:record.played_units,complete:record.complete};
    return true;
  }

  function sendOffer(offer:Offer,command:SayCommand,turn:VectorTurn,requestId?:string,readPlayback?:()=>FirstSayPlayback|null) {
    if(offer.used || active!==offer.flight || offer.flight.signal.aborted || requestId!==offer.flight.requestId ||
        !sameTurn(turn,offer.flight.turn) || command.kind!=='say' || command.text!==offer.text || issued.has(command.action) ||
        (session && (command.body_id!==session.body_id || command.session!==session.session)))return false;
    offer.used=true;
    if (publishing===offer) publishing=null;
    try {
      if (!sameTurn(options.turnFor(requestId),offer.flight.turn) || active!==offer.flight || offer.flight.signal.aborted) return false;
      const packet=encodeThalamus({channel:'intent',status:'fresh',adapter:options.adapter,clock_domain:options.coreDomain,
        seq:++seq,turn:turn.turn,revision:turn.revision,edge_elapsed_ms:null,values:offer.row});
      if (session) {
        if (issued.size>=128) issued.delete(issued.keys().next().value!);
        issued.set(command.action,{nonce:command.nonce,turn:offer.flight.turn,units:[...command.text].length});
        if (readPlayback) try {
          const early=readPlayback();
          if (early?.action===command.action) retainReceipt(early);
        } catch { /* A missing optional cursor cannot suppress the native intent observation. */ }
      }
      options.sendVector(packet);
      return true;
    } catch {
      // A transport/measurement failure cannot stop the already-issued original SAY.
      issued.delete(command.action);
      return false;
    }
  }

  /** Consume the exact pair on vector arrival or after handover if both original
   * inputs arrived inside send. Neither input needs to be submitted again. */
  function reconcileExecution(nativeSeq:number) {
    const p=options.edge.executionRef(nativeSeq);
    if (!session || !p) return null;
    for (const [action,entry] of issued) {
      const receipt=entry.receipt;
      if (receipt?.seq!==nativeSeq || !sameTurn(p,entry.turn) ||
          p.values[0]!==receipt.played_units || p.values[1]!==entry.units ||
          p.values[2]!==Number(receipt.complete)) continue;
      issued.delete(action);
      return {action,source:{...session,seq:nativeSeq},turn:entry.turn,playedUnits:receipt.played_units,complete:receipt.complete};
    }
    return null;
  }

  return Object.freeze({
    bind(source:LatentSpeechSource):LatentSpeechSource {
      return {generate(request,receive) {
        let turn:VectorTurn;
        try {
          const found=options.turnFor(request.requestId);
          if (!found || !validId(found.turn,1n) || !validId(found.revision,0n) || request.signal.aborted) {
            return Promise.reject(new Error('UNKNOWN_VECTOR_TURN'));
          }
          turn={turn:found.turn,revision:found.revision};
        } catch (error) { return Promise.reject(error); }
        let controlBias:number[];
        try { controlBias=project(turn); } catch { controlBias=zeroFeedback(); }
        const flight:Flight={requestId:request.requestId,turn,signal:request.signal};
        active=flight;
        publishing=null;
        let row:Float32Array|null=null, streamOpen=true;
        const closeStream=()=>{
          streamOpen=false;
          row=null;
          if(publishing?.flight===flight)publishing=null;
        };
        const revoke=()=>{ closeStream(); if(active===flight)active=null; };
        function received(frame:LatentFrame) {
          try {
            if(!streamOpen || active!==flight || flight.signal.aborted || !sameTurn(options.turnFor(flight.requestId),turn)) {
              throw new Error('WITHDRAWN_VECTOR_TURN');
            }
            if (frame.kind==='readout') {
              if (frame.values.length!==10) return bad();
              row=Float32Array.from(frame.values);
              if (row.some(value=>!Number.isFinite(value))) return bad();
              receive({kind:'readout',values:Array.from(row)});
            } else if (frame.kind==='clause' && row) {
              const offer={flight,row,text:frame.text,used:false};
              const tagged=withLatentClauseHandover(frame,flight.requestId,(command,readPlayback)=>{
                sendOffer(offer,command,turn,flight.requestId,readPlayback);
              });
              row=null;
              publishing=offer;
              try { receive(tagged); } finally { if(publishing===offer)publishing=null; }
            } else receive(frame);
          } catch (error) { revoke(); throw error; }
        }

        // Only errors before calling the producer are known preflight refusals.
        // A producer throw or malformed witness keeps the original dispatch semantics.
        let witness:Promise<string>;
        try { witness=source.generate({...request,controlBias},received); }
        catch (error) { revoke(); throw error; }
        try {
          if (types.isPromise(witness) && Object.getPrototypeOf(witness)===Promise.prototype &&
              !Object.hasOwn(witness,'constructor') && !Object.hasOwn(witness,'then')) {
            // A successful producer can finish before HEARD. Its particular delivered
            // clause remains eligible at the original physical handover.
            Reflect.apply(Promise.prototype.then,witness,[closeStream,revoke]);
          } else revoke();
        } catch { revoke(); }
        return witness;
      }};
    },
    /** Called by the original command owner after issuing the exact first clause.
     * Without its request ID a legacy caller has no numerical attribution. */
    sent(command:SayCommand,turn:VectorTurn,requestId?:string) {
      return publishing ? sendOffer(publishing,command,turn,requestId) : false;
    },
    /** Call only after original ingress admission, which checks the action/nonce and
     * enforces native sequence uniqueness. Unreferenced execution never settles this projection. */
    acknowledge(record:PlaybackRecord) {
      return retainReceipt(record) ? reconcileExecution(record.seq) : null;
    },
    reconcileExecution,
    withdraw(turn:VectorTurn) {
      if (active && sameTurn(active.turn,turn)) { active=null; publishing=null; }
    },
  });
}
