/** Little-endian numeric bus. Clock domains are negotiated boot/session identities.
 * A source timestamp never participates in subtraction on a different machine. */
export const THALAMUS_VERSION = 1;
export const AVAILABILITY = {offline:0, empty:1, fresh:2, stale:3} as const;
export type Availability = keyof typeof AVAILABILITY;
export const CHANNELS = {
  affect:{id:1,width:8,from:'edge'}, body:{id:2,width:6,from:'edge'}, turn:{id:3,width:8,from:'edge'},
  spatial:{id:4,width:8,from:'edge'}, ambient:{id:5,width:4,from:'edge'},
  fovea:{id:6,width:4*4096,from:'edge'}, intent:{id:7,width:10,from:'core'},
  tool:{id:8,width:8,from:'core'}, execution:{id:9,width:4,from:'edge'},
  // The session owner assigns seq = original native playback record.seq + 1.
  // The old execution channel remains an unreferenced observation.
  execution_ref:{id:10,width:4,from:'edge'},
} as const;
export type Channel = keyof typeof CHANNELS;
export type ThalamusPacket = Readonly<{
  channel:Channel; status:Availability; adapter:number; clock_domain:bigint; seq:bigint; turn:bigint;
  revision:bigint; edge_elapsed_ms:number|null; values:Float32Array;
}>;
const HEADER=56;
const MAGIC=0x314c4854; // THL1
const MAXID=(1n<<64n)-1n;
const MAX_RECEIPT_SEQ = BigInt(Number.MAX_SAFE_INTEGER) + 1n;
const EXECUTION_WINDOW = 128n;
const channels = Object.keys(CHANNELS) as Channel[];
const statuses = Object.keys(AVAILABILITY) as Availability[];
const invalid = ():never=>{throw new Error('THALAMUS_INVALID_FRAME');};
function u64(n:bigint, positive=false) {return typeof n==='bigint' && n>=(positive?1n:0n) && n<=MAXID;}

function checkExecutionRef(p: ThalamusPacket): void {
  if (p.channel !== 'execution_ref') return;
  const [played, total, complete, reserved] = p.values;
  if (p.status !== 'fresh' || p.turn === 0n || p.seq > MAX_RECEIPT_SEQ ||
      !Number.isInteger(played) || !Number.isInteger(total) || played! < 0 ||
      total! < 1 || total! > 65536 || played! > total! ||
      complete !== Number(played === total) || reserved !== 0) invalid();
}

export function encodeThalamus(p:ThalamusPacket):Uint8Array {
  const spec=CHANNELS[p.channel];
  if (!spec || !Object.hasOwn(AVAILABILITY,p.status) || !Number.isInteger(p.adapter) || p.adapter<=0 || p.adapter>0xffffffff
    || !u64(p.clock_domain,true) || !u64(p.seq,true) || !u64(p.turn) || !u64(p.revision)
    || !(p.values instanceof Float32Array) || p.values.length!==spec.width) return invalid();
  checkExecutionRef(p);
  const elapsed=p.edge_elapsed_ms;
  if (spec.from==='edge' ? (elapsed===null || !Number.isFinite(elapsed) || elapsed<0 || !Number.isFinite(Math.fround(elapsed))) : elapsed!==null) return invalid();
  const bytes=new Uint8Array(HEADER+p.values.length*4), d=new DataView(bytes.buffer);
  d.setUint32(0,MAGIC,true);d.setUint8(4,THALAMUS_VERSION);d.setUint8(5,spec.id);d.setUint8(6,AVAILABILITY[p.status]);
  d.setUint32(8,p.adapter,true);d.setUint16(12,spec.width,true);d.setBigUint64(16,p.clock_domain,true);
  d.setBigUint64(24,p.seq,true);d.setBigUint64(32,p.turn,true);d.setBigUint64(40,p.revision,true);
  d.setFloat32(48,elapsed??-1,true);d.setUint32(52,4*spec.width,true);
  for(let i=0;i<spec.width;i++) {
    const x=p.values[i]!;
    if (!Number.isFinite(x) || ((p.status==='empty'||p.status==='offline') && x!==0)) return invalid();
    d.setFloat32(HEADER+i*4,x,true);
  }
  return bytes;
}

export function decodeThalamus(bytes:Uint8Array):ThalamusPacket {
  if (bytes.byteLength<HEADER) return invalid();
  const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
  if (d.getUint32(0,true)!==MAGIC || d.getUint8(4)!==THALAMUS_VERSION || d.getUint8(7) || d.getUint16(14,true)) return invalid();
  const channel=channels.find(k=>CHANNELS[k].id===d.getUint8(5));const status=statuses[d.getUint8(6)];
  if (!channel || status===undefined) return invalid();
  const spec=CHANNELS[channel],width=d.getUint16(12,true),size=d.getUint32(52,true);
  if (width!==spec.width || size!==width*4 || bytes.byteLength!==HEADER+size) return invalid();
  const values=new Float32Array(width);
  for(let i=0;i<width;i++) values[i]=d.getFloat32(HEADER+i*4,true);
  const elapsed=d.getFloat32(48,true);
  const p={channel,status,adapter:d.getUint32(8,true),clock_domain:d.getBigUint64(16,true),seq:d.getBigUint64(24,true),
    turn:d.getBigUint64(32,true),revision:d.getBigUint64(40,true),edge_elapsed_ms:spec.from==='core'&&elapsed===-1?null:elapsed,values};
  if (p.adapter===0 || p.clock_domain===0n || p.seq===0n ||
    (spec.from==='core' ? p.edge_elapsed_ms!==null : !Number.isFinite(elapsed)||elapsed<0) ||
    values.some(x=>!Number.isFinite(x)||((status==='offline'||status==='empty')&&x!==0))) return invalid();
  checkExecutionRef(p);
  return Object.freeze(p);
}

/** maxTransitMs, when present, is the session owner's proved delivery bound from
 * emission to admission here. A missing bound leaves the capture age open above. */
export function createThalamusReceiver(remote:'edge'|'core',domain:bigint,adapters:Readonly<Partial<Record<Channel,number>>>,
  now:()=>number, observe?:(p:ThalamusPacket)=>void, maxTransitMs?: number) {
  if(!u64(domain,true) || (maxTransitMs !== undefined && (!Number.isFinite(maxTransitMs) || maxTransitMs < 0))) return invalid();
  const expected={...adapters},latest=new Map<Channel,{packet:ThalamusPacket;arrived:number}>();
  // Only execution_ref is an event keyed by an original record. Reordering in
  // this finite sequence window can never move the latest snapshot backwards.
  const executions = new Map<bigint,ThalamusPacket>();
  let high=-Infinity;
  function time() {
    const t=now();
    if(!Number.isFinite(t)||t<high)return invalid();
    high=t;
    return t;
  }
  const copy=(p:ThalamusPacket):ThalamusPacket=>({...p,values:p.values.slice()});
  return Object.freeze({
    receive(bytes:Uint8Array) {
      const p=decodeThalamus(bytes);
      if(p.clock_domain!==domain||CHANNELS[p.channel].from!==remote||p.adapter!==expected[p.channel])return invalid();
      const prior=latest.get(p.channel);
      if (p.channel === 'execution_ref') {
        if (executions.has(p.seq) || (prior && p.seq <= prior.packet.seq - EXECUTION_WINDOW)) return false;
      } else if(prior && p.seq<=prior.packet.seq) return false;
      const arrived=time();
      if (!prior || p.seq > prior.packet.seq) latest.set(p.channel,{packet:p,arrived});
      if (p.channel === 'execution_ref') {
        const floor = latest.get(p.channel)!.packet.seq - EXECUTION_WINDOW;
        for (const seq of executions.keys()) if (seq <= floor) executions.delete(seq);
        executions.set(p.seq,p);
      }
      if(observe)try{observe(copy(p));}catch{/* Observability has no control authority. */}
      return true;
    },
    read(channel:Channel) {
      const at=time(), row=latest.get(channel);
      if(!row)return null;
      const sinceReceiptMs=at-row.arrived;
      const elapsed=row.packet.edge_elapsed_ms;
      const ageLowerBoundMs=elapsed===null ? null : sinceReceiptMs+elapsed;
      const ageUpperBoundMs=ageLowerBoundMs===null || maxTransitMs===undefined ? null : ageLowerBoundMs+maxTransitMs;
      return {packet:copy(row.packet),sinceReceiptMs,ageLowerBoundMs,ageUpperBoundMs};
    },
    executionRef(nativeSeq:number) {
      if (!Number.isSafeInteger(nativeSeq) || nativeSeq < 0) return null;
      const p=executions.get(BigInt(nativeSeq)+1n);
      return p ? copy(p) : null;
    },
  });
}

export function linearProbe(weights:Partial<Record<Channel,readonly number[]>>,line:(ndjson:string)=>void) {
  const w=new Map<Channel,readonly number[]>();
  for(const ch of channels)if(weights[ch]) {
    const row=Array.from(weights[ch]!);
    if(row.length!==CHANNELS[ch].width||row.some(v=>!Number.isFinite(v)))return invalid();
    w.set(ch,row);
  }
  return (p:ThalamusPacket)=>{
    const row=w.get(p.channel);if(!row)return;
    const score=row.reduce((acc,v,i)=>acc+v*p.values[i]!,0);
    if(!Number.isFinite(score))return;
    line(JSON.stringify({channel:p.channel,adapter:p.adapter,clock_domain:String(p.clock_domain),seq:String(p.seq),
      turn:String(p.turn),revision:String(p.revision),status:p.status,edge_elapsed_ms:p.edge_elapsed_ms,score})+'\n');
  };
}
