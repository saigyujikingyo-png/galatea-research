/** OWNER-ONLY executable. One child, one initial command, no recovery or retry.
 * Configuration/proofs/receipt are private files; secret material arrives only on stdin. */
import { fork } from 'node:child_process';
import type { ChildProcess } from 'node:child_process';
import { existsSync, lstatSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { basename, dirname, isAbsolute, relative, resolve, sep } from 'node:path';
import { performance } from 'node:perf_hooks';
import { fileURLToPath } from 'node:url';
import { createTier1Driver, parseTier1Input, TIER1_LIMITS } from '../src/tier1-text-driver.ts';
import type { Tier1Input, Tier1Material, Tier1Receipt } from '../src/tier1-text-driver.ts';

const THIS_FILE = fileURLToPath(import.meta.url), SOURCE_ROOT = resolve(dirname(THIS_FILE),'..');
const BOOTSTRAP_LIMIT = 393_216;
type Bootstrap = Readonly<{ planJson:string; planSha256:string; evidenceJson:string; evidenceSha256:string; materialJson:string }>;
type ChildMessage = { kind:'ACK' } | { kind:'PROGRESS'|'FINAL'; receipt:Tier1Receipt } | { kind:'CHILD_ERROR'; code:string };
export type Tier1ProcessReceipt = Readonly<{
  version:1; kind:'TIER1_OWNER_PROCESS_OBSERVATION'; resultAtParent:'RECEIVED'|'NOT_OBSERVED';
  ack:'NOT_OBSERVED'|'ACCEPTED'; ackWait:'IN_TIME'|'TIMED_OUT'|'NOT_OBSERVED';
  final:Tier1Receipt|null; lastChildObservation:Tier1Receipt|null; code:string|null;
  parentStopRequestedAtMs:number|null; stopMessageSent:boolean; killRequested:boolean;
  childExit:Readonly<{ code:number|null; signal:string|null }>|null;
  childClose:Readonly<{ code:number|null; signal:string|null }>|null;
  stdoutBytes:number; stderrBytes:number; receiptBytesReceived:number; elapsedMs:number;
  endCounts:'USE_FINAL_OBSERVATIONS_ONLY'|'UNKNOWN'; remoteStopped:'UNKNOWN';
}>;
function fail(code:string):never { throw new Error(code); }
function material(raw:string):Tier1Material {
  if (typeof raw !== 'string' || Buffer.byteLength(raw) > 196_608) fail('TIER1_MATERIAL_LIMIT');
  const value = JSON.parse(raw) as Record<string,unknown>;
  if (!value || Array.isArray(value) || typeof value !== 'object') fail('TIER1_MATERIAL');
  const keys = Object.keys(value);
  if (!['tlsKey','tlsCertificate','storageDEK','ingressKey','keyEpoch'].every(key => keys.includes(key))
    || keys.some(key => !['tlsKey','tlsCertificate','storageDEK','ingressKey','keyEpoch','apiKey'].includes(key))) fail('TIER1_MATERIAL');
  if (typeof value.tlsKey !== 'string' || typeof value.tlsCertificate !== 'string'
    || value.tlsKey.length > 65_536 || value.tlsCertificate.length > 65_536
    || !Number.isSafeInteger(value.keyEpoch) || Number(value.keyEpoch) < 1) fail('TIER1_MATERIAL');
  const bytes = (v:unknown):Uint8Array => {
    if (typeof v !== 'string' || !/^[A-Za-z0-9+/]{43}=$/u.test(v)) fail('TIER1_MATERIAL');
    const buffer = Buffer.from(v as string,'base64');
    if (buffer.length !== 32 || buffer.toString('base64') !== v) fail('TIER1_MATERIAL');
    return buffer;
  };
  if (value.apiKey !== undefined && (typeof value.apiKey !== 'string' || value.apiKey.length > 4096)) fail('TIER1_MATERIAL');
  return { tlsKey:value.tlsKey, tlsCertificate:value.tlsCertificate,
    keys:{ version:2,keyEpoch:Number(value.keyEpoch),storageDEK:bytes(value.storageDEK),ingressKey:bytes(value.ingressKey) },
    ...(value.apiKey === undefined ? {} : { apiKey:value.apiKey as string }) };
}
function inputOf(bootstrap:Bootstrap):Tier1Input {
  return { planJson:bootstrap.planJson,planSha256:bootstrap.planSha256,evidenceJson:bootstrap.evidenceJson,
    evidenceSha256:bootstrap.evidenceSha256,sourceRoot:SOURCE_ROOT,material:material(bootstrap.materialJson) };
}
// A partial IPC object is not a terminal observation. Validate the existing observation
// structure, without interpreting it as device authentication or changing its verdict.
function completeObservation(value:unknown, final:boolean):value is Tier1Receipt {
  const fields = (v:unknown,names:string[]):v is Record<string,unknown> => v !== null && typeof v === 'object'
    && !Array.isArray(v) && names.every(name => Object.hasOwn(v,name));
  const live = (v:unknown):boolean => fields(v,['semantics','state','logicalPending','actualPending','callsConsumed','lastCycle'])
    && typeof v.logicalPending === 'boolean' && typeof v.actualPending === 'boolean' && Number.isSafeInteger(v.callsConsumed);
  const instance = (v:unknown):boolean => v === null || (fields(v,['semantics','state','live']) && live(v.live));
  if (!fields(value,['version','kind','requestId','ownerRequestId','phase','verdict','code','deviceIdentity','backendEvidence',
    'externalEvidenceHashesMatched','sourceBytesMatched','declaredSource','requestSha256','evidenceSha256','counts','callsConsumed',
    'durableReservedForRequest','hostTerminal','hostTerminalObservation','before','after','close','raw','events','localStopApplied','remoteStopped','usageUnverified'])) return false;
  if (value.version !== 1 || value.kind !== 'TIER1_TEXT_DRIVER_OBSERVATION' || (final && value.phase !== 'FINISHED')
    || !['NOT_RUN','PASS','FAIL','INCONCLUSIVE'].includes(String(value.verdict))
    || value.deviceIdentity !== 'NOT_VERIFIED_BY_DRIVER' || value.backendEvidence !== 'NOT_VERIFIED'
    || value.durableReservedForRequest !== 'UNKNOWN' || value.remoteStopped !== 'UNKNOWN' || value.usageUnverified !== true) return false;
  if (!fields(value.counts,['E','G','S','considerCalls','fetchDelegationsN','offers']) || value.counts.E !== 0 || value.counts.offers !== 0
    || ![null,0,1].includes(value.counts.G as number|null) || ![0,1].includes(value.counts.fetchDelegationsN as number)
    || value.counts.S !== value.counts.fetchDelegationsN || ![0,1].includes(value.counts.considerCalls as number)
    || !fields(value.callsConsumed,['before','after']) || !instance(value.before) || !instance(value.after)) return false;
  if (value.hostTerminalObservation === 'NOT_OBSERVED' ? value.hostTerminal !== null
    : value.hostTerminalObservation !== 'OBSERVED' || !fields(value.hostTerminal,['kind'])) return false;
  if (value.close !== null && (!fields(value.close,['physicalPendingAtClose','live']) || typeof value.close.physicalPendingAtClose !== 'boolean' || !live(value.close.live))) return false;
  if (value.raw !== null && !fields(value.raw,['format','outcome','stage','failureStage','settled','abortObserved','fetchStarted','httpStatus',
    'bytesRead','bytesSaturated','eofObserved','cancelState','json','envelopeKind','choicesKind','choiceCount','choiceKind','messageKind',
    'finishReason','contentKind','reasoningKind','reasoningContentKind','vendorObserved','vendorPresent','vendorNonNull','usageKind','usageUnverified',
    'promptTokens','completionTokens','totalTokens'])) return false;
  if (!Array.isArray(value.events) || value.events.length > 2 || typeof value.localStopApplied !== 'boolean') return false;
  let fetched = false, stopped = false, lastTime = 0;
  for (let i=0;i<value.events.length;i++) {
    const event:unknown = value.events[i];
    if (!fields(event,['sequence','monotonicMs','kind']) || Object.keys(event).length !== 3 || event.sequence !== i+1
      || typeof event.monotonicMs !== 'number' || !Number.isFinite(event.monotonicMs)
      || event.monotonicMs < lastTime || event.monotonicMs > Number.MAX_SAFE_INTEGER) return false;
    lastTime = event.monotonicMs;
    if (event.kind === 'FETCH_DELEGATED') { if (fetched || stopped) return false; fetched = true; }
    else if (event.kind === 'STOP_APPLIED') { if (stopped) return false; stopped = true; }
    else return false;
  }
  if (Number(fetched) !== value.counts.fetchDelegationsN || stopped !== value.localStopApplied) return false;
  if (value.verdict === 'PASS') {
    const r = value as unknown as Tier1Receipt;
    if (r.code !== null || r.localStopApplied || !r.sourceBytesMatched || !r.externalEvidenceHashesMatched
      || r.hostTerminalObservation !== 'OBSERVED' || r.hostTerminal?.kind !== 'DECIDED' || !['ENTER','REST'].includes(r.hostTerminal.choice ?? '')
      || r.counts.G !== 1 || r.counts.S !== 1 || r.counts.considerCalls !== 1 || r.callsConsumed.before !== 0 || r.callsConsumed.after !== 1
      || r.before?.live.state !== 'AWAY' || r.after?.state !== 'CLOSED' || r.after.live.actualPending || r.after.live.logicalPending
      || r.after.live.lastCycle?.mode !== 'AWAY' || r.after.live.lastCycle.inputTaken !== false
      || r.after.live.lastCycle.result.kind !== 'DECIDED' || r.after.live.lastCycle.result.delivery !== null
      || r.close === null || r.raw?.outcome !== 'ACCEPTED' || !r.raw.eofObserved || !r.raw.settled || r.raw.abortObserved || r.raw.cancelState !== 'NOT_REQUESTED') return false;
  }
  return true;
}
/** Trusted process/clock seams exist only for tests; the executable always uses native defaults. */
export function superviseTier1(bootstrap:Bootstrap, dependencies:Readonly<{
  spawn?:() => ChildProcess; now?:() => number;
  schedule?:(callback:() => void,ms:number) => ReturnType<typeof setTimeout>;
  clear?:(timer:ReturnType<typeof setTimeout>) => void; signal?:AbortSignal; startedAtMs?:number;
}> = {}):Promise<Tier1ProcessReceipt> {
  if (Buffer.byteLength(JSON.stringify(bootstrap)) > BOOTSTRAP_LIMIT) return Promise.reject(new Error('TIER1_BOOTSTRAP_LIMIT'));
  const now = dependencies.now ?? (() => performance.now());
  const schedule = dependencies.schedule ?? setTimeout, clear = dependencies.clear ?? clearTimeout;
  const start = dependencies.startedAtMs ?? now();
  const state = { version:1 as const,kind:'TIER1_OWNER_PROCESS_OBSERVATION' as const,
    resultAtParent:'NOT_OBSERVED' as 'RECEIVED'|'NOT_OBSERVED',ack:'NOT_OBSERVED' as 'NOT_OBSERVED'|'ACCEPTED',
    ackWait:'NOT_OBSERVED' as 'IN_TIME'|'TIMED_OUT'|'NOT_OBSERVED',final:null as Tier1Receipt|null,lastChildObservation:null as Tier1Receipt|null,
    code:null as string|null,parentStopRequestedAtMs:null as number|null,stopMessageSent:false,killRequested:false,
    childExit:null as { code:number|null;signal:string|null }|null,childClose:null as { code:number|null;signal:string|null }|null,
    stdoutBytes:0,stderrBytes:0,receiptBytesReceived:0,elapsedMs:0,endCounts:'UNKNOWN' as 'USE_FINAL_OBSERVATIONS_ONLY'|'UNKNOWN',remoteStopped:'UNKNOWN' as const };
  return new Promise((resolveDone,reject) => {
    const elapsed = now() - start;
    if (!Number.isFinite(elapsed) || elapsed < 0 || elapsed >= TIER1_LIMITS.stopAtMs || dependencies.signal?.aborted) {
      state.code = 'TIER1_BOOTSTRAP_STOPPED'; state.elapsedMs = elapsed;
      resolveDone(Object.freeze(state)); return;
    }
    let child:ChildProcess;
    try { child = dependencies.spawn?.() ?? fork(THIS_FILE,['--tier1-owned-child'],{
      execPath:process.execPath,execArgv:['--max-old-space-size=256','--no-warnings'],windowsHide:true,
      stdio:['ignore','pipe','pipe','ipc'],serialization:'json' }); }
    catch { reject(new Error('TIER1_CHILD_START')); return; }
    let done = false, finalReceived = false, hardAt = start + TIER1_LIMITS.requestMs;
    let hard:ReturnType<typeof setTimeout>, ack:ReturnType<typeof setTimeout>, stopTimer:ReturnType<typeof setTimeout>;
    const finish = ():void => {
      if (done) return; done = true; clear(hard); clear(ack); clear(stopTimer);
      dependencies.signal?.removeEventListener('abort',requestStop);
      state.elapsedMs = Math.max(0,now() - start);
      state.endCounts = state.final ? 'USE_FINAL_OBSERVATIONS_ONLY' : 'UNKNOWN';
      const result = JSON.parse(JSON.stringify(state)) as Tier1ProcessReceipt;
      if (state.receiptBytesReceived + Buffer.byteLength(JSON.stringify(result)) + 1 > TIER1_LIMITS.receiptBytes) reject(new Error('TIER1_PROCESS_RECEIPT_LIMIT'));
      else resolveDone(Object.freeze(result));
    };
    const hardStop = ():void => {
      if (done) return;
      state.code ??= 'TIER1_PROCESS_DEADLINE'; state.killRequested = true;
      try { child.kill(); } catch { /* only this owned child; no process lookup */ }
      finish();
    };
    const requestStop = ():void => {
      if (done || state.parentStopRequestedAtMs !== null) return;
      state.parentStopRequestedAtMs = now() - start;
      try { if (child.connected) state.stopMessageSent = child.send({ kind:'STOP' }); } catch { /* send is not child-applied proof */ }
      hardAt = Math.min(hardAt,now() + TIER1_LIMITS.settlementMs);
      clear(hard); hard = schedule(hardStop,Math.max(0,hardAt - now()));
    };
    hard = schedule(hardStop,Math.max(0,hardAt - now()));
    stopTimer = schedule(requestStop,Math.max(0,start + TIER1_LIMITS.stopAtMs - now()));
    ack = schedule(() => { if (!done && state.ack === 'NOT_OBSERVED') state.ackWait = 'TIMED_OUT'; },TIER1_LIMITS.ackMs);
    dependencies.signal?.addEventListener('abort',requestStop,{ once:true });
    const output = (field:'stdoutBytes'|'stderrBytes', chunk:Buffer|string):void => {
      state[field] += Buffer.byteLength(chunk);
      if (state[field] > TIER1_LIMITS.stdioBytes) { state.code = 'TIER1_STDIO_LIMIT'; requestStop(); }
    };
    child.stdout?.on('data',(chunk:Buffer) => output('stdoutBytes',chunk));
    child.stderr?.on('data',(chunk:Buffer) => output('stderrBytes',chunk));
    child.on('message',(message:unknown) => {
      if (done) return;
      state.receiptBytesReceived += Buffer.byteLength(JSON.stringify(message) ?? '');
      if (state.receiptBytesReceived > TIER1_LIMITS.receiptBytes) {
        state.code = 'TIER1_PROCESS_RECEIPT_LIMIT'; requestStop(); return;
      }
      if (!message || typeof message !== 'object') {
        state.code = 'TIER1_CHILD_PROTOCOL'; requestStop(); return;
      }
      const m = message as ChildMessage;
      if (m.kind === 'ACK') {
        if (state.ack === 'ACCEPTED') { state.code = 'TIER1_CHILD_PROTOCOL'; requestStop(); return; }
        state.ack = 'ACCEPTED';
        if (state.ackWait !== 'TIMED_OUT') state.ackWait = now() - start < TIER1_LIMITS.ackMs ? 'IN_TIME' : 'TIMED_OUT';
      } else if (m.kind === 'PROGRESS' || m.kind === 'FINAL') {
        if (!completeObservation(m.receipt,m.kind === 'FINAL') || finalReceived) {
          state.code = 'TIER1_CHILD_PROTOCOL'; requestStop(); return;
        }
        const prior = state.lastChildObservation?.events ?? [];
        if (prior.some((event,i) => { const next = m.receipt.events[i];
          return !next || next.sequence !== event.sequence || next.monotonicMs !== event.monotonicMs || next.kind !== event.kind;
        })) { state.code = 'TIER1_CHILD_PROTOCOL'; requestStop(); return; }
        // Retain an owned snapshot, so a later frame cannot erase or rewrite the
        // already observed event prefix (including through a trusted test seam).
        const observed = JSON.parse(JSON.stringify(m.receipt)) as Tier1Receipt;
        state.lastChildObservation = observed;
        if (m.kind === 'FINAL') { finalReceived = true; state.final = observed; state.resultAtParent = 'RECEIVED'; }
      } else if (m.kind === 'CHILD_ERROR') { state.code = 'TIER1_CHILD_FAILED'; requestStop(); }
      else { state.code = 'TIER1_CHILD_PROTOCOL'; requestStop(); }
    });
    child.once('error',() => { state.code = 'TIER1_CHILD_FAILED'; requestStop(); });
    child.once('exit',(code,signal) => { state.childExit = { code,signal }; });
    child.once('close',(code,signal) => {
      state.childClose = { code,signal };
      if (code !== 0 || signal !== null) state.code ??= 'TIER1_CHILD_EXIT';
      if (!finalReceived) state.code ??= 'TIER1_RESULT_NOT_OBSERVED';
      finish();
    });
    // Exactly one bootstrap. Losing ACK never resends it or removes the final-result listener.
    try { child.send({ kind:'START',bootstrap },error => { if (error) { state.code = 'TIER1_CHILD_SEND'; requestStop(); } }); }
    catch { state.code = 'TIER1_CHILD_SEND'; requestStop(); }
    if (dependencies.signal?.aborted) requestStop();
  });
}

function childMain():void {
  if (!process.send) { process.exitCode = 64; return; }
  let started = false, stopping = false, driver:ReturnType<typeof createTier1Driver> | undefined;
  const send = (message:ChildMessage):void => { process.send?.(message,error => { if (error) driver?.stop(); }); };
  process.on('message',(value:unknown) => {
    if (!value || typeof value !== 'object') { stopping = true; driver?.stop(); return; }
    const message = value as { kind?:unknown; bootstrap?:Bootstrap };
    if (message.kind === 'STOP') { stopping = true; driver?.stop(); return; }
    if (message.kind !== 'START' || started || stopping || !message.bootstrap) { stopping = true; driver?.stop(); return; }
    started = true;
    try {
      const input = inputOf(message.bootstrap);
      driver = createTier1Driver(input,{ observe:receipt => send({ kind:'PROGRESS',receipt }) });
      send({ kind:'ACK' });
      void driver.start().then(receipt => {
        process.send?.({ kind:'FINAL',receipt },error => { process.exit(error ? 2 : 0); });
      },() => { process.send?.({ kind:'CHILD_ERROR',code:'TIER1_CHILD_FAILED' },() => process.exit(2)); });
    } catch { process.send?.({ kind:'CHILD_ERROR',code:'TIER1_CHILD_INPUT' },() => process.exit(2)); }
  });
  process.once('disconnect',() => { stopping = true; driver?.stop(); });
}
function privateFile(path:string, writing = false):string {
  if (!isAbsolute(path)) fail('TIER1_PRIVATE_PATH');
  const absolute = writing ? resolve(realpathSync(dirname(path)),basename(path)) : realpathSync(path);
  const r = relative(realpathSync(SOURCE_ROOT),absolute);
  if (/onedrive/iu.test(absolute) || (r !== '..' && !r.startsWith('..' + sep) && !isAbsolute(r))) fail('TIER1_PRIVATE_PATH');
  if (writing ? existsSync(absolute) : (!lstatSync(absolute).isFile() || lstatSync(absolute).size > 131_072)) fail('TIER1_PRIVATE_FILE');
  return absolute;
}
async function parentMain():Promise<void> {
  // performance.now() is relative to this process start, including module/setup time.
  const startedAtMs = 0;
  const names = ['--request','--request-sha256','--evidence','--evidence-sha256','--receipt'];
  const args = process.argv.slice(2), values = new Map<string,string>();
  if (args.length !== names.length * 2) fail('TIER1_ARGUMENTS');
  for (let i=0;i<args.length;i+=2) {
    if (!names.includes(args[i]!) || values.has(args[i]!) || !args[i+1]) fail('TIER1_ARGUMENTS');
    values.set(args[i]!,args[i+1]!);
  }
  const receiptPath = privateFile(values.get('--receipt')!,true);
  const bootstrap = { planJson:readFileSync(privateFile(values.get('--request')!),'utf8'),planSha256:values.get('--request-sha256')!,
    evidenceJson:readFileSync(privateFile(values.get('--evidence')!),'utf8'),evidenceSha256:values.get('--evidence-sha256')!,materialJson:'' };
  bootstrap.materialJson = await new Promise<string>((resolveInput,reject) => {
    let used = 0; const parts:Buffer[] = [];
    const timer = setTimeout(() => process.stdin.destroy(new Error('TIER1_MATERIAL_TIMEOUT')),TIER1_LIMITS.ackMs);
    process.stdin.on('data',(chunk:Buffer) => {
      used += chunk.length;
      if (used > 196_608) process.stdin.destroy(new Error('TIER1_MATERIAL_LIMIT'));
      else parts.push(chunk);
    });
    process.stdin.once('error',error => { clearTimeout(timer); reject(error); });
    process.stdin.once('end',() => { clearTimeout(timer); resolveInput(Buffer.concat(parts).toString('utf8')); });
  });
  // Parse the same closed input before a child exists; no source/proof label grants dispatch.
  parseTier1Input(inputOf(bootstrap));
  const stop = new AbortController();
  const onSignal = ():void => stop.abort(); process.once('SIGINT',onSignal); process.once('SIGTERM',onSignal);
  const report = await superviseTier1(bootstrap,{ signal:stop.signal,startedAtMs });
  process.off('SIGINT',onSignal); process.off('SIGTERM',onSignal);
  const bytes = JSON.stringify(report) + '\n';
  if (Buffer.byteLength(bytes) > TIER1_LIMITS.receiptBytes) fail('TIER1_PROCESS_RECEIPT_LIMIT');
  writeFileSync(receiptPath,bytes,{ flag:'wx',mode:0o600 });
  const pass = report.code === null && report.final?.verdict === 'PASS' && report.childExit?.code === 0 && report.childClose?.code === 0;
  process.stdout.write(JSON.stringify({ kind:'TIER1_RECEIPT_WRITTEN',transport:pass ? 'PASS' : 'NOT_ACCEPTED',deviceIdentity:'NOT_VERIFIED_BY_DRIVER' }) + '\n');
  process.exit(pass ? 0 : 2);
}
if (process.argv[1] && resolve(process.argv[1]) === THIS_FILE) {
  if (process.argv.slice(2).join(' ') === '--tier1-owned-child') childMain();
  else void parentMain().catch(error => {
    const code = error instanceof Error && error.message === 'TIER1_PROCESS_RECEIPT_LIMIT' ? 'TIER1_PROCESS_RECEIPT_LIMIT' : 'TIER1_DRIVER_REFUSED';
    process.stderr.write(code + '\n'); process.exit(2);
  });
}
