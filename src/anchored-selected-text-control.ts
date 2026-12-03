import { types } from 'node:util';
import { AnchoredVault } from './anchored-vault.ts';
import { MemoryStore } from './store.ts';
import type { InboxQuoteIngressDomain } from './store.ts';
import { CoreError, text as coreText } from './validation.ts';
import { frozenCopy } from './curation-types.ts';
import type { Frozen } from './curation-types.ts';
import type { Evidence, Job, MemoryRecord, Receipt, RunTicket, ScopeIdentity, SourceRef } from './contracts.ts';
import { copyRecallQuery } from './cognitive-seven-choice.ts';
import type { RecallQuery } from './cognitive-seven-choice.ts';

/** Internal composition seam over the original control, not another retrieval owner. */
export type SelectedTextRecallBinding = Readonly<{
  available(): boolean;
  recall(input: RecallQuery, refs: readonly SourceRef[]): readonly Readonly<SourceRef>[];
}>;
const recallBindings = new WeakMap<object, { vault: AnchoredVault; run: RunTicket; identity: ScopeIdentity; binding: SelectedTextRecallBinding }>();
export function bindSelectedTextRecall(control: AnchoredSelectedTextControl, vault: AnchoredVault,
  run: RunTicket, identity: ScopeIdentity): SelectedTextRecallBinding {
  const original = recallBindings.get(control);
  if (!original || original.vault !== vault) refuse('INVALID_CONFIG');
  let copiedRun: Record<string, unknown>, copiedIdentity: Record<string, unknown>;
  try {
    copiedRun = data(run, Object.keys(original.run));
    copiedIdentity = data(identity, IDENTITY);
  } catch { refuse('INVALID_CONFIG'); }
  if (Object.keys(original.run).some(key => original.run[key as keyof RunTicket] !== copiedRun[key])
    || IDENTITY.some(key => original.identity[key] !== copiedIdentity[key])) refuse('INVALID_CONFIG');
  return original.binding;
}

type Permission = 'admit' | 'publishQuote' | 'recall' | 'correct' | 'revoke';
export type AnchoredSelectedTextControlConfig = Readonly<{
  vault: AnchoredVault; run: RunTicket; identity: ScopeIdentity;
  sourceBinding: Readonly<{ namespace:string; speakerId:string; speakerRole:'third_party'; mode:'quotation' }>;
  permissions: Readonly<Record<Permission,boolean> & { publishInference?:boolean; publishReinterpretation?:boolean; revokeInference?:boolean }>;
}>;
export type AnchoredSelectedTextControl = Readonly<{
  admitSelected(input:{ nativeId:string; exactText:string }, authority?:symbol): Readonly<SourceRef>;
  approveQuote(input:{ nativeId:string; sourceRef:SourceRef; exactText:string }, authority?:symbol): Readonly<Receipt>;
  approveInference(input:{ nativeId:string; sourceRef:SourceRef; exactText:string; statement:string; validTo:number }): Readonly<Receipt & SourceRef>;
  approveReinterpretation(input:{ nativeId:string; sourceRef:SourceRef; exactText:string; priorInferenceRef:SourceRef;
    statement:string; validTo:number }): Readonly<Receipt & SourceRef>;
  recall(input:{ query:string; limit:number }): Frozen<MemoryRecord[]>;
  correctSource(input:{ nativeId:string; sourceRef:SourceRef; replacementText:string }): Readonly<SourceRef>;
  revokeSource(input:{ nativeId:string; sourceRef:SourceRef }, authority?:symbol): void;
  revokeInference(input:{ inferenceRef:SourceRef }):void;
  close():void;
}>;
type Code = 'INVALID_CONFIG'|'INVALID_INPUT'|'NOT_ALLOWED'|'BUSY'|'CLOSED'|'SOURCE_CHANGED'|
  'APPROVAL_MISMATCH'|'IDEMPOTENCY_CONFLICT'|'EXTRACTION_IN_PROGRESS'|'EXTRACTION_TERMINATED'|'OPERATION_REFUSED';
export class AnchoredSelectedTextControlError extends Error {
  readonly code:Code;
  constructor(code:Code) { super(code); this.name='AnchoredSelectedTextControlError'; this.code=code; }
}
const internalFailures=new WeakMap<object,Code>();
function refuse(code:Code):never {
  const error=new AnchoredSelectedTextControlError(code);
  internalFailures.set(error,code);
  throw error;
}
function coreCode<T extends string>(error:unknown, allowed:readonly T[]):T|undefined {
  if (error===null || typeof error!=='object' || types.isProxy(error)
    || Object.getPrototypeOf(error)!==CoreError.prototype) return undefined;
  const descriptor=Object.getOwnPropertyDescriptor(error,'code');
  if (!descriptor || !Object.hasOwn(descriptor,'value') || typeof descriptor.value!=='string') return undefined;
  return allowed.includes(descriptor.value as T) ? descriptor.value as T : undefined;
}
function data(value:unknown, keys:readonly string[], optional:readonly string[]=[]):Record<string,unknown> {
  if (value===null || typeof value!=='object' || types.isProxy(value)
    || ![Object.prototype,null].includes(Object.getPrototypeOf(value))) refuse('INVALID_INPUT');
  const descriptors=Object.getOwnPropertyDescriptors(value), copy:Record<string,unknown>=Object.create(null);
  const present=[...keys,...optional.filter(key=>Object.hasOwn(descriptors,key))];
  if (Reflect.ownKeys(descriptors).length!==present.length) refuse('INVALID_INPUT');
  for (const key of present) {
    const d=descriptors[key];
    if (!d || !Object.hasOwn(d,'value') || !d.enumerable) refuse('INVALID_INPUT');
    copy[key]=d.value;
  }
  return copy;
}
function string(value:unknown, max:number, bytes:number, nonblank=false):string {
  if (typeof value!=='string' || value.length===0 || value.length>max || value.includes('\0')
    || (nonblank && value.trim()==='') || Buffer.byteLength(value,'utf8')>bytes
    || Buffer.from(value,'utf8').toString('utf8')!==value) refuse('INVALID_INPUT');
  return value;
}
function ref(value:unknown):Readonly<SourceRef> {
  const r=data(value,['id','revision']), id=string(r.id,128,512,true);
  if (typeof r.revision!=='number' || !Number.isSafeInteger(r.revision) || r.revision<1) refuse('INVALID_INPUT');
  return Object.freeze({ id,revision:r.revision });
}
/** Match the native published-ref search input contract, including its CoreError classification. */
function recallRefs(value:readonly SourceRef[]):readonly Readonly<SourceRef>[] {
  function invalid():never { throw new CoreError('INVALID_INPUT'); }
  if (types.isProxy(value) || !Array.isArray(value) || Object.getPrototypeOf(value)!==Array.prototype) invalid();
  const descriptors:Record<string,PropertyDescriptor>=Object.getOwnPropertyDescriptors(value), length:unknown=descriptors.length?.value;
  if (typeof length!=='number' || !Number.isSafeInteger(length) || length>4
    || Reflect.ownKeys(descriptors).length!==length+1) invalid();
  const copied:Readonly<SourceRef>[]=[], ids=new Set<string>();
  for (let index=0;index<length;index++) {
    const descriptor=descriptors[String(index)];
    if (!descriptor || !Object.hasOwn(descriptor,'value') || !descriptor.enumerable) invalid();
    const value:unknown=descriptor.value;
    if (value===null || typeof value!=='object' || types.isProxy(value)
      || ![Object.prototype,null].includes(Object.getPrototypeOf(value))) invalid();
    const fields=Object.getOwnPropertyDescriptors(value), copiedFields:Record<string,unknown>=Object.create(null);
    if (Reflect.ownKeys(fields).length!==2) invalid();
    for (const key of ['id','revision']) {
      const field=Object.hasOwn(fields,key)?fields[key]:undefined;
      if (!field || !Object.hasOwn(field,'value') || !field.enumerable) invalid();
      copiedFields[key]=field.value;
    }
    coreText(copiedFields.id,128);
    if (!Number.isSafeInteger(copiedFields.revision) || (copiedFields.revision as number)<1 || ids.has(copiedFields.id)) invalid();
    ids.add(copiedFields.id); copied.push(Object.freeze({ id:copiedFields.id,revision:copiedFields.revision as number }));
  }
  return Object.freeze(copied);
}
const IDENTITY=['tenantId','subjectId','personaId','relationshipId'] as const;
const PERMISSIONS=['admit','publishQuote','recall','correct','revoke'] as const;
const sameRef=(a:SourceRef,b:SourceRef):boolean=>a.id===b.id && a.revision===b.revision;

/** Explicit trusted quotation management. Not a mailbox listener or identity service. */
export function createAnchoredSelectedTextControl(config:AnchoredSelectedTextControlConfig, inboxQuoteAuthority?:symbol):AnchoredSelectedTextControl {
  let store:MemoryStore, vault:AnchoredVault, run:RunTicket, identity:ScopeIdentity;
  let namespace:string, speakerId:string, permissions:Readonly<Record<Permission|'publishInference'|'publishReinterpretation'|'revokeInference',boolean>>;
  let closed=false, busy=false;
  const close=():void=>{ closed=true; };
  const current=():void=>{
    if (closed) refuse('CLOSED');
    try {
      MemoryStore.prototype.validateRun.call(store,run);
      const scope=MemoryStore.prototype.scope.call(store,run.id);
      if (IDENTITY.some(key=>scope[key]!==identity[key])) throw new Error('scope');
    } catch { close(); refuse('OPERATION_REFUSED'); }
    if (closed) refuse('CLOSED');
  };
  try {
    if (inboxQuoteAuthority!==undefined && typeof inboxQuoteAuthority!=='symbol') refuse('INVALID_CONFIG');
    const c=data(config,['vault','run','identity','sourceBinding','permissions']);
    if (c.vault===null || typeof c.vault!=='object' || types.isProxy(c.vault)
      || Object.getPrototypeOf(c.vault)!==AnchoredVault.prototype) refuse('INVALID_CONFIG');
    vault = c.vault as AnchoredVault;
    store=Reflect.apply(Object.getOwnPropertyDescriptor(AnchoredVault.prototype,'store')!.get!,c.vault,[]) as MemoryStore;
    if (types.isProxy(store) || Object.getPrototypeOf(store)!==MemoryStore.prototype) refuse('INVALID_CONFIG');
    const r=data(c.run,['id','generation','consentRevision','runtimeEpoch','artifactId']);
    for (const key of ['generation','consentRevision','runtimeEpoch'])
      if (typeof r[key]!=='number' || !Number.isSafeInteger(r[key]) || (r[key] as number)<0) refuse('INVALID_CONFIG');
    if (r.artifactId!==null) refuse('INVALID_CONFIG');
    run=Object.freeze({ id:string(r.id,128,512,true),generation:r.generation as number,
      consentRevision:r.consentRevision as number,runtimeEpoch:r.runtimeEpoch as number,artifactId:null });
    const i=data(c.identity,IDENTITY);
    identity=Object.freeze({ tenantId:string(i.tenantId,128,512,true),subjectId:string(i.subjectId,128,512,true),
      personaId:string(i.personaId,128,512,true),relationshipId:string(i.relationshipId,128,512,true) });
    const s=data(c.sourceBinding,['namespace','speakerId','speakerRole','mode']);
    namespace=string(s.namespace,128,512,true); speakerId=string(s.speakerId,128,512,true);
    if (s.speakerRole!=='third_party' || s.mode!=='quotation' || speakerId===identity.subjectId) refuse('INVALID_CONFIG');
    const p=data(c.permissions,PERMISSIONS,['publishInference','publishReinterpretation','revokeInference']);
    if (PERMISSIONS.some(key=>typeof p[key]!=='boolean')
      || (Object.hasOwn(p,'publishInference') && typeof p.publishInference!=='boolean')
      || (Object.hasOwn(p,'publishReinterpretation') && typeof p.publishReinterpretation!=='boolean')
      || (Object.hasOwn(p,'revokeInference') && typeof p.revokeInference!=='boolean')) refuse('INVALID_CONFIG');
    permissions=Object.freeze({ ...p,publishInference:p.publishInference??false,publishReinterpretation:p.publishReinterpretation??false,
      revokeInference:p.revokeInference??false }) as Readonly<Record<Permission|'publishInference'|'publishReinterpretation'|'revokeInference',boolean>>;
    current();
  } catch { close(); refuse('INVALID_CONFIG'); }

  const invoke=<T>(permission:Permission|'publishInference'|'publishReinterpretation'|'revokeInference', action:()=>T):T=>{
    if (closed) refuse('CLOSED');
    if (busy) refuse('BUSY');
    if (!permissions[permission]) refuse('NOT_ALLOWED');
    busy=true;
    try { current(); return action(); }
    catch (error) {
      const internal=error!==null && typeof error==='object' ? internalFailures.get(error) : undefined;
      if (internal) refuse(internal);
      const retryState=coreCode(error,['IDEMPOTENCY_CONFLICT','EXTRACTION_IN_PROGRESS','EXTRACTION_TERMINATED'] as const);
      if (retryState) refuse(retryState);
      close(); refuse('OPERATION_REFUSED');
    } finally { busy=false; }
  };
  const invokePrepared=<Input,Result>(permission:Parameters<typeof invoke>[0], prepare:()=>Input, action:(input:Input)=>Result):Result=>{
    if (closed) refuse('CLOSED');
    if (busy) refuse('BUSY');
    if (!permissions[permission]) refuse('NOT_ALLOWED');
    // Pure own-data capture precedes schema-2 clocks; current failures still precede input errors.
    let prepared:{ ok:true;value:Input }|{ ok:false;error:unknown };
    try { prepared={ ok:true,value:prepare() }; } catch (error) { prepared={ ok:false,error }; }
    return invoke(permission,()=>{
      if (!prepared.ok) throw prepared.error;
      return action(prepared.value);
    });
  };
  const evidence=(text:string):Evidence=>({ speakerId,speakerRole:'third_party',mode:'quotation',selectedText:text,occurredAt:null });
  const matches=(actual:Evidence, text?:string):boolean=>actual.speakerId===speakerId && actual.speakerRole==='third_party'
    && actual.mode==='quotation' && actual.occurredAt===null && (text===undefined || actual.selectedText===text);
  const domainFor=(authority?:symbol):InboxQuoteIngressDomain|undefined=>{
    if (authority===undefined) return undefined;
    if (authority!==inboxQuoteAuthority) refuse('NOT_ALLOWED');
    return 'COMMITTED_INBOX_UTF8_QUOTE_V1';
  };
  const source=(nativeId:string, expected?:SourceRef, domain?:InboxQuoteIngressDomain)=>{
    let selected:ReturnType<MemoryStore['selectedEventForRun']>;
    try { selected=MemoryStore.prototype.selectedEventForRun.call(store,run,{ source:namespace,eventKey:nativeId },domain); }
    catch (error) {
      if (coreCode(error,['STALE_SOURCE','SOURCE_NOT_FOUND','WRONG_SOURCE_KIND'] as const)) refuse('SOURCE_CHANGED');
      throw error;
    }
    if (!selected || !matches(selected.evidence) || (expected && !sameRef(selected.ref,expected))) refuse('SOURCE_CHANGED');
    current();
    return selected;
  };
  const native=(value:unknown):string=>string(value,256,1024,true);
  const quotation=(value:unknown):string=>string(value,4096,16384);
  const recall = (input: Parameters<AnchoredSelectedTextControl['recall']>[0], refs?: readonly SourceRef[]): Frozen<MemoryRecord[]> =>
    invokePrepared('recall', () => {
      const i = data(input, ['query', 'limit']), query = string(i.query, 256, 1024);
      if (typeof i.limit !== 'number' || !Number.isSafeInteger(i.limit) || i.limit < 1 || i.limit > (refs === undefined ? 20 : 4)) refuse('INVALID_INPUT');
      if (refs !== undefined && copyRecallQuery({ query, limit:i.limit }) === null) refuse('INVALID_INPUT');
      return Object.freeze({ query, limit:i.limit, refs:refs === undefined ? undefined : recallRefs(refs) });
    }, ({ query, limit, refs:capturedRefs }) => {
      const found: readonly SourceRef[] = capturedRefs === undefined ? MemoryStore.prototype.search.call(store, run, query, limit)
        : MemoryStore.prototype.searchPublishedRefsForRun.call(store, run, capturedRefs, query, limit);
      const snapshot = MemoryStore.prototype.retrievalSnapshotForRun.call(store, run, found.map(({ id, revision }) => ({ id, revision })));
      current(); return frozenCopy(snapshot.selected.map(item => item.memory));
    });
  const control: AnchoredSelectedTextControl = Object.freeze({
    admitSelected(input:Parameters<AnchoredSelectedTextControl['admitSelected']>[0], authority?:symbol):Readonly<SourceRef> {
      return invokePrepared('admit',()=>{
        const i=data(input,['nativeId','exactText']), nativeId=native(i.nativeId), exactText=quotation(i.exactText);
        return Object.freeze({ nativeId,exactText,domain:domainFor(authority) });
      },({ nativeId,exactText,domain })=>{
        const accepted=MemoryStore.prototype.acceptEvent.call(store,run,{ source:namespace,eventKey:nativeId,evidence:evidence(exactText) },domain);
        current();
        if (accepted.currentStatus!=='active' || accepted.revision!==1) refuse('SOURCE_CHANGED');
        const actual=source(nativeId,accepted,domain);
        if (!matches(actual.evidence,exactText)) refuse('SOURCE_CHANGED');
        return Object.freeze({ id:actual.ref.id,revision:actual.ref.revision });
      });
    },
    approveQuote(input:Parameters<AnchoredSelectedTextControl['approveQuote']>[0], authority?:symbol):Readonly<Receipt> {
      return invokePrepared('publishQuote',()=>{
        const i=data(input,['nativeId','sourceRef','exactText']), nativeId=native(i.nativeId), expected=ref(i.sourceRef), exactText=quotation(i.exactText);
        return Object.freeze({ nativeId,expected,exactText,domain:domainFor(authority) });
      },({ nativeId,expected,exactText,domain })=>{
        const verify=():void=>{ current(); if (!matches(source(nativeId,expected,domain).evidence,exactText)) refuse('APPROVAL_MISMATCH'); };
        verify();
        const operation=MemoryStore.prototype.beginSelectedExtraction.call(store,run,expected);
        if ('receipt' in operation) {
          verify();
          const record=MemoryStore.prototype.read.call(store,run,{ id:operation.receipt.id,revision:1 });
          if (!record || record.statement!==exactText || record.kind!=='episode' || record.basis!=='quotation'
            || record.validFrom!==null || record.validTo!==null || record.sourceRefs.length!==1 || !sameRef(record.sourceRefs[0]!,expected))
            refuse('APPROVAL_MISMATCH');
          verify(); return Object.freeze({ ...operation.receipt });
        }
        const job:Job=operation.job; let token:string|undefined;
        try {
          verify();
          token=MemoryStore.prototype.claimLease.call(store,run,job.id).token;
          const actual=MemoryStore.prototype.jobEvidence.call(store,run,job.id,token);
          if (actual.length!==1 || !matches(actual[0]!,exactText)) refuse('APPROVAL_MISMATCH');
          verify();
          MemoryStore.prototype.propose.call(store,run,job.id,token,{ kind:'episode',basis:'quotation',statement:exactText,validFrom:null,validTo:null });
          verify();
          const receipt=MemoryStore.prototype.publish.call(store,run,job.id,token);
          current();
          return Object.freeze({ ...receipt });
        } catch (error) {
          try { MemoryStore.prototype.abandonJob.call(store,job,token); } catch { close(); }
          throw error;
        }
      });
    },
    approveInference(input:Parameters<AnchoredSelectedTextControl['approveInference']>[0]):Readonly<Receipt & SourceRef> {
      return invokePrepared('publishInference',()=>{
        const i=data(input,['nativeId','sourceRef','exactText','statement','validTo']);
        const nativeId=native(i.nativeId), expected=ref(i.sourceRef), exactText=quotation(i.exactText);
        const statement=string(i.statement,4096,16384,true), validTo=i.validTo;
        if (typeof validTo!=='number' || !Number.isSafeInteger(validTo) || validTo<0) refuse('INVALID_INPUT');
        return Object.freeze({ nativeId,expected,exactText,statement,validTo });
      },({ nativeId,expected,exactText,statement,validTo })=>{
        const verify=():void=>{ current(); if (!matches(source(nativeId,expected).evidence,exactText)) refuse('APPROVAL_MISMATCH'); };
        const confirmed=(receipt:Receipt):Readonly<Receipt & SourceRef>=>{
          verify();
          // The final native read checks this run, the record and its full source closure at one Store time.
          // Publication always creates memory revision 1; return the ref from that actual record only.
          const snapshot=MemoryStore.prototype.retrievalSnapshotForRun.call(store,run,[{ id:receipt.id,revision:1 }]);
          if (closed) refuse('CLOSED');
          const record=snapshot.selected[0]?.memory;
          if (receipt.currentStatus!=='active' || snapshot.selected.length!==1 || !record || record.id!==receipt.id
            || record.kind!=='belief' || record.basis!=='inference' || record.statement!==statement
            || record.validFrom!==null || record.validTo!==validTo || record.sourceRefs.length!==1
            || !sameRef(record.sourceRefs[0]!,expected)) refuse('APPROVAL_MISMATCH');
          return Object.freeze({ id:record.id,revision:record.revision,currentStatus:receipt.currentStatus });
        };
        verify();
        const operation=MemoryStore.prototype.beginSelectedExtraction.call(store,run,expected);
        if ('receipt' in operation) return confirmed(operation.receipt);
        const job:Job=operation.job; let token:string|undefined, receipt:Receipt;
        try {
          verify();
          token=MemoryStore.prototype.claimLease.call(store,run,job.id).token;
          const actual=MemoryStore.prototype.jobEvidence.call(store,run,job.id,token);
          if (actual.length!==1 || !matches(actual[0]!,exactText)) refuse('APPROVAL_MISMATCH');
          verify();
          MemoryStore.prototype.propose.call(store,run,job.id,token,{ kind:'belief',basis:'inference',statement,validFrom:null,validTo });
          verify();
          receipt=MemoryStore.prototype.publish.call(store,run,job.id,token);
        } catch (error) {
          // Native abandonment is terminal and only affects a still-pending job, never a committed result.
          try { MemoryStore.prototype.abandonJob.call(store,job,token); } catch { close(); }
          throw error;
        }
        // A late refusal cannot undo the publication or restart this selected extraction.
        return confirmed(receipt);
      });
    },
    approveReinterpretation(input:Parameters<AnchoredSelectedTextControl['approveReinterpretation']>[0]):Readonly<Receipt & SourceRef> {
      return invokePrepared('publishReinterpretation',()=>{
        const i=data(input,['nativeId','sourceRef','exactText','priorInferenceRef','statement','validTo']);
        const nativeId=native(i.nativeId), expected=ref(i.sourceRef), exactText=quotation(i.exactText), prior=ref(i.priorInferenceRef);
        const statement=string(i.statement,4096,16384,true), validTo=i.validTo;
        if (typeof validTo!=='number' || !Number.isSafeInteger(validTo) || validTo<0) refuse('INVALID_INPUT');
        return Object.freeze({ nativeId,expected,exactText,prior,statement,validTo });
      },({ nativeId,expected,exactText,prior,statement,validTo })=>{
        const matchesSources=(refs:readonly SourceRef[]):boolean=>refs.length===2
          && [expected,prior].every(wanted=>refs.some(actual=>sameRef(actual,wanted)));
        const verify=():void=>{
          current();
          if (!matches(source(nativeId,expected).evidence,exactText)) refuse('APPROVAL_MISMATCH');
          const snapshot=MemoryStore.prototype.retrievalSnapshotForRun.call(store,run,[prior]);
          if (closed) refuse('CLOSED');
          const selected=snapshot.selected[0];
          if (snapshot.selected.length!==1 || !selected || !sameRef(selected.memory,prior)
            || selected.memory.kind!=='belief' || selected.memory.basis!=='inference'
            || selected.rootEventRefs.some(root=>root.id===expected.id)) refuse('APPROVAL_MISMATCH');
          current();
        };
        const confirmed=(receipt:Receipt):Readonly<Receipt & SourceRef>=>{
          verify();
          // The child snapshot enforces both source closures, including the parent's earlier expiry.
          const snapshot=MemoryStore.prototype.retrievalSnapshotForRun.call(store,run,[{ id:receipt.id,revision:1 }]);
          if (closed) refuse('CLOSED');
          const record=snapshot.selected[0]?.memory;
          if (receipt.currentStatus!=='active' || snapshot.selected.length!==1 || !record || record.id!==receipt.id
            || record.kind!=='belief' || record.basis!=='inference' || record.statement!==statement
            || record.validFrom!==null || record.validTo!==validTo || !matchesSources(record.sourceRefs)) refuse('APPROVAL_MISMATCH');
          return Object.freeze({ id:record.id,revision:record.revision,currentStatus:receipt.currentStatus });
        };
        verify();
        const operation=MemoryStore.prototype.beginSelectedReinterpretation.call(store,run,expected,prior);
        if ('receipt' in operation) return confirmed(operation.receipt);
        const job:Job=operation.job; let token:string|undefined, receipt:Receipt;
        try {
          verify();
          if (!matchesSources(job.sourceRefs)) refuse('APPROVAL_MISMATCH');
          token=MemoryStore.prototype.claimLease.call(store,run,job.id).token;
          // Multiple ancestor events are valid. Only the selected native event proves new exactText.
          MemoryStore.prototype.jobEvidence.call(store,run,job.id,token);
          verify();
          MemoryStore.prototype.propose.call(store,run,job.id,token,{ kind:'belief',basis:'inference',statement,validFrom:null,validTo });
          verify();
          receipt=MemoryStore.prototype.publish.call(store,run,job.id,token);
        } catch (error) {
          try { MemoryStore.prototype.abandonJob.call(store,job,token); } catch { close(); }
          throw error;
        }
        // After publication, refusal preserves the original committed result and consumed event slot.
        return confirmed(receipt);
      });
    },
    recall(input:Parameters<AnchoredSelectedTextControl['recall']>[0]):Frozen<MemoryRecord[]> {
      return recall(input);
    },
    correctSource(input:Parameters<AnchoredSelectedTextControl['correctSource']>[0]):Readonly<SourceRef> {
      return invokePrepared('correct',()=>{
        const i=data(input,['nativeId','sourceRef','replacementText']), nativeId=native(i.nativeId), expected=ref(i.sourceRef), replacement=quotation(i.replacementText);
        return Object.freeze({ nativeId,expected,replacement });
      },({ nativeId,expected,replacement })=>{
        source(nativeId,expected); current();
        try { return Object.freeze(MemoryStore.prototype.reviseEvent.call(store,run,expected,evidence(replacement))); }
        finally { close(); }
      });
    },
    revokeSource(input:Parameters<AnchoredSelectedTextControl['revokeSource']>[0], authority?:symbol):void {
      invokePrepared('revoke',()=>{
        const i=data(input,['nativeId','sourceRef']), nativeId=native(i.nativeId), expected=ref(i.sourceRef);
        return Object.freeze({ nativeId,expected,domain:domainFor(authority) });
      },({ nativeId,expected,domain })=>{
        source(nativeId,expected,domain); current();
        try { MemoryStore.prototype.revoke.call(store,run,expected); } finally { close(); }
      });
    },
    revokeInference(input:Parameters<AnchoredSelectedTextControl['revokeInference']>[0]):void {
      // Freeze before invoke/current: schema 2 can sample the native clock during validateRun.
      if (closed) refuse('CLOSED');
      if (busy) refuse('BUSY');
      if (!permissions.revokeInference) refuse('NOT_ALLOWED');
      const i=data(input,['inferenceRef']), expected=ref(i.inferenceRef);
      invoke('revokeInference',()=>{
        // The ref identifies a current published inference; permission belongs to this scope's manager.
        const snapshot=MemoryStore.prototype.retrievalSnapshotForRun.call(store,run,[expected]);
        if (closed) refuse('CLOSED');
        const record=snapshot.selected[0]?.memory;
        if (snapshot.selected.length!==1 || !record || !sameRef(record,expected) || record.scopeId!==run.id
          || record.kind!=='belief' || record.basis!=='inference') refuse('APPROVAL_MISMATCH');
        current();
        try { MemoryStore.prototype.revoke.call(store,run,expected); } finally { close(); }
      });
    },
    close,
  });
  recallBindings.set(control, { vault, run, identity, binding: Object.freeze({
    available: () => !closed && !busy && permissions.recall,
    recall: (input: RecallQuery, refs: readonly SourceRef[]) => Object.freeze(recall(input, refs)
      .map(({ id, revision }) => Object.freeze({ id, revision }))),
  }) });
  return control;
}
