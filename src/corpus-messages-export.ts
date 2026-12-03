import { artifactRef } from './wf1-contract.ts';
import { canonical,copyJson,digest,hash,id,integer,list,parseJson,shape,stop } from './wf1-json.ts';
import type { ArtifactPort } from './wf1-storage.ts';
import type { ArtifactRef } from './wf1-types.ts';
import { formalMessagesCapability } from './corpus-messages-host-adapter.ts';
import type { FormalMessagesEligibleRow,FormalMessagesLiveSource,FormalArchiveSetMessagesLiveSource,MessagesEligibleRow,MessagesLiveSource } from './corpus-messages-host-adapter.ts';
import { decodeMessagesRow,MESSAGES_TOKENIZER_WORKER_DIGEST,tokenizeMessagesBatch,validateMessagesTokenizerProfile } from './corpus-messages-tokenizer.ts';
import type { MessagesTokenRow,MessagesTokenizerProfile } from './corpus-messages-tokenizer.ts';

type Totals={rows:number;fullTokens:number;lossTokens:number;paddingTokens:number};
const empty=():Totals=>({rows:0,fullTokens:0,lossTokens:0,paddingTokens:0});
export const MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS=2048;
const evidence={actualTrainerParity:'NOT_RUN',attentionMaskEvidence:'LOCALLY_DERIVED_NOT_RECEIVER_PRODUCED',trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED',packing:'OFF'} as const;
const same=(a:unknown,b:unknown)=>{if(canonical(a)!==canonical(b))stop('CME_EXPORT_BINDING');};
const parse=(bytes:Buffer)=>parseJson(new TextDecoder('utf-8',{fatal:true}).decode(bytes));
type ExportRow=MessagesEligibleRow|FormalMessagesEligibleRow;
type Options={source:MessagesLiveSource|FormalMessagesLiveSource|FormalArchiveSetMessagesLiveSource;output:ArtifactPort;profile:unknown;pythonPath:string};
export type MessagesExportReceipt={version:'CorpusMessagesExportReceipt/0.1'|'CorpusMessagesExportReceipt/0.2'|'CorpusMessagesExportReceipt/0.3';exportId:string;manifestRef:ArtifactRef;manifestDigest:string;
  sourceBindingDigest:string;profileDigest:string;receiverMaxSequenceTokens:2048;eligible:{train:number;dev:number};excluded:{train:number;dev:number};train:Totals;dev:Totals;actualTrainerParity:'NOT_RUN';attentionMaskEvidence:'LOCALLY_DERIVED_NOT_RECEIVER_PRODUCED';trainingReady:false;trainingJobPolicy:'NOT_AUTHORIZED';packing:'OFF'};

function source(input:Options['source']):Options['source']{
  // A public getter must never select legacy admission and later promote the
  // same unregistered object into a formal manifest/receipt during this call.
  const binding=copyJson(input.binding) as unknown as Options['source']['binding'];
  if(binding.version==='MessagesLiveSource/0.2'||binding.version==='MessagesLiveSource/0.3'){const cap=formalMessagesCapability(input);same(cap.binding,binding);return cap;}
  if(binding.version!=='MessagesLiveSource/0.1')stop('CME_SOURCE_VERSION');
  const legacy=input as MessagesLiveSource,check=legacy.check.bind(legacy),metadata=legacy.eligibleMetadata.bind(legacy),read=legacy.readEligible.bind(legacy);let failed=false;
  const guard=<T>(operation:()=>T):T=>{if(failed)stop('CME_CLOSED');try{same(copyJson(input.binding),binding);const result=operation();same(copyJson(input.binding),binding);return result;}catch(error){failed=true;throw error;}};
  return Object.freeze({binding,check:()=>guard(check),eligibleMetadata:()=>guard(metadata),readEligible:(key:string)=>guard(()=>read(key)),close:()=>{failed=true;}});
}
function io(o:Options){
  const read=(input:unknown,kind:string)=>{
    o.source.check();const ref=artifactRef(copyJson(input));if(ref.kind!==kind||ref.partition!=='train')stop('CME_ARTIFACT');
    const bytes=o.output.read(ref);o.source.check();if(!Buffer.isBuffer(bytes)||!bytes.length||bytes.length>262144)stop('CME_ARTIFACT');return bytes;
  };
  const put=(kind:string,value:string)=>{
    o.source.check();if(!Buffer.byteLength(value)||Buffer.byteLength(value)>262144)stop('CME_EXPORT_LIMIT');
    const ref=artifactRef(copyJson(o.output.put(kind,value)));o.source.check();
    if(!read(ref,kind).equals(Buffer.from(value)))stop('CME_READBACK');o.source.check();return ref;
  };
  return {read,put};
}
function batches(rows:readonly ExportRow[]){
  if(rows.length>1536||new Set(rows.map(r=>r.rowKey)).size!==rows.length)stop('CME_EXPORT_LIMIT');
  const groups:{split:'train'|'dev';rows:ExportRow[]}[]=[];
  for(const split of ['train','dev'] as const){const selected=rows.filter(r=>r.split===split);for(let i=0;i<selected.length;i+=32)groups.push({split,rows:selected.slice(i,i+32)});}
  if(groups.reduce((n,g)=>n+g.rows.length,0)!==rows.length)stop('CME_EXPORT_BINDING');return groups;
}
function derive(o:Options,profile:MessagesTokenizerProfile,rows:ExportRow[]){
  o.source.check();
  const inputs=rows.map(metadata=>{
    const pair=o.source.readEligible(metadata.rowKey);o.source.check();if(pair.rowDigest!==metadata.rowDigest)stop('CME_BODY_BINDING');
    return {rowDigest:metadata.rowDigest,row:decodeMessagesRow({messages:[{role:'user',content:pair.prompt},{role:'assistant',content:pair.response}]})};
  });
  // The source can expire or be withdrawn while the synchronous worker is running.
  const tokens=tokenizeMessagesBatch(inputs,profile,o.pythonPath);o.source.check();
  return {lines:inputs.map(i=>canonical(i.row)+'\n'),tokens:tokens.rows};
}
function chunks(token:MessagesTokenRow){
  const result=[];for(let i=0;i<token.inputIds.length;i+=2048)result.push({version:'CorpusMessagesLabelChunk/0.1',offset:i,inputIds:token.inputIds.slice(i,i+2048),labels:token.labels.slice(i,i+2048),attentionMask:token.attentionMask.slice(i,i+2048)});return result;
}
function tokenFields(token:MessagesTokenRow){return {messagesDigest:token.messagesDigest,promptTokens:token.promptTokens,answerTokens:token.answerTokens,fullTokens:token.fullTokens,paddingTokens:token.paddingTokens,inputIdsDigest:token.inputIdsDigest,labelsDigest:token.labelsDigest,attentionMaskDigest:token.attentionMaskDigest};}
function add(total:Totals,token:MessagesTokenRow){total.rows++;total.fullTokens=integer(total.fullTokens+token.fullTokens);total.lossTokens=integer(total.lossTokens+token.answerTokens);total.paddingTokens=integer(total.paddingTokens+token.paddingTokens);}
function select(rows:ExportRow[],derived:ReturnType<typeof derive>){
  const accepted=rows.map((metadata,i)=>({metadata,line:derived.lines[i]!,token:derived.tokens[i]!})).filter(r=>r.token.fullTokens<=MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS);
  const excluded=rows.flatMap((metadata,i)=>derived.tokens[i]!.fullTokens>MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS?[{metadata,fullTokens:derived.tokens[i]!.fullTokens,reason:'EXCLUDED_TOO_LONG' as const}]:[]);
  // Remove padding introduced by excluded rows, then right-pad the accepted
  // batch. Tokenization itself is unchanged and no text is truncated.
  const width=Math.max(0,...accepted.map(r=>r.token.fullTokens));
  for(const row of accepted){const t=row.token,paddingTokens=width-t.fullTokens,inputIds=[...t.inputIds.slice(0,t.fullTokens),...Array<number>(paddingTokens).fill(11)],labels=[...t.labels.slice(0,t.fullTokens),...Array<number>(paddingTokens).fill(-100)],attentionMask=[...Array<number>(t.fullTokens).fill(1),...Array<number>(paddingTokens).fill(0)];row.token={...t,paddingTokens,inputIds,labels,attentionMask,inputIdsDigest:hash(canonical(inputIds)),labelsDigest:hash(canonical(labels)),attentionMaskDigest:hash(canonical(attentionMask))};}
  return {accepted,excluded};
}
function shardGroups(lines:string[]){
  const groups:{start:number;lines:string[]}[]=[];let group={start:0,lines:[] as string[]},bytes=0;
  for(const [i,line]of lines.entries()){
    const n=Buffer.byteLength(line);if(n>196608)stop('CME_EXPORT_LIMIT');
    if(bytes+n>196608){groups.push(group);group={start:i,lines:[]};bytes=0;}
    group.lines.push(line);bytes+=n;
  }if(group.lines.length)groups.push(group);return groups;
}

/** Writes only new immutable ArtifactPort objects. The trusted host supplies a
 * fresh separate output broker; this API never mutates source jobs or their ledgers.
 * On failure some encrypted, uncommitted objects may remain, but no success receipt
 * or partial plaintext is returned. A receipt itself is not a live read capability. */
export function exportMessages(input:Options&{exportId:string;receiverMaxSequenceTokens:2048}):MessagesExportReceipt{
  const o={...input,source:source(input.source)},exportId=id(o.exportId),profile=validateMessagesTokenizerProfile(o.profile),store=io(o);
  if(o.source.binding.version==='MessagesLiveSource/0.3'&&o.source.binding.exportId!==exportId)stop('CME_EXPORT_BINDING');
  if(o.receiverMaxSequenceTokens!==MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS)stop('CME_RECEIVER_LIMIT');
  o.source.check();const sourceBinding=copyJson(o.source.binding),sourceBindingDigest=hash(canonical(sourceBinding)),profileDigest=hash(canonical(profile));
  const metadata=o.source.eligibleMetadata(),groups=batches(metadata),train=empty(),dev=empty(),refs:ArtifactRef[]=[],eligible={train:0,dev:0},excluded={train:0,dev:0};
  for(const [index,group]of groups.entries()){
    const selected=select(group.rows,derive(o,profile,group.rows)),shards=shardGroups(selected.accepted.map(r=>r.line)).map(s=>({start:s.start,rows:s.lines.length,ref:store.put('corpus-messages-jsonl',s.lines.join(''))}));
    eligible[group.split]+=group.rows.length;excluded[group.split]+=selected.excluded.length;
    const rows=selected.accepted.map(({metadata,token},i)=>{
      const shard=shards.find(s=>i>=s.start&&i<s.start+s.rows)!;
      const tokenChunks=chunks(token).map(c=>store.put('corpus-messages-labels',canonical(c)));add(group.split==='train'?train:dev,token);
      return {metadata,...tokenFields(token),jsonlRef:shard.ref,line:i-shard.start,tokenChunks};
    });
    refs.push(store.put('corpus-messages-batch',canonical({version:'CorpusMessagesExportBatch/0.1',index,split:group.split,rows,excluded:selected.excluded})));
  }
  o.source.check();same(o.source.eligibleMetadata(),metadata);same(o.source.binding,sourceBinding);
  const manifest={version:o.source.binding.version==='MessagesLiveSource/0.3'?'CorpusMessagesExport/0.3':o.source.binding.version==='MessagesLiveSource/0.2'?'CorpusMessagesExport/0.2':'CorpusMessagesExport/0.1',exportId,sourceBinding,sourceBindingDigest,profile,profileDigest,workerDigest:MESSAGES_TOKENIZER_WORKER_DIGEST,receiverMaxSequenceTokens:MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS,batches:refs,eligible,excluded,train,dev,...evidence};
  const bytes=canonical(manifest),manifestRef=store.put('corpus-messages-manifest',bytes);o.source.check();
  return {version:o.source.binding.version==='MessagesLiveSource/0.3'?'CorpusMessagesExportReceipt/0.3':o.source.binding.version==='MessagesLiveSource/0.2'?'CorpusMessagesExportReceipt/0.2':'CorpusMessagesExportReceipt/0.1',exportId,manifestRef,manifestDigest:hash(bytes),sourceBindingDigest,profileDigest,receiverMaxSequenceTokens:MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS,eligible,excluded,train,dev,...evidence};
}

/** Cold verification requires fresh live source/body capabilities. It reconstructs
 * every messages line and every token/label/attention array using the pinned worker;
 * historical counts or the old suffix-mask receipts are never substituted. */
export function verifyMessagesExport(input:Options&{receipt:MessagesExportReceipt}):MessagesExportReceipt{
  const o={...input,source:source(input.source)},store=io(o),receipt=shape(copyJson(o.receipt),['version','exportId','manifestRef','manifestDigest','sourceBindingDigest','profileDigest','receiverMaxSequenceTokens','eligible','excluded','train','dev',...Object.keys(evidence)]);
  if(o.source.binding.version==='MessagesLiveSource/0.3'&&o.source.binding.exportId!==receipt.exportId)stop('CME_EXPORT_BINDING');
  if(receipt.version!==(o.source.binding.version==='MessagesLiveSource/0.3'?'CorpusMessagesExportReceipt/0.3':o.source.binding.version==='MessagesLiveSource/0.2'?'CorpusMessagesExportReceipt/0.2':'CorpusMessagesExportReceipt/0.1'))stop('CME_EXPORT_BINDING');
  const bytes=store.read(receipt.manifestRef,'corpus-messages-manifest');if(hash(bytes)!==digest(receipt.manifestDigest))stop('CME_EXPORT_BINDING');
  const m=shape(parse(bytes),['version','exportId','sourceBinding','sourceBindingDigest','profile','profileDigest','workerDigest','receiverMaxSequenceTokens','batches','eligible','excluded','train','dev',...Object.keys(evidence)]);
  const profile=validateMessagesTokenizerProfile(o.profile),profileDigest=hash(canonical(profile)),binding=copyJson(o.source.binding),sourceBindingDigest=hash(canonical(binding));
  if(m.version!==(o.source.binding.version==='MessagesLiveSource/0.3'?'CorpusMessagesExport/0.3':o.source.binding.version==='MessagesLiveSource/0.2'?'CorpusMessagesExport/0.2':'CorpusMessagesExport/0.1')||m.exportId!==id(receipt.exportId)||m.workerDigest!==MESSAGES_TOKENIZER_WORKER_DIGEST||m.profileDigest!==profileDigest||m.sourceBindingDigest!==sourceBindingDigest||m.receiverMaxSequenceTokens!==MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS||receipt.receiverMaxSequenceTokens!==MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS)stop('CME_EXPORT_BINDING');
  same(m.profile,profile);same(m.sourceBinding,binding);for(const [key,value]of Object.entries(evidence))if(m[key]!==value||receipt[key]!==value)stop('CME_EXPORT_BINDING');
  o.source.check();const metadata=o.source.eligibleMetadata(),groups=batches(metadata),refs=list(m.batches,groups.length,groups.length),train=empty(),dev=empty(),eligible={train:0,dev:0},excluded={train:0,dev:0};
  const used=new Set<string>();
  for(const [index,group]of groups.entries()){
    const batch=shape(parse(store.read(refs[index],'corpus-messages-batch')),['version','index','split','rows','excluded']);
    if(batch.version!=='CorpusMessagesExportBatch/0.1'||batch.index!==index||batch.split!==group.split)stop('CME_EXPORT_BINDING');
    const selected=select(group.rows,derive(o,profile,group.rows)),recorded=list(batch.rows,selected.accepted.length,selected.accepted.length);same(batch.excluded,selected.excluded);
    eligible[group.split]+=group.rows.length;excluded[group.split]+=selected.excluded.length;
    const jsonl=new Map<string,{ref:ArtifactRef;lines:string[]}>();
    for(const [i,value]of recorded.entries()){
      const r=shape(value,['metadata','messagesDigest','promptTokens','answerTokens','fullTokens','paddingTokens','inputIdsDigest','labelsDigest','attentionMaskDigest','jsonlRef','line','tokenChunks']);
      const accepted=selected.accepted[i]!;same(r.metadata,accepted.metadata);const token=accepted.token;for(const [key,value]of Object.entries(tokenFields(token)))same(r[key],value);
      const ref=artifactRef(r.jsonlRef),key=canonical(ref);let shard=jsonl.get(key);
      if(!shard){if(used.has(key))stop('CME_EXPORT_BINDING');used.add(key);shard={ref,lines:[]};jsonl.set(key,shard);}
      if(r.line!==shard.lines.length)stop('CME_EXPORT_BINDING');shard.lines.push(accepted.line);
      const expected=chunks(token),saved=list(r.tokenChunks,expected.length,expected.length);
      for(const [chunkIndex,chunk]of expected.entries())same(parse(store.read(saved[chunkIndex],'corpus-messages-labels')),chunk);
      add(group.split==='train'?train:dev,token);
    }
    const expectedShards=shardGroups(selected.accepted.map(r=>r.line));
    same([...jsonl.values()].map(s=>s.lines),expectedShards.map(s=>s.lines));
    for(const shard of jsonl.values())if(!store.read(shard.ref,'corpus-messages-jsonl').equals(Buffer.from(shard.lines.join(''))))stop('CME_EXPORT_BINDING');
  }
  same(m.train,train);same(m.dev,dev);same(m.eligible,eligible);same(m.excluded,excluded);same(o.source.eligibleMetadata(),metadata);same(o.source.binding,binding);o.source.check();
  const actual:MessagesExportReceipt={version:o.source.binding.version==='MessagesLiveSource/0.3'?'CorpusMessagesExportReceipt/0.3':o.source.binding.version==='MessagesLiveSource/0.2'?'CorpusMessagesExportReceipt/0.2':'CorpusMessagesExportReceipt/0.1',exportId:String(m.exportId),manifestRef:artifactRef(receipt.manifestRef),manifestDigest:hash(bytes),sourceBindingDigest,profileDigest,receiverMaxSequenceTokens:MESSAGES_RECEIVER_MAX_SEQUENCE_TOKENS,eligible,excluded,train,dev,...evidence};same(receipt,actual);return actual;
}
