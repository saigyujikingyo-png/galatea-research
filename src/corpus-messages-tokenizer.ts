import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { isAbsolute } from 'node:path';
import { types } from 'node:util';
import { canonical,copyJson,digest,hash,integer,list,parseJson,shape,stop,text } from './wf1-json.ts';
import { CorpusTokenizerFailure,tokenizerProcessFailure } from './corpus-tokenizer.ts';
import { STUDENT_TARGET } from './corpus-teacher-types.ts';
import { TEACHER_TOKENIZER_ASSETS } from './corpus-teacher-tokenizer.ts';

/** A separate contract: never reinterpret the frozen assistant-suffix receipts. */
export const MESSAGES_TOKENIZER_POLICY=Object.freeze({
  version:'CorpusMessagesTokenizer/0.1',model:STUDENT_TARGET.repo,revision:STUDENT_TARGET.revision,
  ...TEACHER_TOKENIZER_ASSETS,templatePolicy:'SINGLE_USER_ASSISTANT_NO_REASONING/1',
  lossPolicy:'PROMPT_IGNORED_ANSWER_AND_IM_END/1',addSpecialTokens:false,
  eosTokenId:11,padTokenId:11,maxTokens:16384,maxBatchRows:32,
  packing:'OFF',truncation:'REJECT',padding:'RIGHT_TO_BATCH_LONGEST',
} as const);
export type MessagesTokenizerProfile=typeof MESSAGES_TOKENIZER_POLICY & {
  assetRoot:string;runtime:{python:string;tokenizers:string;jinja2:string;markupsafe:string};
};
export type SingleTurnMessages={readonly messages:readonly [
  {readonly role:'user';readonly content:string},{readonly role:'assistant';readonly content:string}
]};
export type MessagesTokenInput={rowDigest:string;row:SingleTurnMessages};
export type MessagesTokenRow={
  rowDigest:string;messagesDigest:string;inputIds:readonly number[];labels:readonly number[];attentionMask:readonly number[];
  promptTokens:number;answerTokens:number;fullTokens:number;paddingTokens:number;
  inputIdsDigest:string;labelsDigest:string;attentionMaskDigest:string;
};
export type MessagesTokenBatch={
  version:'CorpusMessagesTokens/0.1';profileDigest:string;rows:readonly MessagesTokenRow[];
  actualTrainerParity:'NOT_RUN';trainingReady:false;
};

function dataArray(value:unknown,max:number,min=0):unknown[]{
  if(!Array.isArray(value)||types.isProxy(value)||Object.getPrototypeOf(value)!==Array.prototype)stop('CMT_ARRAY');
  const length=Object.getOwnPropertyDescriptor(value,'length');
  if(!length||!Object.hasOwn(length,'value'))stop('CMT_ARRAY');
  const n=integer(length.value,min,max),keys=Reflect.ownKeys(value);
  if(keys.length!==n+1)stop('CMT_ARRAY');
  const out:unknown[]=[];
  for(let i=0;i<n;i++){const d=Object.getOwnPropertyDescriptor(value,String(i));if(!d||!d.enumerable||!Object.hasOwn(d,'value'))stop('CMT_ARRAY');out.push(d.value);}
  return out;
}
function content(input:unknown,max:number){
  const value=text(input,max);
  // Reserved template/control strings are refused, never stripped or rewritten.
  if(!value.trim()||/[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]/.test(value)||/<\|[^<>]*\|>|<\/?think>/i.test(value))stop('CMT_CONTROL_TEXT');
  return value;
}
export function decodeMessagesRow(input:unknown):SingleTurnMessages{
  const row=shape(copyJson(input),['messages']),messages=list(row.messages,2,2);
  const user=shape(messages[0],['role','content']),assistant=shape(messages[1],['role','content']);
  if(user.role!=='user'||assistant.role!=='assistant')stop('CMT_ROLES');
  return Object.freeze({messages:Object.freeze([
    Object.freeze({role:'user' as const,content:content(user.content,2048)}),
    Object.freeze({role:'assistant' as const,content:content(assistant.content,8192)}),
  ] as const)});
}
export function validateMessagesTokenizerProfile(input:unknown):MessagesTokenizerProfile{
  const p=shape(copyJson(input),[...Object.keys(MESSAGES_TOKENIZER_POLICY),'assetRoot','runtime']);
  for(const [key,value]of Object.entries(MESSAGES_TOKENIZER_POLICY))if(p[key]!==value)stop('CMT_PROFILE');
  const assetRoot=text(p.assetRoot,4096);if(!isAbsolute(assetRoot))stop('CMT_PROFILE');
  const runtime=shape(p.runtime,['python','tokenizers','jinja2','markupsafe']);
  for(const value of Object.values(runtime))if(!/^\d+\.\d+\.\d+$/.test(text(value,32)))stop('CMT_PROFILE');
  return Object.freeze({...MESSAGES_TOKENIZER_POLICY,assetRoot,runtime:Object.freeze({...runtime})}) as MessagesTokenizerProfile;
}
function inputs(input:unknown):MessagesTokenInput[]{
  const rows=dataArray(input,32,1).map(value=>{const p=shape(value,['rowDigest','row']);return {rowDigest:digest(p.rowDigest),row:decodeMessagesRow(p.row)};});
  if(new Set(rows.map(r=>r.rowDigest)).size!==rows.length)stop('CMT_DUPLICATE');return rows;
}

export const MESSAGES_TOKENIZER_WORKER_DIGEST='ee904e0f0abb443a8cffaf4dd10632d373c3bc4832d53f258a38b40e0b0374ce';
export function pinMessagesTokenizerWorker(source:string){if(hash(source)!==MESSAGES_TOKENIZER_WORKER_DIGEST)stop('CMT_WORKER');return source;}
const WORKER_SOURCE=pinMessagesTokenizerWorker(readFileSync(new URL('../workers/corpus/messages-tokenizer.py',import.meta.url),'utf8'));

function result(value:unknown,source:MessagesTokenInput[],profile:MessagesTokenizerProfile):MessagesTokenBatch{
  const p=shape(value,['version','profileDigest','rows']),profileDigest=hash(canonical(profile));
  if(p.version!=='CorpusMessagesTokens/0.1'||p.profileDigest!==profileDigest)stop('CMT_RESULT');
  let paddedLength:number|undefined;
  const rows=list(p.rows,source.length,source.length).map((value,index)=>{
    const r=shape(value,['rowDigest','messagesDigest','promptTokens','answerTokens','fullTokens','paddingTokens','chunks','inputIdsDigest','labelsDigest','attentionMaskDigest']);
    const input=source[index]!;
    if(r.rowDigest!==input.rowDigest||r.messagesDigest!==hash(canonical(input.row)))stop('CMT_RESULT');
    const promptTokens=integer(r.promptTokens,1,profile.maxTokens),answerTokens=integer(r.answerTokens,2,profile.maxTokens),fullTokens=integer(r.fullTokens,1,profile.maxTokens),paddingTokens=integer(r.paddingTokens,0,profile.maxTokens);
    if(promptTokens+answerTokens!==fullTokens||fullTokens+paddingTokens>profile.maxTokens)stop('CMT_RESULT');
    const inputIds:number[]=[],labels:number[]=[],attentionMask:number[]=[];
    for(const value of list(r.chunks,8,1)){
      const c=shape(value,['inputIds','labels','attentionMask']),ids=list(c.inputIds,2048,1),ys=list(c.labels,ids.length,ids.length),attention=list(c.attentionMask,ids.length,ids.length);
      inputIds.push(...ids.map(n=>integer(n,0,2147483647)));labels.push(...ys.map(n=>integer(n,-100,2147483647)));attentionMask.push(...attention.map(n=>integer(n,0,1)));
    }
    if(inputIds.length!==fullTokens+paddingTokens||paddedLength!==undefined&&inputIds.length!==paddedLength)stop('CMT_RESULT');paddedLength=inputIds.length;
    for(let i=0;i<inputIds.length;i++){
      if(attentionMask[i]!==Number(i<fullTokens)||labels[i]!==((i>=promptTokens&&i<fullTokens)?inputIds[i]:-100)||i>=fullTokens&&inputIds[i]!==profile.padTokenId)stop('CMT_LABELS');
    }
    if(inputIds[fullTokens-1]!==profile.eosTokenId||inputIds.slice(promptTokens,fullTokens).filter(n=>n===profile.eosTokenId).length!==1)stop('CMT_LABELS');
    if(hash(canonical(inputIds))!==r.inputIdsDigest||hash(canonical(labels))!==r.labelsDigest||hash(canonical(attentionMask))!==r.attentionMaskDigest)stop('CMT_RESULT');
    return Object.freeze({rowDigest:input.rowDigest,messagesDigest:String(r.messagesDigest),promptTokens,answerTokens,fullTokens,paddingTokens,inputIds:Object.freeze(inputIds),labels:Object.freeze(labels),attentionMask:Object.freeze(attentionMask),inputIdsDigest:String(r.inputIdsDigest),labelsDigest:String(r.labelsDigest),attentionMaskDigest:String(r.attentionMaskDigest)});
  });
  if(!rows.some(r=>r.paddingTokens===0))stop('CMT_RESULT');
  return Object.freeze({version:'CorpusMessagesTokens/0.1',profileDigest,rows:Object.freeze(rows),actualTrainerParity:'NOT_RUN',trainingReady:false});
}

/** Offline CPU tokenizer only. No weights, provider, training or authorization effect. */
export function tokenizeMessagesBatch(rowsInput:unknown,profileInput:unknown,pythonPath:string):MessagesTokenBatch{
  const rows=inputs(rowsInput),profile=validateMessagesTokenizerProfile(profileInput);
  if(!isAbsolute(text(pythonPath,4096)))stop('CMT_PYTHON');
  const request=canonical({version:'CorpusMessagesTokenRequest/0.1',profile,profileDigest:hash(canonical(profile)),rows});
  if(Buffer.byteLength(request)>2097152)stop('CMT_INPUT_LIMIT');
  const env:NodeJS.ProcessEnv={HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1',TOKENIZERS_PARALLELISM:'false',PYTHONDONTWRITEBYTECODE:'1'};
  for(const name of ['SystemRoot','WINDIR','TEMP','TMP','PATH'])if(process.env[name]!==undefined)env[name]=process.env[name];
  const r=spawnSync(pythonPath,['-I','-B','-c',WORKER_SOURCE],{input:request,encoding:null,timeout:60000,maxBuffer:16777216,windowsHide:true,env});
  const diagnostic=tokenizerProcessFailure({status:r.status,signal:r.signal,...(r.error?{error:{code:(r.error as NodeJS.ErrnoException).code??'UNKNOWN'}}:{}),stdout:r.stdout??Buffer.alloc(0),stderr:r.stderr??Buffer.alloc(0)});
  if(diagnostic)throw new CorpusTokenizerFailure(diagnostic);
  return result(parseJson(new TextDecoder('utf-8',{fatal:true}).decode(r.stdout),{bytes:16777216,depth:10,nodes:2097152,stringBytes:8192}),rows,profile);
}
