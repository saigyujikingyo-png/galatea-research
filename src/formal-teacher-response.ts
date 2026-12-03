import { canonical,fields,integer,list,parseJson,stop,text } from './wf1-json.ts';
import { parseNativeUsage } from './wf1-usage-diagnostic.ts';
import { validatePilotEnvelopeExtras } from './wf2-together-pilot.ts';
import { FORMAL_TEACHER_RESPONSE_POLICY,formalTeacherRoute,validateFormalTeacherFinal,validateFormalTeacherRequest } from './formal-teacher-routes.ts';
import type { FormalTeacherProvider,FormalTeacherRequest } from './formal-teacher-routes.ts';
import type { Json,Usage } from './wf1-types.ts';

export type FormalDiagnosticStage='REQUEST'|'AUTHORIZATION'|'TRANSPORT'|'HEADERS'|'HTTP'|'ENVELOPE_JSON'|'ENVELOPE_FIELDS'|'MODEL_IDENTITY'|'USAGE'|'CHOICE_FIELDS'|'MESSAGE_FIELDS'|'FINISH'|'FINAL_JSON'|'FINAL_SCHEMA'|'FINAL_DECODER'|'ARTIFACT_WRITE'|'COMPLETE';
export type FormalDiagnostic={stage:FormalDiagnosticStage;code:'NONE'|'REJECTED'|'UNKNOWN_FIELDS'|'MISSING_USAGE'|'INVALID_USAGE'|'MODEL_MISMATCH'|'INCOMPLETE'|'LIMIT'|'ABORTED'|'UNKNOWN';unknownFieldCount:number;knownFieldNames:string[]};
export function formalDiagnostic(stage:FormalDiagnosticStage,code:FormalDiagnostic['code']='REJECTED'):FormalDiagnostic{return {stage,code,unknownFieldCount:0,knownFieldNames:[]};}
// Only these public protocol spellings can escape. Never echo arbitrary key names
// (which can themselves contain private content), provider values or error text.
const publicFields=new Set(['base_resp','input_sensitive','output_sensitive','input_sensitive_type','output_sensitive_type','output_sensitive_int','total_characters','reasoning_details','reasoning_content','reasoning','prompt','warnings','audio','logprobs','finish_details','usage','error','code','message','status_code','status_msg','cached_tokens','reasoning_tokens','text_tokens']);
function checked(value:unknown,required:string[],optional:string[],diagnostic:FormalDiagnostic):Record<string,unknown>{
 if(value!==null&&typeof value==='object'&&!Array.isArray(value)){
  const extra=Object.keys(value).filter(key=>!required.includes(key)&&!optional.includes(key));
  if(extra.length){diagnostic.code='UNKNOWN_FIELDS';diagnostic.unknownFieldCount=extra.length;diagnostic.knownFieldNames=extra.filter(key=>publicFields.has(key)).sort().slice(0,16);}
 }
 return fields(value,required,optional);
}
export type FormalUsage={status:'UNKNOWN'|'INVALID'|'REPORTED_VALID';tokens:Usage|null};
/** Provider subtotals are subsets of the reported totals, never added again. */
function usage(value:unknown,diagnostic:FormalDiagnostic,provider:FormalTeacherProvider):FormalUsage{
 if(value===undefined||value===null)return {status:'UNKNOWN',tokens:null};
 try{
  const minimax=provider==='minimax',dashscope=provider==='dashscope';
  const u=checked(value,['prompt_tokens','completion_tokens'],['total_tokens','prompt_tokens_details','completion_tokens_details','prompt_cache_hit_tokens','prompt_cache_miss_tokens',...(minimax?FORMAL_TEACHER_RESPONSE_POLICY.minimax.usageOptional:[])],diagnostic);
  const prompt=integer(u.prompt_tokens),completion=integer(u.completion_tokens),tokenUsage={...u};
  if(!Number.isSafeInteger(prompt+completion))stop('FTR_USAGE');
  for(const [key,allowed,limit]of [['prompt_tokens_details',['cached_tokens'],prompt],['completion_tokens_details',['reasoning_tokens','accepted_prediction_tokens','rejected_prediction_tokens'],completion]] as const){
   if(u[key]!==undefined&&u[key]!==null){
    const additional=dashscope&&key==='prompt_tokens_details'?FORMAL_TEACHER_RESPONSE_POLICY.dashscope.promptTokensDetailsOptional:[];
    const detail=checked(u[key],[],[...allowed,...additional],diagnostic);for(const number of Object.values(detail))integer(number,0,limit);
    // Input text and cache counts can overlap; validate each against its parent,
    // then remove only the newly admitted subtotal before the frozen parser.
    if(additional.length){const nativeDetail={...detail};for(const field of additional)delete nativeDetail[field];tokenUsage[key]=nativeDetail;}
   }
  }
  for(const key of ['prompt_cache_hit_tokens','prompt_cache_miss_tokens'])if(u[key]!==undefined)integer(u[key],0,prompt);
  if(u.prompt_cache_hit_tokens!==undefined&&u.prompt_cache_miss_tokens!==undefined&&Number(u.prompt_cache_hit_tokens)+Number(u.prompt_cache_miss_tokens)!==prompt)stop('FTR_USAGE');
  // Validate only the documented MiniMax character metadata, then exclude it
  // from token arithmetic without widening the unchanged native usage parser.
  if(minimax&&u.total_characters!==undefined){integer(u.total_characters);delete tokenUsage.total_characters;}
  const parsed=parseNativeUsage(tokenUsage);if(!parsed.usage)stop('FTR_USAGE');
  return {status:'REPORTED_VALID',tokens:parsed.usage};
 }catch{return {status:'INVALID',tokens:null};}
}
function minimaxMetadata(envelope:Record<string,unknown>,diagnostic:FormalDiagnostic):void{
 const policy=FORMAL_TEACHER_RESPONSE_POLICY.minimax;
 if(envelope.base_resp!==undefined){const base=checked(envelope.base_resp,[...policy.baseRespRequired],[],diagnostic);integer(base.status_code,policy.statusCode,policy.statusCode);text(base.status_msg,policy.statusMessageMaxBytes,0);}
 for(const key of policy.sensitiveFlags)if(envelope[key]!==undefined&&envelope[key]!==false)stop('FTR_MINIMAX_METADATA');
 // The provider documents the type codes; output_sensitive_int has only a zero
 // example. No nonzero value is treated as safe, and absence is not synthesized.
 for(const key of policy.sensitiveZeroIntegers)if(envelope[key]!==undefined)integer(envelope[key],0,0);
}
function minimaxReasoningDetails(message:Record<string,unknown>,diagnostic:FormalDiagnostic):void{
 if(message.reasoning_details===undefined)return;
 // The pinned first-party SDK describes duplicated M3 reasoning. This exact
 // closed detail shape is an observed extension, not a general array allowance.
 const policy=FORMAL_TEACHER_RESPONSE_POLICY.minimax.reasoningDetails;
 const detail=checked(list(message.reasoning_details,policy.items,policy.items)[0],[...policy.required],[],diagnostic);
 if(detail.type!==policy.type||detail.format!==policy.format)stop('FTR_MINIMAX_REASONING');
 integer(detail.index,policy.index,policy.index);text(detail.id,policy.idMaxBytes);
 const duplicate=text(detail.text,policy.textMaxBytes),reasoning=text(message.reasoning_content,policy.textMaxBytes);
 if(!Buffer.from(duplicate,'utf8').equals(Buffer.from(reasoning,'utf8')))stop('FTR_MINIMAX_REASONING');
}
export type FormalFinalDecoder=(value:Json,request:Readonly<FormalTeacherRequest>)=>true;
export type FormalDecoded={accepted:boolean;diagnostic:FormalDiagnostic;usage:FormalUsage;returnedModel:string|null;finish:'STOP'|'OTHER'|'UNKNOWN';reasoning:string|null;final:string|null;value:Json|null};
/** Trusted host only: returned text/value must stay behind its ArtifactPort boundary. */
export function decodeFormalTeacherResponse(requestInput:FormalTeacherRequest,raw:string,decoder:FormalFinalDecoder):FormalDecoded{
 const request=validateFormalTeacherRequest(requestInput),route=formalTeacherRoute(request.input.role);
 const result:FormalDecoded={accepted:false,diagnostic:formalDiagnostic('ENVELOPE_JSON'),usage:{status:'UNKNOWN',tokens:null},returnedModel:null,finish:'UNKNOWN',reasoning:null,final:null,value:null};
 const stage=(value:FormalDiagnosticStage)=>{result.diagnostic=formalDiagnostic(value);return result.diagnostic;};
 try{
  const json=parseJson(raw),together=route.provider==='together',minimax=route.provider==='minimax';
  const envelope=checked(json,['model','choices'],['id','object','created','usage','system_fingerprint','service_tier',...(together?['prompt','warnings']:[]),...(minimax?FORMAL_TEACHER_RESPONSE_POLICY.minimax.envelopeOptional:[])],stage('ENVELOPE_FIELDS'));
  if(together)validatePilotEnvelopeExtras(envelope);
  for(const key of ['id','object','system_fingerprint','service_tier'])if(envelope[key]!==undefined&&envelope[key]!==null)text(envelope[key],256,0);
  if(envelope.created!==undefined)integer(envelope.created);
  // Accounting is independent of content identity; a rejected model can still
  // have incurred valid reported usage. Identity failure never accepts its content.
  const usageDiagnostic=stage('USAGE');result.usage=usage(envelope.usage,usageDiagnostic,route.provider);
  stage('MODEL_IDENTITY');if(envelope.model!==route.model){result.diagnostic.code='MODEL_MISMATCH';stop('FTR_MODEL');}result.returnedModel=route.model;
  if(minimax)minimaxMetadata(envelope,stage('ENVELOPE_FIELDS'));
  if(result.usage.status!=='REPORTED_VALID'){result.diagnostic=usageDiagnostic;if(result.diagnostic.code!=='UNKNOWN_FIELDS')result.diagnostic.code=result.usage.status==='UNKNOWN'?'MISSING_USAGE':'INVALID_USAGE';return result;}
  stage('CHOICE_FIELDS');const choices=list(envelope.choices,1,1);
  const choice=checked(choices[0],['index','message','finish_reason'],['logprobs',...(together?['text','seed','top_logprobs','matched_stop']:[])],result.diagnostic);
  if(choice.index!==0||choice.logprobs!==undefined&&choice.logprobs!==null)stop('FTR_CHOICE');if(together)validatePilotEnvelopeExtras({},choice);
  const message=checked(choice.message,['role','content'],['reasoning','reasoning_content','refusal','tool_calls','annotations','function_call',...(minimax?FORMAL_TEACHER_RESPONSE_POLICY.minimax.messageOptional:[])],stage('MESSAGE_FIELDS'));
  if(message.role!=='assistant')stop('FTR_MESSAGE');
  if(minimax)minimaxReasoningDetails(message,result.diagnostic);
  if(together){
   const policy=FORMAL_TEACHER_RESPONSE_POLICY.together;
   const [first,second]=policy.reasoningAliases.map(key=>message[key]===undefined||message[key]===null?'':text(message[key],policy.reasoningMaxBytes,0));
   // The provider declares both optional strings, not an authority precedence.
   // Our local policy accepts one channel or exact duplicates, never a conflict.
   if(first&&second&&!Buffer.from(first,'utf8').equals(Buffer.from(second,'utf8')))stop('FTR_REASONING_FIELD');
   result.reasoning=first||second||null;
  }else{
   if(message.reasoning!==undefined&&message.reasoning!==null&&message.reasoning!=='')stop('FTR_REASONING_FIELD');
   if(message.reasoning_content!==undefined&&message.reasoning_content!==null){const reason=text(message.reasoning_content,262144,0);if(reason)result.reasoning=reason;}
  }
  if(message.content!==null){const final=text(message.content,262144,0);if(final)result.final=final;}
  if(message.annotations!==undefined&&message.annotations!==null&&list(message.annotations,0).length!==0)stop('FTR_ANNOTATIONS');
  stage('FINISH');result.finish=choice.finish_reason==='stop'?'STOP':'OTHER';
  if(result.finish!=='STOP'||!result.final||message.refusal!==undefined&&message.refusal!==null&&message.refusal!==''||message.function_call!==undefined&&message.function_call!==null||message.tool_calls!==undefined&&message.tool_calls!==null&&list(message.tool_calls,0).length!==0){result.diagnostic.code='INCOMPLETE';stop('FTR_INCOMPLETE');}
  stage('FINAL_JSON');const value=parseJson(result.final);
  stage('FINAL_SCHEMA');const validated=validateFormalTeacherFinal(request.input.schema,value),before=canonical(validated);
  stage('FINAL_DECODER');if(typeof decoder!=='function')stop('FTR_DECODER');const decoded:unknown=decoder(validated,request);
  if(decoded instanceof Promise)void decoded.catch(()=>{});
  if(decoded!==true||canonical(validated)!==before)stop('FTR_DECODER');
  result.value=validated;result.accepted=true;result.diagnostic=formalDiagnostic('COMPLETE','NONE');return result;
 }catch{return result;}
}
