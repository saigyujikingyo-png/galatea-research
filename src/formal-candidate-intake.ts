import { types } from 'node:util';
import { artifactRef } from './wf1-contract.ts';
import { canonical,copyJson,digest,hash,id,integer,oneOf,parseJson,shape,stop,text } from './wf1-json.ts';
import { FORMAL_TEACHER_PROFILE,FORMAL_TEACHER_PROFILE_DIGEST,formalTeacherRoute } from './formal-teacher-routes.ts';
import { withFormalGenerationSource } from './formal-teacher-transport.ts';
import type { FormalGenerationBinding,FormalGenerationSource } from './formal-teacher-transport.ts';
import type { ArtifactPort } from './wf1-storage.ts';
import type { ArtifactRef } from './wf1-types.ts';

const VERSION='FormalCandidateIntake/0.1';
const KIND='formal-candidate-incoming';
const LIMIT=262144;
const FACTS=Object.freeze({status:'INCOMING_UNVERIFIED',durableOnce:'NOT_BOUND',formalQA:'NOT_EVALUATED',truth:'UNKNOWN',trainingReady:false,trainingJobPolicy:'NOT_AUTHORIZED'} as const);
type Facts=typeof FACTS;
export type FormalCandidateBatch={batchId:string;contractDigest:string};
export type FormalCandidateEnvelope=Facts&{
 version:typeof VERSION;batch:FormalCandidateBatch;source:FormalGenerationBinding;sourceDigest:string;finalText:string;
};
export type FormalCandidateReceipt=Facts&{
 version:'FormalCandidateReceipt/0.1';batch:FormalCandidateBatch;artifact:ArtifactRef;bytes:number;digest:string;
 sourceDigest:string;transportLane:FormalGenerationBinding['transportLane'];
};
function freeze<T>(value:T):T{if(value!==null&&typeof value==='object'){Object.values(value).forEach(freeze);Object.freeze(value);}return value;}
function batch(input:unknown):FormalCandidateBatch{const b=shape(copyJson(input),['batchId','contractDigest']);return freeze({batchId:id(b.batchId),contractDigest:digest(b.contractDigest)});}
function facts(value:Record<string,unknown>):void{for(const [key,expected]of Object.entries(FACTS))if(value[key]!==expected)stop('FCI_QUARANTINE');}
function current(check:()=>void):void{
 if(typeof check!=='function')stop('FCI_CURRENT_RIGHTS');const result:unknown=check();
 if(result!==undefined){if(types.isPromise(result))void Promise.prototype.then.call(result,undefined,()=>{});stop('FCI_CURRENT_RIGHTS');}
}
function sourceBinding(input:unknown):FormalGenerationBinding{
 const s=shape(input,['version','transportLane','role','operation','provider','endpoint','modelFamily','requestedModel','returnedModel','accountRef','request','final']);
 if(s.version!=='FormalGenerationBinding/0.1'||s.operation!=='generate')stop('FCI_SOURCE_BINDING');
 const route=formalTeacherRoute(s.role);if(!(route.operations as readonly string[]).includes('generate'))stop('FCI_SOURCE_BINDING');
 oneOf(s.transportLane,['NATIVE_FETCH','SYNTHETIC_FIXTURE']);id(s.accountRef);
 if(s.provider!==route.provider||s.endpoint!==route.endpoint||s.modelFamily!==route.modelFamily||s.requestedModel!==route.model||s.returnedModel!==route.model)stop('FCI_SOURCE_BINDING');
 const r=shape(s.request,['version','digest','profileDigest','payloadDigest','schemaDigest','bodyDigest']);
 if(r.version!=='FormalTeacherRequest/0.1'||r.profileDigest!==FORMAL_TEACHER_PROFILE_DIGEST)stop('FCI_REQUEST_BINDING');
 for(const field of ['digest','profileDigest','payloadDigest','schemaDigest','bodyDigest'])digest(r[field]);
 const f=shape(s.final,['artifact','bytes','digest','valueDigest']),ref=artifactRef(f.artifact);
 if(ref.kind!=='native-final'||ref.partition!=='train')stop('FCI_FINAL_BINDING');
 integer(f.bytes,1,FORMAL_TEACHER_PROFILE.jsonLimits.stringBytes);digest(f.digest);digest(f.valueDigest);
 return s as FormalGenerationBinding;
}
function envelope(input:unknown):FormalCandidateEnvelope{
 const e=shape(input,['version',...Object.keys(FACTS),'batch','source','sourceDigest','finalText']);
 if(e.version!==VERSION)stop('FCI_VERSION');facts(e);batch(e.batch);
 const source=sourceBinding(e.source);if(digest(e.sourceDigest)!==hash(canonical(source)))stop('FCI_SOURCE_BINDING');
 const final=text(e.finalText,FORMAL_TEACHER_PROFILE.jsonLimits.stringBytes),value=parseJson(final);
 // These are preserved, internally consistent declarations. Without the RAM
 // identity we cannot authenticate the request hashes or re-run its host decoder.
 if(!value||typeof value!=='object'||Array.isArray(value)||Buffer.byteLength(final)!==source.final.bytes||hash(final)!==source.final.digest||hash(canonical(value))!==source.final.valueDigest)stop('FCI_FINAL_BINDING');
 return e as FormalCandidateEnvelope;
}
function receipt(input:unknown):FormalCandidateReceipt{
 const r=shape(copyJson(input),['version',...Object.keys(FACTS),'batch','artifact','bytes','digest','sourceDigest','transportLane']);
 if(r.version!=='FormalCandidateReceipt/0.1')stop('FCI_VERSION');facts(r);batch(r.batch);
 const ref=artifactRef(r.artifact);if(ref.kind!==KIND||ref.partition!=='train')stop('FCI_ARTIFACT');
 integer(r.bytes,1,LIMIT);digest(r.digest);digest(r.sourceDigest);oneOf(r.transportLane,['NATIVE_FETCH','SYNTHETIC_FIXTURE']);
 return freeze(r as FormalCandidateReceipt);
}
function readEnvelope(r:FormalCandidateReceipt,read:()=>Buffer):FormalCandidateEnvelope{
 const bytes=read();if(bytes.length>LIMIT||bytes.length!==r.bytes||hash(bytes)!==r.digest)stop('FCI_ARTIFACT_CHANGED');
 const raw=new TextDecoder('utf-8',{fatal:true}).decode(bytes),e=envelope(parseJson(raw));
 if(canonical(e)!==raw||canonical(e.batch)!==canonical(r.batch)||e.sourceDigest!==r.sourceDigest||e.source.transportLane!==r.transportLane)stop('FCI_RECEIPT_BINDING');
 return freeze(e);
}

/** Trusted host only: rights are checked by the source at every storage boundary.
 * An uncertain write is left in quarantine; this function never replays a send,
 * creates production/QA events, or converts the artifact into a training row. */
export function retainFormalCandidate(source:FormalGenerationSource,batchInput:FormalCandidateBatch,artifacts:ArtifactPort):FormalCandidateReceipt{
 return withFormalGenerationSource(source,(snapshot,check)=>{
  const frozenBatch=batch(batchInput);
  if(!artifacts||typeof artifacts.put!=='function'||typeof artifacts.read!=='function')stop('FCI_ARTIFACT_PORT');
  const put=artifacts.put.bind(artifacts),read=artifacts.read.bind(artifacts);
  const e=envelope({...FACTS,version:VERSION,batch:frozenBatch,source:snapshot.binding,sourceDigest:hash(canonical(snapshot.binding)),finalText:snapshot.finalText});
  const raw=canonical(e);if(Buffer.byteLength(raw)>LIMIT)stop('FCI_ARTIFACT_LIMIT');
  check();const ref=artifactRef(copyJson(put(KIND,raw)));check();
  const r=receipt({...FACTS,version:'FormalCandidateReceipt/0.1',batch:frozenBatch,artifact:ref,bytes:Buffer.byteLength(raw),digest:hash(raw),sourceDigest:e.sourceDigest,transportLane:e.source.transportLane});
  if(ref.id===snapshot.binding.final.artifact.id)stop('FCI_SEPARATE_ARTIFACT');
  check();readEnvelope(r,()=>Buffer.from(read(r.artifact)));check();return r;
 },artifacts);
}

/** Cold inspection validates bytes and declared bindings only. Neither a copied
 * receipt nor this view is a live source, once admission, QA or training grant. */
export function inspectFormalCandidate(input:unknown,expectedBatch:FormalCandidateBatch,artifacts:Pick<ArtifactPort,'read'>,assertCurrent:()=>void):{
 authentication:'RECORDED_CLAIMS_ONLY';receipt:FormalCandidateReceipt;envelope:FormalCandidateEnvelope;
}{
 current(assertCurrent);const r=receipt(input),expected=batch(expectedBatch);
 if(canonical(expected)!==canonical(r.batch))stop('FCI_BATCH_BINDING');
 if(!artifacts||typeof artifacts.read!=='function')stop('FCI_ARTIFACT_PORT');const read=artifacts.read.bind(artifacts);
 current(assertCurrent);const e=readEnvelope(r,()=>Buffer.from(read(r.artifact)));current(assertCurrent);
 return freeze({authentication:'RECORDED_CLAIMS_ONLY',receipt:r,envelope:e});
}
