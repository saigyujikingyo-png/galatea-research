import type { Epoch, SourceRef } from './contracts.ts';
import { frozenCopy, type Frozen } from './curation-types.ts';
import { canonical, digest, hash, id, integer, list, oneOf, parseJson, shape, stop, text, unique, Wf1Error } from './wf1-json.ts';

export const MULTIMODAL_OBSERVATION_LIMITS = Object.freeze({
  bytes:65_536, depth:12, nodes:1_024, sources:32, parents:8, textBytes:8_192, questionBytes:4_096,
});
export type ObservationPurpose = 'observe'|'retain_excerpt'|'learning'|'export';
export type ObservationRetention = { mode:'none' } | {
  mode:'authorized_excerpt'; excerptHash:string; receiptHash:string; expiresAt:number;
};
/** A model's declaration about one media item, never Store Evidence or a permission grant. */
export type MultimodalObservationDeclaration = {
  version:1; kind:'multimodal_observation'; id:string; epoch:Epoch; sourceRefs:SourceRef[];
  media:{ sha256:string; modality:'image'|'audio'|'video';
    acquisition:'synthetic'|'selected_upload'|'sensor_excerpt'; sourceRef:SourceRef;
    capturedAt:number|null; acquiredAt:number };
  observedAt:number; validUntil:number|null;
  consent:{ status:'DECLARED_GRANTED'|'DENIED'|'UNKNOWN'; purposes:ObservationPurpose[]; receiptHash:string|null };
  retention:ObservationRetention;
  provenance:{ kind:'derived'|'reconstructed'; parents:Array<{ id:string; sha256:string }> };
  evidence:{ kind:'model_claim'; task:'directed_qa'|'caption'|'reconstruction';
    model:{ id:string; version:string }; question:string; literalText:string;
    normalization:null|{ form:'NFC'|'NFKC'; text:string } };
};
export type MultimodalObservationValidation = Frozen<
  { ok:false; code:'OBS_INVALID'|'OBS_LIMIT'|'OBS_DUPLICATE'|'OBS_TIMELINE'|'OBS_SOURCE'|'OBS_PROVENANCE'|'OBS_NORMALIZATION' } |
  { ok:true; declaration:MultimodalObservationDeclaration; sha256:string; asOf:number;
    freshness:'CURRENT'|'STALE'|'UNKNOWN'|'FUTURE';
    retentionStatus:'NONE'|'DECLARED_CURRENT'|'EXPIRED'|'UNCONFIRMED';
    sourceAuthentication:'NOT_AUTHENTICATED'; lineage:'NOT_VERIFIED';
    factAdmission:'NOT_ESTABLISHED'; authorization:'NOT_GRANTED' }
>;

const nullableTime = (x:unknown) => x === null ? null : integer(x);
const nullableHash = (x:unknown) => x === null ? null : digest(x);
function label(x:unknown, max=128):string {
  const s=text(x,max); if(!s.trim()) stop('OBS_INVALID'); return s;
}
function ref(x:unknown):SourceRef {
  const r=shape(x,['id','revision']); return { id:label(r.id), revision:integer(r.revision,1) };
}
function readDeclaration(raw:string):MultimodalObservationDeclaration {
  const l=MULTIMODAL_OBSERVATION_LIMITS;
  const d=shape(parseJson(raw,{ bytes:l.bytes,depth:l.depth,nodes:l.nodes,stringBytes:l.textBytes }),
    ['version','kind','id','epoch','sourceRefs','media','observedAt','validUntil','consent','retention','provenance','evidence']);
  if(d.version!==1 || d.kind!=='multimodal_observation') stop('OBS_INVALID');
  const declarationId=id(d.id), e=shape(d.epoch,['id','generation','consentRevision']);
  const epoch:Epoch={ id:label(e.id),generation:integer(e.generation),consentRevision:integer(e.consentRevision) };
  const sourceRefs=list(d.sourceRefs,l.sources,1).map(ref); unique(sourceRefs.map(r=>r.id));
  const m=shape(d.media,['sha256','modality','acquisition','sourceRef','capturedAt','acquiredAt']);
  const media:MultimodalObservationDeclaration['media']={ sha256:digest(m.sha256),
    modality:oneOf(m.modality,['image','audio','video']), acquisition:oneOf(m.acquisition,['synthetic','selected_upload','sensor_excerpt']),
    sourceRef:ref(m.sourceRef), capturedAt:nullableTime(m.capturedAt), acquiredAt:integer(m.acquiredAt) };
  if(!sourceRefs.some(r=>r.id===media.sourceRef.id && r.revision===media.sourceRef.revision)) stop('OBS_SOURCE');
  const observedAt=integer(d.observedAt), validUntil=nullableTime(d.validUntil);
  if((media.capturedAt!==null && media.capturedAt>media.acquiredAt) || media.acquiredAt>observedAt ||
    (validUntil!==null && validUntil<=observedAt)) stop('OBS_TIMELINE');
  const c=shape(d.consent,['status','purposes','receiptHash']);
  const consent:MultimodalObservationDeclaration['consent']={ status:oneOf(c.status,['DECLARED_GRANTED','DENIED','UNKNOWN']),
    purposes:list(c.purposes,4).map(p=>oneOf(p,['observe','retain_excerpt','learning','export'])), receiptHash:nullableHash(c.receiptHash) };
  unique(consent.purposes);
  if(consent.status==='DECLARED_GRANTED' && (!consent.purposes.length || consent.receiptHash===null)) stop('OBS_INVALID');
  // An excerpt claim identifies bytes and expiry only. It never reads them or verifies a receipt.
  const retentionMode=shape(d.retention, d.retention!==null && typeof d.retention==='object' &&
    !Array.isArray(d.retention) && (d.retention as Record<string,unknown>).mode==='none'
    ? ['mode'] : ['mode','excerptHash','receiptHash','expiresAt']);
  let retention:ObservationRetention;
  if(retentionMode.mode==='none') retention={mode:'none'};
  else {
    if(retentionMode.mode!=='authorized_excerpt') stop('OBS_INVALID');
    retention={ mode:'authorized_excerpt',excerptHash:digest(retentionMode.excerptHash),
      receiptHash:digest(retentionMode.receiptHash),expiresAt:integer(retentionMode.expiresAt) };
    if(retention.expiresAt<=media.acquiredAt) stop('OBS_TIMELINE');
  }
  const p=shape(d.provenance,['kind','parents']);
  const provenance:MultimodalObservationDeclaration['provenance']={ kind:oneOf(p.kind,['derived','reconstructed']),
    parents:list(p.parents,l.parents).map(x=>{const parent=shape(x,['id','sha256']);return {id:id(parent.id),sha256:digest(parent.sha256)};}) };
  unique(provenance.parents.map(p=>p.id)); unique(provenance.parents.map(p=>p.sha256));
  if(provenance.parents.some(p=>p.id===declarationId) || (provenance.kind==='reconstructed' && !provenance.parents.length)) stop('OBS_PROVENANCE');
  const a=shape(d.evidence,['kind','task','model','question','literalText','normalization']);
  if(a.kind!=='model_claim') stop('OBS_INVALID');
  const model=shape(a.model,['id','version']), task=oneOf(a.task,['directed_qa','caption','reconstruction']);
  if(task==='reconstruction' && provenance.kind!=='reconstructed') stop('OBS_PROVENANCE');
  const literalText=text(a.literalText,l.textBytes);
  let normalization:MultimodalObservationDeclaration['evidence']['normalization']=null;
  if(a.normalization!==null) {
    const n=shape(a.normalization,['form','text']), form=oneOf(n.form,['NFC','NFKC']);
    const normalized=text(n.text,l.textBytes);
    if(normalized!==literalText.normalize(form)) stop('OBS_NORMALIZATION');
    normalization={form,text:normalized};
  }
  return {version:1,kind:'multimodal_observation',id:declarationId,epoch,sourceRefs,media,observedAt,validUntil,consent,retention,provenance,
    evidence:{kind:'model_claim',task,model:{id:label(model.id,256),version:label(model.version,256)},
      question:label(a.question,l.questionBytes),literalText,normalization}};
}

/** asOf is an explicit caller snapshot in milliseconds; no clock, Store, media IO or authority lookup. */
export function validateMultimodalObservation(raw:string, asOf:number):MultimodalObservationValidation {
  try {
    integer(asOf);
    const declaration=readDeclaration(raw), d=declaration;
    // CURRENT describes only the declared interval. It does not establish the age/truth of the actual scene.
    const freshness=d.observedAt>asOf ? 'FUTURE' : d.validUntil!==null && d.validUntil<=asOf ? 'STALE'
      : d.validUntil===null || d.media.capturedAt===null ? 'UNKNOWN' : 'CURRENT';
    const retentionStatus=d.retention.mode==='none' ? 'NONE' : d.retention.expiresAt<=asOf ? 'EXPIRED'
      : d.consent.status!=='DECLARED_GRANTED' || !d.consent.purposes.includes('retain_excerpt') || d.media.acquiredAt>asOf
        ? 'UNCONFIRMED' : 'DECLARED_CURRENT';
    return frozenCopy({ok:true,declaration,sha256:hash(canonical(declaration)),asOf,freshness,retentionStatus,
      sourceAuthentication:'NOT_AUTHENTICATED',lineage:'NOT_VERIFIED',factAdmission:'NOT_ESTABLISHED',authorization:'NOT_GRANTED'});
  } catch(error) {
    const code=error instanceof Wf1Error ? error.code : '';
    const mapped=code==='WF1_JSON_LIMIT'||code==='WF1_LIMIT' ? 'OBS_LIMIT'
      : code==='WF1_DUPLICATE_KEY'||code==='WF1_DUPLICATE' ? 'OBS_DUPLICATE'
      : code==='OBS_TIMELINE'||code==='OBS_SOURCE'||code==='OBS_PROVENANCE'||code==='OBS_NORMALIZATION' ? code : 'OBS_INVALID';
    return Object.freeze({ok:false,code:mapped});
  }
}
