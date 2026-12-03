import assert from 'node:assert/strict';
import { test } from 'node:test';
import { canonical, hash } from '../src/wf1-json.ts';
import { validateMultimodalObservation as validate, MULTIMODAL_OBSERVATION_LIMITS as limits,
  type MultimodalObservationDeclaration as Declaration } from '../src/multimodal-observation.ts';

const digest='a'.repeat(64), other='b'.repeat(64);
function fixture():Declaration {
  return {version:1,kind:'multimodal_observation',id:'synthetic-observation',
    epoch:{id:'synthetic-scope',generation:1,consentRevision:2},sourceRefs:[{id:'event-root',revision:1}],
    media:{sha256:digest,modality:'image',acquisition:'synthetic',sourceRef:{id:'event-root',revision:1},capturedAt:100,acquiredAt:200},
    observedAt:300,validUntil:600,consent:{status:'DECLARED_GRANTED',purposes:['observe'],receiptHash:other},
    retention:{mode:'none'},provenance:{kind:'derived',parents:[]},
    evidence:{kind:'model_claim',task:'directed_qa',model:{id:'synthetic-model',version:'fixture-v1-exact'},
      question:'What glyph is shown?',literalText:'Ａe\u0301 ⓐ',normalization:{form:'NFKC',text:'Aé a'}}};
}
const run=(d:unknown=fixture(),at=400)=>validate(JSON.stringify(d),at);
function good(d:Declaration=fixture(),at=400) {const r=run(d,at);assert.ok(r.ok);return r;}
function bad(d:unknown,code?:string) {const r=run(d);assert.equal(r.ok,false);if(r.ok)throw Error('unexpected valid');if(code)assert.equal(r.code,code);}

test('directed QA retains exact model, media, roots, question and literal glyphs without establishing a fact or a capability',()=>{
  const d=fixture(),r=good(d);
  assert.deepEqual(r.declaration,d); assert.equal(r.declaration.evidence.literalText,'Ａe\u0301 ⓐ');
  assert.equal(r.declaration.evidence.normalization!.text,'Aé a'); assert.equal(r.sha256,hash(canonical(d)));
  assert.equal(r.freshness,'CURRENT');assert.equal(r.retentionStatus,'NONE');
  assert.equal(r.sourceAuthentication,'NOT_AUTHENTICATED');assert.equal(r.lineage,'NOT_VERIFIED');
  assert.equal(r.factAdmission,'NOT_ESTABLISHED');assert.equal(r.authorization,'NOT_GRANTED');
  assert.deepEqual(good(),r);assert.equal(Object.isFrozen(r.declaration.evidence.normalization),true);
  assert.throws(()=>{(r.declaration.sourceRefs[0] as {revision:number}).revision=99;},TypeError);
  assert.equal(d.sourceRefs[0]!.revision,1);
});
test('freshness is checked against the supplied clock; expiration, future and unknown are retained for quarantine',()=>{
  assert.equal(good(fixture(),599).freshness,'CURRENT');assert.equal(good(fixture(),600).freshness,'STALE');
  assert.equal(good(fixture(),299).freshness,'FUTURE');
  const d=fixture();d.media.capturedAt=null;assert.equal(good(d).freshness,'UNKNOWN');
  assert.equal(good(d,600).freshness,'STALE');d.media.capturedAt=100;d.validUntil=null;assert.equal(good(d).freshness,'UNKNOWN');
  assert.equal(good(fixture(),400).sha256,good(fixture(),900).sha256);
  for(const n of [-1,-0,NaN,Infinity,0.5,Number.MAX_SAFE_INTEGER+1])assert.equal(validate(JSON.stringify(fixture()),n).ok,false);
});
test('reversed timestamps and a lifetime ending at observation cannot masquerade as a current declaration',()=>{
  for(const edit of [(d:Declaration)=>{d.media.capturedAt=201;},(d:Declaration)=>{d.media.acquiredAt=301;},
    (d:Declaration)=>{d.validUntil=300;},(d:Declaration)=>{d.observedAt=-1;}]) {const d=fixture();edit(d);bad(d);}
});
test('denied and unknown consent survive parsing; observation permission never grants learning, export or retention',()=>{
  for(const status of ['DENIED','UNKNOWN'] as const) {const d=fixture();d.consent={status,purposes:[],receiptHash:null};
    const r=good(d);assert.equal(r.declaration.consent.status,status);assert.equal(r.authorization,'NOT_GRANTED');}
  const d=fixture();assert.deepEqual(good(d).declaration.consent.purposes,['observe']);
  d.consent.receiptHash=null;bad(d);d.consent.receiptHash=digest;d.consent.purposes=[];bad(d);
  d.consent.purposes=['observe','observe'];bad(d,'OBS_DUPLICATE');
  bad({...fixture(),consent:{...fixture().consent,purposes:['all']}});
});
test('excerpt retention is only a declaration and has its own expiry and purpose; none cannot carry hidden raw payload',()=>{
  const d=fixture();d.retention={mode:'authorized_excerpt',excerptHash:other,receiptHash:digest,expiresAt:500};
  assert.equal(good(d).retentionStatus,'UNCONFIRMED');d.consent.purposes.push('retain_excerpt');
  assert.equal(good(d).retentionStatus,'DECLARED_CURRENT');assert.equal(good(d).authorization,'NOT_GRANTED');
  assert.equal(good(d,500).retentionStatus,'EXPIRED');d.consent.status='DENIED';assert.equal(good(d).retentionStatus,'UNCONFIRMED');
  d.retention.expiresAt=200;bad(d,'OBS_TIMELINE');
  bad({...fixture(),retention:{mode:'none',bytes:'synthetic-data'}});
  bad({...fixture(),retention:{mode:'retain_all'}});bad({...fixture(),retention:{mode:'authorized_excerpt',receiptHash:digest,expiresAt:500}});
});
test('source refs are nonempty unique revisioned declarations and contain the exact media root',()=>{
  for(const edit of [(d:Declaration)=>{d.sourceRefs=[];},(d:Declaration)=>{d.media.sourceRef.revision=2;},
    (d:Declaration)=>{d.media.sourceRef.id='other-root';},(d:Declaration)=>{d.sourceRefs[0]!.revision=0;},
    (d:Declaration)=>{d.sourceRefs.push({...d.sourceRefs[0]!});}]) {const d=fixture();edit(d);bad(d);}
  const d=fixture();d.sourceRefs.push({id:'second-root',revision:3});assert.equal(good(d).declaration.sourceRefs.length,2);
  bad({...d,epoch:{...d.epoch,permission:true}});bad({...d,media:{...d.media,sourceRef:{id:'event-root',revision:1,authorized:true}}});
});
test('caption and reconstruction stay model claims; a reconstruction needs explicit unique parents and cannot self-reference',()=>{
  const d=fixture();d.evidence.task='caption';assert.equal(good(d).factAdmission,'NOT_ESTABLISHED');
  d.provenance={kind:'reconstructed',parents:[{id:'earlier-observation',sha256:other}]};assert.equal(good(d).declaration.provenance.kind,'reconstructed');
  d.evidence.task='reconstruction';const r=good(d);assert.equal(r.lineage,'NOT_VERIFIED');assert.equal(r.factAdmission,'NOT_ESTABLISHED');
  d.provenance.parents=[];bad(d,'OBS_PROVENANCE');d.provenance.parents=[{id:d.id,sha256:other}];bad(d,'OBS_PROVENANCE');
  d.provenance.parents=[{id:'parent',sha256:other},{id:'parent',sha256:digest}];bad(d,'OBS_DUPLICATE');
  d.provenance.parents=[{id:'one',sha256:other},{id:'two',sha256:other}];bad(d,'OBS_DUPLICATE');
  bad({...fixture(),evidence:{...fixture().evidence,kind:'observation'}});
  bad({...fixture(),provenance:{kind:'original',parents:[]}});
});
test('normalization is explicit and verified; it cannot replace literal text, alter meaning or silently fold case',()=>{
  const d=fixture();d.evidence.normalization={form:'NFC',text:'Ａé ⓐ'};const first=good(d);
  d.evidence.literalText='Ａé ⓐ';const second=good(d);
  assert.equal(first.declaration.evidence.normalization!.text,second.declaration.evidence.normalization!.text);
  assert.notEqual(first.sha256,second.sha256);d.evidence.normalization.text='Aé a';bad(d,'OBS_NORMALIZATION');
  d.evidence.normalization=null;assert.equal(good(d).declaration.evidence.literalText,'Ａé ⓐ');
  d.evidence.literalText=' YES\n';d.evidence.normalization={form:'NFKC',text:'yes'};bad(d,'OBS_NORMALIZATION');
  bad({...fixture(),evidence:{...fixture().evidence,normalization:{form:'autocorrect',text:'Aé a'}}});
});
test('the model revision, question, media identity and provenance each affect the declaration hash',()=>{
  const initial=good();
  for(const edit of [(d:Declaration)=>{d.evidence.model.version='fixture-v2';},(d:Declaration)=>{d.evidence.question='Which color?';},
    (d:Declaration)=>{d.media.sha256=other;},(d:Declaration)=>{d.provenance.parents=[{id:'prior',sha256:other}];}]) {
    const d=fixture();edit(d);assert.notEqual(good(d).sha256,initial.sha256);
  }
  const d=fixture();d.evidence.model.version=' ';bad(d);d.evidence.model.version='v1';d.evidence.question=' ';bad(d);
  const reverse=Object.fromEntries(Object.entries(fixture()).reverse());assert.equal(run(reverse).ok,true);
  const result=run(reverse);assert.ok(result.ok);assert.equal(result.sha256,initial.sha256);
});
test('modality declarations do not claim functioning image, audio or video execution',()=>{
  for(const modality of ['image','audio','video'] as const) {
    const d=fixture();d.media.modality=modality;d.media.acquisition='sensor_excerpt';const r=good(d);
    assert.equal(r.sourceAuthentication,'NOT_AUTHENTICATED');assert.equal(r.authorization,'NOT_GRANTED');
  }
  bad({...fixture(),media:{...fixture().media,modality:'filesystem'}});
  bad({...fixture(),media:{...fixture().media,path:'C:/must-not-read'}});
});
test('bounded JSON rejects duplicate and escaped duplicate keys, extra fields, unsafe numbers and invalid Unicode',()=>{
  const raw=JSON.stringify(fixture());
  for(const wire of [raw.replace('"version":1','"version":1,"version":1'),raw.replace('"version":1','"version":1,"\\u0076ersion":1')]) {
    assert.deepEqual(validate(wire,400),{ok:false,code:'OBS_DUPLICATE'});
  }
  for(const wire of [raw.replace('"version":1','"version":1.0'),raw.replace('"version":1','"version":1e0'),
    raw.replace('"generation":1','"generation":9007199254740992'),raw.replace('"generation":1','"generation":-0'),
    raw.replace('"question":','"__proto__":{},"question":'),raw.replace('"question":','"authorization":"GRANTED","question":'),
    raw.replace('"question":"What glyph is shown?"','"question":"\\ud800"'),'[',raw+'true'])assert.equal(validate(wire,400).ok,false);
});
test('byte, source, parent and nesting limits apply before any result; valid multi-byte text has a byte bound',()=>{
  assert.deepEqual(validate(' '.repeat(limits.bytes+1),400),{ok:false,code:'OBS_LIMIT'});
  const d=fixture();d.evidence.literalText='界'.repeat(2_730);d.evidence.normalization=null;good(d);
  d.evidence.literalText+='界';bad(d,'OBS_LIMIT');
  const more=fixture();more.sourceRefs=Array.from({length:limits.sources+1},(_,i)=>({id:'root-'+i,revision:1}));bad(more,'OBS_LIMIT');
  more.sourceRefs=[{id:'event-root',revision:1}];more.provenance.parents=Array.from({length:limits.parents+1},(_,i)=>({id:'p-'+i,sha256:i.toString(16).padStart(64,'0')}));bad(more,'OBS_LIMIT');
  assert.deepEqual(validate('['.repeat(14)+'null'+']'.repeat(14),400),{ok:false,code:'OBS_LIMIT'});
});
test('non-wire objects are not coerced or invoked, and failure results contain no submitted payload',()=>{
  let calls=0;const input={toString(){calls++;throw Error('sensitive fixture');},get kind(){calls++;return 'anything';}};
  assert.equal(validate(input as unknown as string,400).ok,false);assert.equal(calls,0);
  const r=run({privateBody:'synthetic payload not to echo'});assert.deepEqual(Object.keys(r),['ok','code']);
  assert.equal(JSON.stringify(r).includes('synthetic payload'),false);
});
