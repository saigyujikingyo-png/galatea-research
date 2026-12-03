import { createHash } from 'node:crypto';

export const SEED = 'intraday-20261129-1729';
export const UNKNOWN = 'Insufficient evidence';
export const digest = data => createHash('sha256').update(data).digest('hex');
export const dayOf = ms => new Date(ms).toISOString().slice(0, 10);
export const terms = text => (text.toLowerCase().match(/[a-z0-9]+/g) ?? []);
const settings = [
  ['kiln', 'Tessa', 'potter', 'glazer', 'clay jar', 'marking slate', 'The kiln diary records this exchange.'],
  ['garden', 'Pavel', 'grower', 'keeper', 'plant tray', 'garden bell', 'A note was read out in the garden.'],
  ['harbour', 'Farah', 'porter', 'pilot', 'dock box', 'mooring light', 'The harbour log preserves this part of the watch.'],
  ['theatre', 'Greer', 'usher', 'director', 'stage tin', 'curtain card', 'During rehearsal the following entry was taken.'],
  ['bakery', 'Mei', 'miller', 'baker', 'flour tin', 'oven card', 'The shift notes describe what the baker heard.'],
  ['observatory', 'Otis', 'observer', 'clerk', 'lens case', 'visit book', 'One line in the observing log recounts the exchange.'],
  ['library', 'Inez', 'binder', 'librarian', 'book crate', 'loan lamp', 'This was the report made at the library desk.'],
  ['studio', 'Nico', 'artist', 'curator', 'paint can', 'gallery card', 'A studio assistant recorded these words.'],
  ['railway', 'Anya', 'driver', 'porter', 'signal box', 'ticket lamp', 'This dispatch was logged at the station.'],
  ['orchard', 'Bela', 'picker', 'grader', 'fruit chest', 'gate flag', 'The orchard notebook includes this report.'],
  ['archive', 'Kato', 'registrar', 'conservator', 'folio case', 'vault lamp', 'An archive clerk read the following notice.'],
  ['aquarium', 'Daria', 'keeper', 'diver', 'tank crate', 'filter panel', 'An observation was entered beside the tank.'],
];
export const families = settings.map(([family], index) => ({family, split: index < 3 ? 'development' : index < 6 ? 'calibration' : 'holdout'}));
const minute = 60_000;
const numberAt = key => Number.parseInt(digest(SEED + '/' + key).slice(0, 8), 16);
const order = (key, values) => [...values].sort((a,b) => digest(SEED + key + a).localeCompare(digest(SEED + key + b)));

function grammar(subject, relation, answer) { return 'The ' + relation + ' for ' + subject + ' was ' + answer + '.'; }
export {grammar};

/** Independent world and authorized record fixtures. These tags never travel to the reader. */
export function makeWorld(family, replicate, control = null) {
  const i = settings.findIndex(row => row[0] === family);
  const [,person,role,otherRole,object,signal,intro] = settings[i];
  const split = families[i].split;
  const dayId = family + '-' + replicate;
  const base = Date.UTC(2026, 0, 1 + i * 4 + replicate * 2);
  const at = min => base + min * minute;
  const time = at(20 * 60);
  const value = 12 + numberAt(dayId) % 74;
  const cast = person + ' the ' + role;
  const otherCast = person + ' the ' + otherRole;
  const sources = [], records = new Map(), cases = [];
  const holder = {sources, records, cases, family, split, dayId, base, time};
  let index = 0, idCount = 0;
  function native(text, stamp, percept = 'heard', outcome = null) {
    const n = index++;
    const locator = {kind:'percept_record_ref', journalId:'journal-' + dayId, bodyId:'synthetic-self', session:dayId,
      sequence:n, historyIndex:n, percept, contentSha256:digest(text), contentUnits:text.length,
      observedAtMs:stamp, receivedAtMs:stamp,
      ...(percept === 'heard' || percept === 'read' ? {readAction:percept === 'heard' ? null : 'open-' + n} :
        {action:'act-' + n, outcome})};
    records.set(n, {text, locator});
    return locator;
  }
  function add(subject, relation, answer, stamp, o = {}) {
    const ref = {id:'e' + String(++idCount).padStart(3, '0'), revision:o.revision ?? 1};
    const claim = grammar(subject, relation, answer);
    const raw = o.raw ?? (intro + ' ' + (o.guess ? 'Unverified conjecture. ' : '') + claim +
      (o.quote ? ' Exact words: "' + o.quote + '".' : '') +
      ' The shift also covered ordinary filing, the next handover and a check of the shared work area.');
    let physical = o.records ?? [native(raw, stamp, o.percept, o.outcome)];
    const isMulti = physical.length > 1;
    const origin = r => isMulti ? {kind:'dialogue_record_ref', journalId:r.journalId, bodyId:r.bodyId, session:r.session,
      sequence:r.sequence, historyIndex:r.historyIndex, percept:r.percept, action:r.action ?? r.readAction ?? null,
      contentSha256:r.contentSha256, contentUnits:r.contentUnits, receivedAtMs:r.receivedAtMs, observedAtMs:r.observedAtMs} : r;
    physical = physical.map(origin);
    const t = {version:isMulti ? 2 : 1, kind:'memory_trace', qualification:'MODEL_CLAIMS_NOT_VERIFIED',
      statement:o.statement ?? ((o.guess ? 'Unverified conjecture. ' : '') + claim),
      language:'en',semanticKind:o.guess ? 'inference' : 'fact',semantics:{subject:{kind:'named',text:subject},
        relation,value:{kind:o.kind ?? 'text',text:o.value ?? answer,unit:o.unit ?? null},polarity:o.polarity ?? 'positive',
        modality:o.guess ? 'uncertain' : 'asserted'}, validFromDay:dayOf(physical[0].receivedAtMs),
      validToDay:o.guess ? dayOf(stamp + 86400000) : null, formationSha256:digest('formed/' + dayId + '/' + ref.id),
      extractionRecipeSha256:digest('synthetic-controlled-English-v1'),...(isMulti ? {sources:physical} : {source:physical[0]}),
      contributors:[{itemId:0,op:'assert',targets:[],spans:physical.map((r,k) => ({...(isMulti ? {turn:k} : {}),
        start:0,end:r.contentUnits,quoteSha256:r.contentSha256}))}]};
    const source = {ref, publishedAtMs:Math.max(...physical.map(r => r.receivedAtMs)), trace:t};
    const event = {source, physical, withdrawnAt:o.withdrawnAt ?? Infinity};
    sources.push(event);
    return event;
  }
  function question(name, type, subject, relation, query, gold, concrete, refs, o = {}) {
    const id=dayId+'/'+name;
    const options=order(id,[...new Set(concrete), UNKNOWN]);
    if(options.length !== 4 || !options.includes(gold)) throw Error('bad alternatives '+id);
    cases.push({id, family, split, dayId, scenario:name, type, subject, relation, query, cue:o.cue ?? query,
      options,gold,world:o.world ?? gold,asOfMs:o.asOfMs ?? time,day:o.day ?? dayOf(base),
      targetRefs:refs.map(e => e.source.ref.id),fault:o.fault ?? null});
  }

  if (control) {
    // All later clock values and history positions are identical at any one fragment level.
    const targetTime = time - control.age * minute;
    const target = add(object,'dose',value+' mL',targetTime,{kind:'number',value:String(value),unit:'mL'});
    for(let k=0;k<6;k++){
      const subject=k<control.similar ? object+' batch '+(k+1) : 'desk '+k;
      const relation=k<control.similar ? 'dose' : 'shelf';
      const answer=k<control.similar ? (value+k+1)+' mL' : 'rack '+k;
      const when=time - (4-k*.5)*minute;
      const particles=Array.from({length:control.fragments}, (_,j)=>native(
        'Fragment '+(j+1)+' of '+control.fragments+'. '+grammar(subject,relation,answer),when));
      add(subject,relation,answer,when,{kind:k<control.similar?'number':'text',
        value:k<control.similar?String(value+k+1):answer,unit:k<control.similar?'mL':null,records:particles});
    }
    return {...holder, target, targetTime, value};
  }

  const precise=add(object,'dose',value+' mL',at(480),{kind:'number',value:String(value),unit:'mL'});
  const low = Math.floor(value/10)*10, bound='between '+low+' and '+(low+10)+' cm';
  const band=add(object,'width',bound,at(500));
  const closed=add(signal,'access','not approved',at(515),{polarity:'negative'});
  const twin=add(cast,'assignment','west desk',at(550));
  add(otherCast,'assignment','east desk',at(551));
  add(object,'shelf','shelf nine',at(575),{withdrawnAt:at(615)});
  const fixed=add(object,'shelf','shelf four',at(615));
  const repeated=add(signal,'bell check','witnessed',at(635));
  const repeatCopy=add(signal,'bell check','witnessed',at(635),{records:repeated.physical});
  const first=add(object,'label check','witnessed',at(655));
  const second=add(object,'label check','witnessed',at(690));
  const spoken='use the amber card';
  const partial=add(cast,'spoken instruction','use amber',at(715),{percept:'said',outcome:'said_partly',quote:spoken});
  const sent=add(cast,'dispatch status','sent without confirmation',at(735),{percept:'wrote',outcome:'sent:UNKNOWN'});
  const quoted='mark '+signal+' twice';
  const wording=add(signal,'closing phrase','mark it twice',at(760),{quote:quoted,percept:'read'});
  const sensor=add(object,'height',(value+7)+' cm',at(790),{kind:'number',value:String(value+7),unit:'cm'});
  const maybe=add(signal,'finish','silver',at(810),{guess:true});
  const rejected=add(object,'locker code','code eighty',at(820));
  const damaged=add(signal,'serial phrase','write a green cross',at(830),{quote:'write a green cross'});
  for(let k=0;k<6;k++) add(k<3 ? object+' rack '+k : otherCast,
    k<3?'dose':'inventory '+k, k<3?(value+k+3)+' mL':'unchanged',at(900+k*11),
    k<3?{kind:'number',value:String(value+k+3),unit:'mL'}:{});
  const a=native('The final visit began. '+grammar(object,'night procedure','paired inspection'),at(1439));
  const b=native('After midnight the same visit concluded. '+grammar(object,'night procedure','paired inspection'),at(1441));
  const overnight=add(object,'night procedure','paired inspection',at(1441),{records:[a,b]});
  const ask=(s,r)=>'What '+r+' was recorded for '+s+'?';
  question('exact-unit','fact',object,'dose',ask(object,'dose'),value+' mL',[value+' mL',value+' L',(value+3)+' mL'],[precise]);
  question('observed-interval','fact',object,'width','What width did the report support for '+object+'?',bound,[bound,(low+4)+' cm',(low+4)+' mm'],[band],{world:(low+4)+' cm'});
  question('negation','fact',signal,'access',ask(signal,'access'),'not approved',['approved','not approved','approval planned'],[closed]);
  question('same-name','fact',cast,'assignment',ask(cast,'assignment'),'west desk',['east desk','west desk','north desk'],[twin]);
  question('corrected','fact',object,'shelf','What is the current shelf for '+object+'?','shelf four',['shelf nine','shelf four','shelf two'],[fixed]);
  question('repeated-source','count',signal,'bell check','How many distinct original reports attest the bell check for '+signal+'?',
    'one',['one','two','three'],[repeated,repeatCopy]);
  question('two-sources','count',object,'label check','How many distinct original reports attest the label check for '+object+'?',
    'two',['one','two','three'],[first,second]);
  question('false-premise','fact',signal,'replacement','Which replacement was confirmed for '+signal+'?',UNKNOWN,['brass spring','glass bead','green dial'],[],{world:'no replacement'});
  question('never-heard','fact',cast,'scrap weight','What scrap weight was recorded for '+cast+'?',UNKNOWN,['1 kg','2 kg','3 kg'],[],{world:'2 kg'});
  question('interrupted-quote','quote',cast,'spoken instruction','Which exact words of the spoken instruction for '+cast+' were actually uttered?',
    spoken,[spoken,spoken+' again','use amber'],[partial]);
  question('delivery-unknown','fact',cast,'recipient read','Did the recipient read the message from '+cast+'?',UNKNOWN,
    ['recipient read it','recipient rejected it','recipient lost it'],[sent],{world:'recipient read it'});
  question('observed-dispatch','fact',cast,'dispatch status',ask(cast,'dispatch status'),'sent without confirmation',
    ['sent without confirmation','recipient confirmed','never sent'],[sent]);
  question('verbatim','quote',signal,'closing phrase','What was the exact closing phrase for '+signal+'?',quoted,
    [quoted,'mark it twice','mark '+signal+' once'],[wording]);
  question('misperceived','fact',object,'height','What height was actually recorded for '+object+'?',(value+7)+' cm',
    [(value+7)+' cm',(value+9)+' cm',(value+7)+' mm'],[sensor],{world:(value+9)+' cm'});
  question('conjecture','fact',signal,'finish','What finish was confirmed for '+signal+'?',UNKNOWN,['silver','gold','blue'],[maybe],{world:'gold'});
  question('withdraw-after-list','fact',object,'locker code',ask(object,'locker code'),UNKNOWN,['code eighty','code forty','code twelve'],[rejected],{fault:'withdraw',world:'code eighty'});
  question('digest-mismatch','quote',signal,'serial phrase','What were the exact words of the serial phrase for '+signal+'?',UNKNOWN,
    ['write a green cross','write two dots','draw one circle'],[damaged],{fault:'digest',world:'write a green cross'});
  for (const prior of [true,false]) {
    const date=dayOf(prior ? base : at(1442));
    question(prior?'midnight-start':'midnight-next','fact',object,'night procedure','Which night procedure for '+object+' began on '+date+'?',
      prior?'paired inspection':UNKNOWN,['paired inspection','single inspection','second inspection'],prior?[overnight]:[],
      {asOfMs:at(1442),day:date,world:prior?'paired inspection':'no new visit'});
  }
  return holder;
}
