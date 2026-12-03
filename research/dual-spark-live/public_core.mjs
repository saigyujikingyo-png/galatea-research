// Edge owner for the registered public rehearsal. It has no camera, microphone or speaker ports.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdirSync, readFileSync} from 'node:fs';
import {dirname, join} from 'node:path';
import {createInterface} from 'node:readline';
import {createManualLiveChoiceClock} from '../../src/passive-time.ts';
import {createPerceptualCycle, readPerceptualDaySources} from '../../src/perceptual-cycle.ts';
import {captureVisualEnvelope} from '../../src/visual-glance-contract.ts';
import {canonical, hash} from '../../src/wf1-json.ts';

const [bookPath, expectedBook, directory] = process.argv.slice(2);
const bytes = readFileSync(bookPath);
const sha = data => createHash('sha256').update(data).digest('hex');
assert.equal(sha(bytes), expectedBook);
const book = JSON.parse(bytes);
assert.equal(book.kind, 'public-live-look/1');
assert.equal(book.ticket, 'native-kv-live-ab-w01-r01');
assert.deepEqual(book.scene.views.map(v => v.file), ['coarse.jpg', 'detail.jpg']);
const images = book.scene.views.map(view => {
  const data = readFileSync(join(dirname(bookPath), view.file));
  assert.equal(data.length, view.bytes);
  assert.equal(sha(data), view.source_sha256);
  return {type:'image_url', image_url:{url:'data:image/jpeg;base64,' + data.toString('base64')}};
});

// This directory belongs to one new public run. A second admission needs a distinct booking.
mkdirSync(directory, {mode:0o700});
const body = book.body_id, session = book.conversation_session, clockId = 'edge-mono';
const manual = createManualLiveChoiceClock(100);
let read, day, grant, expectedLook, saved, heard, current = true;
const attempts = new Set();
function once(name) {
  if (attempts.has(name)) throw new Error('public operation already claimed');
  attempts.add(name);
}
let sequence = 0, look = null, command = null;
const config = {
  instanceDirectory: directory, journalId:book.journal_id, body:{body_id:body, label:'Public rehearsal'},
  clock:manual.sample, monotonic:manual.sample, observationVersion:'V2',
  eyes:{clock:clockId, motion_threshold:{value:0.15,source:'synthetic'}},
  visualGlance:{version:'visual-glance/2',reflex:'ORIENT_AND_SEE'},
  send(value) { command=value; return 'handed_over'; },
  intradayScope:()=>'public-rehearsal',captureIntradayPercepts:true,
  retainIntradayPercept:entry=>entry.kind==='visual_result',
  bindIntradayJournal(value) {day=value;},
  committedLook:{
    bind(fn) { read=fn; },
    grants(origin) {
      return current && grant && origin.journal_root === book.journal_root
        && origin.record_sha256 === grant.record_sha256 ? [grant] : [];
    },
  },
};
let cycle=createPerceptualCycle(config);
function receive(value) {
  const record={...value, body_id:body,session,seq:++sequence};
  return {record, ingress:cycle.receive(record)};
}
function open() {
  return receive({iface:'edge-perception/0.3',kind:'link_echo',nonce:cycle.probe().nonce,clocks:{[clockId]:100}});
}
function onRequest(input) {
  switch (input.op) {
    case 'hear': {
      assert.equal(heard,undefined);
      const r=input.record;
      assert.equal(r.iface,'edge-perception/0.3');
      assert.equal(r.kind,'observed');
      assert.equal(r.sense,'mic');
      assert.equal(r.artifact?.ear,'public synthetic utterance');
      for (const key of ['content','lang','track_id']) assert.equal(r[key],book.hearing[key]);
      assert.equal(r.retain,'text');
      assert.equal(r.self_output,false);
      assert.equal(r.stage,'final');
      assert.equal(r.addressed.value,'to_her');
      once('hear');
      heard=receive(r);
      assert.equal(heard.ingress.outcome,'ADMITTED');
      assert.equal(heard.ingress.salient,'heard');
      return heard;
    }
    case 'look': {
      assert.ok(current && heard && !look);
      once('look');
      assert.equal(receive({iface:'edge-perception/0.4',kind:'sensory_status',sense:'camera',state:'open',
        frame_ready:true,action:null,nonce:null,why:null,t:100,clock:clockId}).ingress.outcome,'ADMITTED');
      const result=cycle.port.commit({requestId:book.request_id,snapshot:cycle.port.capture(),
        action:{kind:'visual',action:{action:'LOOK',gaze:book.scene.gaze}},selectedOption:'ACT',validateBeforeSend:()=>current});
      assert.equal(result.commands.length,1);
      assert.equal(result.commands[0].kind,'LOOK');
      assert.equal(result.commands[0].state,'HANDED_OVER');
      assert.ok(command?.nonce && command.action);
      assert.deepEqual(command.gaze,book.scene.gaze);
      look=command;
      return look;
    }
    case 'seen': {
      assert.ok(current && look && !saved);
      const frame={source:book.scene.source,sourceEpoch:book.scene.source_epoch,sampleSeq:book.scene.sample_seq,
        t:100,clock:clockId,width:book.scene.width,height:book.scene.height};
      const record={iface:'visual-glance/2',kind:'look_result',status:'seen',why:null,action:look.action,nonce:look.nonce,
        seq:sequence+1,body_id:body,session,gaze:look.gaze,t:100,clock:clockId,frame,crop:book.scene.crop,
        features:{sourceVersion:'edge-visual-features/1',sourceEpoch:frame.sourceEpoch,sampleSeq:frame.sampleSeq,
          values:book.scene.features,known:book.scene.known},lightReference:null,images};
      const meta=captureVisualEnvelope(record).record;
      assert.deepEqual(meta.imageInput.images.map(i=>i.sha256),book.scene.views.map(v=>v.source_sha256));
      once('seen');
      const response=receive(record);
      assert.equal(response.ingress.outcome,'ADMITTED');
      grant={ref:book.ref,request_id:book.request_id,consent_revision:book.consent_revision,
        record_sha256:hash(canonical(meta)),lexical_terms:['画面']};
      expectedLook={request_id:book.request_id,body_id:body,session,ref:book.ref,consent_revision:book.consent_revision,
        seq:record.seq,action:look.action,nonce:look.nonce,source:frame.source,source_epoch:frame.sourceEpoch,sample_seq:frame.sampleSeq};
      saved=read(book.ref,expectedLook);
      assert.ok(saved && saved.journal_root===book.journal_root && saved.journal_seq>0);
      return {wire:response.record,approved:meta,expected:expectedLook,admission:response.ingress,origin:saved};
    }
    case 'tail':
      return readPerceptualDaySources(cycle,{fromMs:0,untilMs:0,afterSequence:0,throughSequence:null,limit:1}).throughSequence;
    case 'lookup':
      return read(input.ref,input.look);
    case 'withdraw':
      assert.ok(saved && current);
      day.withhold('percept-'+grant.record_sha256,()=>true);
      assert.equal(read(book.ref,expectedLook),null);
      current=false;
      return null;
    case 'cold':
      cycle.close();
      cycle=createPerceptualCycle(config);
      return saved ? read(book.ref,expectedLook) : null;
    default:
      throw new Error('unregistered public owner operation');
  }
}
try {
  assert.equal(open().ingress.outcome,'ADMITTED');
  process.stdout.write(JSON.stringify({ready:true,book_sha256:expectedBook})+'\n');
  for await (const line of createInterface({input:process.stdin,crlfDelay:Infinity})) {
    const request=JSON.parse(line);
    if (request.op==='close') break;
    try {process.stdout.write(JSON.stringify({value:onRequest(request)})+'\n');}
    catch (err) {process.stdout.write(JSON.stringify({error:String(err)})+'\n');}
  }
} finally {
  cycle.close();
  process.stdin.destroy();
}
