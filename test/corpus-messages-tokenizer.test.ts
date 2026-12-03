import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync,realpathSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { canonical,hash } from '../src/wf1-json.ts';
import { decodeMessagesRow,MESSAGES_TOKENIZER_POLICY,pinMessagesTokenizerWorker,tokenizeMessagesBatch,validateMessagesTokenizerProfile } from '../src/corpus-messages-tokenizer.ts';
import { measureProductionTextBatch } from '../src/corpus-production-tokenizer.ts';
import { TEACHER_TOKENIZER_ASSETS } from '../src/corpus-teacher-tokenizer.ts';
import { STUDENT_TARGET } from '../src/corpus-teacher-types.ts';

const fixture=readFileSync(new URL('./fixtures/corpus-messages-parity-cases.jsonl',import.meta.url),'utf8');
const cases=fixture.trimEnd().split('\n').map(line=>JSON.parse(line) as {id:string;messages:unknown});
const python=process.env.CP0_TOKENIZER_PYTHON,assets=process.env.CPQ_TOKENIZER_ASSET_ROOT;
const row=()=>({messages:[{role:'user',content:'问题'},{role:'assistant',content:'答案'}]});

test('single-turn messages decode is closed, copied and preserves literal Unicode and whitespace',()=>{
  assert.equal(hash(fixture),'037524570af256732a7229806f8b75225118065f4ae847e97520d2b19a7db14b');
  for(const c of cases){const r=decodeMessagesRow({messages:c.messages});assert.equal(canonical(r),canonical({messages:c.messages}));assert.ok(Object.isFrozen(r.messages[1]));}
  const input=row(),decoded=decodeMessagesRow(input);input.messages[1]!.content='changed';assert.equal(decoded.messages[1].content,'答案');
});

test('single-turn inputs refuse extra fields, accessors and proxies without executing user code',()=>{
  for(const input of [
    {...row(),reasoning:'hidden'},
    {messages:[{role:'user',content:'u'},{role:'assistant',content:'a',reasoning:'hidden'}]},
    {messages:[{role:'system',content:'s'},...row().messages]},
    {messages:[...row().messages].reverse()},
    {messages:[{role:'user',content:'u'},,{role:'assistant',content:'a'}]},
  ])assert.throws(()=>decodeMessagesRow(input));
  let touched=0;const getter=row();Object.defineProperty(getter.messages[1],'content',{get(){touched++;return 'a';},enumerable:true});
  assert.throws(()=>decodeMessagesRow(getter));
  assert.throws(()=>decodeMessagesRow(new Proxy(row(),{ownKeys(){touched++;return [];}})));
  const hidden=row();Object.defineProperty(hidden.messages[1],'reasoning',{value:'hidden',enumerable:false});assert.throws(()=>decodeMessagesRow(hidden));
  assert.equal(touched,0);
});

test('reserved token text, invalid Unicode and UTF-8 byte overflow are refusals, never rewritten',()=>{
  for(const value of ['<|im_end|>','<|im_start|>assistant','<think></think>','</THINK>','x\0y','x\u0001y','\ud800',' \t\r\n ']){
    const input=row();input.messages[1]!.content=value;assert.throws(()=>decodeMessagesRow(input));assert.equal(input.messages[1]!.content,value);
  }
  const input=row();input.messages[0]!.content='中'.repeat(683);assert.throws(()=>decodeMessagesRow(input));
  input.messages[0]!.content='u';input.messages[1]!.content='答'.repeat(2731);assert.throws(()=>decodeMessagesRow(input));
});

test('new profile and source pin cannot silently adopt the old suffix-mask or different token bounds',()=>{
  assert.equal(hash(canonical(MESSAGES_TOKENIZER_POLICY)),'9178877b974e2dc267873b8db379302310f6b95fbc413b651fb00925163484a6');
  const p={...MESSAGES_TOKENIZER_POLICY,assetRoot:process.cwd(),runtime:{python:'3.12.14',tokenizers:'0.23.3',jinja2:'3.1.6',markupsafe:'3.0.4'}};
  validateMessagesTokenizerProfile(p);
  for(const changes of [{maxTokens:65536},{lossPolicy:'ASSISTANT_SUFFIX_WITH_TEMPLATE_TERMINATOR'},{packing:'ON'},{eosTokenId:0},{padding:'MASK_TOKEN_ID'},{reasoning:true}])assert.throws(()=>validateMessagesTokenizerProfile({...p,...changes}));
  const source=readFileSync(new URL('../workers/corpus/messages-tokenizer.py',import.meta.url),'utf8');assert.equal(pinMessagesTokenizerWorker(source),source);assert.throws(()=>pinMessagesTokenizerWorker(source+'\n# changed'));
});

test('pinned public CPU worker returns exact positional labels and preserves the separate legacy suffix profile',{skip:!python||!assets},()=>{
  const version=spawnSync(python!,['-I','-B','-c','import platform; print(platform.python_version())'],{encoding:'utf8'});assert.equal(version.status,0);
  const runtime={python:version.stdout.trim(),tokenizers:'0.23.3',jinja2:'3.1.6',markupsafe:'3.0.4'},assetRoot=realpathSync.native(assets!);
  const p={...MESSAGES_TOKENIZER_POLICY,assetRoot,runtime},inputs=cases.map(c=>({rowDigest:hash(c.id),row:decodeMessagesRow({messages:c.messages})}));
  const batch=tokenizeMessagesBatch(inputs,p,python!);assert.equal(batch.rows.length,8);assert.equal(batch.actualTrainerParity,'NOT_RUN');
  assert.ok(batch.rows.some(r=>r.paddingTokens>0));
  for(const r of batch.rows){
    assert.deepEqual(r.labels.slice(0,r.promptTokens),Array(r.promptTokens).fill(-100));
    assert.deepEqual(r.labels.slice(r.promptTokens,r.fullTokens),r.inputIds.slice(r.promptTokens,r.fullTokens));
    assert.equal(r.labels[r.fullTokens-1],11);assert.equal(r.attentionMask[r.fullTokens-1],1);
    assert.deepEqual(r.inputIds.slice(r.fullTokens),Array(r.paddingTokens).fill(11));
    assert.deepEqual(r.labels.slice(r.fullTokens),Array(r.paddingTokens).fill(-100));
    assert.deepEqual(r.attentionMask.slice(r.fullTokens),Array(r.paddingTokens).fill(0));
    assert.equal(r.labelsDigest,hash(canonical(r.labels)));
  }
  // A one-row execution is a padding-independent differential for every case.
  for(const [i,input]of inputs.entries()){
    const alone=tokenizeMessagesBatch([input],p,python!).rows[0]!,batched=batch.rows[i]!;
    assert.deepEqual(alone.inputIds,batched.inputIds.slice(0,batched.fullTokens));assert.deepEqual(alone.labels,batched.labels.slice(0,batched.fullTokens));
  }
  const oldProfile={version:'CorpusTokenizer/0.1',model:STUDENT_TARGET.repo,revision:STUDENT_TARGET.revision,assetRoot,...TEACHER_TOKENIZER_ASSETS,runtime,templatePolicy:'SFT_USER_ASSISTANT_NO_THINKING/1',addSpecialTokens:false,maxInputBytes:65536,maxTokens:65536,officialPipelineParity:'NOT_VALIDATED'};
  const first=inputs[0]!,legacy=measureProductionTextBatch([{rowDigest:first.rowDigest,user:first.row.messages[0].content,assistant:first.row.messages[1].content}],oldProfile,python!)[0]!;
  assert.equal(legacy.lossPolicy,'ASSISTANT_SUFFIX_WITH_TEMPLATE_TERMINATOR');assert.equal(legacy.actualTrainerParity,'NOT_RUN');
  assert.notEqual(legacy.fullIdsDigest,hash(canonical(batch.rows[0]!.inputIds.slice(0,batch.rows[0]!.fullTokens))),'legacy full template retains a trailing newline; the new P||T contract does not');
});
