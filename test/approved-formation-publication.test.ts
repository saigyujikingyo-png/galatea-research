import assert from 'node:assert/strict';
import { test } from 'node:test';
import type { TestContext } from 'node:test';
import { createHash } from 'node:crypto';
import { mkdtempSync, realpathSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';
import { DatabaseSync } from 'node:sqlite';
import { MemoryStore } from '../src/store.ts';
import type { ApprovedMemoryBatch, Evidence, MemoryBatchReceipt, RunTicket, SourceRef } from '../src/contracts.ts';
import { AnchoredVault } from '../src/anchored-vault.ts';
import type { AnchoredFault } from '../src/anchored-vault.ts';
import { LocalSqliteAuthority } from '../src/local-sqlite-authority.ts';
import { generateKeySet } from '../src/anchored-codec.ts';
import { createMemoryFormation, projectFormationPublication, MEMORY_FORMATION_EXTRACTION_PROMPT } from '../src/memory-formation.ts';
import type { FormationDialogue, FormationEncoderIdentity, FormationItem, FormationRelation, FormationResult, FormationStructuredOutput } from '../src/memory-formation.ts';
import { createRawTextHttpPortWithDiagnostics } from '../src/raw-text-http.ts';
import type { RawTextHttpConfig } from '../src/raw-text-http.ts';
import { publishApprovedFormationMemories } from '../src/memory-formation-publication.ts';
import type { ApprovedFormationPublication } from '../src/memory-formation-publication.ts';

// Synthetic scripted responses through the actual Raw serializer/reader. No model or network.
const who = { tenantId: 'synthetic', subjectId: 'subject', personaId: 'publication', relationshipId: 'test' };
const first = 'I keep blue notes.', second = 'I walk each morning.', selectedText = first + '\n' + second;
const nativeKey = { source: 'synthetic-formation', eventKey: 'selected' };
const sha = (value: string | Uint8Array) => createHash('sha256').update(value).digest('hex');
const identity: FormationEncoderIdentity = { modelId: 'intfloat/multilingual-e5-small',
  revision: '614241f622f53c4eeff9890bdc4f31cfecc418b3', manifestSha256: 'a'.repeat(64), workerSha256: 'b'.repeat(64),
  dimension: 384, maxLength: 512, queryPrefix: 'query: ', passagePrefix: 'passage: ', pooling: 'ATTENTION_MASK_MEAN', normalization: 'L2' };
const request = { model: 'synthetic-formation', maxTokens: 4096,
  requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1' as const, thinking: 'off' as const, temperature: 0.25, topP: 0.95 } };
const http: RawTextHttpConfig = { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', ...request };
type Mutable<T> = T extends readonly (infer V)[] ? Mutable<V>[] : T extends object ? { -readonly [K in keyof T]: Mutable<T[K]> } : T;
const clone = <T>(value: T): Mutable<T> => JSON.parse(JSON.stringify(value)) as Mutable<T>;
function dialogue(texts = [selectedText]): FormationDialogue {
  return { dialogueId: 'synthetic-dialogue', lang: 'en', date: '2026-11-05',
    turns: texts.map((text, i) => ({ lang: 'en', speaker: i % 2 ? 'her' : 'partner', text })) };
}
function item(d: FormationDialogue, id: number, statement = id === 0 ? first : second, extra: Partial<FormationItem> = {}): FormationItem {
  return { id, op: 'assert', kind: 'fact', statement, validFrom: d.date, validTo: null,
    evidence: [{ turn: 0, start: 0, end: d.turns[0]!.text.length }], targets: [], ...extra };
}
async function formed(d = dialogue(), items = [item(d, 0), item(d, 1)], relations: readonly FormationRelation[] = [], structuredOutput?: FormationStructuredOutput) {
  const wires: string[] = []; let encodes = 0;
  const records = relations.length ? [{ memoryId: 'old', sourceEventId: 'old-event', lang: 'en' as const, kind: 'fact' as const,
    basis: 'self_report', statement: first, createdAt: '2025-01-01T00:00:00Z', validFrom: '2025-01-01', validTo: null, revoked: false }] : [];
  const handle = createRawTextHttpPortWithDiagnostics(http, { fetch: async (_url, init) => {
    assert.equal(typeof init?.body, 'string'); wires.push(init!.body as string);
    const wire = JSON.parse(wires.at(-1)!) as { messages: { content: string }[] }, payload = JSON.parse(wire.messages[1]!.content) as { pageId?: number };
    const content = payload.pageId === undefined ? { version: 1, dialogueId: d.dialogueId, items }
      : { version: 1, dialogueId: d.dialogueId, pageId: payload.pageId, relations };
    return new Response(JSON.stringify({ choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: JSON.stringify(content) } }] }),
      { headers: { 'content-type': 'application/json' } });
  } });
  const unit = Array.from({ length: 384 }, (_, i) => Number(i === 0));
  const extractionRequest = { ...request, ...(structuredOutput === undefined ? {} : { structuredOutput }) };
  const engine = createMemoryFormation({ rawText: handle.port, rawConfig: http, encoder: identity,
    ...(structuredOutput === undefined ? {} : { structuredOutput }),
    bank: { sourceSha256: sha('synthetic-bank'), records, encoder: identity, embeddings: records.map(r => ({ memoryId: r.memoryId, embedding: unit })) },
    embedding: { async encode() { encodes++; return { query: unit, candidates: [] }; } },
    budget: { contextTokens: 16384, countPromptTokens: () => 100 }, validateBeforeSend: () => true });
  const result = await engine.form({ dialogue: d, requestId: 'synthetic-request', signal: new AbortController().signal });
  assert.equal(result.status, 'COMPLETE');
  return { d, result: result as Extract<FormationResult, { status: 'COMPLETE' }>, wires, encodes: () => encodes, extractionRequest };
}
function approval(g: Awaited<ReturnType<typeof formed>>, indexes = g.result.output.memories.map((_, i) => i), basis: 'self_report' | 'observation' = 'self_report'): ApprovedMemoryBatch {
  return { operation: 'save_new', formationSha256: sha(JSON.stringify(g.result)), items: indexes.map(outputIndex => ({ outputIndex,
    proposal: { kind: 'claim', basis, statement: g.result.output.memories[outputIndex]!.statement, validFrom: null, validTo: null } })) };
}
function input(f: { ref: SourceRef }, g: Awaited<ReturnType<typeof formed>>, indexes?: number[], basis: 'self_report' | 'observation' = 'self_report'): ApprovedFormationPublication {
  return { selected: { ...nativeKey, ref: { ...f.ref }, turnIndex: 0 }, dialogue: g.d,
    completeUtf8: JSON.stringify(g.result), extractionRequest: g.extractionRequest, approved: approval(g, indexes, basis) };
}
const repository = realpathSync(fileURLToPath(new URL('..', import.meta.url)));
function retained(t: TestContext, label: string) {
  const temp = realpathSync(tmpdir()), rel = relative(repository, temp);
  assert(rel !== '' && (isAbsolute(rel) || rel === '..' || rel.startsWith('..' + sep)), 'fixtures must be outside source');
  for (const name of ['TEMP', 'TMP', 'TMPDIR']) assert.equal(realpathSync(process.env[name]!), temp);
  const root = realpathSync(mkdtempSync(join(temp, 'formation-publication-')));
  writeFileSync(join(root, 'INDEX.json'), JSON.stringify({ label, synthetic: true, retain: true, parentTmp: temp }) + '\n');
  t.diagnostic('retained synthetic fixture: ' + root); return root;
}
function evidence(text = selectedText, extra: Partial<Evidence> = {}): Evidence {
  return { speakerId: who.subjectId, speakerRole: 'subject', mode: 'self_report', selectedText: text, occurredAt: null, ...extra };
}
function ram(t: TestContext, e = evidence()) {
  const root = retained(t, 'RAM native schema3'); let mono = 0, countdown = 0, hook: (() => void) | undefined;
  let guardCountdown = 0, guard: ((body: () => unknown) => unknown) | undefined;
  const s = new MemoryStore(':memory:', { schemaVersion: 3, clock: { wall: () => 100, monotonic: () => mono },
    aroundAccess: body => {
      if (hook && --countdown === 0) { const call = hook; hook = undefined; call(); }
      if (guard && --guardCountdown === 0) { const call = guard; guard = undefined; return call(body) as ReturnType<typeof body>; }
      return body();
    } });
  t.after(() => s.close()); const scope = s.ensureScope(who), accepted = s.acceptEvent(scope, { ...nativeKey, evidence: e });
  const ref = { id: accepted.id, revision: accepted.revision }, run = s.beginRun(scope);
  return { root, s, scope, ref, run, mono: (n: number) => { mono = n; },
    onAccess: (n: number, fn: () => void) => { countdown = n; hook = fn; },
    onGuard: (n: number, fn: (body: () => unknown) => unknown) => { guardCountdown = n; guard = fn; } };
}
function rows(s: MemoryStore) {
  const db = new DatabaseSync(':memory:');
  try { db.deserialize(s.snapshot()); return {
    jobs: db.prepare('SELECT status,draft,result_id,batch_count FROM jobs').all(),
    memories: db.prepare("SELECT id FROM nodes WHERE type='memory'").all().length,
    mappings: db.prepare('SELECT output_index,memory_id FROM memory_batch_results ORDER BY ordinal').all(),
  }; } finally { db.close(); }
}
function empty(s: MemoryStore) { const r = rows(s); assert.equal(r.jobs.length, 0); assert.equal(r.memories, 0); assert.equal(r.mappings.length, 0); }
function expectedHash(run: RunTicket, ref: SourceRef, approved: ApprovedMemoryBatch) {
  return sha(JSON.stringify(['selected-memory-batch-v1', [run.id, run.generation, run.consentRevision, run.runtimeEpoch, run.artifactId],
    [ref.id, ref.revision], approved.operation, approved.formationSha256,
    approved.items.map(({ outputIndex, proposal: p }) => [outputIndex, p.kind, p.basis, p.statement, p.validFrom, p.validTo])]));
}
function anchored(t: TestContext, fault?: (point: AnchoredFault) => void) {
  const root = retained(t, 'actual anchored schema3'), keys = generateKeySet();
  const authorityConfig = { directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'authority-domain' };
  const authority = LocalSqliteAuthority.create(authorityConfig);
  const config = { directory: join(root, 'vault'), vaultId: 'synthetic-vault', identity: 'synthetic-publication',
    storageDomain: 'payload-domain', authority, keys, schemaVersion: 3 as const };
  const vault = AnchoredVault.create(config, 0, { clock: { wall: () => 100, monotonic: () => 0 }, ...(fault ? { fault } : {}) });
  let closed = false;
  const close = () => { if (!closed) { vault.close(); authority.close(); closed = true; } }; t.after(close);
  const s = vault.store, scope = s.ensureScope(who), accepted = s.acceptEvent(scope, { ...nativeKey, evidence: evidence() });
  const ref = { id: accepted.id, revision: accepted.revision }, run = s.beginRun(scope);
  return { root, keys, authorityConfig, authority, config, vault, s, scope, ref, run, close };
}
const coldScript = `
import assert from 'node:assert/strict';
import {realpathSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {DatabaseSync} from 'node:sqlite';
import {LocalSqliteAuthority} from ${JSON.stringify(new URL('../src/local-sqlite-authority.ts', import.meta.url).href)};
import {AnchoredVault} from ${JSON.stringify(new URL('../src/anchored-vault.ts', import.meta.url).href)};
const chunks=[];for await(const chunk of process.stdin)chunks.push(chunk);
const input=JSON.parse(Buffer.concat(chunks).toString('utf8'));
for(const name of ['TEMP','TMP','TMPDIR'])assert.equal(realpathSync(process.env[name]),realpathSync(input.parentTmp));
assert.equal(realpathSync(tmpdir()),realpathSync(input.parentTmp));assert.notEqual(process.pid,input.parentPid);
const authority=LocalSqliteAuthority.open(input.authority);
const keys={version:2,keyEpoch:input.keys.keyEpoch,storageDEK:Buffer.from(input.keys.storageDEK,'base64'),ingressKey:Buffer.from(input.keys.ingressKey,'base64')};
const vault=AnchoredVault.open({...input.config,authority,keys},0,{clock:{wall:()=>100,monotonic:()=>0}});
try{
  const s=vault.store,scope=s.scope(input.scopeId),run=s.beginRun(scope);
  assert.notEqual(run.runtimeEpoch,input.runtimeEpoch);
  const receipt=s.readSelectedMemoryBatch(run,input.ref);assert(receipt);
  assert.equal(receipt.batchSha256,input.batchSha256);assert.equal(receipt.results.length,input.approved.items.length);
  assert.deepEqual(s.readSelectedMemoryBatch(run,input.ref),receipt);
  assert.throws(()=>s.beginSelectedMemoryBatch(run,input.ref,input.approved),/BATCH_ALREADY_PUBLISHED/);
  for(const [i,result] of receipt.results.entries()){
    const memory=s.read(run,result.ref);assert(memory);
    assert.equal(memory.statement,input.approved.items[i].proposal.statement);assert.deepEqual(memory.sourceRefs,[input.ref]);
  }
  const db=new DatabaseSync(':memory:');
  try{db.deserialize(s.snapshot());const mappings=db.prepare('SELECT output_index,memory_id,memory_revision FROM memory_batch_results ORDER BY ordinal').all();
    assert.deepEqual(mappings.map(r=>({outputIndex:r.output_index,ref:{id:r.memory_id,revision:r.memory_revision}})),receipt.results.map(({outputIndex,ref})=>({outputIndex,ref})));
    assert.equal(db.prepare('SELECT count(*) n FROM jobs').get().n,1);
    assert.equal(db.prepare("SELECT count(*) n FROM nodes WHERE type='memory'").get().n,receipt.results.length);
  }finally{db.close();}
  if(input.revoke){s.revoke(run,input.ref);const fresh=s.beginRun(s.scope(scope.id));
    for(const result of receipt.results)assert.equal(s.read(fresh,result.ref),null);
    assert.throws(()=>s.readSelectedMemoryBatch(fresh,input.ref),/STALE_SOURCE/);}
  console.log(JSON.stringify({pid:process.pid,receipt}));
}finally{vault.close();authority.close();}
`;
function cold(f: ReturnType<typeof anchored>, approved: ApprovedMemoryBatch, revoke = false) {
  const wire = { approved, ref: f.ref, scopeId: f.scope.id, runtimeEpoch: f.run.runtimeEpoch,
    batchSha256: expectedHash(f.run, f.ref, approved), revoke, parentTmp: realpathSync(tmpdir()), parentPid: process.pid,
    authority: f.authorityConfig, config: { directory: f.config.directory, vaultId: f.config.vaultId, identity: f.config.identity,
      storageDomain: f.config.storageDomain, schemaVersion: 3 }, keys: { keyEpoch: f.keys.keyEpoch,
      storageDEK: Buffer.from(f.keys.storageDEK).toString('base64'), ingressKey: Buffer.from(f.keys.ingressKey).toString('base64') } };
  f.close();
  const child = spawnSync(process.execPath, ['--input-type=module', '-e', coldScript], { cwd: repository, input: JSON.stringify(wire),
    encoding: 'utf8', timeout: 30_000, windowsHide: true, env: { ...process.env, TEMP: tmpdir(), TMP: tmpdir(), TMPDIR: tmpdir() } });
  writeFileSync(join(f.root, 'child.stdout.json'), child.stdout ?? ''); writeFileSync(join(f.root, 'child.stderr.txt'), child.stderr ?? '');
  assert.equal(child.error, undefined); assert.equal(child.signal, null); assert.equal(child.status, 0, child.stderr);
  const result = JSON.parse(child.stdout) as { pid: number; receipt: MemoryBatchReceipt }; assert.notEqual(result.pid, process.pid); return result;
}

test('formation publication: one native batch, exact original bytes and independent cold read', async t => {
  await t.test('two memories share one selected slot and survive a different PID', async t => {
    const f = anchored(t), g = await formed(), i = input(f, g), before = JSON.stringify(g.result);
    const originalBody = JSON.stringify({ model: request.model, stream: false, max_tokens: request.maxTokens,
      messages: [{ role: 'system', content: MEMORY_FORMATION_EXTRACTION_PROMPT }, { role: 'user', content: JSON.stringify({ version: 1, dialogue: g.d }) }],
      temperature: request.requestRecipe.temperature, top_p: request.requestRecipe.topP, chat_template_kwargs: { enable_thinking: false, medium_effort: false } });
    assert.equal(g.wires[0], originalBody);
    const projected = projectFormationPublication({ dialogue: g.d, completeUtf8: before, extractionRequest: request });
    assert.equal(JSON.stringify(projected.output), JSON.stringify({ dialogueId: g.d.dialogueId, memories: [first, second].map(statement => ({
      statement, kind: 'fact', validFrom: g.d.date, validTo: null, conflicts: [] })) }));
    const receipt = publishApprovedFormationMemories(f.s, f.run, i);
    assert.equal(receipt.batchSha256, expectedHash(f.run, f.ref, i.approved)); assert.deepEqual(receipt.results.map(r => r.outputIndex), [0, 1]);
    const saved = rows(f.s); assert.equal(saved.jobs.length, 1); assert.equal(saved.jobs[0]!.batch_count, 2);
    assert.equal(saved.jobs[0]!.draft, null); assert.equal(saved.jobs[0]!.result_id, null); assert.equal(saved.memories, 2);
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i), /BATCH_ALREADY_PUBLISHED/);
    const read = cold(f, i.approved, true); assert.deepEqual(read.receipt, receipt);
    assert.equal(g.wires.length, 1); assert.equal(g.encodes(), 0); assert.equal(JSON.stringify(g.result), before); assert.equal(g.wires[0], originalBody);
    writeFileSync(join(f.root, 'original-complete.json'), before); writeFileSync(join(f.root, 'original-request.json'), originalBody);
  });
  await t.test('sixteen explicit new facts use the same bounded entry', async t => {
    const d = dialogue(), g = await formed(d, Array.from({ length: 16 }, (_, id) => item(d, id, 'Synthetic fact ' + id))), f = ram(t);
    const receipt = publishApprovedFormationMemories(f.s, f.run, input(f, g));
    assert.equal(receipt.results.length, 16); assert.equal(rows(f.s).memories, 16); assert.equal(rows(f.s).jobs.length, 1);
  });
});

test('formation publication: mismatches and hostile input cannot partially create jobs', async t => {
  const g = await formed();
  const changes: [string, (i: Mutable<ApprovedFormationPublication>) => void][] = [
    ['second statement', i => { i.approved.items[1]!.proposal.statement += ' changed'; }],
    ['second output index', i => { i.approved.items[1]!.outputIndex = 3; }],
    ['approval order', i => { i.approved.items.reverse(); }],
    ['duplicate index', i => { i.approved.items[1]!.outputIndex = 0; }],
    ['exact snapshot bytes', i => { i.completeUtf8 += '\n'; }],
    ['same dialogue ID different context', i => { i.dialogue.turns.push({ lang: 'en', speaker: 'her', text: 'Changed context.' }); }],
    ['request recipe', i => { i.extractionRequest.requestRecipe!.topP = 0.9; }],
    ['request model', i => { i.extractionRequest.model = 'changed'; }],
    ['resolved token cap', i => { i.extractionRequest.maxTokens = 2048; }],
    ['original planned digest', i => { const r = clone(g.result); r.receipts.calls[0]!.plannedBodySha256 = 'b'.repeat(64);
      i.completeUtf8 = JSON.stringify(r); i.approved.formationSha256 = sha(i.completeUtf8); }],
    ['original observed body', i => { const r = clone(g.result); r.receipts.calls[0]!.raw!.actualBodyUtf8 += ' ';
      i.completeUtf8 = JSON.stringify(r); i.approved.formationSha256 = sha(i.completeUtf8); }],
    ['duplicate extraction receipt', i => { const r = clone(g.result); r.receipts.calls.push(clone(r.receipts.calls[0]!)); r.receipts.rawInvocations++;
      i.completeUtf8 = JSON.stringify(r); i.approved.formationSha256 = sha(i.completeUtf8); }],
    ['forged fold', i => { const r = clone(g.result); r.output.memories[1]!.statement = 'Changed result';
      i.approved.items[1]!.proposal.statement = 'Changed result'; i.completeUtf8 = JSON.stringify(r); i.approved.formationSha256 = sha(i.completeUtf8); }],
    ['native event key', i => { i.selected.eventKey = 'different'; }],
    ['native event ref', i => { i.selected.ref.id = 'different'; }],
    ['native event revision', i => { i.selected.ref.revision++; }],
    ['future native interval', i => { i.approved.items[1]!.proposal.validFrom = 200; }],
    ['different native basis', i => { i.approved.items[1]!.proposal.basis = 'observation'; }],
  ];
  for (const [label, change] of changes) await t.test(label, t => {
    const f = ram(t), i = clone(input(f, g)); change(i);
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i)); empty(f.s);
  });
  await t.test('same ref cannot bind different native selected text', t => {
    const f = ram(t, evidence('A different event body.'));
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, input(f, g)), /FORMATION_SELECTED_EVENT_MISMATCH/); empty(f.s);
  });
  await t.test('getters, proxies and recipe accessors are not invoked', t => {
    const f = ram(t); let invoked = 0;
    const getter = clone(input(f, g)); Object.defineProperty(getter.approved.items[1]!.proposal, 'statement', { enumerable: true, get() { invoked++; return second; } });
    const recipe = clone(input(f, g)); Object.defineProperty(recipe.extractionRequest.requestRecipe!, 'topP', { enumerable: true, get() { invoked++; return 0.95; } });
    const proxy = new Proxy(input(f, g), { ownKeys(target) { invoked++; return Reflect.ownKeys(target); } });
    for (const i of [getter, recipe, proxy]) { assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i)); empty(f.s); }
    assert.equal(invoked, 0);
  });
  await t.test('first native callback cannot swap captured deep inputs or run', t => {
    const f = ram(t), i = clone(input(f, g)), run = { ...f.run }, original = clone(i.approved);
    f.onAccess(1, () => { i.approved.items[1]!.proposal.statement = 'Changed after capture'; i.approved.formationSha256 = 'b'.repeat(64);
      i.selected.ref.revision++; i.selected.eventKey = 'changed'; i.dialogue.turns[0]!.text = 'changed';
      i.extractionRequest.requestRecipe!.temperature = 2; i.completeUtf8 = '{}'; run.runtimeEpoch++; });
    const receipt = publishApprovedFormationMemories(f.s, run, i);
    assert.equal(receipt.batchSha256, expectedHash(f.run, f.ref, original));
    assert.equal(f.s.read(f.run, receipt.results[1]!.ref)!.statement, second);
  });
  assert.equal(g.wires.length, 1); assert.equal(g.encodes(), 0);
});

test('formation publication: original fold and every contributor govern the new-fact boundary', async t => {
  for (const outside of [false, true]) await t.test('deduplicated nonmatching action IDs; cross-turn=' + outside, async t => {
    const d = dialogue([selectedText, first]), items = [item(d, 0, 'Retracted synthetic fact.'),
      item(d, 1, 'Retracted synthetic fact.', { op: 'do_not_remember', targets: [0] }), item(d, 2, first),
      item(d, 3, first, { evidence: [{ turn: outside ? 1 : 0, start: 0, end: first.length }] })];
    const g = await formed(d, items), f = ram(t), i = input(f, g), before = JSON.stringify(g.result);
    const projection = projectFormationPublication({ dialogue: d, completeUtf8: i.completeUtf8, extractionRequest: request });
    assert.deepEqual(projection.contributors.map(items => items.map(item => item.id)), [[2, 3]]);
    assert.deepEqual(g.result.output.memories.map(m => m.statement), [first]);
    if (outside) { assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i), /FORMATION_EVIDENCE_OUTSIDE_SELECTION/); empty(f.s); }
    else { const receipt = publishApprovedFormationMemories(f.s, f.run, i); assert.deepEqual(receipt.results.map(r => r.outputIndex), [0]); }
    assert.equal(JSON.stringify(g.result), before);
  });
  const unsupported: [string, Partial<FormationItem>][] = [
    ...(['preference', 'plan', 'inference', 'self', 'episode'] as const).map(kind => [kind, { kind }] as [string, Partial<FormationItem>]),
    ['change', { op: 'change' }], ['correct', { op: 'correct' }],
    ['historical confirmation', { validFrom: '2025-01-01' }], ['future day', { validFrom: '2027-01-01' }], ['inclusive end day', { validTo: '2026-11-05' }],
  ];
  for (const [label, extra] of unsupported) await t.test(label + ' is never silently converted or filtered', async t => {
    const d = dialogue(), g = await formed(d, [item(d, 0), item(d, 1, second, extra)]), f = ram(t);
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, input(f, g)), /FORMATION_UNSUPPORTED_SAVE_NEW/); empty(f.s);
  });
  for (const relation of ['equivalent', 'temporal_replacement', 'correction', 'contradiction'] as const) await t.test('original history relation ' + relation, async t => {
    const d = dialogue(), g = await formed(d, [item(d, 0), item(d, 1)], [{ itemId: 1, memoryId: 'old', relation }]), f = ram(t);
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, input(f, g)), /FORMATION_UNSUPPORTED_SAVE_NEW/); empty(f.s);
  });
  for (const op of ['withdraw', 'do_not_remember', 'joke'] as const) await t.test('suppressed ' + op + ' cannot reappear in approved output', async t => {
    const d = dialogue(), g = await formed(d, [item(d, 0), item(d, 1), item(d, 2, second, { op, targets: [1] })]), f = ram(t);
    assert.deepEqual(g.result.output.memories.map(m => m.statement), [first]);
    const i = clone(input(f, g)); i.approved.items.push({ outputIndex: 1, proposal: { kind: 'claim', basis: 'self_report', statement: second, validFrom: null, validTo: null } });
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i)); empty(f.s);
  });
  await t.test('explicit eligible subset is accepted without approving unrelated context', async t => {
    const d = dialogue(), g = await formed(d, [item(d, 0), item(d, 1, second, { kind: 'preference' })]), f = ram(t);
    const receipt = publishApprovedFormationMemories(f.s, f.run, input(f, g, [0])); assert.equal(receipt.results.length, 1);
  });
  await t.test('native observation sets basis; speaker aliases grant no factual authority', async t => {
    const g = await formed(), observation = ram(t, evidence(selectedText, { mode: 'observation', speakerRole: 'sensor', speakerId: 'synthetic-sensor' }));
    const receipt = publishApprovedFormationMemories(observation.s, observation.run, input(observation, g, undefined, 'observation'));
    assert.equal(observation.s.read(observation.run, receipt.results[0]!.ref)!.basis, 'observation');
    const quotation = ram(t, evidence(selectedText, { mode: 'quotation', speakerRole: 'third_party', speakerId: 'synthetic-third-party' }));
    assert.throws(() => publishApprovedFormationMemories(quotation.s, quotation.run, input(quotation, g)), /FORMATION_SOURCE_BASIS_MISMATCH/); empty(quotation.s);
  });
});

test('formation publication: native source, run, lease and once gates remain decisive', async t => {
  const g = await formed();
  for (const kind of ['revoke', 'revise', 'run', 'lease-expiry', 'lease-fenced', 'cancel'] as const) await t.test(kind + ' after begin', t => {
    const f = ram(t), i = input(f, g), controller = new AbortController();
    // beginRun reads the current epoch. Revoking an unrelated source retires the runtime
    // while keeping this selected event and its consent/generation unchanged.
    const unrelated = kind === 'run' ? f.s.acceptEvent(f.scope, { ...nativeKey, eventKey: 'unrelated', evidence: evidence('Unrelated synthetic source.') }) : undefined;
    f.onAccess(kind === 'revoke' || kind === 'cancel' ? 4 : kind.startsWith('lease') ? 5 : 6, () => {
      if (kind === 'revoke') f.s.revoke(f.run, f.ref);
      else if (kind === 'revise') f.s.reviseEvent(f.scope, f.ref, evidence('Revised source.'));
      else if (kind === 'run') f.s.revoke(f.run, unrelated!);
      else if (kind === 'cancel') controller.abort();
      else { f.mono(30_001); if (kind === 'lease-fenced') {
        const db = new DatabaseSync(':memory:'); let id: string;
        try { db.deserialize(f.s.snapshot()); id = db.prepare('SELECT id FROM jobs').get()!.id as string; } finally { db.close(); }
        f.s.claimLease(f.run, id);
      } }
    });
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i, controller.signal));
    const state = rows(f.s); assert.equal(state.jobs.length, 1); assert.equal(state.memories, 0); assert.equal(state.mappings.length, 0);
    assert.equal(state.jobs[0]!.status, kind === 'lease-fenced' ? 'pending' : 'revoked');
    if (kind === 'run') {
      assert.throws(() => f.s.validateRun(f.run), /STALE_RUN/);
      assert.deepEqual(f.s.selectedEventForRun(f.s.beginRun(f.scope), nativeKey)!.ref, f.ref);
    }
    if (kind.startsWith('lease') || kind === 'cancel') {
      assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i), kind === 'lease-fenced' ? /EXTRACTION_IN_PROGRESS/ : /EXTRACTION_TERMINATED/);
    }
  });
  await t.test('already cancelled input consumes no native slot', t => {
    const f = ram(t), controller = new AbortController(); controller.abort();
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, input(f, g), controller.signal), { name: 'AbortError' }); empty(f.s);
  });
  for (const mode of ['single-pending', 'single-published', 'batch-pending'] as const) await t.test('never reopens ' + mode, t => {
    const f = ram(t), i = input(f, g);
    if (mode === 'batch-pending') f.s.beginSelectedMemoryBatch(f.run, f.ref, i.approved);
    else {
      const begun = f.s.beginSelectedExtraction(f.run, f.ref); assert('job' in begun);
      if (mode === 'single-published') { const lease = f.s.claimLease(f.run, begun.job.id);
        f.s.propose(f.run, begun.job.id, lease.token, i.approved.items[0]!.proposal); f.s.publish(f.run, begun.job.id, lease.token); }
    }
    const before = sha(f.s.snapshot()); assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i), /MODE|EXTRACTION/);
    assert.equal(sha(f.s.snapshot()), before); assert.equal(rows(f.s).jobs.length, 1);
  });
  await t.test('source revocation in the final delivery read hides committed results', t => {
    const f = ram(t), i = input(f, g); f.onAccess(9, () => { f.s.revoke(f.run, f.ref); });
    assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i));
    const state = rows(f.s); assert.equal(state.memories, 2); assert.equal(state.mappings.length, 2); assert.equal(state.jobs.length, 1);
    const fresh = f.s.beginRun(f.s.scope(f.scope.id));
    for (const mapping of state.mappings) assert.equal(f.s.read(fresh, { id: mapping.memory_id as string, revision: 1 }), null);
  });
});

test('formation publication: post-COMMIT UNKNOWN and late cancellation use original recovery', async t => {
  const g = await formed();
  for (const point of ['record-published', 'finalized'] as const) await t.test(point + ' fault is reconciled without business replay', t => {
    let armed = false, checkpoints = 0;
    const f = anchored(t, observed => { if (armed && observed === point && ++checkpoints === 3) throw new Error('SYNTHETIC_POST_COMMIT'); });
    const i = input(f, g), before = f.vault.head; armed = true; let delivered: MemoryBatchReceipt | undefined;
    assert.throws(() => { delivered = publishApprovedFormationMemories(f.s, f.run, i); }, /ANCHOR_WRITE_FAILED/);
    assert.equal(delivered, undefined); assert.equal(checkpoints, 3);
    assert.throws(() => f.s.readSelectedMemoryBatch(f.run, f.ref), /UNAVAILABLE/);
    f.vault.close(); const state = f.authority.inspect(f.config.vaultId)!;
    if (point === 'record-published') {
      assert.equal(state.status, 'PREPARED'); assert(state.pending);
      const reconciled = AnchoredVault.reconcile({ authority: f.authority, vaultId: f.config.vaultId,
        operationId: state.pending.operationId, keys: f.keys, maxCalls: 0 });
      assert.equal(reconciled.newHead.sequence, before.sequence + 3);
    } else { assert.equal(state.status, 'ACTIVE'); assert.equal(state.head!.sequence, before.sequence + 3); }
    const read = cold(f, i.approved); assert.equal(read.receipt.results.length, 2);
    assert.equal(read.receipt.batchSha256, expectedHash(f.run, f.ref, i.approved));
  });
  await t.test('late abort withholds success but retains full durable mapping', t => {
    let armed = false, checkpoints = 0; const controller = new AbortController();
    const f = anchored(t, observed => { if (armed && observed === 'finalized' && ++checkpoints === 3) controller.abort(); });
    const i = input(f, g); armed = true; let delivered: MemoryBatchReceipt | undefined;
    assert.throws(() => { delivered = publishApprovedFormationMemories(f.s, f.run, i, controller.signal); }, { name: 'AbortError' });
    assert.equal(delivered, undefined); const committed = f.s.readSelectedMemoryBatch(f.run, f.ref); assert(committed);
    assert.equal(committed.results.length, 2); assert.equal(rows(f.s).jobs.length, 1);
    assert.deepEqual(cold(f, i.approved).receipt, committed);
  });
  assert.equal(g.wires.length, 1); assert.equal(g.encodes(), 0);
});


test('formation publication: after-body source revocation withholds the original active receipt', async t => {
  const f = ram(t), g = await formed(), i = input(f, g);
  let observed: MemoryBatchReceipt | undefined, delivered: MemoryBatchReceipt | undefined, failure: unknown;
  f.onGuard(9, body => {
    observed = body() as MemoryBatchReceipt;
    assert.equal(observed.results.length, 2); assert(observed.results.every(row => row.currentStatus === 'active'));
    // The native read has completed. Retire its source in the OUTER guard, then return that exact stale object.
    f.s.revoke(f.run, f.ref);
    return observed;
  });
  try { delivered = publishApprovedFormationMemories(f.s, f.run, i); } catch (error) { failure = error; }
  const state = rows(f.s);
  writeFileSync(join(f.root, 'after-body-revocation.json'), JSON.stringify({ observed, delivered: delivered ?? null,
    failure: failure instanceof Error ? failure.message : null, state }) + '\n');
  assert(observed); assert.equal(delivered, undefined, 'must not deliver the stale active receipt after native revocation');
  assert.equal((failure as { code?: string } | undefined)?.code, 'MEMORY_BATCH_READ_UNCONFIRMED');
  assert.equal(state.jobs.length, 1); assert.equal(state.jobs[0]!.status, 'revoked'); assert.equal(state.memories, 2);
  assert.deepEqual(state.mappings.map(row => ({ outputIndex: row.output_index, id: row.memory_id })),
    observed.results.map(row => ({ outputIndex: row.outputIndex, id: row.ref.id })));
  const fresh = f.s.beginRun(f.s.scope(f.scope.id));
  for (const row of observed.results) assert.equal(f.s.read(fresh, row.ref), null);
  assert.throws(() => f.s.readSelectedMemoryBatch(fresh, f.ref), /STALE_SOURCE/);
  assert.throws(() => f.s.beginSelectedMemoryBatch(fresh, f.ref, i.approved), /STALE_SOURCE/);
  assert.equal(rows(f.s).jobs.length, 1); assert.equal(g.wires.length, 1); assert.equal(g.encodes(), 0);
});

test('native batch read: one original result survives only its unchanged final guard', async t => {
  const g = await formed();
  for (const mode of ['skipped', 'repeated', 'replaced', 'intervening-read', 'late-cancel'] as const) await t.test(mode, t => {
    const f = ram(t), i = input(f, g), controller = new AbortController();
    const published = publishApprovedFormationMemories(f.s, f.run, i), before = rows(f.s); let calls = 0;
    f.onGuard(1, body => {
      if (mode === 'skipped') return published;
      const result = body(); calls++;
      if (mode === 'repeated') { try { body(); } catch { /* returning the first result must still be refused */ } }
      if (mode === 'intervening-read') f.s.scope(f.scope.id);
      if (mode === 'late-cancel') controller.abort();
      return mode === 'replaced' ? clone(result) : result;
    });
    if (mode === 'late-cancel') {
      // Store's exact original result is unchanged by a caller-local abort; the wrapper owns its signal gate.
      assert.deepEqual(f.s.readSelectedMemoryBatch(f.run, f.ref), published); assert(controller.signal.aborted);
    } else assert.throws(() => f.s.readSelectedMemoryBatch(f.run, f.ref), /MEMORY_BATCH_READ_UNCONFIRMED/);
    assert.equal(calls, mode === 'skipped' ? 0 : 1); assert.deepEqual(rows(f.s), before);
    assert.deepEqual(f.s.readSelectedMemoryBatch(f.run, f.ref), published);
    assert.throws(() => f.s.beginSelectedMemoryBatch(f.run, f.ref, i.approved), /BATCH_ALREADY_PUBLISHED/);
  });
  await t.test('native null is valid only after one completed read', t => {
    const f = ram(t); assert.equal(f.s.readSelectedMemoryBatch(f.run, f.ref), null);
    f.onGuard(1, () => null);
    assert.throws(() => f.s.readSelectedMemoryBatch(f.run, f.ref), /MEMORY_BATCH_READ_UNCONFIRMED/); empty(f.s);
  });
});


test('structured output exact COMPLETE publishes through the original native batch with explicit matching mode', async t => {
  const d = dialogue(), g = await formed(d, [item(d, 0), item(d, 1)], [], 'json-schema-v1');
  const original = JSON.stringify(g.result), f = ram(t), i = input(f, g);
  assert.ok(JSON.parse(g.wires[0]!).response_format);
  const projected = projectFormationPublication({ dialogue: d, completeUtf8: original, extractionRequest: i.extractionRequest });
  assert.equal(projected.formationSha256, sha(original)); assert.deepEqual(projected.output, g.result.output);
  const receipt = publishApprovedFormationMemories(f.s, f.run, i);
  assert.equal(receipt.results.length, 2); assert.equal(rows(f.s).memories, 2); assert.equal(rows(f.s).jobs.length, 1);
  assert.deepEqual(f.s.readSelectedMemoryBatch(f.run, f.ref), receipt);
  assert.throws(() => publishApprovedFormationMemories(f.s, f.run, i), /BATCH_ALREADY_PUBLISHED/);
  assert.equal(JSON.stringify(g.result), original); assert.equal(g.wires.length, 1); assert.equal(g.encodes(), 0);
  writeFileSync(join(f.root, 'schema-complete.json'), original); writeFileSync(join(f.root, 'schema-request.json'), g.wires[0]!);
});

test('structured output mode mismatches reject before Store mutation and never infer the mode from receipts', async t => {
  const d = dialogue();
  for (const mode of [undefined, 'off', 'json-schema-v1'] as const) {
    const g = await formed(d, [item(d, 0), item(d, 1)], [], mode);
    const mismatches = mode === 'json-schema-v1' ? [undefined, 'off'] as const : ['json-schema-v1'] as const;
    for (const requested of mismatches) {
      const f = ram(t), i = input(f, g);
      const wrong = { ...i, extractionRequest: { ...request, ...(requested === undefined ? {} : { structuredOutput: requested }) } };
      assert.throws(() => publishApprovedFormationMemories(f.s, f.run, wrong), /RAW_REQUEST_MISMATCH/); empty(f.s);
    }
  }
});
