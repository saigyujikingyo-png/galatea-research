import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import type { FirstReplyPreparationMessage } from '../src/first-reply-preparation.ts';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import type { TestContext } from 'node:test';
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindings, Cp1SleepConfig } from '../src/cp1-local-bindings.ts';
import type { AuditoryPreparationConfig } from '../src/auditory-preparation.ts';
import { processClock } from '../src/passive-time.ts';
import { readNativePerceptualClockBounds } from '../src/perceptual-cycle.ts';
import { PERCEPTUAL_JOURNAL_FILE } from '../src/perceptual-journal.ts';
import { cp1BodyFixtureConfig } from './fixtures/cp1-body-config.ts';

const BODY = 'synthetic-body', SESSION = 'synthetic-cp1-auditory-state';
const PARTIAL = 'synthetic shared question';
type Physiology = Readonly<{ pressure: number; fatigue: number | null }>;
type Mode = NonNullable<AuditoryPreparationConfig['branchTree']>['mode'];

function sleepConfig(initial: Physiology): Cp1SleepConfig {
  return { v2: {},
    physiology: { wakeTauMs: 3600000, sleepTauMs: 1000, circadianPeriodMs: 86400000,
      circadianAmplitude: 0, sleepThreshold: .7, wakeThreshold: .1, minimumSleepMs: 100,
      maximumSleepMs: 500, v2: { profile: 'PHYSIOLOGY_V2', fatigueWorkTauMs: 1000,
        fatigueIdleTauMs: 2000, fatigueSleepTauMs: 1000, criticalPressure: .9,
        criticalDwellMs: 50, reentryDelayMs: 100000,
        stages: { lightMs: 100, deepMs: 200, replayMs: 100 }, recovery: { light: 1, deep: 2, replay: 1 } } },
    initial: { pressure: initial.pressure, circadianPhase: 0,
      v2: { fatigue: initial.fatigue, awakeElapsedMs: 0, awakePressureCostSeconds: 0, lastSleep: null } },
    plans: [{ id: 'sleep', text: 'Synthetic physiological plan; no driver or sleep timer is started.',
      stages: { light: true, deep: false, dream: false }, finish: 'KEEP_CURRENT' }],
    intervalMs: 50, opportunityIntervalMs: 1000, maximumOpportunities: 0 };
}
function auditoryConfig(base: ReturnType<typeof cp1BodyFixtureConfig>, mode: Mode | undefined): AuditoryPreparationConfig {
  assert(base.http.requestRecipe);
  assert(typeof base.http.maxTokens === 'number');
  return { endpoint: base.http.endpoint, model: base.http.model,
    targetKey: 'synthetic-cp1-auditory-state-target', vocabularySize: 256,
    maxTokens: base.http.maxTokens, requestRecipe: base.http.requestRecipe,
    visual: false, maxDraftTokens: 64, budgetMs: 16, computePrice: 0,
    ...(mode === undefined ? {} : { branchTree: { mode, totalDraftTokens: 64 } }),
    branches: [
      { intent: 'left', anticipatedInput: 'synthetic left continuation', estimatedSavedMs: 100, estimatedPreparationMs: 1 },
      { intent: 'right', anticipatedInput: 'synthetic right continuation', estimatedSavedMs: 100, estimatedPreparationMs: 1 },
    ],
    // Identical counts/features produce a uniform posterior in the real forecast.
    examples: [{ intent: 'left', text: PARTIAL }, { intent: 'right', text: PARTIAL }] };
}
function provisional() {
  return { iface: 'auditory-provisional/1', kind: 'provisional', body_id: BODY, session: SESSION,
    job_id: 1, speech_on: 99, t_audio_end: 100, t_observed: 100, clock: 'edge-mono',
    source: 'sensevoice', text: PARTIAL, lang: 'en', addressed: 'unknown', ttl_ms: 8000 };
}
function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}
function draftResponse(): Response {
  return new Response('data: ' + JSON.stringify({ choices: [{ index: 0,
    delta: { content: 'Synthetic uncommitted draft.' }, token_ids: [11, 12], finish_reason: 'length' }] })
    + '\n\ndata: [DONE]\n\n', { headers: { 'content-type': 'text/event-stream' } });
}
async function settle(): Promise<void> {
  // Only synthetic stream/microtask completion; no timer advances the physiological owner.
  await new Promise<void>(resolve => setImmediate(resolve));
  await new Promise<void>(resolve => setImmediate(resolve));
}
function journal(directory: string) {
  return readdirSync(directory).sort().map(name => ({ name, bytes: readFileSync(join(directory, name)) }));
}

async function runCase(t: TestContext, input: Readonly<{
  mode?: Mode; physiology?: Physiology; expected: readonly number[];
  extraClock?: () => number; auditoryOff?: true;
}>) {
  const root = mkdtempSync(join(tmpdir(), 'cp1-auditory-state-'));
  writeFileSync(join(root, 'INDEX.md'), 'Synthetic original CP1/Host/sleep/LinkEcho. HTTP is replaced with a synthetic SSE response. No driver, model, media, final heard or formal Host opportunity.\n');
  const runDirectory = join(root, 'run'); mkdirSync(runDirectory);
  t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const base = cp1BodyFixtureConfig(root, runDirectory);
  const requests: Record<string, unknown>[] = [], sent: unknown[] = [];
  let forbiddenRequests = 0;
  const responseErrors: unknown[] = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url: unknown, init?: RequestInit) => {
    try {
      const body: unknown = JSON.parse(String(init?.body));
      assert(record(body)); requests.push(body);
      const messages = body.messages;
      const user = Array.isArray(messages) ? messages.find(m => record(m) && m.role === 'user') : undefined;
      const view: unknown = record(user) && typeof user.content === 'string' ? JSON.parse(user.content) : null;
      if (String(url) !== base.http.endpoint || !record(view) || !record(view.provisional_hypothesis)
        || !record(view.now) || !record(view.now.hearing) || view.now.hearing.heard_so_far !== PARTIAL) {
        forbiddenRequests++;
        throw new Error('NO_FORMAL_HOST_OR_OTHER_HTTP_REQUEST');
      }
      assert.equal(view.now.hearing.addressed, 'unknown');
      assert.equal(view.now.hearing.stage, 'partial');
      assert.equal(body.model, base.http.model);
      assert.equal(body.stream, true); assert.equal(body.return_token_ids, true);
      assert.equal(body.temperature, 0); assert.equal(body.top_p, 1);
      assert(typeof body.max_tokens === 'number' && Number.isInteger(body.max_tokens)
        && body.max_tokens >= 1 && body.max_tokens <= 64);
      return draftResponse();
    } catch (error) { responseErrors.push(error); throw error; }
  };
  let bindings: Cp1LocalBindings | undefined;
  try {
    const physiological = input.physiology === undefined ? undefined : sleepConfig(input.physiology);
    // This structural variable deliberately retains an extra JS property. No cast removes it.
    const suppliedSleep = physiological === undefined ? undefined : { ...physiological,
      ...(input.extraClock === undefined ? {} : { clock: input.extraClock }) };
    const beforeConstruction = processClock();
    const live = bindings = createCp1LocalBindings({ ...base, decisionWire: 'first-clause-v1',
      ...(suppliedSleep === undefined ? {} : { sleep: suppliedSleep }),
      ...(input.auditoryOff ? {} : { auditoryPreparation: auditoryConfig(base, input.mode) }),
    }, { send: command => { sent.push(command); return 'handed_over'; } });
    const afterConstruction = processClock(), beforePhysiology = live.sleep?.snapshot().physiology;
    assert.equal(requests.length, 0, 'construction must not prepare a draft');
    if (input.physiology !== undefined) {
      assert(beforePhysiology);
      assert(beforePhysiology.atMs >= beforeConstruction && beforePhysiology.atMs <= afterConstruction);
      assert.equal(beforePhysiology.pressure, input.physiology.pressure);
      assert.equal(beforePhysiology.v2?.state, 'AWAKE');
      assert(beforePhysiology.v2);
      assert.equal(beforePhysiology.v2.p16.known[1], input.physiology.fatigue !== null);
      assert.equal(beforePhysiology.v2.p16.values[1], input.physiology.fatigue ?? 0);
    } else assert.equal(live.sleep, undefined);
    const hostBefore = live.host.snapshot();
    assert.equal(hostBefore.actualPending, false); assert.equal(hostBefore.logicalPending, false);
    const owner = live.auditoryPreparation;
    if (input.auditoryOff) assert.equal(owner, undefined); else assert(owner);
    // The real native manager cannot admit an unanchored advisory.
    owner?.advisory(provisional()); await settle();
    assert.equal(requests.length, 0);
    const probe = live.perception.probe();
    assert.equal(live.perception.receive({ iface: 'edge-perception/0.3', kind: 'link_echo',
      body_id: BODY, session: SESSION, seq: 1, nonce: probe.nonce, clocks: { 'edge-mono': 100 } }).outcome, 'ADMITTED');
    assert(readNativePerceptualClockBounds(live.perception.port, SESSION, 'edge-mono', 100));
    const journalDirectory = join(runDirectory, 'journal'), beforeJournal = journal(journalDirectory);
    assert(beforeJournal.some(row => row.name === PERCEPTUAL_JOURNAL_FILE));
    owner?.advisory(provisional()); await settle();
    assert.equal(forbiddenRequests, 0);
    assert.equal(responseErrors.length, 0, String(responseErrors[0]));
    assert.deepEqual(requests.map(r => r.max_tokens), input.expected);
    const declaredTokens = requests.reduce((sum, r) => sum + Number(r.max_tokens), 0);
    assert.equal(declaredTokens, input.expected.reduce((sum, n) => sum + n, 0));
    assert.equal(new Set(requests.map(r => r.request_id)).size, requests.length);
    // A new pause job in the same segment does not create additional physical drafts.
    owner?.advisory({ ...provisional(), job_id: 2 }); await settle();
    assert.equal(requests.length, input.expected.length);
    owner?.advisory({ iface: 'auditory-provisional/1', kind: 'boundary', body_id: BODY,
      session: SESSION, job_id: 2, speech_on: 99, t_observed: 100, clock: 'edge-mono', reason: 'closed' });
    await settle();
    assert.deepEqual(live.sleep?.snapshot().physiology, beforePhysiology, 'reading state must not tick its owner');
    assert.equal(live.sleep?.snapshot().night ?? null, null);
    assert.equal(live.sleep?.snapshot().v2?.episode ?? null, null);
    const hostAfter = live.host.snapshot();
    assert.equal(hostAfter.state, hostBefore.state); assert.equal(hostAfter.bodyMode, hostBefore.bodyMode);
    assert.equal(hostAfter.actualPending, false); assert.equal(hostAfter.logicalPending, false);
    assert.equal(live.perception.physicalPending(), false);
    assert.equal(sent.length, 0, 'neither provisional drafts nor closure dispatch an action');
    assert.deepEqual(journal(journalDirectory), beforeJournal, 'no perception, cue, cut or action record is appended');
    const limits = requests.map(r => r.max_tokens);
    await live.close(); bindings = undefined;
    owner?.advisory({ ...provisional(), job_id: 3, speech_on: 99.5 }); await settle();
    assert.equal(forbiddenRequests, 0); assert.equal(responseErrors.length, 0, String(responseErrors[0]));
    assert.deepEqual(requests.map(r => r.max_tokens), limits);
    assert.deepEqual(journal(journalDirectory).filter(row => row.name === PERCEPTUAL_JOURNAL_FILE),
      beforeJournal.filter(row => row.name === PERCEPTUAL_JOURNAL_FILE));
    return limits;
  } finally {
    try { await bindings?.close(); } finally { globalThis.fetch = originalFetch; }
  }
}

test('CP1 sends a settled, state-conditioned listening preference and retracts it without a foreground command', async t => {
  const root = mkdtempSync(join(tmpdir(), 'cp1-listening-floor-')), run = join(root, 'run');
  mkdirSync(run); t.diagnostic('RETAINED_SYNTHETIC_ROOT: ' + root);
  const base = cp1BodyFixtureConfig(root, run), original = auditoryConfig(base, undefined);
  const open = 'What are the signs of autumn?';
  const posts: Array<{ messages: Array<{role:string;content:string}> }> = [], hints: FirstReplyPreparationMessage[] = [];
  let release!: () => void, arrived!: () => void;
  const gate = new Promise<void>(done => { release = done; }), arrival = new Promise<void>(done => { arrived = done; });
  const server = createServer(async (req, res) => {
    const chunks: Buffer[] = []; for await (const chunk of req) chunks.push(Buffer.from(chunk));
    posts.push(JSON.parse(Buffer.concat(chunks).toString('utf8')));
    const content = JSON.stringify({stream_version:1,head:{version:6,z:[-4,-4,-4,-4,-4,-4,4],
      payloads:{SPEAK:{mode:'SAY',say:'This tempting candidate is not selected.'}}},tails:[]});
    res.writeHead(200,{'content-type':'text/event-stream'});
    res.write('data: '+JSON.stringify({choices:[{index:0,delta:{content},token_ids:[11,12],finish_reason:'stop'}]})+'\n\n');
    arrived(); await gate; res.end('data: [DONE]\n\n');
  });
  await new Promise<void>(done => server.listen(0,'127.0.0.1',done));
  t.after(async()=>{release();server.closeAllConnections();await new Promise<void>(done=>server.close(()=>done()));});
  const endpoint = 'http://127.0.0.1:'+String((server.address() as AddressInfo).port)+'/v1/chat/completions';
  const live = createCp1LocalBindings({...base, decisionWire:'first-clause-v1', http:{...base.http,endpoint},
    sleep:sleepConfig({pressure:.2,fatigue:.1}), auditoryPreparation:{...original,endpoint,firstReply:true,functionalFloor:true,
      branches:original.branches.map((b,i)=>i===0?{...b,firstReply:'auditory-only' as const}:b)}},
    {send:()=>assert.fail('provisional hearing is private'),sendFirstReply:message=>{hints.push(message);return 'handed_over';}});
  t.after(()=>live.close());
  const probe = live.perception.probe();
  assert.equal(live.perception.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:BODY,session:SESSION,seq:1,
    nonce:probe.nonce,clocks:{'edge-mono':100}}).outcome,'ADMITTED');
  live.auditoryPreparation!.advisory({...provisional(),text:open});
  await Promise.race([arrival,new Promise<never>((_,reject)=>setTimeout(()=>reject(new Error('missing synthetic draft')),2500).unref())]);
  assert.equal(hints.length,0); assert.equal(live.host.snapshot().actualPending,false);
  assert.equal(JSON.parse(posts[0]!.messages[2]!.content).sleep.pressure,.2);
  assert.equal(JSON.parse(posts[0]!.messages.at(-1)!.content).now.hearing.heard_so_far,open);
  assert.equal(JSON.parse(posts[0]!.messages.at(-1)!.content).provisional_hypothesis,undefined);
  release();
  const end=performance.now()+2500;while(!hints.length){assert(performance.now()<end);await settle();}
  const stance=hints[0]!;assert.equal(stance.kind,'first_reply_stance');assert.equal(stance.stance,'silent');
  assert.deepEqual(Object.keys(stance).sort(),['body_id','iface','job_id','kind','proposal','session','speech_on','stance','t_observed'].sort());
  live.auditoryPreparation!.advisory({...provisional(),job_id:2,text:'Correction.'});
  assert.deepEqual(hints.map(h=>h.kind),['first_reply_stance','drop_first_reply']);
  assert.equal(hints[1]!.proposal,stance.proposal);
});

test('CP1 real pressure changes actual draft width while conserving the 64-token envelope', async t => {
  await runCase(t, { mode: 'state', physiology: { pressure: 0, fatigue: 0 }, expected: [32, 32] });
  await runCase(t, { mode: 'state', physiology: { pressure: 1, fatigue: 0 }, expected: [64] });
});

test('CP1 uses P16 fatigue evidence and does not promote its unknown placeholder', async t => {
  await runCase(t, { mode: 'state', physiology: { pressure: 0, fatigue: 1 }, expected: [64] });
  await runCase(t, { mode: 'state', physiology: { pressure: 0, fatigue: null }, expected: [32, 32] });
});

test('CP1 moderate engineering pressure and fatigue retain two real requests', async t => {
  await runCase(t, { mode: 'state', physiology: { pressure: .2, fatigue: .2 }, expected: [32, 32] });
});

test('CP1 without a physiological owner has the same requests as uncertainty-only allocation', async t => {
  const missing = await runCase(t, { mode: 'state', expected: [32, 32] });
  const uncertainty = await runCase(t, { mode: 'uncertainty', expected: [32, 32] });
  assert.deepEqual(missing, uncertainty);
});

test('CP1 ignores a structural extra sleep clock and projects the original process-clock owner', async t => {
  let foreignReads = 0;
  await runCase(t, { mode: 'state', physiology: { pressure: 1, fatigue: 0 }, expected: [64],
    extraClock: () => { foreignReads++; throw new Error('FOREIGN_SLEEP_CLOCK_MUST_NOT_RUN'); } });
  assert.equal(foreignReads, 0);
});

test('CP1 branch-tree absent preserves legacy draft limits and preparation remains explicitly opt-in', async t => {
  await runCase(t, { physiology: { pressure: 1, fatigue: 1 }, expected: [64, 64] });
  await runCase(t, { physiology: { pressure: 1, fatigue: 1 }, auditoryOff: true, expected: [] });
});
