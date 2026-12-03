import { AssertionError } from 'node:assert';
import assert from 'node:assert/strict';
import type { Epoch, Proposal, SourceRef } from './contracts.ts';
import { createLinuxMemoryHybridHost } from './linux-memory-hybrid-host.ts';
import type { LinuxMemoryHybridHostConfig } from './linux-memory-hybrid-host.ts';
import { HYBRID_PROTOCOL, profileDigest } from './hybrid-profile.ts';
import type { HybridBinding, HybridProfile } from './hybrid-profile.ts';
import { MemoryStore } from './store.ts';
import { CoreError } from './validation.ts';

// Synthetic A→B→A continuity over the frozen rebindSource contract: two events in one native
// RAM MemoryStore, and an injected
// fetch that never opens a socket. Prints one final summary only: no text, IDs, paths or replies.
// The approving hooks and /proc sample are synthetic fixtures, not a permission source; this is
// not Spark, model, deployment or authentication evidence.
const who = { tenantId:'synthetic-continuous-demo', subjectId:'synthetic-user', personaId:'test', relationshipId:'continuous' };
const hash = 'a'.repeat(64);
const proposal:Proposal = { kind:'claim', statement:'SYNTHETIC continuous memory', basis:'self_report', validFrom:null, validTo:null };
const profile:HybridProfile = { version:1, profileId:'synthetic/continuous',
  model:{ id:'synthetic/model', revision:'a'.repeat(40), sha256:hash, precision:'synthetic/fp32' },
  tokenizer:{ id:'synthetic/tokenizer', revision:hash, sha256:hash }, processor:{ id:'synthetic/processor', revision:hash, sha256:hash },
  chatTemplateSha256:hash, adapterSha256:null, routerAuxSha256:null,
  runtime:{ id:'synthetic/runtime', buildSha256:hash, kernelSha256:hash, cacheLayoutSha256:hash, topologySha256:hash },
  modelModalities:['text'], stateFamilies:['attention-kv','ssm','convolution','position-prefix'], protocol:HYBRID_PROTOCOL };
const reply = ():Response => new Response(JSON.stringify({ choices:[{ index:0, finish_reason:'stop',
  message:{ role:'assistant', content:JSON.stringify(proposal), annotations:null } }] }), { headers:{ 'content-type':'application/json' } });
type Gate = Parameters<LinuxMemoryHybridHostConfig['validateCurrent']>[0];

async function run() {
  const store = new MemoryStore(':memory:', { schemaVersion:2, clock:{ wall:() => 100_000, monotonic:() => 0 } });
  let closeHost = ():void => undefined;
  try {
    const scope = store.ensureScope(who);
    const epoch:Epoch = { id:scope.id, generation:scope.generation, consentRevision:scope.consentRevision };
    const event = (label:string):SourceRef => {
      const { id, revision } = store.acceptEvent(scope, { source:'synthetic-continuous-demo', eventKey:label, evidence:{
        speakerId:who.subjectId, speakerRole:'subject', mode:'self_report', selectedText:`SYNTHETIC continuous input ${label}`, occurredAt:null } });
      return { id, revision };
    };
    const a = event('A'), gates:Gate[] = [];
    const binding:HybridBinding = { namespace:{ ...who }, scopeId:scope.id, generation:scope.generation,
      consentRevision:scope.consentRevision, runtimeEpoch:scope.runtimeEpoch, permissionEpoch:0, sessionId:'synthetic/continuous-session',
      purpose:'memory-proposal', evaluationGroup:'synthetic/continuous-demo', sourceRefs:[a] };
    let http = 0;
    const host = createLinuxMemoryHybridHost({
      http:{ endpoint:'http://127.0.0.1:1/synthetic', model:'synthetic/model', protocol:'openai-chat-completions', responseProfile:'vllm-0.31-final-v1' },
      profile, binding, memory:{ minimumAvailableBytes:1024, maxSampleAgeMs:100 }, pollIntervalMs:60_000, timeoutMs:1000,
      validateCurrent:context => { gates.push(context); return true; }, validateBeforeSend:() => true,
    }, { platform:'linux', clock:() => 1, readMeminfo:() => 'MemTotal: 16 kB\nMemAvailable: 8 kB\n',
      fetch:async () => { http++; return reply(); } });
    closeHost = () => host.close();
    const b = event('B'); // An ordinary second event, accepted after the owner exists.
    assert.equal(store.scope(scope.id).runtimeEpoch, scope.runtimeEpoch, 'ORDINARY_EVENT_KEEPS_RUNTIME');
    const input = (sourceRef:SourceRef) => ({ store, epoch, sourceRef });
    const rebind = (sourceRef:SourceRef) => {
      const result = host.rebindSource({ sourceRef });
      assert.deepEqual(gates[gates.length - 1], { profileDigest:profileDigest(profile), binding:{ ...binding, sourceRefs:[sourceRef] }, phase:'dispatch' },
        'REBIND_GATE_KEEPS_FIXED_EPOCHS');
      return result;
    };
    const receiptA = await host.extractSelected(input(a));
    const rebinds = [rebind(b)];
    const receiptB = await host.extractSelected(input(b));
    rebinds.push(rebind(a));
    const beforeReplay = http;
    assert.deepEqual(await host.extractSelected(input(a)), receiptA, 'A_DURABLE_RECEIPT');
    const replayHttp = http - beforeReplay;
    rebinds.push(rebind(a));
    assert.deepEqual(rebinds, ['REBOUND', 'REBOUND', 'UNCHANGED'], 'REBIND_RESULTS');
    assert.equal(http, 2, 'SYNTHETIC_HTTP_COUNT'); assert.equal(replayHttp, 0, 'A_REPLAY_WITHOUT_HTTP');
    assert.notEqual(receiptA.id, receiptB.id, 'DISTINCT_RECEIPTS');
    assert.deepEqual(store.read(scope, { id:receiptA.id, revision:1 })?.sourceRefs, [a], 'A_RECEIPT_SOURCE');
    assert.deepEqual(store.read(scope, { id:receiptB.id, revision:1 })?.sourceRefs, [b], 'B_RECEIPT_SOURCE');
    host.close(); await new Promise<void>(resolve => setImmediate(resolve));
    assert.equal(host.snapshot().fenceReceipt?.epoch, 3, 'TWO_SESSION_REBINDS_THEN_CLOSE');
    return { rebinds, http, replayHttp };
  } finally { closeHost(); store.close(); }
}

async function main():Promise<void> {
  let outcome:Awaited<ReturnType<typeof run>> | undefined, failure:string | undefined;
  try { outcome = await run(); }
  catch (error) {
    // Labels only: never an evidence body, reply, ID or path.
    failure = error instanceof CoreError ? error.code : error instanceof AssertionError ? error.message
      : error instanceof Error ? error.name : 'UNKNOWN_FAILURE';
  }
  if (outcome === undefined) process.exitCode = 1;
  console.log(JSON.stringify({ status:outcome === undefined ? 'CONTINUOUS_REBIND_SYNTHETIC_FAIL' : 'CONTINUOUS_REBIND_SYNTHETIC_PASS',
    ...(failure === undefined ? {} : { failure }),
    ...(outcome === undefined ? {} : { sequence:'A>B>A', rebinds:outcome.rebinds,
      counts:{ events:2, receipts:2, syntheticHttpRequests:outcome.http, replayAdditionalHttp:outcome.replayHttp } }),
    store:'NATIVE_MEMORY_STORE_SCHEMA2_RAM', memorySample:'SYNTHETIC', externalNetwork:0, realModelCalls:0,
    spark:'NOT_RUN', modelQuality:'NOT_EVALUATED', productionData:false }, null, 2));
}
void main();
