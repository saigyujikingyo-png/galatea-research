import assert from 'node:assert/strict';
import test from 'node:test';
import {mkdtempSync,mkdirSync} from 'node:fs';
import {join} from 'node:path';
import {tmpdir} from 'node:os';
import {generateKeySet} from '../src/anchored-codec.ts';
import {MODEL_ONLY_DECISION_POLICY} from '../src/cognitive-decision-policy.ts';
import {createCp1LocalBindings} from '../src/cp1-local-bindings.ts';
import type {Cp1LocalBindingsConfig} from '../src/cp1-local-bindings.ts';
import {STUDENT_TARGET} from '../src/corpus-teacher-types.ts';
import {createPerceptualDriver} from '../src/perceptual-driver.ts';
import {BODY_SUMMARY_UNITS} from '../src/edge-body-summary.ts';
import type {EffectorCommand} from '../src/edge-percept-contract.ts';

test('actual CP1 starts unknown, installs measured Body and sends original sleep/wake packets without model or media',async t=>{
 const root=mkdtempSync(join(tmpdir(),'cp1-body-')),runDirectory=join(root,'run');mkdirSync(runDirectory);
 const oldFetch=globalThis.fetch;let calls=0;globalThis.fetch=(()=>{calls++;throw new Error('NO_NETWORK');}) as typeof fetch;
 t.after(()=>{globalThis.fetch=oldFetch;});
  const config: Cp1LocalBindingsConfig = { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 2 },
    identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
    perception: { journalId: 'synthetic-journal', body: { body_id: 'synthetic-body', label: 'Synthetic' } }, disclosure: 'BOUND_ROUTE',
    expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted',
      maxRequestBytes: 32768, maxTokens: 256, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(root, 'MUST_NOT_EXECUTE'), assetRoot: join(root, 'MUST_NOT_READ'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 2, hourly: 2, daily: 2 }, timeoutMs: 5000, maxInputTokens: 8192,
    decision: { parameters: MODEL_ONLY_DECISION_POLICY, seed: 11, initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } },
    observationVersion: 'V2' };

 const source={sourceId:'edge-intero:synthetic',bootId:'synthetic-boot',collectorInstance:'10:20',defs:'intero-summary/0.2' as const};
 const channel={id:'cpu_load',unit:'fraction',calibrationVersion:'synthetic/1',low:0,high:1,fastTauMs:1000,slowTauMs:10000,maxAgeMs:60000};
 const sent:EffectorCommand[]=[];
 const bindings=createCp1LocalBindings({...config,perception:{...config.perception,
   interoception:{clock:'edge-mono',source,windowMs:30000,maxReportDelayMs:1000,channels:[channel]}},
   body:{choiceChannelId:channel.id,inputs:[{channelId:channel.id,direction:'increasing'}],
    profile:{refillPerSecond:.02,channels:[{id:channel.id,workCostPerSecond:.08,
      fast:{formationPerSecond:.06,recoveryPerSecond:.04,recoveryCost:0},
      slow:{formationPerSecond:.006,recoveryPerSecond:.004,recoveryCost:0}}]},
    initial:{reserve:.9,channels:[{id:channel.id,fast:0,slow:0}]},numerics:{absoluteTolerance:1e-7,maxStepSeconds:1}}},
   {send:c=>{sent.push(c);return 'handed_over';}});
 const driver=createPerceptualDriver(bindings);t.after(()=>driver.close());
 assert.equal(bindings.perception.bodyState!().owner.snapshot().channels[0]!.validity,'UNKNOWN');
 const probe=driver.probe();assert.equal(driver.receive({iface:'edge-perception/0.3',kind:'link_echo',body_id:'synthetic-body',
  session:'s',seq:1,nonce:probe.nonce,clocks:{'edge-mono':100}}).outcome,'ADMITTED');
 const values=Object.fromEntries(Object.keys(BODY_SUMMARY_UNITS).map(k=>[k,{unknown:'unsupported'}]));
 values.cpu_load={value:.3,n:30} as never;
 assert.equal(driver.receive({iface:'edge-perception/0.4',kind:'body_summary',body_id:'synthetic-body',session:'s',seq:2,
  clock:'edge-mono',t_start:70,t_end:100,t_reported:100,collector:'edge-intero/0.2; intero-summary/0.2',source,values,unreadable_limits:[]}).outcome,'ADMITTED');
 const sleep=bindings.host.enterNormalSleep();assert.equal(sleep.kind,'SLEEPING');assert.equal(sleep.bodyControl.status,'handed_over');
 const wake=bindings.host.wakeFromSleep();assert.equal(wake.kind,'AWAKE');assert.equal(wake.bodyControl.status,'handed_over');
 assert.deepEqual(sent.map(x=>x.kind==='body_control'?x.control.mode:x.kind),['NORMAL_SLEEP','AWAKE_IDLE']);
 assert.equal(calls,0);await driver.idle();assert.equal(calls,0);
});
