import {join} from 'node:path';
import {generateKeySet} from '../../src/anchored-codec.ts';
import {MODEL_ONLY_DECISION_POLICY} from '../../src/cognitive-decision-policy.ts';
import {STUDENT_TARGET} from '../../src/corpus-teacher-types.ts';
import type {Cp1LocalBindingsConfig} from '../../src/cp1-local-bindings.ts';
export function cp1BodyFixtureConfig(root:string,runDirectory:string){
  const config: Cp1LocalBindingsConfig = { mode: 'create', run: null, runDirectory,
    authority: { mode: 'create', directory: join(root, 'authority'), authorityId: 'synthetic-authority', custodyDomain: 'synthetic-custody' },
    vault: { vaultId: 'synthetic-vault', identity: 'synthetic-instance', storageDomain: 'synthetic-storage', keys: generateKeySet(), maxCalls: 4, schemaVersion: 3 },
    identity: { tenantId: 'synthetic-tenant', subjectId: 'synthetic-subject', personaId: 'synthetic-persona', relationshipId: 'synthetic-relationship' },
    contact: { publicOrigin: 'https://synthetic.invalid', routeLease: 'synthetic-route',
      sender: { id: 'synthetic-sender', displayName: 'Synthetic' }, channel: { id: 'synthetic-channel', displayName: 'Synthetic' } },
    perception: { journalId: 'synthetic-journal', body: { body_id: 'synthetic-body', label: 'Synthetic' } }, disclosure: 'BOUND_ROUTE',
    expectedModel: { repository: STUDENT_TARGET.repo, revision: STUDENT_TARGET.revision },
    http: { endpoint: 'https://synthetic.invalid/v1/chat/completions', protocol: 'openai-chat-completions', model: 'synthetic-uncontacted',
      maxRequestBytes: 32768, maxTokens: 256, requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1', thinking: 'off', temperature: .6, topP: .95 } },
    tokenizer: { pythonPath: join(root, 'MUST_NOT_EXECUTE'), assetRoot: join(root, 'MUST_NOT_READ'),
      runtime: { python: 'synthetic', tokenizers: 'synthetic', jinja2: 'synthetic', markupsafe: 'synthetic' } },
    memory: { minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, limits: { total: 4, hourly: 4, daily: 4 }, timeoutMs: 5000, maxInputTokens: 8192,
    decision: { parameters: {...MODEL_ONLY_DECISION_POLICY,selection:'top'}, seed: 11, initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5, verbosity: .5, riskAversion: .5 } },
    observationVersion: 'V2' };

 const source={sourceId:'edge-intero:synthetic',bootId:'synthetic-boot',collectorInstance:'10:20',defs:'intero-summary/0.2' as const};
 const channel={id:'cpu_load',unit:'fraction',calibrationVersion:'synthetic/1',low:0,high:1,fastTauMs:1000,slowTauMs:10000,maxAgeMs:60000};
 return {...config,perception:{...config.perception,interoception:{clock:'edge-mono',source,windowMs:30000,maxReportDelayMs:1000,channels:[channel]}},
 body:{choiceChannelId:channel.id,inputs:[{channelId:channel.id,direction:'increasing' as const}],
 profile:{refillPerSecond:.02,channels:[{id:channel.id,workCostPerSecond:.08,fast:{formationPerSecond:.06,recoveryPerSecond:.04,recoveryCost:0},slow:{formationPerSecond:.006,recoveryPerSecond:.004,recoveryCost:0}}]},
 initial:{reserve:.9,channels:[{id:channel.id,fast:0,slow:0}]},numerics:{absoluteTolerance:1e-7,maxStepSeconds:1}}};
}
