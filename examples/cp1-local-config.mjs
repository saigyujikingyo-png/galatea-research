// Operator-selected trusted module for:
//   node scripts/perceptual-stdio.ts --config <absolute-path-to-this-local-module.mjs>
// Copy this template outside the checkout/OneDrive and change BOTH imports below
// to the frozen checkout's absolute file: URLs. Keep the completed module out of Git.
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import { FIXED_DECISION_POLICY, MODEL_ONLY_DECISION_POLICY } from '../src/cognitive-decision-policy.ts';

// CP1 candidate: choose the highest eligible adjusted score; use one seeded draw
// only for exact ties. This is independent of requestRecipe sampling. Temperature
// now describes the retained softmax reference, not TOP execution probabilities.
// The generic model-only baseline remains sampled at 1. Actual response quality
// needs a new owner rehearsal on new inputs.
export const CP1_DECISION_POLICY = Object.freeze({ ...MODEL_ONLY_DECISION_POLICY, temperatureBase: 0.7, selection: 'top' });
// Explicit learned-affect recipe. Paired neutral comparisons use these SAME
// parameters, candidate scores, mask, utilities and seed, with modulation=.5.
export const CP1_NETWORK_DECISION_POLICY = Object.freeze({ ...FIXED_DECISION_POLICY,
  temperatureBase: 0.7, temperatureSlope: 0, selection: 'top' });

// Replace this function with your existing local custody/config loader. No edge
// message selects this loader or supplies paths, keys, grants, policy or selection.
// Never generate RAM-only keys here: securely persist the original KeySet BEFORE
// create, retain its independent authority, then supply the SAME keys for open.
// This template deliberately cannot start until the operator fills these inputs.
async function loadPrivateInputs() {
  throw new Error('CP1_PRIVATE_INPUTS_REQUIRED');
  // Return:
  // {
  //   mode: 'create' | 'open', authorityMode: 'create' | 'open',
  //   callBudgetProfile?: 'cp1-30m-120-v1', // explicit NEW 120-call vault; same profile on open
  //   runDirectory: <existing canonical external directory>,
  //   authorityDirectory: <independent external directory, outside runDirectory>,
  //   authorityId, custodyDomain, vaultId, vaultIdentity, storageDomain,
  //   keys: <original KeySet: version=2, keyEpoch, 32-byte storageDEK and ingressKey>,
  //   identity: { tenantId, subjectId, personaId, relationshipId },
  //   run: null for create; for open the complete saved START.run ticket
  //     from this base-only instance (artifactId must be null),
  //   contact: { publicOrigin: <https origin>, sender: { id, displayName },
  //     channel: { id, displayName }, routeLease: <explicit local route lease> },
  //   perception: { journalId, body: { body_id, label },
  //     affectEvents?: { mode: 'record' } },
  //   affect?: { mode: 'off' } | { mode: 'network' | 'network-n2', manifestPath, weightsPath, weightsSha256 },
  //     // Enable only the accepted, frozen learned artifact. Off/absent retains
  //     // CP1_DECISION_POLICY. Record-only collection keeps all modulation=.5.
  //   decisionWire?: 'compact-v6', // opt-in only; omission retains the original V5
  //   promptLayout?: 'stable-prefix', // opt-in only; retain original roles and content
  //   voiceModulation?: { version: 'affect-voice-v1', ttlMs: 1000 }, // optional n2 engineering readout
  //   situated?: { version: 'situated-v1', channels: { voice: true, text: false },
  //     declared: <trusted local declaration lines; never commit their content> },
  //   endpoint: <owner's full private HTTPS or HTTP loopback /v1/chat/completions URL>,
  //   servedModelName: <owner's exact OpenAI API model alias; not the weight repository>,
  //   requestRecipe: { kind: 'nemotron-3.5-vllm-text-v1',
  //     thinking: 'off' | 'medium' | 'high', temperature, topP },
  //   pythonPath: <absolute installed Python executable>,
  //   assetRoot: <absolute directory containing pinned tokenizer.json and chat_template.jinja>,
  //   apiKey?: <optional RAM-only secret returned by existing custody>
  // }
}

export async function createBindings({ send, sendVoiceModulation, sendSpeechPreparation }) {
  const p = await loadPrivateInputs();
  const longSession = p.callBudgetProfile === 'cp1-30m-120-v1';
  const maxCalls = longSession ? 120 : 32;
  return createCp1LocalBindings({
    mode: p.mode, run: p.run, runDirectory: p.runDirectory,
    authority: { mode: p.authorityMode, directory: p.authorityDirectory,
      authorityId: p.authorityId, custodyDomain: p.custodyDomain },
    vault: { vaultId: p.vaultId, identity: p.vaultIdentity, storageDomain: p.storageDomain,
      keys: p.keys, schemaVersion: 3, maxCalls,
      ...(p.callBudgetProfile === undefined ? {} : { callBudgetProfile: p.callBudgetProfile }),
      ...(longSession ? { storageProfile: 'blocks-br4-safety-br4-v1' } : {}) },
    identity: p.identity, contact: p.contact, perception: p.perception,
    // Explicit local disclosure to this original bound route. No default grant,
    // session/probe/JSON command can create this permission. No server is started.
    disclosure: 'BOUND_ROUTE',
    expectedModel: { repository: 'nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4',
      revision: 'da5b2650a835292c678994a1fa3fb653250fb508' },
    http: { endpoint: p.endpoint, protocol: 'openai-chat-completions',
      model: p.servedModelName,
      responseProfile: 'vllm-0.31-final-v1', requestRecipe: p.requestRecipe,
      maxRequestBytes: 131072, maxResponseBytes: 65536, maxFinalBytes: 16384, maxTokens: 4096 },
    ...(p.apiKey === undefined ? {} : { apiKey: p.apiKey }),
    tokenizer: { pythonPath: p.pythonPath, assetRoot: p.assetRoot,
      // Laptop package metadata checked by Root; not Spark's tokenizers 0.22.2.
      // Original counter verifies versions and both pinned asset hashes at use.
      runtime: { python: '3.12.14', tokenizers: '0.22.1', jinja2: '3.1.6', markupsafe: '3.0.3' } },
    memory: { minimumAvailableBytes: 1024 * 1024 * 1024, maxSampleAgeMs: 1000 },
    // Freeze these explicit example budgets/deadline before the owner's window.
    // Default stays32; the explicit new profile selects120 plus packed block storage.
    // READ/THINK continuation consumes another call; legal SILENT/REST consume too.
    // Reopen never refunds spend or upgrades an old32 vault. The profile name is
    // a workload label, not a 30-minute timer or a guaranteed duration.
    limits: { total: maxCalls, hourly: maxCalls, daily: maxCalls }, timeoutMs: 120000, maxInputTokens: 16384,
    // Metadata-only opt-in records TOP, exact ties and null draw for unique maxima.
    observationVersion: 'V2',
    ...(p.decisionWire === undefined ? {} : { decisionWire: p.decisionWire }),
    ...(p.promptLayout === undefined ? {} : { promptLayout: p.promptLayout }),
    ...(p.voiceModulation === undefined ? {} : { voiceModulation: p.voiceModulation }),
    // Default off; only first-clause-v1 with the dedicated volatile edge transport may prepare a future SAY.
    ...(p.speechPreparation === undefined ? {} : { speechPreparation: p.speechPreparation }),
    ...(p.situated === undefined ? {} : { situated: p.situated }),
    decision: { parameters: p.affect?.mode === 'network' || p.affect?.mode === 'network-n2'
        ? CP1_NETWORK_DECISION_POLICY : CP1_DECISION_POLICY,
      ...(p.affect === undefined ? {} : { affect: p.affect }), seed: 1, initiative: false,
      modulation: { explorationTemperature: .5, proactiveThreshold: .5, restBias: .5,
        verbosity: .5, riskAversion: .5 } },
  }, { send, ...(sendVoiceModulation === undefined ? {} : { sendVoiceModulation }),
    ...(sendSpeechPreparation === undefined ? {} : { sendSpeechPreparation }) });
}

// Fill the private endpoint, pinned assetRoot and owner-confirmed thinking/sampling
// recipe before use. Remote plain HTTP is
// refused: only HTTPS or an existing 127.0.0.1/[::1] HTTP entry is allowed.
// Supply the complete /v1/chat/completions URL: the Raw port does not append it.
// expectedModel pins the expected official weights; servedModelName is only the
// service alias. START.model records both with EXPECTED_NOT_BACKEND_VERIFIED.
// Expected service plan (not verified by this module): official factory NVFP4,
// TP2, cache on, chunked on, mnbt16384, util .70, R3, NCCL Ring-Simple, no LoRA.
// No tokenizer/model/device/network call occurs on construct -> probe -> close.
// Set TEMP/TMP/TMPDIR to an external local runtime directory before launching.
// The default synchronous counter retains its 15s deadline and 192 misses.
// The explicit 120-call profile uses one lazily started Python tokenizer with
// 1081 uncached counts per process and the same exact render, pinned assets and
// 15s count deadline. Close awaits that owned child; probe never starts it.
// This tokenizer cap is process-local, distinct from the vault's durable calls.
// No failed counter is restarted or replaced. Native tokens quota is
// still NO_NATIVE_TOKEN_QUOTA; provider usage remains explicitly unverified.
//
// Retain runDirectory/cp1-observations-<process UUID>.ndjson privately. START.run
// contains {id,generation,consentRevision,runtimeEpoch,artifactId}; save that entire
// ticket in existing local custody and supply it as p.run when explicitly opening
// this same vault/journal. Native Store boot advances runtimeEpoch: open validates
// the original scope/identity/generation/consent and an older, base-only ticket,
// then obtains a NEW current base-only ticket through original Store.beginRun.
// It never restores an old handle or silently drops an artifact-backed model.
// START.priorRun records the supplied old ticket (null on create); START.run is
// the new ticket to retain for the next explicit open. Budget/once/journal persist.
// START is engineering metadata, not a new authority or permission to replay work.
// If CP1_OBSERVATIONS_INCOMPLETE appears on stderr, the log is incomplete; logging
// failure never retries an action. Keep the failed file and original once state.
// Original down commands/edge receipts are in runDirectory/journal/perceptual.sqlite.
// Host boundary timestamps, stdout queue handover and TTS completion do not prove
// audible playback. Measure first playback on the edge with original action/nonce
// and clock evidence. UNKNOWN commands are never replayed on reopening.
