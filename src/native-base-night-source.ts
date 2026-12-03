/** Thin current-self adapter for one admitted immutable base vLLM window.
 * The trusted window owner supplies actual argv/container/model proofs and the local
 * rank-controller liveness fence. Only the original engine wait-pause proves drain.
 * No weight switch, training, new process, retry, persistent state or Raw wrapper. */
import type { NativeNightSource } from './native-night-owner.ts';
import type { NightOwnerStage, NightPreSleepCopy } from './night-consolidation.ts';
import type { RawTextHttpConfig, RawTextPort } from './raw-text-http.ts';
import { resolveRawTextHttpConfig } from './raw-text-http.ts';
import { traceDigest } from './memory-trace.ts';
import { canonical, copyJson, digest, fields, integer, list, text } from './wf1-json.ts';

export type NativeBaseNightIdentity = Readonly<{ pid: number; birthTicks: string }>;
export type NativeBaseNightProof = Readonly<{
  schema: 'base-window-v1'; windowId: string; deadlineMs: number;
  /** Container API process identity, distinct from host Docker/rank-controller PIDs. */
  api: NativeBaseNightIdentity;
  /** Original rank controller on this Core host (B); not the total window controller on A. */
  controller: NativeBaseNightIdentity;
  ranks: readonly Readonly<{ rank: 0 | 1; cid: string; hostPid: number; birthTicks: string;
    effectiveArgvSha256: string; imageSha256: string; loaderSha256: string; weightsManifestSha256: string }>[];
  middlewareSha256: string; proofReceiptSha256: string;
  servedModelName: string; requestRecipeSha256: string;
  artifactId: null; lora: false; weightUpdates: false;
}>;
export type NativeBaseNightSourceConfig = Readonly<{
  proof: NativeBaseNightProof; rawText: RawTextPort; rawConfig: RawTextHttpConfig;
  /** Actual original local rank-controller PID/birth/deadline/revocation fence.
   * A health response, served name, or a constant true is not this ownership proof. */
  current(): boolean;
  timeoutMs: number;
  /** Standard HTTP transport override for isolated protocol tests only. */
  fetch?: typeof globalThis.fetch;
}>;
function requireValue(value: unknown, code: string): asserts value { if (!value) throw new Error(code); }
function frozen<T>(value: T): T {
  if (value !== null && typeof value === 'object') { for (const child of Object.values(value)) frozen(child); Object.freeze(value); }
  return value;
}
function identity(value: unknown): NativeBaseNightIdentity {
  const r = fields(value, ['pid', 'birthTicks']), ticks = text(r.birthTicks, 32);
  requireValue(/^[0-9]+$/.test(ticks), 'NATIVE_BASE_IDENTITY');
  return { pid: integer(r.pid, 1), birthTicks: ticks };
}
function capture(value: unknown): NativeBaseNightProof {
  const p = fields(copyJson(value), ['schema', 'windowId', 'deadlineMs', 'api', 'controller', 'ranks',
    'middlewareSha256', 'proofReceiptSha256', 'servedModelName', 'requestRecipeSha256', 'artifactId', 'lora', 'weightUpdates']);
  requireValue(p.schema === 'base-window-v1' && p.artifactId === null && p.lora === false && p.weightUpdates === false, 'NATIVE_BASE_IMMUTABLE');
  const windowId = text(p.windowId, 96); requireValue(/^[a-z0-9][a-z0-9-]{0,95}$/.test(windowId), 'NATIVE_BASE_WINDOW');
  const ranks = list(p.ranks, 2).map(value => {
    const r = fields(value, ['rank', 'cid', 'hostPid', 'birthTicks', 'effectiveArgvSha256', 'imageSha256', 'loaderSha256', 'weightsManifestSha256']);
    const host = identity({ pid: r.hostPid, birthTicks: r.birthTicks });
    return { rank: integer(r.rank, 0, 1) as 0 | 1, cid: digest(r.cid), hostPid: host.pid, birthTicks: host.birthTicks,
      effectiveArgvSha256: digest(r.effectiveArgvSha256), imageSha256: digest(r.imageSha256),
      loaderSha256: digest(r.loaderSha256), weightsManifestSha256: digest(r.weightsManifestSha256) };
  });
  requireValue(ranks.length === 2 && ranks[0]!.rank === 0 && ranks[1]!.rank === 1 && ranks[0]!.cid !== ranks[1]!.cid, 'NATIVE_BASE_RANKS');
  return frozen({ schema: 'base-window-v1', windowId, deadlineMs: integer(p.deadlineMs, 1), api: identity(p.api), controller: identity(p.controller), ranks,
    middlewareSha256: digest(p.middlewareSha256), proofReceiptSha256: digest(p.proofReceiptSha256),
    servedModelName: text(p.servedModelName, 256), requestRecipeSha256: digest(p.requestRecipeSha256), artifactId: null, lora: false, weightUpdates: false });
}
type Operation = 'state' | 'pause' | 'resume';
type LifecycleReceipt = Readonly<{ version: 1; identity: NativeBaseNightIdentity & Readonly<{ windowId: string }>;
  generation: number; operation: Operation; paused: boolean }>;
type Settled = Awaited<NightOwnerStage<unknown>['settled']>;

export function createNativeBaseNightSource(config: NativeBaseNightSourceConfig): Readonly<{ referenceVersionDigest: string; source: NativeNightSource }> {
  const proof = capture(config.proof), referenceVersionDigest = traceDigest(proof);
  const rawConfig = resolveRawTextHttpConfig(config.rawConfig), http = rawConfig;
  requireValue(rawConfig.requestRecipe !== undefined && http.model === proof.servedModelName
    && traceDigest(rawConfig.requestRecipe) === proof.requestRecipeSha256, 'NATIVE_BASE_RECIPE');
  const origin = new URL(http.endpoint).origin, timeoutMs = integer(config.timeoutMs, 1, 120000);
  const transport = config.fetch ?? globalThis.fetch, current = config.current.bind(config), rawText = config.rawText;
  let failed = false, cancelled = false, started = false, bound = false, generation: number | null = null;
  let pinned: NightPreSleepCopy | null = null, settling: Promise<Settled> | null = null, lightOperation: string | null = null;
  function owned(): boolean {
    if (failed) return false;
    try { if (Date.now() < proof.deadlineMs && current() === true) return true; } catch { /* UNKNOWN stays fenced. */ }
    failed = true; return false;
  }
  function live(): void { requireValue(owned(), 'NATIVE_BASE_OWNER_UNAVAILABLE'); }
  async function lifecycle(operation: Operation): Promise<LifecycleReceipt> {
    live();
    const controller = new AbortController(); let timer: ReturnType<typeof setTimeout> | undefined;
    const request = async () => {
      const response = await transport(origin + '/galatea/subject/' + operation, {
        method: operation === 'state' ? 'GET' : 'POST', redirect: 'error', signal: controller.signal });
      requireValue(response.status === 200 && response.body !== null, 'NATIVE_BASE_LIFECYCLE_UNKNOWN');
      const reader = response.body.getReader(), chunks: Uint8Array[] = []; let size = 0;
      try { for (;;) { const part = await reader.read(); if (part.done) break;
        size += part.value.length; requireValue(size <= 8192, 'NATIVE_BASE_LIFECYCLE_BYTES'); chunks.push(part.value); } }
      finally { reader.releaseLock(); }
      const r = fields(JSON.parse(Buffer.concat(chunks).toString('utf8')), ['version', 'identity', 'generation', 'operation', 'paused']);
      const received = fields(r.identity, ['windowId', 'pid', 'birthTicks']);
      requireValue(r.version === 1 && r.operation === operation && received.windowId === proof.windowId
        && canonical(identity({ pid: received.pid, birthTicks: received.birthTicks })) === canonical(proof.api)
        && typeof r.paused === 'boolean', 'NATIVE_BASE_LIFECYCLE_IDENTITY');
      const next = integer(r.generation, 0);
      requireValue(generation === null ? operation === 'state' : next === generation + (operation === 'state' ? 0 : 1), 'NATIVE_BASE_LIFECYCLE_GENERATION');
      requireValue(operation === 'state' || r.paused === (operation === 'pause'), 'NATIVE_BASE_LIFECYCLE_STATE');
      live(); generation = next;
      return frozen({ version: 1 as const, identity: { windowId: proof.windowId, ...proof.api }, generation: next, operation, paused: r.paused });
    };
    try {
      return await Promise.race([request(), new Promise<never>((_, reject) => {
        timer = setTimeout(() => { controller.abort(); reject(new Error('NATIVE_BASE_LIFECYCLE_UNKNOWN')); }, Math.min(timeoutMs, proof.deadlineMs - Date.now()));
      })]);
    } catch (error) { failed = true; controller.abort(); throw error; }
    finally { if (timer !== undefined) clearTimeout(timer); }
  }
  async function drain(operationId: string, initialize = false): Promise<Settled> {
    if (initialize) { const initial = await lifecycle('state'); requireValue(!initial.paused, 'NATIVE_BASE_ALREADY_PAUSED'); }
    // A native Raw EOF or result never substitutes for this independent engine wait.
    const paused = await lifecycle('pause'), resumed = await lifecycle('resume');
    return frozen({ operationId, status: 'PHYSICALLY_SETTLED', receiptDigest: traceDigest({ proof: referenceVersionDigest, paused, resumed }) });
  }
  const source: NativeNightSource = Object.freeze({
    freezeCurrent(input) {
      requireValue(!started && input.run.artifactId === null && input.referenceDigest === referenceVersionDigest, 'NATIVE_BASE_FREEZE_ONCE');
      started = true; live();
      const operationId = 'base-freeze-' + traceDigest([input.run, input.requestId, referenceVersionDigest]).slice(0, 48);
      const settled = Promise.resolve().then(() => drain(operationId, true));
      const result = settled.then(receipt => {
        requireValue(!cancelled, 'NATIVE_BASE_CANCELLED'); live();
        pinned = frozen({ kind: 'PRE_SLEEP_SELF_COPY', referenceDigest: referenceVersionDigest,
          snapshotDigest: traceDigest({ proof, generation }), receiptDigest: receipt.receiptDigest });
        return frozen({ operationId, referenceDigest: referenceVersionDigest, value: pinned });
      });
      return Object.freeze({ operationId, result, settled, cancel() { cancelled = true; } });
    },
    bind(reference) {
      requireValue(!bound && pinned !== null && canonical(reference) === canonical(pinned) && !cancelled, 'NATIVE_BASE_BINDING'); live(); bound = true;
      return Object.freeze({ reference: pinned, rawText, rawConfig, current: () => !cancelled && owned(),
        settled(operationId) {
          text(operationId, 256);
          requireValue(lightOperation === null || lightOperation === operationId, 'NATIVE_BASE_LIGHT_ONCE'); lightOperation = operationId;
          // Re-reading this operation returns its original Promise, never another HTTP attempt.
          settling ??= Promise.resolve().then(() => drain(operationId)); return settling;
        },
        cancel(operationId) {
          text(operationId, 256); requireValue(lightOperation === null || lightOperation === operationId, 'NATIVE_BASE_LIGHT_ONCE');
          lightOperation = operationId; cancelled = true;
          // The original native owner aborts its Raw request. Keep the independent
          // wait-pause possible; cancellation or client EOF is not physical settlement.
        },
      });
    },
  });
  return Object.freeze({ referenceVersionDigest, source });
}
