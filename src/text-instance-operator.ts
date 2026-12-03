import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import { createOwnedRawTextHttpPort, createRawTextHttpPort, createRawTextHttpPortWithDiagnostics, resolveRawTextHttpConfig } from './raw-text-http.ts';
import type { OwnedRawTextTransport, RawTextPort, RawTextHttpConfig, RawTextRequestRecipe, RawTextResponseProfile } from './raw-text-http.ts';
import { launchTextInstance } from './text-instance-launcher.ts';
import type { TextInstance, TextInstanceConfig } from './text-instance-launcher.ts';
import { bindCognitiveCycleHttpBudget } from './cognitive-cycle-runtime.ts';
import type { CognitiveCycleSetupConfig } from './cognitive-cycle-runtime.ts';

export const TEXT_INSTANCE_MODEL_BASELINE = 'nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4';
export type TextInstanceAdapterDeclaration = Readonly<{ kind: 'unknown' | 'none' }> |
  Readonly<{ kind: 'declared'; sha256: string }>;
export type TextInstancePrecisionDeclaration = 'unknown' | 'auto' | 'float16' | 'bfloat16' | 'float32' |
  'fp8' | 'fp8_e4m3' | 'fp8_e5m2';
export type TextInstanceModelDeclaration = Readonly<{
  repository: typeof TEXT_INSTANCE_MODEL_BASELINE;
  revision: string;
  adapter: TextInstanceAdapterDeclaration;
}>;
export type TextInstanceBackendDeclaration = Readonly<{
  kind: 'vllm';
  version: string;
  precision: Readonly<{ weightStorage: 'nvfp4'; compute: TextInstancePrecisionDeclaration;
    kvCache: TextInstancePrecisionDeclaration; ssmState: TextInstancePrecisionDeclaration }>;
}>;
export type TextInstanceOperatorConfig = Readonly<{
  model: TextInstanceModelDeclaration;
  backend: TextInstanceBackendDeclaration;
  http: RawTextHttpConfig;
}>;
export type TextInstanceOperatorBinding = Readonly<{
  semantics: 'TEXT_INSTANCE_OPERATOR_DECLARATION_V1';
  backendEvidence: 'NOT_VERIFIED';
  sha256: string;
  model: TextInstanceModelDeclaration;
  backend: TextInstanceBackendDeclaration;
  request: Readonly<{ endpointSha256: string; modelAliasSha256: string; protocol: 'openai-chat-completions';
    responseProfile: RawTextResponseProfile; requestRecipe: RawTextRequestRecipe | null;
    maxTokens: number; maxRequestBytes: number; maxResponseBytes: number; maxFinalBytes: number }>;
}>;
export type TextInstanceOperatorLaunchConfig = Omit<TextInstanceConfig, 'raw'>;
export type TextInstanceOperator = Readonly<{
  binding: TextInstanceOperatorBinding;
  launch(config: TextInstanceOperatorLaunchConfig): Promise<TextInstance>;
}>;
export class TextInstanceOperatorError extends Error {
  readonly code = 'TEXT_INSTANCE_OPERATOR_CONFIG';
  constructor() { super('TEXT_INSTANCE_OPERATOR_CONFIG'); this.name = 'TextInstanceOperatorError'; }
}

function invalid(): never { throw new TextInstanceOperatorError(); }
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || isProxy(value) ||
    ![Object.prototype, null].includes(Object.getPrototypeOf(value))) invalid();
  const descriptors = Object.getOwnPropertyDescriptors(value), copy: Record<string, unknown> = Object.create(null);
  if (required.some(key => !Object.hasOwn(descriptors, key))) invalid();
  for (const key of Reflect.ownKeys(descriptors)) {
    if (typeof key !== 'string' || ![...required, ...optional].includes(key)) invalid();
    const descriptor = descriptors[key]!;
    if (!Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) invalid();
    copy[key] = descriptor.value;
  }
  return copy;
}
function digest(value: string): string { return createHash('sha256').update(value, 'utf8').digest('hex'); }
function precision(value: unknown): TextInstancePrecisionDeclaration {
  if (value !== 'unknown' && value !== 'auto' && value !== 'float16' && value !== 'bfloat16' && value !== 'float32' &&
    value !== 'fp8' && value !== 'fp8_e4m3' && value !== 'fp8_e5m2') invalid();
  return value;
}
function modelDeclaration(value: unknown): TextInstanceModelDeclaration {
  const model = record(value, ['repository', 'revision', 'adapter']);
  if (model.repository !== TEXT_INSTANCE_MODEL_BASELINE || typeof model.revision !== 'string' ||
    (model.revision !== 'unknown' && !/^[0-9a-f]{40}$/u.test(model.revision))) invalid();
  const adapter = record(model.adapter, ['kind'], ['sha256']);
  let declaration: TextInstanceAdapterDeclaration;
  if (adapter.kind === 'declared') {
    if (typeof adapter.sha256 !== 'string' || !/^[0-9a-f]{64}$/u.test(adapter.sha256)) invalid();
    declaration = Object.freeze({ kind: 'declared', sha256: adapter.sha256 });
  } else {
    if ((adapter.kind !== 'none' && adapter.kind !== 'unknown') || Object.hasOwn(adapter, 'sha256')) invalid();
    declaration = Object.freeze({ kind: adapter.kind });
  }
  return Object.freeze({ repository: model.repository, revision: model.revision, adapter: declaration });
}
function backendDeclaration(value: unknown): TextInstanceBackendDeclaration {
  const backend = record(value, ['kind', 'version', 'precision']);
  if (backend.kind !== 'vllm' || typeof backend.version !== 'string' || backend.version.length > 32 ||
    (backend.version !== 'unknown' && !/^\d{1,4}\.\d{1,4}\.\d{1,4}(?:rc\d{1,4})?$/u.test(backend.version))) invalid();
  const declared = record(backend.precision, ['weightStorage', 'compute', 'kvCache', 'ssmState']);
  if (declared.weightStorage !== 'nvfp4') invalid();
  return Object.freeze({ kind: 'vllm', version: backend.version, precision: Object.freeze({ weightStorage: 'nvfp4',
    compute: precision(declared.compute), kvCache: precision(declared.kvCache), ssmState: precision(declared.ssmState) }) });
}

export function createTextInstanceOperator(config: TextInstanceOperatorConfig,
  dependencies: { apiKey?: string; fetch?: typeof fetch } = {}): TextInstanceOperator {
  return buildTextInstanceOperator(config, http => createRawTextHttpPort(http, dependencies));
}

/** Explicit local request observation; the binding remains an unverified parameter declaration. */
export function createTextInstanceOperatorWithDiagnostics(config: TextInstanceOperatorConfig,
  dependencies: { apiKey?: string; fetch?: typeof fetch } = {}): TextInstanceOperator {
  return buildTextInstanceOperator(config, http => createRawTextHttpPortWithDiagnostics(http, dependencies).port);
}

/** Explicit opt-in. The public declaration remains backendEvidence:NOT_VERIFIED. */
export function createOwnedTextInstanceOperator(config: TextInstanceOperatorConfig, transport: OwnedRawTextTransport): TextInstanceOperator {
  return buildTextInstanceOperator(config, http => createOwnedRawTextHttpPort(http, transport));
}

function buildTextInstanceOperator(config: TextInstanceOperatorConfig, makeRaw: (http: RawTextHttpConfig) => RawTextPort): TextInstanceOperator {
  const input = record(config, ['model', 'backend', 'http']);
  const model = modelDeclaration(input.model), backend = backendDeclaration(input.backend);
  const http = resolveRawTextHttpConfig(input.http as RawTextHttpConfig);
  const raw = makeRaw(http);
  const request = Object.freeze({ endpointSha256: digest(http.endpoint), modelAliasSha256: digest(http.model),
    protocol: http.protocol, responseProfile: http.responseProfile, requestRecipe: http.requestRecipe ?? null,
    maxTokens: http.maxTokens, maxRequestBytes: http.maxRequestBytes, maxResponseBytes: http.maxResponseBytes,
    maxFinalBytes: http.maxFinalBytes });
  const declaration = { semantics: 'TEXT_INSTANCE_OPERATOR_DECLARATION_V1' as const,
    backendEvidence: 'NOT_VERIFIED' as const, model, backend, request };
  const binding = Object.freeze({ ...declaration, sha256: digest(JSON.stringify(declaration)) });
  return Object.freeze({ binding, async launch(config: TextInstanceOperatorLaunchConfig): Promise<TextInstance> {
    const launch = record(config, ['mode', 'authority', 'vault', 'scope', 'contact', 'tls', 'quotation', 'choice', 'memory'], ['inbox', 'image', 'hostVoiceCollection', 'committedSpeech', 'bodyChoice', 'cognitiveCycle']);
    return launchTextInstance({ ...launch, raw, ...(launch.cognitiveCycle === undefined ? {} : {
      cognitiveCycle: bindCognitiveCycleHttpBudget(launch.cognitiveCycle as CognitiveCycleSetupConfig, http) }) } as TextInstanceConfig);
  } });
}
