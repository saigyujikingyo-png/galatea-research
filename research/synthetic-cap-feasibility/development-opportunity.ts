/** One explicit development opportunity over the pinned public synthetic 18-row source.
 * Owner capabilities supply the original operator, launch configuration and bounded TLS input client.
 * No credential loading, raw-port replacement, retry, scheduler, durable ledger or deployment assertion. */
import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';
import type { ChatInputReference } from '../../src/chat-http-service.ts';
import type { InboxIdentity, InboxReceipt } from '../../src/text-instance-inbox-journal.ts';
import { inboxIdentity } from '../../src/text-instance-inbox-journal-format.ts';
import type { NativeConsiderObservationSnapshot, NativeSevenObservationSnapshot, SevenObservationIntent } from '../../src/native-seven-observation-types.ts';
import { readNativeConsiderObservation, readNativeSevenOpportunityObservation } from '../../src/text-instance-launcher.ts';
import type { TextInstance, TextInstanceCloseReport } from '../../src/text-instance-launcher.ts';
import type { TextInstanceOperator, TextInstanceOperatorLaunchConfig } from '../../src/text-instance-operator.ts';
import { runAuxiliarySevenOnce } from './auxiliary-driver.ts';

export const DEVELOPMENT_OPPORTUNITY_PROTOCOL = 'GALATEA_DEVELOPMENT_OPPORTUNITY_V1\n'
  + 'source=static-cap-dev-20261104-01\n'
  + 'flow=pair,inbox-post-once,save-once,inspect,auxiliary-seven-once\n'
  + 'cap=one-shared-cap\nN0=1\ndesignConditions=NOT_EVALUATED\n';
export const DEVELOPMENT_OPPORTUNITY_PROTOCOL_SHA256 = 'd2d84ded59031495a8019e07bee696ec865ff11afe530a33babdddb270f0d460';
export const DEVELOPMENT_OPPORTUNITY_SOURCE = Object.freeze({
  manifestBytes: 4892, manifestSha256: '9d16eb210a1cdcf9f096025916e769b742e3e82db9d05d1a92a29bc6660022bc',
  promptsBytes: 8143, promptsSha256: '1b02570afb3ace1ce3f5eacbde3f1dd5cbffa40c337f9b4a064004414d056cab',
  sourcePlanId: 'scap-d967405d3c13f8f3970fb1137aaafae96593851ecce906a74aa41cfa6797dc95',
});
/** Complete native snapshots fit this structural bound; they are never truncated or redacted here. */
export const DEVELOPMENT_OPPORTUNITY_REPORT_MAX_BYTES = 1_048_576;
type Cap = 256 | 512 | 1024;
export type DevelopmentOpportunityInput = Readonly<{
  manifestUtf8: string; promptsUtf8: string; promptId: string; maxTokens: Cap;
  auxiliaryRequestId: string; targetRequestId: string; clientMessageId: string;
}>;
export type DevelopmentInputPost = Readonly<{ kind: 'RESPONSE'; status: number; bodyUtf8: string }>
  | Readonly<{ kind: 'UNKNOWN' }>;
export type DevelopmentInputClient = Readonly<{
  /** Pair only this origin/listener. Owner retains TLS trust material, cookies and CSRF privately.
   * One GET + one POST /api/session are separate from the single input POST. No redirect/retry.
   * certificateSha256 hashes configured PEM bytes; it is not a TLS peer observation. */
  pair(binding: Readonly<{ origin: string; host: string; port: number; certificateSha256: string;
    issuePairingCode: () => Readonly<{ code: string; validForMs: number }> }>): Promise<Readonly<{ serverEpoch: string }>>;
  postInboxOnce(body: Readonly<{ version: 1; serverEpoch: string; clientMessageId: string; text: string }>): Promise<DevelopmentInputPost>;
  /** Must settle after this capability's actual owned requests close, including a failed pair/post. */
  close(): Promise<void>;
}>;
export type DevelopmentOpportunityOwner = Readonly<{
  operator: TextInstanceOperator; launchConfig: TextInstanceOperatorLaunchConfig;
  conditions: Readonly<{ model: string; templateSha256: string | null; operatorBindingSha256: string }>;
  inputClient: DevelopmentInputClient;
}>;
export type DevelopmentUsageMetric = Readonly<{
  knownSubtotal: number | null; totalOverflow: boolean;
  coverage: Readonly<{ knownStages: 0 | 1 | 2; invokedStages: 0 | 1 | 2 }>;
}>;
type Ack = Readonly<{ version: 1; kind: 'ACCEPTED_VOLATILE'; serverEpoch: string;
  clientMessageId: string; messageId: string; acceptedAt: number }>;
export type DevelopmentOpportunityReport = Readonly<{
  format: 'DEVELOPMENT_OPPORTUNITY_V1'; designConditions: 'NOT_EVALUATED'; N0: 1; Ne: 0 | 1 | null;
  phase: 'PREFLIGHT' | 'LAUNCH' | 'PAIR' | 'POST' | 'RECEIVED' | 'SAVE' | 'INSPECT' | 'DRIVER' | 'DONE';
  code: 'RECORDED' | 'INVALID_OWNER' | 'LAUNCH_FAILED' | 'PAIR_FAILED' | 'POST_UNKNOWN' | 'POST_NOT_ACCEPTED'
    | 'RECEIVED_MISMATCH' | 'SAVE_FAILED' | 'INSPECT_MISMATCH' | 'DRIVER_FAILED';
  declaration: Readonly<{ sourcePlanId: string; manifestSha256: string; promptsSha256: string;
    auxiliaryRequestId: string; clientMessageId: string; targetIntent: SevenObservationIntent }>;
  /** Owner declarations only, not authenticated model/template/backend or TLS evidence. */
  conditions: Readonly<{ model: string; templateSha256: string | null; operatorBindingSha256: string;
    maxTokens: Cap; designConditions: 'NOT_EVALUATED' }> | null;
  input: Readonly<{ postInvoked: boolean; ack: Ack | null; saveInvoked: boolean;
    selectedInbox: InboxIdentity | null; inspectedTextSha256: string | null }>;
  /** Original-reader data copies, never original opaque handles or reconstructed observations. */
  auxiliary: Readonly<{ invoked: boolean; snapshot: NativeConsiderObservationSnapshot | null;
    errorPhase: 'BEFORE_SNAPSHOT' | 'SELECTION' | 'CALL' | 'AFTER_SNAPSHOT' | null;
    observationIssue: 'UNAVAILABLE' | 'REQUEST_ID_MISMATCH' | null }>;
  target: Readonly<{ invoked: boolean; snapshot: NativeSevenObservationSnapshot | null;
    errorPhase: 'SELECTION' | 'CALL' | null; observationIssue: 'UNAVAILABLE' | null }>;
  usage: Readonly<{ usageUnverified: true; promptTokens: DevelopmentUsageMetric;
    completionTokens: DevelopmentUsageMetric; totalTokens: DevelopmentUsageMetric }>;
  cleanup: Readonly<{ instanceClose: TextInstanceCloseReport | null;
    instanceCloseCode: 'NOT_LAUNCHED' | 'RETURNED' | 'UNKNOWN'; inputClientClose: 'NOT_ENTERED' | 'RETURNED' | 'UNKNOWN';
    physicalPendingAfterClose: boolean | null }>;
}>;
export class DevelopmentOpportunityInputError extends Error {
  readonly code = 'DEVELOPMENT_OPPORTUNITY_INPUT' as const;
  constructor() { super('DEVELOPMENT_OPPORTUNITY_INPUT'); this.name = 'DevelopmentOpportunityInputError'; }
}
const sha = (text: string) => createHash('sha256').update(text, 'utf8').digest('hex');
const uuid = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/u;
const digest = /^[0-9a-f]{64}$/u;
function requireValue(condition: unknown): asserts condition { if (!condition) throw new Error('INVALID_DATA'); }
function record(value: unknown, required: readonly string[], optional: readonly string[] = []): Record<string, unknown> {
  requireValue(value !== null && typeof value === 'object' && !isProxy(value)
    && [Object.prototype, null].includes(Object.getPrototypeOf(value)));
  const descriptors = Object.getOwnPropertyDescriptors(value), keys = Reflect.ownKeys(descriptors);
  requireValue(required.every(key => Object.hasOwn(descriptors, key)));
  const copy: Record<string, unknown> = Object.create(null);
  for (const key of keys) {
    requireValue(typeof key === 'string' && [...required, ...optional].includes(key));
    const entry = descriptors[key]!; requireValue(Object.hasOwn(entry, 'value') && entry.enumerable);
    copy[key] = entry.value;
  }
  return copy;
}
function array(value: unknown, maximum: number): readonly unknown[] {
  requireValue(Array.isArray(value) && !isProxy(value) && Object.getPrototypeOf(value) === Array.prototype);
  requireValue(value.length <= maximum && Reflect.ownKeys(value).length === value.length + 1);
  return Array.from({ length: value.length }, (_, index) => {
    const entry = Object.getOwnPropertyDescriptor(value, String(index));
    requireValue(entry && Object.hasOwn(entry, 'value') && entry.enumerable); return entry.value as unknown;
  });
}
function utf8(value: unknown, maximum: number): string {
  requireValue(typeof value === 'string' && value.length <= maximum && Buffer.byteLength(value, 'utf8') <= maximum);
  requireValue(new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }).decode(Buffer.from(value, 'utf8')) === value);
  return value;
}
function nativeId(value: unknown): string {
  const text = utf8(value, 128);
  requireValue(text.trim() !== '' && text.length <= 128 && !/[\u0000-\u001f\u007f-\u009f]/u.test(text)); return text;
}
function time(value: unknown): number {
  requireValue(typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 && !Object.is(value, -0)); return value;
}
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}
const dataCopy = <T>(value: T): T => freeze(structuredClone(value));
function preflight(value: unknown) {
  try {
    const input = record(value, ['manifestUtf8', 'promptsUtf8', 'promptId', 'maxTokens', 'auxiliaryRequestId', 'targetRequestId', 'clientMessageId']);
    const pin = DEVELOPMENT_OPPORTUNITY_SOURCE;
    const manifestText = utf8(input.manifestUtf8, pin.manifestBytes), promptsText = utf8(input.promptsUtf8, pin.promptsBytes);
    requireValue(Buffer.byteLength(manifestText) === pin.manifestBytes && sha(manifestText) === pin.manifestSha256
      && Buffer.byteLength(promptsText) === pin.promptsBytes && sha(promptsText) === pin.promptsSha256);
    const manifest = record(JSON.parse(manifestText), ['version', 'kind', 'datasetId', 'files', 'prompts', 'metadataSha256']);
    requireValue(manifest.version === 1 && manifest.kind === 'static-cap-development-manifest'
      && manifest.datasetId === 'static-cap-dev-20261104-01' && typeof manifest.metadataSha256 === 'string' && digest.test(manifest.metadataSha256));
    const files = record(manifest.files, ['prompts', 'gold']), file = record(files.prompts, ['path', 'bytes', 'sha256']);
    requireValue(file.path === 'dev-prompts.jsonl' && file.bytes === pin.promptsBytes && file.sha256 === pin.promptsSha256);
    // The pinned manifest contains gold metadata. No gold file is accepted, loaded or used here.
    record(files.gold, ['path', 'bytes', 'sha256']);
    const metadata = array(manifest.prompts, 18); requireValue(metadata.length === 18);
    const lines = promptsText.split('\n'); if (lines.at(-1) === '') lines.pop(); requireValue(lines.length === 18);
    const seen = new Set<string>();
    const rows = lines.map((line, index) => {
      const row = record(JSON.parse(line), ['promptId', 'languageId', 'split', 'templateFamilyId', 'prompt']);
      const meta = record(metadata[index], ['promptId', 'languageId', 'split', 'templateFamilyId', 'promptSha256']);
      const promptId = nativeId(row.promptId), prompt = utf8(row.prompt, 16_384);
      requireValue(!seen.has(promptId) && row.split === 'dev' && ['zh', 'en', 'ja'].includes(row.languageId as string)
        && typeof row.templateFamilyId === 'string' && typeof meta.promptSha256 === 'string' && digest.test(meta.promptSha256));
      seen.add(promptId);
      for (const key of ['promptId', 'languageId', 'split', 'templateFamilyId']) requireValue(row[key] === meta[key]);
      requireValue(sha(prompt) === meta.promptSha256);
      return { promptId, prompt, languageId: row.languageId as SevenObservationIntent['languageId'], promptSha256: meta.promptSha256 };
    });
    requireValue(typeof input.promptId === 'string');
    const selected = rows.find(row => row.promptId === input.promptId); requireValue(selected);
    requireValue(input.maxTokens === 256 || input.maxTokens === 512 || input.maxTokens === 1024);
    const maxTokens: Cap = input.maxTokens, capId = maxTokens === 256 ? 'cap256' : maxTokens === 512 ? 'cap512' : 'cap1024';
    const auxiliaryRequestId = nativeId(input.auxiliaryRequestId), targetRequestId = nativeId(input.targetRequestId);
    requireValue(auxiliaryRequestId !== targetRequestId && typeof input.clientMessageId === 'string' && uuid.test(input.clientMessageId));
    const clientMessageId = input.clientMessageId, protocolSha256 = DEVELOPMENT_OPPORTUNITY_PROTOCOL_SHA256;
    const planId = 'scap-' + sha(JSON.stringify(['DEVELOPMENT_PLAN_V1', protocolSha256, pin.sourcePlanId,
      pin.manifestSha256, pin.promptsSha256, selected.promptId, selected.languageId, selected.promptSha256,
      capId, maxTokens, auxiliaryRequestId, targetRequestId, clientMessageId]));
    const opportunityId = 'op-' + sha(JSON.stringify(['DEVELOPMENT_OPPORTUNITY_V1', planId, auxiliaryRequestId, targetRequestId, clientMessageId]));
    const targetIntent: SevenObservationIntent = Object.freeze({ planId, protocolSha256, datasetSha256: pin.manifestSha256,
      opportunityId, promptId: selected.promptId, languageId: selected.languageId, promptSha256: selected.promptSha256,
      capId, maxTokens, nativeRequestId: targetRequestId });
    return freeze({ prompt: selected.prompt, maxTokens, declaration: { sourcePlanId: pin.sourcePlanId,
      manifestSha256: pin.manifestSha256, promptsSha256: pin.promptsSha256, auxiliaryRequestId, clientMessageId, targetIntent } });
  } catch { throw new DevelopmentOpportunityInputError(); }
}

function ownerOf(value: unknown, maxTokens: Cap) {
  const owner = record(value, ['operator', 'launchConfig', 'conditions', 'inputClient']);
  const op = record(owner.operator, ['binding', 'launch']); requireValue(typeof op.launch === 'function');
  const binding = record(op.binding, ['semantics', 'backendEvidence', 'sha256', 'model', 'backend', 'request']);
  const model = record(binding.model, ['repository', 'revision', 'adapter']);
  const request = record(binding.request, ['endpointSha256', 'modelAliasSha256', 'protocol', 'responseProfile',
    'requestRecipe', 'maxTokens', 'maxRequestBytes', 'maxResponseBytes', 'maxFinalBytes']);
  const declared = record(owner.conditions, ['model', 'templateSha256', 'operatorBindingSha256']);
  requireValue(binding.semantics === 'TEXT_INSTANCE_OPERATOR_DECLARATION_V1' && binding.backendEvidence === 'NOT_VERIFIED'
    && typeof binding.sha256 === 'string' && digest.test(binding.sha256) && binding.sha256 === declared.operatorBindingSha256
    && request.maxTokens === maxTokens && model.repository === declared.model);
  const modelName = utf8(declared.model, 256); requireValue(modelName.trim() !== '');
  requireValue(declared.templateSha256 === null || typeof declared.templateSha256 === 'string' && digest.test(declared.templateSha256));
  const conditions: NonNullable<DevelopmentOpportunityReport['conditions']> = Object.freeze({ model: modelName,
    templateSha256: declared.templateSha256, operatorBindingSha256: binding.sha256, maxTokens, designConditions: 'NOT_EVALUATED' });
  const launch = record(owner.launchConfig, ['mode', 'authority', 'vault', 'scope', 'contact', 'tls', 'quotation', 'choice', 'memory', 'inbox'],
    ['image', 'hostVoiceCollection']);
  const tls = record(launch.tls, ['key', 'cert', 'host', 'port']);
  const contact = record(launch.contact, ['publicOrigin', 'sender', 'channel', 'routeLease', 'takeInput']);
  const sender = record(contact.sender, ['id', 'displayName']), channel = record(contact.channel, ['id', 'displayName']);
  const scope = record(launch.scope, ['identity', 'scopeId']);
  const who = record(scope.identity, ['tenantId', 'subjectId', 'personaId', 'relationshipId']);
  for (const key of ['tenantId', 'subjectId', 'personaId', 'relationshipId']) utf8(who[key], 512);
  const inbox = record(launch.inbox, ['mode', 'directory', 'journalId', 'ttlMs']);
  const ttlMs = time(inbox.ttlMs); requireValue(ttlMs > 0);
  const route = Object.freeze({ origin: utf8(contact.publicOrigin, 512), host: utf8(tls.host, 128), port: time(tls.port),
    certificateSha256: sha(utf8(tls.cert, 65_536)), senderId: utf8(sender.id, 512), channelId: utf8(channel.id, 512) });
  requireValue(route.port >= 1 && route.port <= 65_535);
  // Borrow the original keys/memory/other capabilities. Only own data and routing primitives are copied;
  // the original launcher remains the validator and owner of its full configuration.
  const config = Object.freeze({ ...launch, tls: Object.freeze(tls), inbox: Object.freeze(inbox),
    scope: Object.freeze({ ...scope, identity: Object.freeze(who) }),
    contact: Object.freeze({ ...contact, sender: Object.freeze(sender), channel: Object.freeze(channel) }),
  }) as unknown as TextInstanceOperatorLaunchConfig;
  const client = record(owner.inputClient, ['pair', 'postInboxOnce', 'close']);
  requireValue(typeof client.pair === 'function' && typeof client.postInboxOnce === 'function' && typeof client.close === 'function');
  return { operator: owner.operator as TextInstanceOperator, launch: op.launch as TextInstanceOperator['launch'], config, conditions, route, who, ttlMs,
    client: owner.inputClient as DevelopmentInputClient, pair: client.pair as DevelopmentInputClient['pair'],
    post: client.postInboxOnce as DevelopmentInputClient['postInboxOnce'], close: client.close as DevelopmentInputClient['close'] };
}
type Code = DevelopmentOpportunityReport['code'];
class Stop extends Error { readonly code: Code; constructor(code: Code) { super(code); this.code = code; } }
function stop(code: Code): never { throw new Stop(code); }
function ackOf(value: unknown, serverEpoch: string, clientMessageId: string): Ack {
  const ack = record(value, ['version', 'kind', 'serverEpoch', 'clientMessageId', 'messageId', 'acceptedAt']);
  requireValue(ack.version === 1 && ack.kind === 'ACCEPTED_VOLATILE' && ack.serverEpoch === serverEpoch
    && ack.clientMessageId === clientMessageId && typeof ack.messageId === 'string' && uuid.test(ack.messageId));
  return Object.freeze({ version: 1, kind: 'ACCEPTED_VOLATILE', serverEpoch, clientMessageId,
    messageId: ack.messageId, acceptedAt: time(ack.acceptedAt) });
}
function selectedReference(value: unknown, ack: Ack, route: ReturnType<typeof ownerOf>['route']): ChatInputReference {
  const matches: ChatInputReference[] = [];
  for (const item of array(value, 64)) {
    const metadata = record(item, ['reference', 'sender', 'channel', 'acceptedAt']);
    const ref = record(metadata.reference, ['transport', 'serverEpoch', 'roomEpoch', 'sessionRef', 'clientMessageId', 'messageId']);
    const sender = record(metadata.sender, ['id', 'displayName']), channel = record(metadata.channel, ['id', 'displayName']);
    if (ref.transport === 'inbox' && ref.roomEpoch === null && ref.serverEpoch === ack.serverEpoch
      && ref.clientMessageId === ack.clientMessageId && ref.messageId === ack.messageId && metadata.acceptedAt === ack.acceptedAt
      && sender.id === route.senderId && channel.id === route.channelId && typeof ref.sessionRef === 'string' && uuid.test(ref.sessionRef))
      matches.push(Object.freeze({ transport: 'inbox', roomEpoch: null, serverEpoch: ack.serverEpoch,
        clientMessageId: ack.clientMessageId, messageId: ack.messageId, sessionRef: ref.sessionRef }));
  }
  requireValue(matches.length === 1); return matches[0]!;
}
function receiptOf(value: unknown): InboxReceipt {
  const r = record(value, ['key', 'identity', 'committedAt', 'commitSequence', 'expiresAt', 'state', 'disposition', 'disposedAt', 'dispositionSequence']);
  requireValue(typeof r.key === 'string' && digest.test(r.key) && r.state === 'COMMITTED'
    && r.disposition === null && r.disposedAt === null && r.dispositionSequence === null);
  const commitSequence = time(r.commitSequence); requireValue(commitSequence > 0);
  return Object.freeze({ key: r.key, identity: inboxIdentity(r.identity), committedAt: time(r.committedAt), commitSequence,
    expiresAt: time(r.expiresAt), state: 'COMMITTED', disposition: null, disposedAt: null, dispositionSequence: null });
}
const sameIdentity = (a: InboxIdentity, b: InboxIdentity) => JSON.stringify(a) === JSON.stringify(b);
function verifiedText(value: unknown, committed: InboxReceipt, ack: Ack): string {
  const inspection = record(value, ['kind', 'records']); requireValue(inspection.kind === 'INSPECTION_ONLY');
  const matches = array(inspection.records, 64).filter(item => {
    const row = record(item, ['receipt', 'input', 'expired']);
    const r = record(row.receipt, ['key', 'identity', 'committedAt', 'commitSequence', 'expiresAt', 'state', 'disposition', 'disposedAt', 'dispositionSequence']);
    return sameIdentity(inboxIdentity(r.identity), committed.identity);
  });
  requireValue(matches.length === 1);
  const row = record(matches[0], ['receipt', 'input', 'expired']), r = receiptOf(row.receipt);
  requireValue(row.expired === false && r.key === committed.key && r.commitSequence === committed.commitSequence
    && r.committedAt === committed.committedAt && r.expiresAt === committed.expiresAt);
  const input = record(row.input, ['scope', 'source', 'clientMessageId', 'text', 'receivedAt', 'expiresAt']);
  requireValue(sameIdentity(inboxIdentity({ scope: input.scope, source: input.source, clientMessageId: input.clientMessageId }), committed.identity)
    && input.receivedAt === ack.acceptedAt && input.expiresAt === committed.expiresAt);
  return utf8(input.text, 16_384);
}
function usageOf(auxiliary: DevelopmentOpportunityReport['auxiliary'], target: DevelopmentOpportunityReport['target']): DevelopmentOpportunityReport['usage'] {
  const stages = [...(auxiliary.invoked ? [auxiliary.snapshot?.raw?.diagnostic ?? null] : []),
    ...(target.invoked ? [target.snapshot?.raw?.diagnostic ?? null] : [])];
  const metric = (key: 'promptTokens' | 'completionTokens' | 'totalTokens'): DevelopmentUsageMetric => {
    const known = stages.map(stage => stage?.[key] ?? null).filter((value): value is number => value !== null);
    const total = known.reduce((sum, value) => sum + BigInt(value), 0n), totalOverflow = total > BigInt(Number.MAX_SAFE_INTEGER);
    return Object.freeze({ knownSubtotal: known.length === 0 || totalOverflow ? null : Number(total), totalOverflow,
      coverage: Object.freeze({ knownStages: known.length as 0 | 1 | 2, invokedStages: stages.length as 0 | 1 | 2 }) });
  };
  return Object.freeze({ usageUnverified: true, promptTokens: metric('promptTokens'), completionTokens: metric('completionTokens'), totalTokens: metric('totalTokens') });
}
type Mutable<T> = { -readonly [K in keyof T]: T[K] };
type Report = Omit<Mutable<DevelopmentOpportunityReport>, 'input' | 'auxiliary' | 'target' | 'cleanup'> & {
  input: Mutable<DevelopmentOpportunityReport['input']>; auxiliary: Mutable<DevelopmentOpportunityReport['auxiliary']>;
  target: Mutable<DevelopmentOpportunityReport['target']>; cleanup: Mutable<DevelopmentOpportunityReport['cleanup']>;
};

/** Native IDs are caller-declared fresh, never derived from an old opportunity or globally certified here.
 * Invalid source/declaration rejects before even reading owner. After that point N0 cannot be removed. */
export async function runDevelopmentOpportunityOnce(frozenSourceAndDeclaration: DevelopmentOpportunityInput,
  owner: DevelopmentOpportunityOwner): Promise<DevelopmentOpportunityReport> {
  const frozen = preflight(frozenSourceAndDeclaration);
  const auxiliary: Report['auxiliary'] = { invoked: false, snapshot: null, errorPhase: null, observationIssue: null };
  const target: Report['target'] = { invoked: false, snapshot: null, errorPhase: null, observationIssue: null };
  const report: Report = { format: 'DEVELOPMENT_OPPORTUNITY_V1', designConditions: 'NOT_EVALUATED', N0: 1, Ne: null,
    phase: 'PREFLIGHT', code: 'RECORDED', declaration: frozen.declaration, conditions: null,
    input: { postInvoked: false, ack: null, saveInvoked: false, selectedInbox: null, inspectedTextSha256: null },
    auxiliary, target, usage: usageOf(auxiliary, target),
    cleanup: { instanceClose: null, instanceCloseCode: 'NOT_LAUNCHED', inputClientClose: 'NOT_ENTERED', physicalPendingAfterClose: null } };
  let bound: ReturnType<typeof ownerOf> | undefined, instance: TextInstance | undefined, pairingOpen = false, pairingUsed = false;
  try {
    bound = ownerOf(owner, frozen.maxTokens); report.conditions = bound.conditions;
    report.phase = 'LAUNCH'; instance = await bound.launch.call(bound.operator, bound.config);
    requireValue(instance.descriptor.origin === bound.route.origin && instance.inbox !== null);
    const inbox = instance.inbox;
    report.phase = 'PAIR'; pairingOpen = true;
    let paired: Readonly<{ serverEpoch: string }>;
    try {
      const result = await bound.pair.call(bound.client, Object.freeze({ origin: bound.route.origin, host: bound.route.host,
        port: bound.route.port, certificateSha256: bound.route.certificateSha256, issuePairingCode() {
          requireValue(pairingOpen && !pairingUsed); pairingUsed = true;
          return instance!.issuePairingCode();
        } }));
      const data = record(result, ['serverEpoch']); requireValue(typeof data.serverEpoch === 'string' && uuid.test(data.serverEpoch));
      paired = Object.freeze({ serverEpoch: data.serverEpoch });
    } finally { pairingOpen = false; }
    report.phase = 'POST'; report.input.postInvoked = true;
    const posted = await bound.post.call(bound.client, Object.freeze({ version: 1, serverEpoch: paired.serverEpoch,
      clientMessageId: frozen.declaration.clientMessageId, text: frozen.prompt }));
    const post = record(posted, ['kind'], ['status', 'bodyUtf8']);
    if (post.kind === 'UNKNOWN') stop('POST_UNKNOWN');
    requireValue(post.kind === 'RESPONSE');
    if (post.status !== 202) stop('POST_NOT_ACCEPTED');
    const ack = ackOf(JSON.parse(utf8(post.bodyUtf8, 65_536)), paired.serverEpoch, frozen.declaration.clientMessageId);
    report.input.ack = ack;
    report.phase = 'RECEIVED';
    const reference = selectedReference(inbox.received(), ack, bound.route);
    report.phase = 'SAVE'; report.input.saveInvoked = true;
    const saved = record(inbox.save(reference), ['result', 'receipt']); requireValue(saved.result === 'COMMITTED');
    const committed = receiptOf(saved.receipt), identity = committed.identity;
    requireValue(identity.clientMessageId === ack.clientMessageId && identity.source.serverEpoch === ack.serverEpoch
      && identity.source.senderId === bound.route.senderId && identity.source.channelId === bound.route.channelId
      && identity.source.sessionRef === `inbox:${reference.sessionRef}:${reference.messageId}`
      && identity.scope.scopeId === instance.descriptor.scopeId && committed.expiresAt === ack.acceptedAt + bound.ttlMs);
    for (const key of ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const) requireValue(identity.scope[key] === bound.who[key]);
    report.input.selectedInbox = identity;
    report.phase = 'INSPECT';
    const text = verifiedText(inbox.inspect(), committed, ack); report.input.inspectedTextSha256 = sha(text);
    requireValue(text === frozen.prompt && report.input.inspectedTextSha256 === frozen.declaration.targetIntent.promptSha256);
    report.phase = 'DRIVER';
    const pair = await runAuxiliarySevenOnce(instance, { auxiliaryRequestId: frozen.declaration.auxiliaryRequestId,
      targetIntent: frozen.declaration.targetIntent, selectedInbox: identity });
    // Preserve eligibility before interpreting any later target exception/observation gap.
    report.Ne = pair.eligibility === 'ELIGIBLE' ? 1 : pair.eligibility === 'INELIGIBLE' ? 0 : null;
    auxiliary.invoked = pair.auxiliaryInvoked; auxiliary.errorPhase = pair.auxiliaryErrorPhase; auxiliary.observationIssue = pair.auxiliaryObservationIssue;
    auxiliary.snapshot = dataCopy(readNativeConsiderObservation(pair.auxiliaryObservation));
    target.invoked = pair.targetInvoked; target.errorPhase = pair.targetErrorPhase; target.observationIssue = pair.targetObservationIssue;
    target.snapshot = dataCopy(readNativeSevenOpportunityObservation(pair.targetObservation));
    report.usage = usageOf(auxiliary, target);
    if (auxiliary.errorPhase !== null || target.errorPhase !== null || auxiliary.observationIssue !== null || target.observationIssue !== null) stop('DRIVER_FAILED');
    report.phase = 'DONE';
  } catch (error) {
    const byPhase: Record<DevelopmentOpportunityReport['phase'], Code> = { PREFLIGHT: 'INVALID_OWNER', LAUNCH: 'LAUNCH_FAILED',
      PAIR: 'PAIR_FAILED', POST: 'POST_UNKNOWN', RECEIVED: 'RECEIVED_MISMATCH', SAVE: 'SAVE_FAILED', INSPECT: 'INSPECT_MISMATCH',
      DRIVER: 'DRIVER_FAILED', DONE: 'DRIVER_FAILED' };
    report.code = error instanceof Stop ? error.code : byPhase[report.phase];
  } finally {
    pairingOpen = false;
    let closing: Promise<void> | undefined;
    if (instance !== undefined) {
      report.cleanup.instanceCloseCode = 'UNKNOWN';
      // Enter original native close/fencing synchronously BEFORE closing the owned input client.
      try { closing = instance.close().then(value => {
        report.cleanup.instanceClose = dataCopy(value); report.cleanup.instanceCloseCode = 'RETURNED';
      }, () => undefined); } catch { /* fixed UNKNOWN; never serialize the exception */ }
    }
    if (bound !== undefined) {
      report.cleanup.inputClientClose = 'UNKNOWN';
      try { await bound.close.call(bound.client); report.cleanup.inputClientClose = 'RETURNED'; } catch { /* preserve UNKNOWN */ }
    }
    await closing;
    if (instance !== undefined) {
      try { report.cleanup.physicalPendingAfterClose = instance.snapshot().live.actualPending; } catch { /* unavailable remains null */ }
    }
  }
  // Only bounded declarations, fixed codes and complete native data copies enter this report.
  // In particular, no extra prompt/manifest text, opaque observation or owner credential is returned.
  return freeze(report);
}
