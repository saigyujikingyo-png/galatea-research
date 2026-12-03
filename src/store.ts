import { createHash, createHmac, randomBytes, randomUUID } from 'node:crypto';
import { performance } from 'node:perf_hooks';
import { types } from 'node:util';
import { DatabaseSync } from 'node:sqlite';
import type { SQLInputValue } from 'node:sqlite';
import type { Epoch, EventInput, Evidence, Job, Lease, MemoryRecord, Proposal, Receipt,
  RunTicket, Scope, ScopeIdentity, SourceRef, ProjectionChange, ApprovedMemoryBatch, MemoryBatchReceipt } from './contracts.ts';
import { actualLayoutHash, assertMemoryLayout, inspectMemoryImage, schemaHash, schemaSQL } from './memory-image.ts';
import type { MemorySchema } from './memory-image.ts';
import { validateMemoryBatchImage } from './schema-v3.ts';
import { DurableFanout, validateFanoutImage } from './durable-fanout.ts';
import type { ConsumerHandle, ConsumerProjection, ConsumerStatus, FanoutFault, FanoutProfile, JournalBatch, MetadataRef } from './fanout-types.ts';
import * as v from './validation.ts';
import { CURATION_LIMITS, canonical, frozenCopy } from './curation-types.ts';
import type { CurationSnapshot, CurationNode, CurationEdge } from './curation-types.ts';
import { RETRIEVAL_LIMITS, copyRetrievalConsumerHandle } from './retrieval-types.ts';
import type { ConsumerRetrievalSnapshot, RetrievalSnapshot } from './retrieval-types.ts';
import { SCENE_SOURCE_LIMITS } from './scene-authority-types.ts';
import type { SceneSourceSnapshot } from './scene-authority-types.ts';
import { ENDOGENOUS_CONTROL_KEY } from './endogenous-durable.ts';
import { copyJson, parseJson, fields as jsonFields } from './wf1-json.ts';
import { assertTraceSource, capturePerceptualMemorySource, captureToolRecordRef, captureDialogueRecords, traceDigest, perceptualMemoryNativeKey,
  perceptualSourceEvidence, PERCEPTUAL_MEMORY_NAMESPACE, PERCEPTUAL_DIALOGUE_NAMESPACE, validateMemoryTraceImage } from './memory-trace.ts';
import type { ApprovedPerceptualMemories, ApprovedDialogueMemories, DialogueMemoryReceipt, DialogueRecordRef, PerceptualMemorySourceV2, PerceptualMemoryReceipt, ToolRecordRef } from './memory-trace.ts';
import type { WorkingStateSlots } from './private-working-state.ts';
import type { WorkingStateContinuationRecord, WorkingStateContinuationContext, WorkingStateContinuationRetainInput,
  WorkingStateContinuationClearInput, WorkingStateContinuationRetained, WorkingStateContinuationCleared,
  WorkingStateContinuationInspection, WorkingStateContinuationIssue } from './working-state-continuation.ts';

type Row = Record<string, string | number | null>;
type SourceNode = { meta:CurationNode; body:Evidence|Proposal; parents:SourceRef[] };
type SourceBudget = { bytes:number; prefix:'CURATION'|'RETRIEVAL'|'SCENE_SOURCE'; limits:{ nodes:number; edges:number; bytes:number } };
export type Clock = { wall(): number; monotonic(): number };
export type AccessGuard = <T>(operation: () => T) => T;
const clock: Clock = { wall: Date.now, monotonic: () => performance.now() };

export type InboxQuoteIngressDomain = 'COMMITTED_INBOX_UTF8_QUOTE_V1';

const CONTINUATION_KEY = 'working-state-continuation:v1';
const CONTINUATION_ROLES = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const;
const CONTINUATION_IDENTITY = ['tenantId', 'subjectId', 'personaId', 'relationshipId'] as const;
function continuationData(value: unknown, keys: readonly string[]): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || types.isProxy(value)
    || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) v.fail('INVALID_INPUT');
  const descriptors = Object.getOwnPropertyDescriptors(value), copy: Record<string, unknown> = Object.create(null);
  if (Reflect.ownKeys(descriptors).length !== keys.length) v.fail('INVALID_INPUT');
  for (const key of keys) {
    const descriptor = Object.hasOwn(descriptors, key) ? descriptors[key] : undefined;
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) v.fail('INVALID_INPUT');
    copy[key] = descriptor.value;
  }
  return copy;
}
function continuationRun(value: unknown): RunTicket {
  const r = continuationData(value, ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId']);
  v.text(r.id, 128);
  for (const key of ['generation', 'consentRevision', 'runtimeEpoch'] as const)
    if (!Number.isSafeInteger(r[key]) || (r[key] as number) < 0) v.fail('INVALID_INPUT');
  if (r.artifactId !== null) v.text(r.artifactId, 128);
  return { id: r.id, generation: r.generation as number, consentRevision: r.consentRevision as number,
    runtimeEpoch: r.runtimeEpoch as number, artifactId: r.artifactId as string | null };
}
function continuationIdentity(value: unknown): ScopeIdentity {
  const identity = continuationData(value, CONTINUATION_IDENTITY);
  for (const key of CONTINUATION_IDENTITY) v.text(identity[key], 128);
  return identity as ScopeIdentity;
}
function continuationRef(value: unknown): SourceRef {
  const ref = continuationData(value, ['id', 'revision']); v.text(ref.id, 128);
  if (!Number.isSafeInteger(ref.revision) || (ref.revision as number) < 1) v.fail('INVALID_INPUT');
  return { id: ref.id, revision: ref.revision as number };
}
function continuationRefs(value: unknown): SourceRef[] {
  if (types.isProxy(value) || !Array.isArray(value) || Object.getPrototypeOf(value) !== Array.prototype) v.fail('INVALID_INPUT');
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(value);
  const length: unknown = descriptors.length?.value;
  if (typeof length !== 'number' || !Number.isSafeInteger(length) || length > 4
    || Reflect.ownKeys(descriptors).length !== length + 1) v.fail('INVALID_INPUT');
  const refs: SourceRef[] = [], ids = new Set<string>();
  for (let index = 0; index < length; index++) {
    const descriptor = descriptors[String(index)];
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) v.fail('INVALID_INPUT');
    const ref = continuationRef(descriptor.value);
    if (ids.has(ref.id)) v.fail('INVALID_INPUT');
    ids.add(ref.id); refs.push(ref);
  }
  return refs;
}
function continuationSlots(value: unknown): { slots: WorkingStateSlots; refs: SourceRef[] } {
  const input = continuationData(value, CONTINUATION_ROLES), slots = {} as Record<typeof CONTINUATION_ROLES[number], SourceRef | null>;
  const selected = new Map<string, SourceRef>();
  for (const role of CONTINUATION_ROLES) {
    const ref = input[role] === null ? null : continuationRef(input[role]); slots[role] = ref;
    if (ref !== null) {
      const prior = selected.get(ref.id);
      if (prior && prior.revision !== ref.revision) v.fail('INVALID_INPUT');
      selected.set(ref.id, ref);
    }
  }
  if (!selected.size) v.fail('CONTINUATION_EMPTY');
  return { slots: frozenCopy(slots), refs: [...selected.values()] };
}
function continuationRecord(encoded: unknown): WorkingStateContinuationRecord {
  if (typeof encoded !== 'string' || Buffer.byteLength(encoded, 'utf8') > 8192) v.fail('CONTINUATION_RECORD_INVALID');
  try {
    const record = continuationData(parseJson(encoded, { bytes: 8192, depth: 4, nodes: 64, stringBytes: 512 }), ['version', 'scope', 'slots']);
    if (record.version !== 1) v.fail('INVALID_INPUT');
    const s = continuationData(record.scope, ['id', ...CONTINUATION_IDENTITY, 'generation', 'consentRevision']);
    v.text(s.id, 128);
    for (const key of [...CONTINUATION_IDENTITY] as const) v.text(s[key], 128);
    for (const key of ['generation', 'consentRevision'] as const)
      if (!Number.isSafeInteger(s[key]) || (s[key] as number) < 0) v.fail('INVALID_INPUT');
    return frozenCopy({ version: 1 as const, scope: s as Epoch & ScopeIdentity, slots: continuationSlots(record.slots).slots });
  } catch { return v.fail('CONTINUATION_RECORD_INVALID'); }
}
function continuationCode(error: unknown): string | null {
  if (error === null || typeof error !== 'object' || types.isProxy(error) || Object.getPrototypeOf(error) !== v.CoreError.prototype) return null;
  const descriptor = Object.getOwnPropertyDescriptor(error, 'code');
  return descriptor && Object.hasOwn(descriptor, 'value') && typeof descriptor.value === 'string' ? descriptor.value : null;
}

function captureApprovedBatch(value: unknown): ApprovedMemoryBatch {
  const input = continuationData(value, ['operation', 'formationSha256', 'items']);
  if (input.operation !== 'save_new' || typeof input.formationSha256 !== 'string' || input.formationSha256.length !== 64
    || !/^[a-f0-9]{64}$/.test(input.formationSha256)) v.fail('INVALID_INPUT');
  const array = input.items;
  if (types.isProxy(array) || !Array.isArray(array) || Object.getPrototypeOf(array) !== Array.prototype) v.fail('INVALID_INPUT');
  const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(array);
  const length: unknown = descriptors.length?.value;
  if (typeof length !== 'number' || !Number.isInteger(length) || length < 1 || length > 16
    || Reflect.ownKeys(descriptors).length !== length + 1) v.fail('INVALID_INPUT');
  const items: { outputIndex: number; proposal: Proposal }[] = [];
  let previous = -1;
  for (let ordinal = 0; ordinal < length; ordinal++) {
    const descriptor = descriptors[String(ordinal)];
    if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) v.fail('INVALID_INPUT');
    const item = continuationData(descriptor.value, ['outputIndex', 'proposal']);
    if (typeof item.outputIndex !== 'number' || !Number.isInteger(item.outputIndex)
      || item.outputIndex <= previous || item.outputIndex > 15) v.fail('INVALID_INPUT');
    // Keep this public capture boundary's original error class without invoking accessors.
    let capturedProposal: unknown;
    try { capturedProposal = copyJson(jsonFields(item.proposal, ['kind', 'basis', 'statement', 'validFrom', 'validTo'], ['trace'])); }
    catch { v.fail('INVALID_INPUT'); }
    const proposal = v.proposal(capturedProposal);
    previous = item.outputIndex;
    items.push(Object.freeze({ outputIndex: item.outputIndex, proposal: Object.freeze(proposal) }));
  }
  return Object.freeze({ operation: 'save_new', formationSha256: input.formationSha256, items: Object.freeze(items) });
}
function approvedBatchSha(run: RunTicket, event: SourceRef, batch: ApprovedMemoryBatch): string {
  return createHash('sha256').update(JSON.stringify(['selected-memory-batch-v1',
    [run.id, run.generation, run.consentRevision, run.runtimeEpoch, run.artifactId], [event.id, event.revision],
    batch.operation, batch.formationSha256, batch.items.map(({ outputIndex, proposal: p }) =>
      [outputIndex, p.kind, p.basis, p.statement, p.validFrom, p.validTo, ...(p.trace === undefined ? [] : [p.trace])])]), 'utf8').digest('hex');
}
const CONTINUATION_SOURCE_FAILURES = new Set(['SOURCE_NOT_FOUND', 'STALE_SOURCE', 'SOURCE_NOT_PUBLISHED',
  'EVENT_PROVENANCE_REQUIRED', 'RETRIEVAL_LIMIT', 'RETRIEVAL_VERSION_CONFLICT', 'RETRIEVAL_SOURCE_INVALID',
  'RETRIEVAL_GRAPH_INVALID', 'RETRIEVAL_CYCLE']);

/** One authoritative local service. Worker processes receive opaque jobs, never this DB. */
export class MemoryStore {
  #db: DatabaseSync;
  #clock: Clock;
  #owner = randomUUID();
  #key: string;
  #persist: ((image: Uint8Array, revocationHighWater: number) => void) | undefined;
  #assertHealthy: (() => void) | undefined;
  #onPoison: (() => void) | undefined;
  #assertCloseAllowed: (() => void) | undefined;
  #aroundAccess: AccessGuard | undefined;
  #accessDepth = 0;
  #accessMarker: object = {};
  #poisoned = false;
  #schema: MemorySchema;
  #fanout: DurableFanout | undefined;
  #endogenousMutation: ((encoded: string, scope: (id: string) => Scope) => string) | undefined;
  #onEndogenousInvalidated: (() => void) | undefined;

  constructor(path: string, options: { clock?: Clock; image?: Uint8Array;
    persist?: (image: Uint8Array, revocationHighWater: number) => void; assertHealthy?: () => void; onPoison?: () => void;
    assertCloseAllowed?: () => void; aroundAccess?: AccessGuard; schemaVersion?: MemorySchema; fanoutFault?: (point: FanoutFault) => void;
    endogenousBoot?: (encoded: string, scope: (id: string) => Scope) => string;
    endogenousMutation?: (encoded: string, scope: (id: string) => Scope) => string; onEndogenousInvalidated?: () => void;
    bindEndogenousWriter?: (write: (expected: string | null, next: string) => void) => void } = {}) {
    if ((options.image || options.persist) && path !== ':memory:') v.fail('DURABLE_MEMORY_ONLY');
    this.#clock = options.clock ?? clock;
    this.#schema = options.schemaVersion ?? 1;
    if (![1,2,3].includes(this.#schema)) v.fail('UNSUPPORTED_SCHEMA');
    this.#db = new DatabaseSync(path, { timeout: 5000, enableForeignKeyConstraints: true,
      enableDoubleQuotedStringLiterals: false, allowExtension: false });
    try {
      if ((options.image || options.persist) && (typeof this.#db.serialize !== 'function' || typeof this.#db.deserialize !== 'function'))
        v.fail('DURABLE_UNSUPPORTED');
      if (options.image) this.#db.deserialize(options.image);
      const version = this.#one('PRAGMA user_version')!.user_version as number;
      if (options.image && version !== this.#schema) v.fail('UNSUPPORTED_SCHEMA');
      if (version !== 0 && version !== this.#schema) v.fail('UNSUPPORTED_SCHEMA');
      if (version === 0 && this.#one("SELECT name FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%'")) v.fail('UNKNOWN_DATABASE');
      if (version !== 0) {
        assertMemoryLayout(this.#db, this.#schema);
      }
      this.#db.exec('PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL; PRAGMA secure_delete=ON; PRAGMA temp_store=MEMORY;');
      if (version === 0) this.#tx(() => {
        this.#db.exec(schemaSQL(this.#schema));
        this.#run('INSERT INTO meta VALUES (?,?)', 'schema_hash', this.#schemaHash());
        this.#run('INSERT INTO meta VALUES (?,?)', 'ledger_key', randomBytes(32).toString('hex'));
        this.#run('INSERT INTO meta VALUES (?,?)', 'layout_hash', this.#layoutHash());
        this.#db.exec(`PRAGMA user_version=${this.#schema}`);
      });
      if (this.#one("SELECT value FROM meta WHERE key='schema_hash'")?.value !== this.#schemaHash()) v.fail('SCHEMA_MISMATCH');
      this.#key = this.#one("SELECT value FROM meta WHERE key='ledger_key'")!.value as string;
      this.#db.enableDefensive(true);
      if (this.#schema === 3) validateMemoryBatchImage(this.#db);
      validateMemoryTraceImage(this.#db);
      if (this.#schema >= 2) {
        validateFanoutImage(this.#db);
        this.#fanout = new DurableFanout(this.#db, () => this.#clock.wall(), options.fanoutFault);
      }
      if (options.image || (this.#schema >= 2 && version !== 0)) {
        if (!this.diagnostics().integrity || !this.diagnostics().foreignKeys) v.fail('DURABLE_CORRUPT');
        this.#db.exec("INSERT INTO memory_fts(memory_fts, rank) VALUES('integrity-check',1);");
        // A process restart never revives worker leases, active artifacts or run tickets.
        const boot = () => {
          const control = this.#one('SELECT value FROM meta WHERE key=?', ENDOGENOUS_CONTROL_KEY)?.value;
          if (control !== undefined && options.endogenousBoot) {
            if (typeof control !== 'string') v.fail('E1_CONTROL_INVALID');
            this.#run('UPDATE meta SET value=? WHERE key=?', options.endogenousBoot(control, id => this.#scope(id)), ENDOGENOUS_CONTROL_KEY);
          }
          this.#db.exec("UPDATE jobs SET lease_owner=NULL,lease_token=NULL,lease_deadline=NULL; UPDATE scopes SET runtime_epoch=runtime_epoch+1; UPDATE artifacts SET status='registered' WHERE status='active';");
        };
        if (this.#fanout) this.#access(() => this.#transaction(boot, false, 'boot')); else boot();
      }
      this.#persist = options.persist;
      this.#assertHealthy = options.assertHealthy;
      this.#onPoison = options.onPoison;
      this.#assertCloseAllowed = options.assertCloseAllowed;
      this.#aroundAccess = options.aroundAccess;
      this.#endogenousMutation = options.endogenousMutation;
      this.#onEndogenousInvalidated = options.onEndogenousInvalidated;
      options.bindEndogenousWriter?.((expected, next) => this.#compareEndogenousControl(expected, next));
    } catch (error) { this.#db.close(); throw error; }
  }

  /** Schema-1 compatibility contract; no boot resets or persistent side effects. */
  static validateImage(image: Uint8Array): { schema: 1; revocationHighWater: number } {
    return { ...inspectMemoryImage(image, 1), schema: 1 };
  }

  #schemaHash(): string { return schemaHash(this.#schema); }
  #layoutHash(): string { return actualLayoutHash(this.#db); }
  #check(): void { if (this.#poisoned) v.fail('DURABLE_UNAVAILABLE'); this.#assertHealthy?.(); }
  #one(sql: string, ...args: SQLInputValue[]): Row | undefined { this.#check(); return this.#db.prepare(sql).get(...args) as Row | undefined; }
  #all(sql: string, ...args: SQLInputValue[]): Row[] { return this.#db.prepare(sql).all(...args) as Row[]; }
  #run(sql: string, ...args: SQLInputValue[]): void { this.#db.prepare(sql).run(...args); }
  #access<T>(body: (accessMarker: object) => T): T {
    const accessMarker = {}; this.#accessMarker = accessMarker;
    if (this.#accessDepth) v.fail('DURABLE_ACCESS_BUSY');
    let attempted = false;
    const run = () => {
      // A repeated operation can fail in #check before entering its native body.
      if (attempted) this.#accessMarker = {}; attempted = true;
      this.#accessDepth++; try { this.#check(); return body(accessMarker); } finally { this.#accessDepth--; }
    };
    const result = !this.#aroundAccess ? run() : this.#aroundAccess(run);
    if (result !== null && (typeof result === 'object' || typeof result === 'function') && typeof (result as any).then === 'function') v.fail('DURABLE_ASYNC_ACCESS');
    return result;
  }
  #tx<T>(body: (accessMarker: object) => T, readOnly = false): T {
    return this.#access(accessMarker => this.#transaction(() => body(accessMarker), readOnly));
  }
  #transaction<T>(body: () => T, readOnly: boolean, phase: 'source' | 'boot' = 'source', frozenAsOf?: number): T {
    this.#check();
    this.#db.exec(readOnly ? 'BEGIN' : 'BEGIN IMMEDIATE');
    let committing = false, committed = false;
    try {
      const before = this.#one('SELECT total_changes() AS n')!.n;
      this.#fanout?.begin(phase, frozenAsOf);
      const result = body();
      if (!readOnly && this.#endogenousMutation) {
        const control = this.#one('SELECT value FROM meta WHERE key=?', ENDOGENOUS_CONTROL_KEY)?.value;
        if (control !== undefined) {
          if (typeof control !== 'string') v.fail('E1_CONTROL_INVALID');
          const next = this.#endogenousMutation(control, id => this.#scope(id));
          if (next !== control) {
            this.#onEndogenousInvalidated?.();
            this.#run('UPDATE meta SET value=? WHERE key=?', next, ENDOGENOUS_CONTROL_KEY);
          }
        }
      }
      if (!readOnly) this.#fanout?.finish(before !== this.#one('SELECT total_changes() AS n')!.n);
      const changed = !readOnly && before !== this.#one('SELECT total_changes() AS n')!.n;
      // FTS5 flushes pending index changes during COMMIT. Serializing before it
      // can capture content rows without their matching inverted index pages.
      // This RAM commit is not an externally acknowledged durable commit: the
      // entire synchronous checkpoint must still succeed before we return.
      committing = true; this.#db.exec('COMMIT'); committed = true;
      if (this.#persist && changed) this.#persist(this.#db.serialize(), this.#revocationHighWater());
      return result;
    } catch (error) {
      // Neither a possibly committed RAM mutation nor uncertain persistence may
      // be used after failure. Body errors can still roll back normally.
      if (this.#persist && committing) { this.#poisoned = true; this.#onPoison?.(); }
      if (!committed) try { this.#db.exec('ROLLBACK'); } catch { /* Fail closed even if COMMIT failed. */ }
      throw error;
    } finally { this.#fanout?.end(); }
  }
  snapshot(): Uint8Array { return this.#access(() => this.#db.serialize()); }
  /** Fixed metadata cell only; this confers no execution authority on raw/legacy stores. */
  endogenousControl(): string | null {
    return this.#access(() => {
      const value = this.#one('SELECT value FROM meta WHERE key=?', ENDOGENOUS_CONTROL_KEY)?.value;
      if (value === undefined) return null;
      if (typeof value !== 'string' || Buffer.byteLength(value) > 16_384) v.fail('E1_CONTROL_LIMIT');
      return value;
    });
  }
  #compareEndogenousControl(expected: string | null, next: string): void {
    if (typeof next !== 'string' || Buffer.byteLength(next) > 16_384) v.fail('E1_CONTROL_LIMIT');
    this.#tx(() => {
      const actual = this.#one('SELECT value FROM meta WHERE key=?', ENDOGENOUS_CONTROL_KEY)?.value ?? null;
      if (actual !== expected) v.fail('E1_CONTROL_CAS');
      this.#run('INSERT INTO meta(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', ENDOGENOUS_CONTROL_KEY, next);
    });
  }
  #continuationRecord(): WorkingStateContinuationRecord | null {
    const value = this.#one('SELECT value FROM meta WHERE key=?', CONTINUATION_KEY)?.value;
    return value === undefined ? null : continuationRecord(value);
  }
  #continuationScope(run: RunTicket, identity: ScopeIdentity, asOf: number): Scope {
    const scope = this.#epoch(run);
    if (scope.runtimeEpoch !== run.runtimeEpoch) v.fail('STALE_RUN');
    if (CONTINUATION_IDENTITY.some(key => scope[key] !== identity[key])) v.fail('CONTINUATION_IDENTITY_MISMATCH');
    this.#activeArtifactMetadata(scope, run.artifactId, asOf);
    return scope;
  }
  /** Artifact authority is separate from the explicitly granted memory pool. Reuse the
   * existing metadata checks without materializing an unrelated artifact source body. */
  #activeArtifactMetadata(scope: Scope, artifactId: string | null, asOf: number): void {
    if (artifactId === null) return;
    const artifact = this.#one('SELECT scope_id,generation,consent_revision,status,refs FROM artifacts WHERE id=? AND scope_id=?', artifactId, scope.id);
    if (!artifact) v.fail('ARTIFACT_NOT_FOUND');
    this.#epoch(this.#epochFrom(artifact));
    if (!scope.learningAllowed || artifact.status === 'revoked') v.fail('ARTIFACT_REVOKED');
    if (artifact.status !== 'active') v.fail('ARTIFACT_NOT_ACTIVE');
    for (const ref of JSON.parse(artifact.refs as string) as SourceRef[]) {
      const row = this.#one('SELECT revision,status,generation FROM nodes WHERE id=? AND scope_id=?', ref.id, scope.id);
      if (!row) v.fail('SOURCE_NOT_FOUND');
      if (row.status !== 'active' || row.revision !== ref.revision || row.generation !== scope.generation) v.fail('STALE_SOURCE');
      const invalid = this.#one(`WITH RECURSIVE ancestry(id) AS (
        SELECT ? UNION SELECT d.parent_id FROM dependencies d JOIN ancestry a ON d.child_id=a.id
      ) SELECT n.id FROM ancestry a JOIN nodes n ON n.id=a.id
        WHERE n.status!='active' OR n.scope_id!=? OR n.generation!=?
        OR (n.valid_from IS NOT NULL AND n.valid_from>?) OR (n.valid_to IS NOT NULL AND n.valid_to<=?) OR EXISTS (
          SELECT 1 FROM dependencies d JOIN nodes p ON p.id=d.parent_id
          WHERE d.child_id=n.id AND p.revision!=d.parent_revision
        ) LIMIT 1`, ref.id, scope.id, scope.generation, asOf, asOf);
      if (invalid) v.fail('STALE_SOURCE');
    }
  }
  /** One optional vault-wide cell. Explicit replacement only; source validity is checked
   * even for UNCHANGED. The existing synchronous persistence callback owns durability. */
  retainWorkingStateContinuation(input: WorkingStateContinuationRetainInput): WorkingStateContinuationRetained {
    const c = continuationData(input, ['run', 'identity', 'grantedRefs', 'slots']);
    const run = continuationRun(c.run), identity = continuationIdentity(c.identity), granted = continuationRefs(c.grantedRefs);
    const { slots, refs } = continuationSlots(c.slots);
    if (refs.some(ref => !granted.some(item => item.id === ref.id && item.revision === ref.revision))) v.fail('CONTINUATION_NOT_GRANTED');
    let calls = 0, observedAccess: object | null = null, nativeResult: WorkingStateContinuationRetained | null = null;
    const result = this.#tx(accessMarker => {
      if (++calls !== 1) v.fail('CONTINUATION_UNCONFIRMED');
      observedAccess = accessMarker;
      const asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      const scope = this.#continuationScope(run, identity, asOf), previous = this.#continuationRecord();
      if (previous && (previous.scope.id !== scope.id || CONTINUATION_IDENTITY.some(key => previous.scope[key] !== scope[key])))
        v.fail('CONTINUATION_SCOPE_MISMATCH');
      this.#retrievalSnapshotAt(scope, refs, asOf);
      const next: WorkingStateContinuationRecord = { version: 1, scope: { id: scope.id, ...identity,
        generation: scope.generation, consentRevision: scope.consentRevision }, slots };
      const encoded = canonical(next);
      // Check our output with the same closed codec before any write.
      continuationRecord(encoded);
      const unchanged = previous !== null && canonical(previous) === encoded;
      if (!unchanged) this.#run('INSERT INTO meta(key,value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value', CONTINUATION_KEY, encoded);
      nativeResult = Object.freeze({ status: unchanged ? 'UNCHANGED' as const : 'RETAINED' as const, asOf });
      return nativeResult;
    });
    if (calls !== 1 || nativeResult === null || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('CONTINUATION_UNCONFIRMED');
    const returnedAt = this.#clock.wall();
    if (!Number.isSafeInteger(returnedAt) || returnedAt < result.asOf) v.fail('CONTINUATION_CLOCK_ROLLBACK');
    if (calls !== 1 || nativeResult === null || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('CONTINUATION_UNCONFIRMED');
    return result;
  }
  /** Only a complete current, newly granted role set can be reselected. A refusal or
   * partial invalidation returns no slots, bodies or refs, and never edits the cell. */
  inspectWorkingStateContinuation(input: WorkingStateContinuationContext): WorkingStateContinuationInspection {
    const c = continuationData(input, ['run', 'identity', 'grantedRefs']);
    const run = continuationRun(c.run), identity = continuationIdentity(c.identity), granted = continuationRefs(c.grantedRefs);
    let calls = 0, observedAccess: object | null = null, nativeResult: WorkingStateContinuationInspection | null = null;
    const result = this.#tx(accessMarker => {
      if (++calls !== 1) v.fail('CONTINUATION_UNCONFIRMED');
      observedAccess = accessMarker;
      const asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      const finish = (value: WorkingStateContinuationInspection): WorkingStateContinuationInspection => {
        nativeResult = frozenCopy(value); return nativeResult;
      };
      let scope: Scope;
      try { scope = this.#continuationScope(run, identity, asOf); }
      catch (error) {
        const code = continuationCode(error);
        if (code === 'CONTINUATION_IDENTITY_MISMATCH') return finish({ status: 'REFUSED', asOf, reason: 'IDENTITY_MISMATCH' });
        if (code !== null && ['SCOPE_NOT_FOUND', 'STALE_SCOPE', 'STALE_CONSENT', 'STALE_RUN', 'ARTIFACT_NOT_FOUND',
          'ARTIFACT_NOT_ACTIVE', 'ARTIFACT_REVOKED', 'SOURCE_NOT_FOUND', 'STALE_SOURCE'].includes(code))
          return finish({ status: 'REFUSED', asOf, reason: 'RUN_UNAVAILABLE' });
        throw error;
      }
      let record: WorkingStateContinuationRecord | null;
      try { record = this.#continuationRecord(); }
      catch (error) {
        if (continuationCode(error) === 'CONTINUATION_RECORD_INVALID') return finish({ status: 'REFUSED', asOf, reason: 'INVALID_RECORD' });
        throw error;
      }
      if (record === null) return finish({ status: 'ABSENT', asOf });
      if (record.scope.id !== scope.id) return finish({ status: 'REFUSED', asOf, reason: 'SCOPE_MISMATCH' });
      if (CONTINUATION_IDENTITY.some(key => record.scope[key] !== scope[key])) return finish({ status: 'REFUSED', asOf, reason: 'IDENTITY_MISMATCH' });
      if (record.scope.generation !== scope.generation || record.scope.consentRevision !== scope.consentRevision)
        return finish({ status: 'REFUSED', asOf, reason: 'RETAINED_AUTHORITY_CHANGED' });
      const roles: WorkingStateContinuationIssue[] = [];
      for (const role of CONTINUATION_ROLES) {
        const ref = record.slots[role];
        if (ref && !granted.some(item => item.id === ref.id && item.revision === ref.revision)) roles.push({ role, reason: 'NOT_GRANTED' });
      }
      // Missing grant is sufficient to require an explicit new choice. Do not read any
      // stored source body in this branch, including an ungranted role that is an ancestor.
      if (roles.length) return finish({ status: 'NEEDS_RESELECT', asOf, roles });
      const { refs } = continuationSlots(record.slots);
      try { this.#retrievalSnapshotAt(scope, refs, asOf); }
      catch (error) {
        if (!CONTINUATION_SOURCE_FAILURES.has(continuationCode(error) ?? '')) throw error;
        const unavailable = new Set<string>();
        for (const ref of refs) {
          try { this.#retrievalSnapshotAt(scope, [ref], asOf); }
          catch (error) {
            if (!CONTINUATION_SOURCE_FAILURES.has(continuationCode(error) ?? '')) throw error;
            unavailable.add(ref.id);
          }
        }
        // A combined closure limit can fail even when each single reference fits.
        for (const role of CONTINUATION_ROLES) {
          const ref = record.slots[role];
          if (ref && (!unavailable.size || unavailable.has(ref.id))) roles.push({ role, reason: 'SOURCE_UNAVAILABLE' });
        }
        return finish({ status: 'NEEDS_RESELECT', asOf, roles });
      }
      return finish({ status: 'RESELECTABLE', asOf, slots: record.slots });
    }, true);
    if (calls !== 1 || nativeResult === null || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('CONTINUATION_UNCONFIRMED');
    const returnedAt = this.#clock.wall();
    if (!Number.isSafeInteger(returnedAt) || returnedAt < result.asOf) v.fail('CONTINUATION_CLOCK_ROLLBACK');
    if (calls !== 1 || nativeResult === null || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('CONTINUATION_UNCONFIRMED');
    return result;
  }
  /** Clear requires the original scope's current run and identity, never a source grant.
   * Stale role references can be forgotten; corrupt/unknown records remain untouched. */
  clearWorkingStateContinuation(input: WorkingStateContinuationClearInput): WorkingStateContinuationCleared {
    const c = continuationData(input, ['run', 'identity']), run = continuationRun(c.run), identity = continuationIdentity(c.identity);
    let calls = 0, observedAccess: object | null = null, nativeResult: WorkingStateContinuationCleared | null = null;
    const result = this.#tx(accessMarker => {
      if (++calls !== 1) v.fail('CONTINUATION_UNCONFIRMED');
      observedAccess = accessMarker;
      const asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      const scope = this.#continuationScope(run, identity, asOf), record = this.#continuationRecord();
      if (record && (record.scope.id !== scope.id || CONTINUATION_IDENTITY.some(key => record.scope[key] !== scope[key])))
        v.fail('CONTINUATION_SCOPE_MISMATCH');
      if (record) this.#run('DELETE FROM meta WHERE key=?', CONTINUATION_KEY);
      nativeResult = Object.freeze({ status: record === null ? 'ABSENT' as const : 'CLEARED' as const, asOf });
      return nativeResult;
    });
    if (calls !== 1 || nativeResult === null || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('CONTINUATION_UNCONFIRMED');
    const returnedAt = this.#clock.wall();
    if (!Number.isSafeInteger(returnedAt) || returnedAt < result.asOf) v.fail('CONTINUATION_CLOCK_ROLLBACK');
    if (calls !== 1 || nativeResult === null || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('CONTINUATION_UNCONFIRMED');
    return result;
  }
  #revocationHighWater(): number { return this.#one('SELECT coalesce(max(id),0) AS n FROM revocations')!.n as number; }
  revocationHighWater(): number { return this.#access(() => this.#revocationHighWater()); }
  #digest(value: unknown): string { return createHmac('sha256', this.#key).update(JSON.stringify(value)).digest('hex'); }
  #ingressDigest(source: string, eventKey: string, domain?: InboxQuoteIngressDomain): string {
    if (domain === undefined) return this.#digest([source,eventKey]);
    if (domain !== 'COMMITTED_INBOX_UTF8_QUOTE_V1') v.fail('INVALID_INPUT');
    return this.#digest([domain,source,eventKey]);
  }
  #scope(id: string): Scope {
    v.text(id, 128);
    const row = this.#one('SELECT * FROM scopes WHERE id=?', id);
    if (!row) v.fail('SCOPE_NOT_FOUND');
    const [tenantId, subjectId, personaId, relationshipId] = JSON.parse(row.identity as string) as string[];
    return { id, tenantId:tenantId!, subjectId:subjectId!, personaId:personaId!, relationshipId:relationshipId!,
      generation:row.generation as number, consentRevision:row.consent_revision as number,
      learningAllowed:row.learning_allowed === 1, runtimeEpoch:row.runtime_epoch as number };
  }
  #epoch(epoch: Epoch): Scope {
    v.object(epoch);
    const scope = this.#scope(epoch.id);
    if (scope.generation !== epoch.generation) v.fail('STALE_SCOPE');
    if (scope.consentRevision !== epoch.consentRevision) v.fail('STALE_CONSENT');
    return scope;
  }
  #epochFrom(row: Row): Epoch {
    return { id:row.scope_id as string, generation:row.generation as number, consentRevision:row.consent_revision as number };
  }
  #node(scopeId: string, id: string): Row {
    const row = this.#one('SELECT * FROM nodes WHERE id=? AND scope_id=?', id, scopeId);
    if (!row) v.fail('SOURCE_NOT_FOUND');
    return row;
  }
  #dependencies(id: string): SourceRef[] {
    return this.#all('SELECT parent_id,parent_revision FROM dependencies WHERE child_id=? ORDER BY parent_id', id)
      .map(r => ({ id:r.parent_id as string, revision:r.parent_revision as number }));
  }
  #valid(scope: Scope, ref: SourceRef, asOf = this.#clock.wall()): Row {
    const row = this.#node(scope.id, ref.id);
    if (row.status !== 'active' || row.revision !== ref.revision || row.generation !== scope.generation) v.fail('STALE_SOURCE');
    // Revocation walks the complete DAG. Revalidation also checks every ancestor,
    // independently of cached search hits and outbox delivery ordering.
    const invalid = this.#one(`WITH RECURSIVE ancestry(id) AS (
      SELECT ? UNION SELECT d.parent_id FROM dependencies d JOIN ancestry a ON d.child_id=a.id
    ) SELECT n.id FROM ancestry a JOIN nodes n ON n.id=a.id
      WHERE n.status!='active' OR n.scope_id!=? OR n.generation!=?
      OR (n.valid_from IS NOT NULL AND n.valid_from>?) OR (n.valid_to IS NOT NULL AND n.valid_to<=?) OR EXISTS (
        SELECT 1 FROM dependencies d JOIN nodes p ON p.id=d.parent_id
        WHERE d.child_id=n.id AND p.revision!=d.parent_revision
      ) LIMIT 1`, ref.id, scope.id, scope.generation, asOf, asOf);
    if (invalid) v.fail('STALE_SOURCE');
    return row;
  }
  #validateRefs(scope: Scope, refs: SourceRef[], asOf?: number): void { for (const ref of refs) this.#valid(scope, ref, asOf); }
  #ancestry(scope: Scope, refs: SourceRef[]): Row[] {
    const found = new Map<string, Row>();
    const remaining = [...refs];
    while (remaining.length) {
      const ref = remaining.pop()!;
      if (found.has(ref.id)) continue;
      const row = this.#valid(scope, ref); found.set(ref.id, row);
      remaining.push(...this.#dependencies(ref.id));
    }
    return [...found.values()];
  }

  ensureScope(value: ScopeIdentity): Scope {
    const identity = v.identity(value);
    return this.#tx(() => {
      this.#run('INSERT OR IGNORE INTO scopes(id,identity) VALUES (?,?)', randomUUID(), identity);
      return this.#scope(this.#one('SELECT id FROM scopes WHERE identity=?', identity)!.id as string);
    });
  }
  scope(id: string): Scope { return this.#access(() => this.#scope(id)); }

  acceptEvent(epoch: Epoch, input: EventInput, domain?: InboxQuoteIngressDomain): Receipt & SourceRef {
    v.object(input);
    v.text(input.source, 128); v.text(input.eventKey, 256);
    if (input.source === PERCEPTUAL_MEMORY_NAMESPACE || input.evidence?.traceSource !== undefined) v.fail('PERCEPTUAL_ATOMIC_PUBLICATION_REQUIRED');
    return this.#tx(() => {
      const scope = this.#epoch(epoch);
      const evidence = v.evidence(input.evidence, scope.subjectId);
      const key = this.#ingressDigest(input.source,input.eventKey,domain);
      const payload = this.#digest(evidence);
      const existing = this.#one('SELECT * FROM ingress WHERE scope_id=? AND key_hash=?', scope.id, key);
      if (existing) {
        if (existing.payload_hash !== payload) v.fail('IDEMPOTENCY_CONFLICT');
        const node = this.#node(scope.id, existing.node_id as string);
        return { id:node.id as string, revision:node.revision as number, currentStatus:node.status as 'active' | 'revoked' };
      }
      const id = randomUUID();
      this.#run(`INSERT INTO nodes(id,scope_id,type,revision,generation,consent_revision,status,body,created_at)
        VALUES (?,?,'event',1,?,?,'active',?,?)`, id, scope.id, scope.generation, scope.consentRevision,
        JSON.stringify(evidence), this.#clock.wall());
      this.#run('INSERT INTO ingress VALUES (?,?,?,?)', scope.id, key, payload, id);
      return { id, revision:1, currentStatus:'active' };
    });
  }

  /** Trusted native-key lookup; no create, mutation or caller-selected asOf. */
  selectedEventForRun(ticket:RunTicket, input:{ source:string; eventKey:string }, domain?: InboxQuoteIngressDomain):
    Readonly<{ ref:Readonly<SourceRef>; evidence:Readonly<Evidence> }> | null {
    const data = (value:unknown, keys:string[]):Record<string,unknown> => {
      if (value === null || typeof value !== 'object' || types.isProxy(value)
        || ![Object.prototype,null].includes(Object.getPrototypeOf(value))) v.fail('INVALID_INPUT');
      const descriptors = Object.getOwnPropertyDescriptors(value);
      if (Reflect.ownKeys(descriptors).length !== keys.length) v.fail('INVALID_INPUT');
      const result:Record<string,unknown> = Object.create(null);
      for (const key of keys) {
        const d = descriptors[key];
        if (!d || !Object.hasOwn(d,'value') || !d.enumerable) v.fail('INVALID_INPUT');
        result[key] = d.value;
      }
      return result;
    };
    const r = data(ticket,['id','generation','consentRevision','runtimeEpoch','artifactId']);
    const i = data(input,['source','eventKey']);
    v.text(r.id,128); v.text(i.source,128); v.text(i.eventKey,256);
    for (const value of [r.id,i.source,i.eventKey])
      if (value.trim()==='' || Buffer.from(value,'utf8').toString('utf8')!==value) v.fail('INVALID_INPUT');
    for (const key of ['generation','consentRevision','runtimeEpoch'])
      if (!Number.isSafeInteger(r[key]) || (r[key] as number) < 0) v.fail('INVALID_INPUT');
    if (r.artifactId !== null) v.text(r.artifactId,128);
    const run = r as unknown as RunTicket, source = i.source, eventKey = i.eventKey;
    return this.#tx(() => {
      const asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      const scope = this.#epoch(run);
      if (scope.runtimeEpoch !== run.runtimeEpoch) v.fail('STALE_RUN');
      if (run.artifactId !== null && this.#artifact(scope,run.artifactId,asOf).status !== 'active')
        v.fail('ARTIFACT_NOT_ACTIVE');
      const row = this.#one('SELECT node_id FROM ingress WHERE scope_id=? AND key_hash=?',scope.id,this.#ingressDigest(source,eventKey,domain));
      if (!row) return null;
      const node = this.#node(scope.id,row.node_id as string), ref = { id:node.id as string, revision:node.revision as number };
      const current = this.#valid(scope,ref,asOf);
      if (current.type !== 'event') v.fail('WRONG_SOURCE_KIND');
      return frozenCopy({ ref,evidence:JSON.parse(current.body as string) as Evidence });
    },true);
  }

  /** Freeze BEFORE inference/training; never re-label old computation with new refs. */
  beginJob(epoch: Epoch, sourceRefs: SourceRef[], kind: 'memory' | 'training' = 'memory', parentArtifactId?: string): Job {
    const requested = v.refs(sourceRefs);
    if (!['memory','training'].includes(kind)) v.fail('INVALID_INPUT');
    return this.#tx(() => {
      const scope = this.#epoch(epoch);
      if (kind === 'training' && !scope.learningAllowed) v.fail('LEARNING_NOT_ALLOWED');
      const all = new Map(requested.map(ref => [ref.id, ref]));
      if (parentArtifactId !== undefined) {
        if (kind !== 'training') v.fail('INVALID_INPUT');
        const parent = this.#artifact(scope, parentArtifactId);
        for (const ref of JSON.parse(parent.refs as string) as SourceRef[]) {
          if (all.has(ref.id) && all.get(ref.id)!.revision !== ref.revision) v.fail('STALE_SOURCE');
          all.set(ref.id, ref);
        }
      }
      if (all.size > 256) v.fail('DEPENDENCY_LIMIT');
      const refs = [...all.values()];
      this.#validateRefs(scope, refs);
      const id = randomUUID();
      this.#run(`INSERT INTO jobs(id,scope_id,kind,generation,consent_revision,refs,status)
        VALUES (?,?,?,?,?,?,'pending')`, id, scope.id, kind, scope.generation, scope.consentRevision, JSON.stringify(refs));
      return { id, epoch:{ id:scope.id, generation:scope.generation, consentRevision:scope.consentRevision }, sourceRefs:refs };
    });
  }
  #job(epoch: Epoch, id: string): Row {
    this.#epoch(epoch);
    const job = this.#one('SELECT * FROM jobs WHERE id=? AND scope_id=?', id, epoch.id);
    if (!job) v.fail('JOB_NOT_FOUND');
    return job;
  }
  /** One durable extraction operation per selected event revision.
   * A terminal failure is never replayed by duplicate ingress. Pending work from
   * a crash is deliberately not auto-restarted by a host message. */
  beginSelectedExtraction(epoch: Epoch, ref: SourceRef): { job: Job } | { receipt: Receipt } {
    const refs = v.refs([ref]);
    return this.#tx(() => {
      const scope = this.#epoch(epoch); this.#validateRefs(scope, refs);
      if (this.#node(scope.id, ref.id).type !== 'event') v.fail('INVALID_INPUT');
      // Scope/source revisions already identify the frozen evidence. Do not add
      // current consent here: reauthentication must not restart a failed job.
      const id = `selected-v1:${this.#digest([scope.id,refs])}`;
      const existing = this.#one('SELECT * FROM jobs WHERE id=?', id);
      if (existing) {
        this.#memoryJobMode(existing, false);
        if (existing.result_id !== null) {
          const result = this.#node(scope.id, existing.result_id as string);
          return { receipt:{ id:result.id as string, currentStatus:result.status as 'active' | 'revoked' } };
        }
        v.fail(existing.status === 'pending' ? 'EXTRACTION_IN_PROGRESS' : 'EXTRACTION_TERMINATED');
      }
      this.#run("INSERT INTO jobs(id,scope_id,kind,generation,consent_revision,refs,status) VALUES (?,?,'memory',?,?,?,'pending')",
        id, scope.id, scope.generation, scope.consentRevision, JSON.stringify(refs));
      return { job:{ id, epoch:{ id:scope.id, generation:scope.generation, consentRevision:scope.consentRevision }, sourceRefs:refs } };
    });
  }
  /** A new selected event and one prior inference share the event's original once slot.
   * Changing the prior never creates another extraction or rewrites a committed job. */
  beginSelectedReinterpretation(run: RunTicket, eventRef: SourceRef, priorInferenceRef: SourceRef): { job: Job } | { receipt: Receipt } {
    const ticket = Object.freeze(continuationRun(run));
    // Copy and validate before the access guard/clock can mutate caller-owned inputs.
    const refs = Object.freeze(v.refs([eventRef, priorInferenceRef]).map(ref => Object.freeze(continuationRef(ref))));
    const event = refs[0]!, prior = refs[1]!;
    return this.#tx(() => {
      const asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      const scope = this.#epoch(ticket);
      if (scope.runtimeEpoch !== ticket.runtimeEpoch) v.fail('STALE_RUN');
      if (ticket.artifactId !== null && this.#artifact(scope, ticket.artifactId, asOf).status !== 'active')
        v.fail('ARTIFACT_NOT_ACTIVE');
      if (this.#valid(scope, event, asOf).type !== 'event' || this.#node(scope.id, prior.id).type !== 'memory')
        v.fail('INVALID_INPUT');
      const selected = this.#retrievalSnapshotAt(scope, [prior], asOf).selected[0]!;
      if (selected.memory.kind !== 'belief' || selected.memory.basis !== 'inference'
        || selected.rootEventRefs.some(root => root.id === event.id)) v.fail('INVALID_INPUT');
      // Byte-identical to beginSelectedExtraction: only this event identifies the slot.
      const id = `selected-v1:${this.#digest([scope.id, v.refs([event])])}`;
      const existing = this.#one('SELECT * FROM jobs WHERE id=?', id);
      if (existing) {
        this.#memoryJobMode(existing, false);
        if (existing.result_id === null)
          v.fail(existing.status === 'pending' ? 'EXTRACTION_IN_PROGRESS' : 'EXTRACTION_TERMINATED');
        const original = v.refs(JSON.parse(existing.refs as string) as SourceRef[]);
        if (original.length !== refs.length || !refs.every(ref => original.some(item => item.id === ref.id && item.revision === ref.revision)))
          v.fail('IDEMPOTENCY_CONFLICT');
        const result = this.#node(scope.id, existing.result_id as string);
        return { receipt:{ id:result.id as string, currentStatus:result.status as 'active' | 'revoked' } };
      }
      this.#run("INSERT INTO jobs(id,scope_id,kind,generation,consent_revision,refs,status) VALUES (?,?,'memory',?,?,?,'pending')",
        id, scope.id, scope.generation, scope.consentRevision, JSON.stringify(refs));
      return { job:{ id, epoch:{ id:scope.id, generation:scope.generation, consentRevision:scope.consentRevision },
        sourceRefs:refs.map(ref => ({ ...ref })) } };
    });
  }
  #memoryJobMode(job: Row, batch: boolean): void {
    if ((job.batch_sha256 !== null && job.batch_sha256 !== undefined) !== batch) v.fail('MEMORY_JOB_MODE_MISMATCH');
  }
  #batchScope(run: RunTicket, asOf: number): Scope {
    if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
    const scope = this.#epoch(run);
    if (scope.runtimeEpoch !== run.runtimeEpoch) v.fail('STALE_RUN');
    if (run.artifactId !== null && this.#artifact(scope, run.artifactId, asOf).status !== 'active') v.fail('ARTIFACT_NOT_ACTIVE');
    return scope;
  }
  #batchSource(job: Row): SourceRef {
    const refs = v.refs(JSON.parse(job.refs as string) as SourceRef[]);
    if (refs.length !== 1 || job.id !== `selected-v1:${this.#digest([job.scope_id, refs])}`) v.fail('MEMORY_BATCH_CORRUPT');
    return refs[0]!;
  }
  #batchReceipt(scope: Scope, job: Row, asOf: number): MemoryBatchReceipt {
    const rows = this.#all('SELECT * FROM memory_batch_results WHERE job_id=? ORDER BY ordinal', job.id as string);
    if (rows.length === 0) v.fail(job.status === 'pending' ? 'EXTRACTION_IN_PROGRESS' : 'EXTRACTION_TERMINATED');
    if (rows.length !== job.batch_count || !['published','revoked'].includes(job.status as string)) v.fail('MEMORY_BATCH_CORRUPT');
    const event = this.#batchSource(job);
    if (this.#valid(scope, event, asOf).type !== 'event') v.fail('MEMORY_BATCH_CORRUPT');
    let previous = -1;
    const results = rows.map((row, ordinal) => {
      if (row.ordinal !== ordinal || typeof row.output_index !== 'number' || !Number.isInteger(row.output_index)
        || row.output_index <= previous || row.output_index > 15 || row.memory_revision !== 1) v.fail('MEMORY_BATCH_CORRUPT');
      previous = row.output_index;
      const ref = { id: row.memory_id as string, revision: row.memory_revision as number };
      // Receipt metadata is not readable memory content. A future/expired or revoked
      // result keeps its original ref; only Store.read decides whether its body is visible.
      const node = this.#node(scope.id, ref.id), refs = this.#dependencies(ref.id);
      if (node.type !== 'memory' || node.revision !== ref.revision || node.generation !== job.generation
        || node.consent_revision !== job.consent_revision || refs.length !== 1 || refs[0]!.id !== event.id
        || refs[0]!.revision !== event.revision) v.fail('MEMORY_BATCH_CORRUPT');
      return { outputIndex: row.output_index, ref, currentStatus: node.status as Receipt['currentStatus'] };
    });
    return frozenCopy({ jobId: job.id as string, batchSha256: job.batch_sha256 as string, results });
  }
  /** Bind already formed, host-approved new facts to the ORIGINAL selected event once slot.
   * No model call, grant, proposal body persistence, or restartable pending-job lookup. */
  beginSelectedMemoryBatch(run: RunTicket, eventRef: SourceRef, input: ApprovedMemoryBatch): { job: Job; batchSha256: string } {
    if (this.#schema !== 3) v.fail('MEMORY_BATCH_SCHEMA_REQUIRED');
    const ticket = Object.freeze(continuationRun(run)), event = Object.freeze(continuationRef(eventRef));
    const batch = captureApprovedBatch(input), digest = approvedBatchSha(ticket, event, batch);
    return this.#tx(() => {
      const scope = this.#batchScope(ticket, this.#clock.wall());
      if (this.#valid(scope, event).type !== 'event') v.fail('INVALID_INPUT');
      const refs = [event], id = `selected-v1:${this.#digest([scope.id, refs])}`;
      const existing = this.#one('SELECT * FROM jobs WHERE id=?', id);
      if (existing) {
        this.#memoryJobMode(existing, true);
        if (existing.status === 'published' || this.#one('SELECT 1 FROM memory_batch_results WHERE job_id=?', id)) v.fail('BATCH_ALREADY_PUBLISHED');
        v.fail(existing.status === 'pending' ? 'EXTRACTION_IN_PROGRESS' : 'EXTRACTION_TERMINATED');
      }
      for (const item of batch.items) this.#proposalSources(scope, refs, item.proposal);
      const asOf = this.#clock.wall(); this.#batchScope(ticket, asOf); this.#validateRefs(scope, refs, asOf);
      for (const { proposal } of batch.items) if (proposal.validTo !== null && proposal.validTo <= asOf) v.fail('EXPIRED_PROPOSAL');
      this.#run(`INSERT INTO jobs(id,scope_id,kind,generation,consent_revision,refs,status,batch_sha256,batch_count)
        VALUES (?,?,'memory',?,?,?,'pending',?,?)`, id, scope.id, scope.generation, scope.consentRevision, JSON.stringify(refs), digest, batch.items.length);
      return { job: { id, epoch: { id: scope.id, generation: scope.generation, consentRevision: scope.consentRevision },
        sourceRefs: refs.map(ref => ({ ...ref })) }, batchSha256: digest };
    });
  }
  /** One native transaction for all nodes, dependencies, search/outbox rows, ordered
   * results and published state. Original synchronous persistence/poison owns durability. */
  publishApprovedMemoryBatch(run: RunTicket, jobId: string, token: string, input: ApprovedMemoryBatch): MemoryBatchReceipt {
    if (this.#schema !== 3) v.fail('MEMORY_BATCH_SCHEMA_REQUIRED');
    const ticket = Object.freeze(continuationRun(run)), batch = captureApprovedBatch(input);
    v.text(jobId, 256); v.text(token, 128);
    return this.#tx(() => {
      const job = this.#job(ticket, jobId); this.#memoryJobMode(job, true);
      const event = this.#batchSource(job), digest = approvedBatchSha(ticket, event, batch);
      let scope = this.#batchScope(ticket, this.#clock.wall());
      if (job.batch_sha256 !== digest || job.batch_count !== batch.items.length) v.fail('IDEMPOTENCY_CONFLICT');
      if (job.status === 'published' || this.#one('SELECT 1 FROM memory_batch_results WHERE job_id=?', jobId)) {
        if (job.lease_token !== token) v.fail('LEASE_LOST');
        return this.#batchReceipt(scope, job, this.#clock.wall());
      }
      scope = this.#jobGuard(job); this.#lease(job, token);
      if (this.#valid(scope, event).type !== 'event') v.fail('INVALID_INPUT');
      for (const item of batch.items) this.#proposalSources(scope, [event], item.proposal);
      this.#lease(job, token);
      const asOf = this.#clock.wall(); scope = this.#batchScope(ticket, asOf); this.#validateRefs(scope, [event], asOf);
      for (const { proposal } of batch.items) if (proposal.validTo !== null && proposal.validTo <= asOf) v.fail('EXPIRED_PROPOSAL');
      const results = this.#insertMemoryBatch(scope, event, jobId, batch, asOf);
      return frozenCopy({ jobId, batchSha256: digest, results });
    });
  }
  /** Cold read uses today's native run/event gates and the stored binding. It never
   * rehashes with the new run, claims a lease, or exposes pending work for replay. */
  readSelectedMemoryBatch(run: RunTicket, eventRef: SourceRef): MemoryBatchReceipt | null {
    if (this.#schema !== 3) v.fail('MEMORY_BATCH_SCHEMA_REQUIRED');
    const ticket = Object.freeze(continuationRun(run)), event = Object.freeze(continuationRef(eventRef));
    let calls = 0, observedAccess: object | null = null, nativeResult: MemoryBatchReceipt | null | undefined;
    const result = this.#tx(accessMarker => {
      if (++calls !== 1) v.fail('MEMORY_BATCH_READ_UNCONFIRMED');
      observedAccess = accessMarker;
      const asOf = this.#clock.wall(), scope = this.#batchScope(ticket, asOf);
      if (this.#valid(scope, event, asOf).type !== 'event') v.fail('INVALID_INPUT');
      const id = `selected-v1:${this.#digest([scope.id, [event]])}`, job = this.#one('SELECT * FROM jobs WHERE id=?', id);
      if (!job) { nativeResult = null; return nativeResult; }
      this.#memoryJobMode(job, true); nativeResult = this.#batchReceipt(scope, job, asOf); return nativeResult;
    }, true);
    // The outer access guard has finished. Require the one original result (including
    // a native null) and no intervening native access/close or poison. No callbacks follow.
    if (calls !== 1 || nativeResult === undefined || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('MEMORY_BATCH_READ_UNCONFIRMED');
    return result;
  }
  /** Shared original batch writes. Both publication entries use the same nodes, DAG, FTS, outbox and results. */
  #insertMemoryBatch(scope: Scope, event: SourceRef | readonly SourceRef[], jobId: string, batch: ApprovedMemoryBatch, asOf: number): MemoryBatchReceipt['results'] {
    const results: MemoryBatchReceipt['results'][number][] = [];
    for (const [ordinal, item] of batch.items.entries()) {
      const memoryId = randomUUID(), draft = item.proposal;
      this.#run(`INSERT INTO nodes(id,scope_id,type,revision,generation,consent_revision,status,body,search_text,created_at,valid_from,valid_to)
        VALUES (?,?,'memory',1,?,?,'active',?,?,?,?,?)`, memoryId, scope.id, scope.generation, scope.consentRevision,
        JSON.stringify(draft), draft.statement, asOf, draft.validFrom, draft.validTo);
      for (const parent of Array.isArray(event) ? event : [event as SourceRef])
        this.#run('INSERT INTO dependencies VALUES (?,?,?)', memoryId, parent.id, parent.revision);
      this.#run('INSERT INTO memory_fts(node_id,statement) VALUES (?,?)', memoryId, draft.statement);
      this.#run('UPDATE nodes SET projection_visible=? WHERE id=?', Number(draft.validFrom === null || draft.validFrom <= asOf), memoryId);
      this.#run("INSERT INTO outbox(scope_id,node_id,node_revision,status) VALUES (?,?,1,'pending')", scope.id, memoryId);
      this.#run('INSERT INTO memory_batch_results(job_id,ordinal,output_index,memory_id,memory_revision) VALUES (?,?,?,?,1)',
        jobId, ordinal, item.outputIndex, memoryId);
      results.push({ outputIndex: item.outputIndex, ref: { id: memoryId, revision: 1 }, currentStatus: 'active' });
    }
    this.#run("UPDATE jobs SET status='published' WHERE id=?", jobId);
    return results;
  }
  /** Explicit approval of one native percept. All permanent data is processed: no original
   * turn, quote, model request/response or media enters this transaction. Corrections invalidate
   * only the exact approved source refs, atomically with the new once slot and publication. */
  publishApprovedPerceptualMemories(run: RunTicket, input: ApprovedPerceptualMemories): PerceptualMemoryReceipt {
    if (this.#schema !== 3) v.fail('MEMORY_BATCH_SCHEMA_REQUIRED');
    const ticket = Object.freeze(continuationRun(run)), data = jsonFields(copyJson(input), ['source', 'items']);
    const source = capturePerceptualMemorySource(data.source);
    if (source.version !== 1) v.fail('FORMATION_APPROVAL_MISMATCH');
    if (!Array.isArray(data.items) || data.items.length !== source.approvedItemIds.length) v.fail('FORMATION_APPROVAL_MISMATCH');
    const contributors = new Set<number>();
    const items = data.items.map((value, ordinal) => {
      const i = jsonFields(value, ['itemId', 'proposal']);
      if (i.itemId !== source.approvedItemIds[ordinal]) v.fail('FORMATION_APPROVAL_MISMATCH');
      const p = v.proposal(jsonFields(i.proposal, ['kind', 'basis', 'statement', 'validFrom', 'validTo', 'trace']) as Proposal);
      if (p.trace === undefined || p.trace.contributors[0]!.itemId !== i.itemId) v.fail('FORMATION_APPROVAL_MISMATCH');
      assertTraceSource(p.trace, source);
      for (const c of p.trace.contributors) {
        if (contributors.has(c.itemId)) v.fail('FORMATION_APPROVAL_MISMATCH'); contributors.add(c.itemId);
      }
      return { outputIndex: i.itemId as number, proposal: p };
    });
    const eventEvidence = perceptualSourceEvidence(source), nativeKey = perceptualMemoryNativeKey(source.record);
    return this.#tx(() => {
      const asOf = this.#clock.wall(), scope = this.#batchScope(ticket, asOf);
      const key = this.#ingressDigest(PERCEPTUAL_MEMORY_NAMESPACE, nativeKey);
      // A tombstone, earlier subset, or UNKNOWN commit never becomes another publish opportunity.
      if (this.#one('SELECT node_id FROM ingress WHERE scope_id=? AND key_hash=?', scope.id, key)) v.fail('PERCEPTUAL_ALREADY_CONSUMED');
      if (items.length && source.referenceDigest === undefined) v.fail('PERCEPTUAL_MEMORY_MODEL_REFERENCE_REQUIRED');
      for (const { proposal } of items) if (proposal.validTo !== null && proposal.validTo <= asOf) v.fail('EXPIRED_PROPOSAL');
      for (const target of source.invalidations) {
        const node = this.#valid(scope, target.sourceRef, asOf);
        if (node.type !== 'event') v.fail('PERCEPTUAL_TARGET_SOURCE_REQUIRED');
        capturePerceptualMemorySource((JSON.parse(node.body as string) as Evidence).traceSource);
      }
      const event: SourceRef = { id: randomUUID(), revision: 1 };
      this.#run(`INSERT INTO nodes(id,scope_id,type,revision,generation,consent_revision,status,body,created_at)
        VALUES (?,?,'event',1,?,?,'active',?,?)`, event.id, scope.id, scope.generation, scope.consentRevision, JSON.stringify(eventEvidence), asOf);
      this.#run('INSERT INTO ingress VALUES (?,?,?,?)', scope.id, key, this.#digest({ source, items }), event.id);
      for (const target of source.invalidations) {
        this.#invalidate(scope, target.sourceRef.id);
        this.#ledger(scope, target.sourceRef.id, source.topology[target.itemId]!.op === 'correct' ? 'source_corrected' : 'source_revoked');
      }
      if (items.length > 0) {
        const batch: ApprovedMemoryBatch = { operation: 'save_new', formationSha256: source.formationSha256, items };
        const jobId = `selected-v1:${this.#digest([scope.id, [event]])}`, batchSha256 = approvedBatchSha(ticket, event, batch);
        this.#run(`INSERT INTO jobs(id,scope_id,kind,generation,consent_revision,refs,status,batch_sha256,batch_count)
          VALUES (?,?,'memory',?,?,?,'pending',?,?)`, jobId, scope.id, scope.generation, scope.consentRevision, JSON.stringify([event]), batchSha256, items.length);
        this.#insertMemoryBatch(scope, event, jobId, batch, asOf);
      }
      return this.#perceptualReceipt(scope, event.id);
    });
  }
  /** Whole-dialogue approval. One original event/once slot per committed percept; every
   * output keeps the complete context closure AND exact evidence.turn coordinates in trace v2.
   * A group ingress index permits receipt-only cold lookup, including an empty/revoked batch. */
  publishApprovedDialogueMemories(run: RunTicket, input: ApprovedDialogueMemories): DialogueMemoryReceipt {
    if (this.#schema !== 3) v.fail('MEMORY_BATCH_SCHEMA_REQUIRED');
    const ticket = Object.freeze(continuationRun(run)), data = jsonFields(copyJson(input), ['sources', 'items']);
    if (!Array.isArray(data.sources) || data.sources.length < 1 || data.sources.length > 32) v.fail('FORMATION_APPROVAL_MISMATCH');
    const sources = data.sources.map(value => {
      const source = capturePerceptualMemorySource(value);
      if (source.version !== 2) v.fail('FORMATION_APPROVAL_MISMATCH');
      return source;
    });
    const records = captureDialogueRecords(sources.map(s => s.record)), first = sources[0]!;
    const { record: _r, dialogue: _d, ...common } = first;
    for (const [index, source] of sources.entries()) {
      const { record, dialogue, ...rest } = source;
      if (canonical(rest) !== canonical(common) || dialogue.index !== index || dialogue.count !== sources.length
        || dialogue.recordsSha256 !== traceDigest(records)) v.fail('FORMATION_APPROVAL_MISMATCH');
    }
    if (!Array.isArray(data.items) || data.items.length !== first.approvedItemIds.length) v.fail('FORMATION_APPROVAL_MISMATCH');
    const contributors = new Set<number>();
    const items = data.items.map((value, ordinal) => {
      const item = jsonFields(value, ['itemId', 'proposal']);
      if (item.itemId !== first.approvedItemIds[ordinal]) v.fail('FORMATION_APPROVAL_MISMATCH');
      const proposal = v.proposal(jsonFields(item.proposal, ['kind', 'basis', 'statement', 'validFrom', 'validTo', 'trace']) as Proposal);
      if (proposal.trace?.version !== 2 || proposal.trace.contributors[0]!.itemId !== item.itemId) v.fail('FORMATION_APPROVAL_MISMATCH');
      for (const source of sources) assertTraceSource(proposal.trace, source);
      for (const contributor of proposal.trace.contributors) {
        if (contributors.has(contributor.itemId)) v.fail('FORMATION_APPROVAL_MISMATCH'); contributors.add(contributor.itemId);
      }
      return { outputIndex: item.itemId as number, proposal };
    });
    return this.#tx(() => {
      const asOf = this.#clock.wall(), scope = this.#batchScope(ticket, asOf);
      const keys = records.map(r => this.#ingressDigest(PERCEPTUAL_MEMORY_NAMESPACE, perceptualMemoryNativeKey(r)));
      const groupKey = this.#ingressDigest(PERCEPTUAL_DIALOGUE_NAMESPACE, traceDigest(records.map(perceptualMemoryNativeKey)));
      for (const key of [...keys, groupKey]) if (this.#one('SELECT node_id FROM ingress WHERE scope_id=? AND key_hash=?', scope.id, key))
        v.fail('PERCEPTUAL_ALREADY_CONSUMED');
      if (items.length && first.referenceDigest === undefined) v.fail('PERCEPTUAL_MEMORY_MODEL_REFERENCE_REQUIRED');
      for (const { proposal } of items) if (proposal.validTo !== null && proposal.validTo <= asOf) v.fail('EXPIRED_PROPOSAL');
      for (const target of first.invalidations) {
        const node = this.#valid(scope, target.sourceRef, asOf);
        if (node.type !== 'event') v.fail('PERCEPTUAL_TARGET_SOURCE_REQUIRED');
        capturePerceptualMemorySource((JSON.parse(node.body as string) as Evidence).traceSource);
      }
      const events: SourceRef[] = [], payload = this.#digest({ sources, items });
      for (const [index, source] of sources.entries()) {
        const event = { id: randomUUID(), revision: 1 }; events.push(event);
        this.#run(`INSERT INTO nodes(id,scope_id,type,revision,generation,consent_revision,status,body,created_at)
          VALUES (?,?,'event',1,?,?,'active',?,?)`, event.id, scope.id, scope.generation, scope.consentRevision,
          JSON.stringify(perceptualSourceEvidence(source)), asOf);
        this.#run('INSERT INTO ingress VALUES (?,?,?,?)', scope.id, keys[index]!, payload, event.id);
      }
      this.#run('INSERT INTO ingress VALUES (?,?,?,?)', scope.id, groupKey, this.#digest(records), events[0]!.id);
      for (const target of first.invalidations) {
        this.#invalidate(scope, target.sourceRef.id);
        this.#ledger(scope, target.sourceRef.id, first.topology[target.itemId]!.op === 'correct' ? 'source_corrected' : 'source_revoked');
      }
      if (items.length > 0) {
        const batch: ApprovedMemoryBatch = { operation: 'save_new', formationSha256: first.formationSha256, items };
        const jobId = `dialogue-v2:${this.#digest([scope.id, events])}`;
        this.#run(`INSERT INTO jobs(id,scope_id,kind,generation,consent_revision,refs,status,batch_sha256,batch_count)
          VALUES (?,?,'memory',?,?,?,'pending',?,?)`, jobId, scope.id, scope.generation, scope.consentRevision,
          JSON.stringify(events), this.#digest([ticket, records, batch]), items.length);
        this.#insertMemoryBatch(scope, events, jobId, batch, asOf);
      }
      return this.#dialogueReceipt(scope, events);
    });
  }
  #dialogueReceipt(scope: Scope, sourceRefs: readonly SourceRef[]): DialogueMemoryReceipt {
    const nodes = sourceRefs.map(ref => this.#node(scope.id, ref.id));
    if (nodes.some((n, i) => n.type !== 'event' || n.revision !== sourceRefs[i]!.revision)) v.fail('MEMORY_TRACE_CORRUPT');
    const jobId = `dialogue-v2:${this.#digest([scope.id, sourceRefs])}`;
    const results = this.#all(`SELECT r.output_index,r.memory_id,r.memory_revision,n.status FROM memory_batch_results r
      JOIN nodes n ON n.id=r.memory_id WHERE r.job_id=? ORDER BY r.ordinal`, jobId).map(row => ({
        itemId: row.output_index as number, ref: { id: row.memory_id as string, revision: row.memory_revision as number },
        currentStatus: row.status as 'active' | 'revoked',
      }));
    return frozenCopy({ sourceRefs, currentStatus: nodes.every(n => n.status === 'active') ? 'active' : 'revoked', results });
  }
  readDialogueMemoryReceipt(run: RunTicket, input: readonly DialogueRecordRef[]): DialogueMemoryReceipt | null {
    if (this.#schema !== 3) v.fail('MEMORY_BATCH_SCHEMA_REQUIRED');
    const ticket = Object.freeze(continuationRun(run)), records = captureDialogueRecords(input);
    return this.#tx(() => {
      const scope = this.#batchScope(ticket, this.#clock.wall());
      const groupKey = this.#ingressDigest(PERCEPTUAL_DIALOGUE_NAMESPACE, traceDigest(records.map(perceptualMemoryNativeKey)));
      const group = this.#one('SELECT * FROM ingress WHERE scope_id=? AND key_hash=?', scope.id, groupKey);
      if (!group) return null;
      if (group.payload_hash !== this.#digest(records)) v.fail('IDEMPOTENCY_CONFLICT');
      const sourceRefs = records.map(record => {
        const row = this.#one('SELECT node_id FROM ingress WHERE scope_id=? AND key_hash=?', scope.id,
          this.#ingressDigest(PERCEPTUAL_MEMORY_NAMESPACE, perceptualMemoryNativeKey(record)));
        if (!row) v.fail('MEMORY_TRACE_CORRUPT');
        return { id: row.node_id as string, revision: 1 };
      });
      if (sourceRefs[0]!.id !== group.node_id) v.fail('MEMORY_TRACE_CORRUPT');
      return this.#dialogueReceipt(scope, sourceRefs);
    }, true);
  }
  #perceptualReceipt(scope: Scope, eventId: string): PerceptualMemoryReceipt {
    const event = this.#node(scope.id, eventId), sourceRef = { id: eventId, revision: event.revision as number };
    if (event.type !== 'event' || event.revision !== 1) v.fail('MEMORY_TRACE_CORRUPT');
    const results = this.#all(`SELECT r.output_index,r.memory_id,r.memory_revision,n.status FROM memory_batch_results r
      JOIN nodes n ON n.id=r.memory_id JOIN dependencies d ON d.child_id=r.memory_id
      WHERE d.parent_id=? ORDER BY r.ordinal`, eventId).map(row => ({
        itemId: row.output_index as number, ref: { id: row.memory_id as string, revision: row.memory_revision as number },
        currentStatus: row.status as 'active' | 'revoked',
      }));
    return frozenCopy({ sourceRef, currentStatus: event.status as 'active' | 'revoked', results });
  }
  /** Receipt-only inspection, including a retained native tombstone. Never fetches a percept,
   * returns its body, resumes an unpublished job, or treats the locator as an access capability. */
  readPerceptualMemoryReceipt(run: RunTicket, input: ToolRecordRef): PerceptualMemoryReceipt | null {
    if (this.#schema !== 3) v.fail('MEMORY_BATCH_SCHEMA_REQUIRED');
    const ticket = Object.freeze(continuationRun(run)), nativeKey = perceptualMemoryNativeKey(captureToolRecordRef(input));
    return this.#tx(() => {
      const scope = this.#batchScope(ticket, this.#clock.wall());
      const existing = this.#one('SELECT node_id FROM ingress WHERE scope_id=? AND key_hash=?', scope.id,
        this.#ingressDigest(PERCEPTUAL_MEMORY_NAMESPACE, nativeKey));
      return existing === undefined ? null : this.#perceptualReceipt(scope, existing.node_id as string);
    }, true);
  }
  #jobGuard(job: Row): Scope {
    const scope = this.#epoch(this.#epochFrom(job));
    if (job.status !== 'pending') v.fail('JOB_NOT_PENDING');
    if (job.kind === 'training' && !scope.learningAllowed) v.fail('LEARNING_NOT_ALLOWED');
    this.#validateRefs(scope, JSON.parse(job.refs as string));
    return scope;
  }
  claimLease(epoch: Epoch, id: string, ttlMs = 30_000): Lease {
    if (!Number.isSafeInteger(ttlMs) || ttlMs < 1 || ttlMs > 300_000) v.fail('INVALID_INPUT');
    return this.#tx(() => {
      const job = this.#job(epoch, id); this.#jobGuard(job);
      if (job.lease_owner === this.#owner && job.lease_deadline !== null && this.#clock.monotonic() < (job.lease_deadline as number)) v.fail('LEASE_BUSY');
      const token = randomUUID();
      // A reopened authority cannot inherit process-monotonic leases. Reclaim fences
      // the old owner and always requires a new token; the single-service contract applies.
      this.#run('UPDATE jobs SET lease_owner=?,lease_token=?,lease_deadline=?,draft=NULL WHERE id=?',
        this.#owner, token, this.#clock.monotonic() + ttlMs, id);
      return { token, expiresAt:this.#clock.wall() + ttlMs };
    });
  }
  #lease(job: Row, token: string): void {
    if (job.lease_owner !== this.#owner || job.lease_token !== token) v.fail('LEASE_LOST');
    if (job.lease_deadline === null || this.#clock.monotonic() >= (job.lease_deadline as number)) v.fail('LEASE_EXPIRED');
  }
  /** Read-only currentness proof for the caller's exact frozen memory job and
   * original lease. Returns no body, draft or token; never persists or fans out. */
  validateMemoryJobLease(job: Job, token: string): Readonly<Scope> {
    v.object(job); v.text(job.id, 256); v.object(job.epoch); v.text(token, 128);
    const id = job.id, epoch: Epoch = { id:job.epoch.id, generation:job.epoch.generation, consentRevision:job.epoch.consentRevision };
    const refs = JSON.stringify(v.refs(job.sourceRefs));
    return this.#tx(() => {
      const row = this.#job(epoch, id);
      if (row.kind !== 'memory') v.fail('WRONG_JOB_KIND');
      // The stored row, not the caller's copy, is authoritative for epoch and refs.
      if (row.generation !== epoch.generation || row.consent_revision !== epoch.consentRevision || row.refs !== refs) v.fail('JOB_MISMATCH');
      const scope = this.#jobGuard(row); this.#lease(row, token);
      this.#ancestry(scope, JSON.parse(row.refs as string));
      return Object.freeze({ ...scope });
    }, true);
  }
  /** Read-only proof for the exact frozen training job and original lease.
   * Stored kind, epoch and sources are authoritative; no renewal or admission. */
  validateTrainingJobLease(job: Job, token: string): Readonly<Scope> {
    const copied = copyJson({ job, token }) as unknown as { job: Job; token: string };
    job = copied.job; token = copied.token;
    v.object(job); v.text(job.id, 256); v.object(job.epoch); v.text(token, 128);
    const id = job.id, epoch: Epoch = { id:job.epoch.id, generation:job.epoch.generation, consentRevision:job.epoch.consentRevision };
    // Native training jobs can inherit up to 256 refs; direct inputs still use v.refs' 32 limit.
    if (!Array.isArray(job.sourceRefs) || job.sourceRefs.length < 1 || job.sourceRefs.length > 256) v.fail('INVALID_INPUT');
    const seen = new Set<string>();
    const refs = JSON.stringify(job.sourceRefs.map(ref => {
      const checked = v.refs([ref])[0]!;
      if (seen.has(checked.id)) v.fail('INVALID_INPUT');
      seen.add(checked.id); return checked;
    }));
    let calls = 0, observedAccess: object | null = null, nativeResult: Readonly<Scope> | null = null;
    const result = this.#tx(accessMarker => {
      if (++calls !== 1) v.fail('TRAINING_LEASE_UNCONFIRMED');
      observedAccess = accessMarker;
      const row = this.#job(epoch, id);
      if (row.kind !== 'training') v.fail('WRONG_JOB_KIND');
      if (row.generation !== epoch.generation || row.consent_revision !== epoch.consentRevision || row.refs !== refs) v.fail('JOB_MISMATCH');
      const scope = this.#jobGuard(row); this.#lease(row, token);
      this.#ancestry(scope, JSON.parse(row.refs as string));
      nativeResult = Object.freeze({ ...scope }); return nativeResult;
    }, true);
    // The outer guard has finished. No callbacks, clocks or database reads here:
    // require this one native result and no intervening native access/close attempt.
    if (calls !== 1 || nativeResult === null || result !== nativeResult ||
      observedAccess !== this.#accessMarker || this.#poisoned) v.fail('TRAINING_LEASE_UNCONFIRMED');
    return result;
  }
  /** Terminal cleanup uses the frozen epoch even after a purge. An expired
   * worker can clean up its lease, but never a replacement owner's lease. */
  abandonJob(job: Job, token?: string): boolean {
    return this.#tx(() => {
      const row = this.#one('SELECT * FROM jobs WHERE id=? AND scope_id=?', job.id, job.epoch.id);
      if (!row || row.status !== 'pending' || row.generation !== job.epoch.generation ||
        row.consent_revision !== job.epoch.consentRevision) return false;
      if (token === undefined ? row.lease_token !== null :
        row.lease_token !== token || row.lease_owner !== this.#owner) return false;
      this.#run("UPDATE jobs SET status='revoked',draft=NULL,lease_owner=NULL,lease_token=NULL,lease_deadline=NULL WHERE id=?", job.id);
      return true;
    });
  }
  jobEvidence(epoch: Epoch, id: string, token: string): Evidence[] {
    return this.#tx(() => {
      const job = this.#job(epoch, id); const scope = this.#jobGuard(job); this.#lease(job, token);
      const evidence = this.#ancestry(scope, JSON.parse(job.refs as string)).filter(row => row.type === 'event').map(row => JSON.parse(row.body as string) as Evidence);
      if (evidence.some(item => item.traceSource !== undefined)) v.fail('PERCEPTUAL_RAW_CONTENT_UNAVAILABLE');
      return evidence;
    });
  }
  propose(epoch: Epoch, id: string, token: string, input: Proposal): void {
    const proposal = v.proposal(input);
    this.#tx(() => {
      const job = this.#job(epoch, id); this.#memoryJobMode(job, false);
      const scope = this.#jobGuard(job); this.#lease(job, token);
      if (job.kind !== 'memory') v.fail('WRONG_JOB_KIND');
      this.#proposalSources(scope, JSON.parse(job.refs as string), proposal);
      const body = JSON.stringify(proposal);
      if (job.draft !== null && job.draft !== body) v.fail('DRAFT_IMMUTABLE');
      this.#run('UPDATE jobs SET draft=? WHERE id=?', body, id);
    });
  }
  #proposalSources(scope: Scope, refs: SourceRef[], proposal: Proposal): void {
    if (proposal.trace !== undefined || this.#ancestry(scope, refs).some(row => row.type === 'event'
      && (JSON.parse(row.body as string) as Evidence).traceSource !== undefined)) v.fail('PERCEPTUAL_ATOMIC_PUBLICATION_REQUIRED');
    if (proposal.basis === 'self_report') {
      const ancestry = this.#ancestry(scope, refs);
      if (!ancestry.every(row => {
        if (row.type === 'memory') { const p = JSON.parse(row.body as string) as Proposal; return p.basis === 'self_report' && p.kind !== 'belief'; }
        const e = JSON.parse(row.body as string) as Evidence;
        return e.mode === 'self_report' && e.speakerRole === 'subject' && e.speakerId === scope.subjectId;
      })) v.fail('SPEAKER_MISMATCH');
    }
    if (proposal.basis === 'observation' && !this.#ancestry(scope, refs)
      .every(row => row.type === 'event' ? (JSON.parse(row.body as string) as Evidence).mode === 'observation'
        : (JSON.parse(row.body as string) as Proposal).basis === 'observation')) v.fail('EVIDENCE_MISMATCH');
    if (proposal.basis === 'quotation' && !this.#ancestry(scope, refs).every(row => {
      if (row.type === 'event') return (JSON.parse(row.body as string) as Evidence).mode === 'quotation';
      const ancestor = JSON.parse(row.body as string) as Proposal;
      return ancestor.basis === 'quotation' && ancestor.kind === 'episode';
    })) v.fail('EVIDENCE_MISMATCH');
  }
  #receipt(job: Row, token: string): Receipt | null {
    if (job.status !== 'published' && job.result_id === null) return null;
    if (job.lease_token !== token) v.fail('LEASE_LOST');
    const result = job.kind === 'memory' ? this.#one('SELECT status FROM nodes WHERE id=?', job.result_id as string)
      : this.#one('SELECT status FROM artifacts WHERE id=?', job.result_id as string);
    if (!result) v.fail('CORRUPT_RECEIPT');
    return { id:job.result_id as string, currentStatus:result?.status === 'revoked' ? 'revoked' : 'active' };
  }
  publish(epoch: Epoch, id: string, token: string): Receipt {
    return this.#tx(() => {
      const job = this.#job(epoch, id);
      this.#memoryJobMode(job, false);
      if (job.kind !== 'memory') v.fail('WRONG_JOB_KIND');
      const receipt = this.#receipt(job, token); if (receipt) return receipt;
      const scope = this.#jobGuard(job); this.#lease(job, token);
      if (job.kind !== 'memory') v.fail('WRONG_JOB_KIND');
      if (job.draft === null) v.fail('NO_DRAFT');
      const draft = JSON.parse(job.draft as string) as Proposal;
      if (draft.validTo !== null && draft.validTo <= this.#clock.wall()) v.fail('EXPIRED_PROPOSAL');
      const memoryId = randomUUID();
      this.#run(`INSERT INTO nodes(id,scope_id,type,revision,generation,consent_revision,status,body,search_text,created_at,valid_from,valid_to)
        VALUES (?,?,'memory',1,?,?,'active',?,?,?,?,?)`, memoryId, scope.id, scope.generation, scope.consentRevision,
        job.draft as string, draft.statement, this.#clock.wall(), draft.validFrom, draft.validTo);
      for (const ref of JSON.parse(job.refs as string) as SourceRef[]) {
        this.#run('INSERT INTO dependencies VALUES (?,?,?)', memoryId, ref.id, ref.revision);
      }
      this.#run('INSERT INTO memory_fts(node_id,statement) VALUES (?,?)', memoryId, draft.statement);
      this.#run('UPDATE nodes SET projection_visible=? WHERE id=?', Number(draft.validFrom === null || draft.validFrom <= this.#clock.wall()), memoryId);
      this.#run("INSERT INTO outbox(scope_id,node_id,node_revision,status) VALUES (?,?,1,'pending')", scope.id, memoryId);
      this.#run("UPDATE jobs SET status='published',result_id=?,draft=NULL WHERE id=?", memoryId, id);
      return { id:memoryId, currentStatus:'active' };
    });
  }

  #record(scope: Scope, ref: SourceRef, asOf: number): MemoryRecord | null {
    let row: Row;
    try { row = this.#valid(scope, ref, asOf); }
    catch (error) { if (error instanceof v.CoreError && ['STALE_SOURCE','SOURCE_NOT_FOUND'].includes(error.code)) return null; throw error; }
    if (row.type !== 'memory' || (row.valid_from !== null && asOf < (row.valid_from as number)) ||
      (row.valid_to !== null && asOf >= (row.valid_to as number))) return null;
    return { ...JSON.parse(row.body as string), id:row.id as string, revision:row.revision as number,
      scopeId:scope.id, generation:row.generation as number, consentRevision:row.consent_revision as number,
      sourceRefs:this.#dependencies(ref.id), recordedAt:row.created_at as number };
  }
  /** Only approved percept/dialogue batch results for this owner and UTC receive interval.
   * Recheck validity both at the knowledge cut and now. An old date cannot revive a revoked source. */
  intradayTraceSources(run: RunTicket, journalId: string, bodyId: string, fromMs: number, throughMs: number, asOfMs: number) {
    const ticket = continuationRun(run);
    return this.#tx(() => {
      const now = this.#clock.wall(), scope = this.#batchScope(ticket, now);
      if (![fromMs, throughMs, asOfMs].every(n => Number.isSafeInteger(n) && n >= 0)
        || fromMs > throughMs || throughMs > asOfMs || asOfMs > now) v.fail('INVALID_INPUT');
      const rows = this.#db.prepare(`SELECT n.id,n.revision FROM nodes n
        JOIN memory_batch_results r ON r.memory_id=n.id AND r.memory_revision=n.revision
        WHERE n.scope_id=? AND n.generation=? AND n.consent_revision=? AND n.type='memory'
        AND n.status='active' AND n.created_at<=? AND json_extract(n.body,'$.trace.kind')='memory_trace'
        AND EXISTS (SELECT 1 FROM json_each(CASE WHEN json_extract(n.body,'$.trace.version')=1
          THEN json_array(json_extract(n.body,'$.trace.source')) ELSE json_extract(n.body,'$.trace.sources') END) t
          WHERE json_extract(t.value,'$.journalId')=? AND json_extract(t.value,'$.bodyId')=?
          AND json_extract(t.value,'$.receivedAtMs') BETWEEN ? AND ?)
        ORDER BY n.created_at,n.id`).iterate(scope.id, scope.generation, scope.consentRevision, asOfMs, journalId, bodyId, fromMs, throughMs);
      const sources: import('./intraday-buffer.ts').IntradaySource[] = [];
      for (const row of rows) {
        const ref = { id: row.id as string, revision: row.revision as number };
        const record = this.#record(scope, ref, now);
        if (record?.trace && (asOfMs === now || this.#record(scope, ref, asOfMs)))
          sources.push({ref, publishedAtMs: record.recordedAt, trace: record.trace});
      }
      return sources;
    }, true);
  }
  read(epoch: Epoch, ref: SourceRef, asOf?: number): MemoryRecord | null {
    v.refs([ref]);
    return this.#tx(() => { const time = asOf ?? this.#clock.wall(); v.timestamp(time); return this.#record(this.#epoch(epoch), ref, time); }, true);
  }
  /** Read-only provenance for currently visible published memories. No source text.
   * Multiple publications/derived memories from the same interaction share its event ref.
   */
  publishedEventSources(epoch: Epoch, sourceRefs: SourceRef[]): SourceRef[] {
    const requested = v.refs(sourceRefs);
    return this.#tx(() => {
      const scope = this.#epoch(epoch), asOf = this.#clock.wall();
      for (const ref of requested) if (!this.#record(scope, ref, asOf)) v.fail('SOURCE_NOT_PUBLISHED');
      const events = this.#ancestry(scope, requested).filter(row => row.type === 'event')
        .map(row => ({ id: row.id as string, revision: row.revision as number }));
      if (events.length === 0) v.fail('EVENT_PROVENANCE_REQUIRED');
      return events.sort((a, b) => a.id.localeCompare(b.id));
    }, true);
  }

  #sourceCharge(budget:SourceBudget, amount:number):void {
    if (!Number.isSafeInteger(amount) || amount < 0 || amount > budget.limits.bytes - budget.bytes) v.fail(budget.prefix + '_LIMIT');
    budget.bytes += amount;
  }
  /** Shared bounded collector; called only inside the caller's synchronous read transaction. */
  #collectSources(scope:Scope, requested:SourceRef[], asOf:number, budget:SourceBudget) {
    const size = (value:unknown) => Buffer.byteLength(JSON.stringify(value), 'utf8');
    const revisions = new Map<string,number>(), queue:SourceRef[] = [];
    const enqueue = (ref:SourceRef): void => {
      v.refs([ref]);
      if (revisions.has(ref.id)) {
        if (revisions.get(ref.id) !== ref.revision) v.fail(budget.prefix + '_VERSION_CONFLICT');
        return;
      }
      if (revisions.size >= budget.limits.nodes) v.fail(budget.prefix + '_LIMIT');
      revisions.set(ref.id, ref.revision); queue.push({ id:ref.id, revision:ref.revision });
    };
    requested.forEach(enqueue);
    const nodes = new Map<string,SourceNode>();
    const edges:CurationEdge[] = [];
    for (let index = 0; index < queue.length; index++) {
      const ref = queue[index]!;
      // Do not read an arbitrarily large body before checking its UTF-8 cost.
      const row = this.#one(`SELECT type,revision,generation,consent_revision,status,created_at,valid_from,valid_to,
        length(CAST(body AS BLOB)) AS body_bytes FROM nodes WHERE id=? AND scope_id=?`, ref.id, scope.id);
      if (!row) v.fail('SOURCE_NOT_FOUND');
      if (row.status !== 'active' || row.revision !== ref.revision || row.generation !== scope.generation ||
        (row.valid_from !== null && (row.valid_from as number) > asOf) ||
        (row.valid_to !== null && (row.valid_to as number) <= asOf)) v.fail('STALE_SOURCE');
      if (row.body_bytes === null || !['event','memory'].includes(row.type as string)) v.fail(budget.prefix + '_SOURCE_INVALID');
      v.timestamp(row.created_at); v.timestamp(row.valid_from); v.timestamp(row.valid_to);
      const meta:CurationNode = { ...ref, type:row.type as CurationNode['type'], generation:row.generation as number,
        consentRevision:row.consent_revision as number, recordedAt:row.created_at as number,
        validFrom:row.valid_from as number|null, validTo:row.valid_to as number|null };
      // Historical node consent revisions do not override the current scope's permission.
      this.#sourceCharge(budget, size(meta) + (row.body_bytes as number));
      let body:Evidence|Proposal;
      try {
        const parsed:unknown = JSON.parse(this.#one('SELECT body FROM nodes WHERE id=? AND scope_id=?', ref.id, scope.id)!.body as string);
        body = meta.type === 'event' ? v.evidence(parsed as Evidence, scope.subjectId) : v.proposal(parsed as Proposal);
      } catch { v.fail(budget.prefix + '_SOURCE_INVALID'); }
      if (meta.type === 'memory' && ((body as Proposal).validFrom !== meta.validFrom || (body as Proposal).validTo !== meta.validTo)) v.fail(budget.prefix + '_SOURCE_INVALID');
      const remaining = budget.limits.edges - edges.length;
      const parents = this.#all(`SELECT CASE WHEN length(CAST(parent_id AS BLOB))<=512 THEN parent_id ELSE NULL END AS parent_id,
        parent_revision FROM dependencies WHERE child_id=? ORDER BY parent_id LIMIT ?`, ref.id, remaining + 1);
      if (parents.length > remaining) v.fail(budget.prefix + '_LIMIT');
      if (meta.type === 'event' && parents.length) v.fail(budget.prefix + '_GRAPH_INVALID');
      const refs:SourceRef[] = [];
      for (const parent of parents) {
        const parentRef = { id:parent.parent_id as string, revision:parent.parent_revision as number };
        enqueue(parentRef);
        const edge = { child:{ ...ref }, parent:parentRef };
        this.#sourceCharge(budget, size(edge)); edges.push(edge); refs.push(parentRef);
      }
      nodes.set(ref.id, { meta, body, parents:refs });
    }
    return { nodes, edges };
  }
  #sourceRoots(id:string, nodes:Map<string,SourceNode>, visiting:Set<string>, roots:Map<string,SourceRef[]>, prefix:string):SourceRef[] {
    if (visiting.has(id)) v.fail(prefix + '_CYCLE');
    if (roots.has(id)) return roots.get(id)!;
    visiting.add(id);
    const node = nodes.get(id)!;
    const found = new Map<string,SourceRef>();
    if (node.meta.type === 'event') found.set(id, { id, revision:node.meta.revision });
    for (const parent of node.parents) for (const root of this.#sourceRoots(parent.id, nodes, visiting, roots, prefix)) found.set(root.id, root);
    if (!found.size) v.fail('EVENT_PROVENANCE_REQUIRED');
    const result = [...found.values()].sort((a,b) => a.id.localeCompare(b.id));
    visiting.delete(id); roots.set(id, result); return result;
  }

  /** Bounded, read-only curation authority. No unbounded ancestry helper is used.
   * bytes conservatively accounts for read metadata/raw bodies/edges AND the
   * complete returned representation, including repeated selected-root mappings.
   * A rejection returns no partial snapshot and never invokes persistence. */
  curationSnapshot(epoch: Epoch, publishedRefs: SourceRef[]): CurationSnapshot {
    return this.#tx(() => {
      const scope = this.#epoch(epoch);
      if (!scope.learningAllowed) v.fail('LEARNING_NOT_ALLOWED');
      const asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      if (!Array.isArray(publishedRefs) || publishedRefs.length > CURATION_LIMITS.selected) v.fail('CURATION_LIMIT');
      const requested = publishedRefs.length ? v.refs(publishedRefs) : [];
      const authority = { id:scope.id, generation:scope.generation, consentRevision:scope.consentRevision,
        runtimeEpoch:scope.runtimeEpoch, learningAllowed:true as const };
      const budget:SourceBudget = { bytes:0, prefix:'CURATION', limits:CURATION_LIMITS };
      const addBytes = (amount:number):void => this.#sourceCharge(budget, amount);
      const size = (value:unknown) => Buffer.byteLength(JSON.stringify(value), 'utf8');
      // Reserve the complete envelope and maximum-width count metadata up front.
      addBytes(size({ version:1, authority, asOf, selected:[], events:[], closure:{ nodes:[], edges:[] },
        counts:{ selected:32, nodes:128, edges:512, bytes:CURATION_LIMITS.bytes } }));
      const { nodes, edges } = this.#collectSources(scope, requested, asOf, budget);
      const visiting = new Set<string>(), roots = new Map<string,SourceRef[]>();
      const selected = requested.map(ref => {
        const node = nodes.get(ref.id)!;
        if (node.meta.type !== 'memory') v.fail('SOURCE_NOT_PUBLISHED');
        const memory:MemoryRecord = { ...(node.body as Proposal), ...ref, scopeId:scope.id,
          generation:node.meta.generation, consentRevision:node.meta.consentRevision,
          sourceRefs:node.parents, recordedAt:node.meta.recordedAt };
        const item = { memory, contentKind:'derived_memory' as const, rootEventRefs:this.#sourceRoots(ref.id, nodes, visiting, roots, 'CURATION') };
        addBytes(size(item) + 1); return item;
      });
      const events = [...nodes.values()].filter(node => node.meta.type === 'event').map(node => {
        const item = { ref:{ id:node.meta.id, revision:node.meta.revision }, evidence:node.body as Evidence };
        addBytes(size(item) + 1); return item;
      }).sort((a,b) => a.ref.id.localeCompare(b.ref.id));
      const metadata = [...nodes.values()].map(node => node.meta);
      // These nodes/edges appear again in the output; count that duplication too.
      for (const node of metadata) addBytes(size(node) + 1);
      for (const edge of edges) addBytes(size(edge) + 1);
      return frozenCopy({ version:1 as const, authority, asOf, selected, events, closure:{ nodes:metadata, edges },
        counts:{ selected:selected.length, nodes:nodes.size, edges:edges.length, bytes:budget.bytes } });
    }, true);
  }
  /** Current memory-only authority; ordinary recall never borrows learning consent.
   * Ancestors are validated internally, never returned as evidence/body text. */
  retrievalSnapshot(epoch:Epoch, publishedRefs:SourceRef[]):RetrievalSnapshot {
    return this.#tx(() => {
      const scope = this.#epoch(epoch), asOf = this.#clock.wall();
      return this.#retrievalSnapshotAt(scope,publishedRefs,asOf);
    }, true);
  }
  /** One current asOf for BOTH the original active run's sources and the selected memories.
   * No caller-supplied time or second source clock; artifact bodies never enter the snapshot. */
  retrievalSnapshotForRun(ticket:RunTicket, publishedRefs:SourceRef[]):RetrievalSnapshot {
    return this.#tx(() => {
      const asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      const scope = this.#epoch(ticket);
      if (scope.runtimeEpoch !== ticket.runtimeEpoch) v.fail('STALE_RUN');
      if (ticket.artifactId !== null && this.#artifact(scope, ticket.artifactId, asOf).status !== 'active')
        v.fail('ARTIFACT_NOT_ACTIVE');
      return this.#retrievalSnapshotAt(scope, publishedRefs, asOf);
    }, true);
  }
  /** Metadata only, paired with an already validated run snapshot. Include all selected and
   * artifact ancestors: a parent can expire before its still-valid child. No retained ledger. */
  receiptSourceWindow(ticket: RunTicket, publishedRefs: SourceRef[]): Readonly<{ asOf: number; expiresAt: number | null }> {
    return this.#tx(() => {
      const scope = this.#epoch(ticket), asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0 || scope.runtimeEpoch !== ticket.runtimeEpoch) v.fail('STALE_RUN');
      if (!Array.isArray(publishedRefs) || publishedRefs.length > RETRIEVAL_LIMITS.selected) v.fail('RETRIEVAL_LIMIT');
      const refs = publishedRefs.length ? v.refs(publishedRefs) : [];
      this.#validateRefs(scope, refs, asOf);
      const artifact = ticket.artifactId === null ? null : this.#artifact(scope, ticket.artifactId, asOf);
      if (artifact && artifact.status !== 'active') v.fail('ARTIFACT_NOT_ACTIVE');
      const inputs: SourceRef[] = artifact ? refs.concat(JSON.parse(artifact.refs as string)) : refs;
      const row = this.#one(`WITH RECURSIVE ancestors(id) AS (
        SELECT value FROM json_each(?) UNION SELECT d.parent_id FROM dependencies d JOIN ancestors a ON d.child_id=a.id LIMIT ?
      ) SELECT count(*) AS n, min(nodes.valid_to) AS expires FROM ancestors JOIN nodes ON nodes.id=ancestors.id`,
      JSON.stringify(inputs.map(ref => ref.id)), RETRIEVAL_LIMITS.nodes + 1)!;
      if ((row.n as number) > RETRIEVAL_LIMITS.nodes) v.fail('RETRIEVAL_LIMIT');
      v.timestamp(row.expires);
      return Object.freeze({ asOf, expiresAt: row.expires as number | null });
    }, true);
  }
  #retrievalSnapshotAt(scope:Scope,publishedRefs:SourceRef[],asOf:number,extraBytes=0,metadata?:MetadataRef[]):RetrievalSnapshot {
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      if (!Array.isArray(publishedRefs) || publishedRefs.length > RETRIEVAL_LIMITS.selected) v.fail('RETRIEVAL_LIMIT');
      const requested = publishedRefs.length ? v.refs(publishedRefs) : [];
      const authority = { id:scope.id, generation:scope.generation, consentRevision:scope.consentRevision, runtimeEpoch:scope.runtimeEpoch };
      const budget:SourceBudget = { bytes:0, prefix:'RETRIEVAL', limits:RETRIEVAL_LIMITS };
      this.#sourceCharge(budget,extraBytes);
      const size = (value:unknown) => Buffer.byteLength(JSON.stringify(value), 'utf8');
      this.#sourceCharge(budget, size({ version:1, authority, asOf, selected:[],
        counts:{ selected:32, nodes:128, edges:512, bytes:RETRIEVAL_LIMITS.bytes } }));
      const { nodes, edges } = this.#collectSources(scope, requested, asOf, budget);
      const visiting = new Set<string>(), roots = new Map<string,SourceRef[]>();
      const selected = requested.map((ref,index) => {
        const node = nodes.get(ref.id)!;
        if (node.meta.type !== 'memory') v.fail('SOURCE_NOT_PUBLISHED');
        const memory:MemoryRecord = { ...(node.body as Proposal), ...ref, scopeId:scope.id,
          generation:node.meta.generation, consentRevision:node.meta.consentRevision,
          sourceRefs:node.parents, recordedAt:node.meta.recordedAt };
        const item = { memory, rootEventRefs:this.#sourceRoots(ref.id, nodes, visiting, roots, 'RETRIEVAL') };
        if(metadata && canonical(metadata[index])!==canonical({...node.meta,parents:node.parents,rootEventRefs:item.rootEventRefs}))
          v.fail('RETRIEVAL_PROJECTION_MISMATCH');
        this.#sourceCharge(budget, size(item) + 1); return item;
      });
      return frozenCopy({ version:1 as const, authority, asOf, selected,
        counts:{ selected:selected.length, nodes:nodes.size, edges:edges.length, bytes:budget.bytes } });
  }
  /** One external guard, a durable TTL barrier, then one frozen-time read of the
   * complete current consumer selection and its bodies/full source closure. */
  consumerRetrievalSnapshot(handle:ConsumerHandle):ConsumerRetrievalSnapshot {
    const copied=copyRetrievalConsumerHandle(handle);
    return this.#access(()=>{
      const asOf=this.#transaction(()=>{const fanout=this.#fanoutRequired();fanout.sweep();return fanout.time();},false);
      return this.#transaction(()=>{
        const fanout=this.#fanoutRequired(),projection=fanout.read(copied),status=fanout.status(copied.id);
        const scope=this.#scope(projection.scopeId),authority={id:scope.id,generation:scope.generation,
          consentRevision:scope.consentRevision,runtimeEpoch:scope.runtimeEpoch};
        const consumer={version:1 as const,id:status.id,profile:'retrieval-refs-v1' as const,generation:status.generation,
          scopeId:scope.id,bootId:copied.bootId,authority,applied:projection.applied,head:status.head,
          baseline:status.baseline,floor:status.floor,projectionAsOf:projection.asOf,readAsOf:asOf};
        const extraBytes=Buffer.byteLength(JSON.stringify({consumer}),'utf8')+Buffer.byteLength(JSON.stringify(projection.refs),'utf8');
        const snapshot=this.#retrievalSnapshotAt(scope,projection.refs.map(ref=>({id:ref.id,revision:ref.revision})),asOf,extraBytes,projection.refs);
        return frozenCopy({...snapshot,consumer});
      },true,'source',asOf);
    });
  }
  /** Metadata-only scene authorization over an explicit pool of published memories.
   * All ancestors are current; original evidence and memory text never leave this method. */
  sceneSourceSnapshot(epoch:Epoch,publishedRefs:SourceRef[]):SceneSourceSnapshot {
    return this.#tx(()=>{
      const scope=this.#epoch(epoch),asOf=this.#clock.wall();
      if(!Number.isSafeInteger(asOf)||asOf<0)v.fail('INVALID_INPUT');
      if(!Array.isArray(publishedRefs)||publishedRefs.length>SCENE_SOURCE_LIMITS.selected)v.fail('SCENE_SOURCE_LIMIT');
      const requested=publishedRefs.length?v.refs(publishedRefs):[];
      const authority={id:scope.id,generation:scope.generation,consentRevision:scope.consentRevision,runtimeEpoch:scope.runtimeEpoch};
      const budget:SourceBudget={bytes:0,prefix:'SCENE_SOURCE',limits:SCENE_SOURCE_LIMITS};
      const charge=(value:unknown)=>this.#sourceCharge(budget,Buffer.byteLength(JSON.stringify(value),'utf8'));
      charge({version:1,authority,asOf,metadataIdentity:'0'.repeat(64),selected:[],roots:[],
        counts:{selected:32,nodes:128,edges:512,bytes:SCENE_SOURCE_LIMITS.bytes}});
      const {nodes}=this.#collectSources(scope,requested,asOf,budget);
      const visiting=new Set<string>(),rootCache=new Map<string,SourceRef[]>();
      const selected=requested.map(ref=>{
        if(nodes.get(ref.id)!.meta.type!=='memory')v.fail('SOURCE_NOT_PUBLISHED');
        const item={ref,rootEventRefs:this.#sourceRoots(ref.id,nodes,visiting,rootCache,'SCENE_SOURCE')};
        charge(item);this.#sourceCharge(budget,1);return item;
      });
      const roots=[...nodes.values()].filter(node=>node.meta.type==='event').map(node=>{
        const evidence=node.body as Evidence;
        const item={ref:{id:node.meta.id,revision:node.meta.revision},mode:evidence.mode,speakerRole:evidence.speakerRole,
          occurredAt:evidence.occurredAt,recordedAt:node.meta.recordedAt};
        charge(item);this.#sourceCharge(budget,1);return item;
      });
      // Identity covers all ancestor metadata and edges, not plaintext or its digest.
      const identity=createHash('sha256');let edgeCount=0;
      for(const node of nodes.values()) {
        const body=node.body;
        identity.update(JSON.stringify({meta:node.meta,parents:node.parents,
          origin:node.meta.type==='event'?{mode:(body as Evidence).mode,speakerRole:(body as Evidence).speakerRole,
            occurredAt:(body as Evidence).occurredAt}:{basis:(body as Proposal).basis,kind:(body as Proposal).kind}}));
        edgeCount+=node.parents.length;
      }
      return frozenCopy({version:1 as const,authority,asOf,metadataIdentity:identity.digest('hex'),selected,roots,
        counts:{selected:selected.length,nodes:nodes.size,edges:edgeCount,bytes:budget.bytes}});
    },true);
  }
  /** Exact granted pool only: validate every published source and the original run at one
   * asOf before matching. Returns no bodies or selection authority; callers still revalidate
   * when consuming the refs. Empty pools never become scope-wide searches. */
  searchPublishedRefsForRun(ticket: RunTicket, publishedRefs: readonly SourceRef[], query: string, limit: number): readonly SourceRef[] {
    const data = (value: unknown, keys: readonly string[]): Record<string, unknown> => {
      if (value === null || typeof value !== 'object' || types.isProxy(value)
        || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) v.fail('INVALID_INPUT');
      const descriptors = Object.getOwnPropertyDescriptors(value), copy: Record<string, unknown> = Object.create(null);
      if (Reflect.ownKeys(descriptors).length !== keys.length) v.fail('INVALID_INPUT');
      for (const key of keys) {
        const descriptor = Object.hasOwn(descriptors, key) ? descriptors[key] : undefined;
        if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) v.fail('INVALID_INPUT');
        copy[key] = descriptor.value;
      }
      return copy;
    };
    const r = data(ticket, ['id', 'generation', 'consentRevision', 'runtimeEpoch', 'artifactId']);
    v.text(r.id, 128);
    for (const key of ['generation', 'consentRevision', 'runtimeEpoch'] as const)
      if (!Number.isSafeInteger(r[key]) || (r[key] as number) < 0) v.fail('INVALID_INPUT');
    if (r.artifactId !== null) v.text(r.artifactId, 128);
    const run: RunTicket = { id: r.id, generation: r.generation as number, consentRevision: r.consentRevision as number,
      runtimeEpoch: r.runtimeEpoch as number, artifactId: r.artifactId as string | null };
    if (types.isProxy(publishedRefs) || !Array.isArray(publishedRefs)
      || Object.getPrototypeOf(publishedRefs) !== Array.prototype) v.fail('INVALID_INPUT');
    const descriptors: Record<string, PropertyDescriptor> = Object.getOwnPropertyDescriptors(publishedRefs);
    const length: unknown = descriptors.length?.value;
    if (typeof length !== 'number' || !Number.isSafeInteger(length) || length > 4
      || Reflect.ownKeys(descriptors).length !== length + 1) v.fail('INVALID_INPUT');
    const refs: SourceRef[] = [], ids = new Set<string>();
    for (let index = 0; index < length; index++) {
      const descriptor = descriptors[String(index)];
      if (!descriptor || !Object.hasOwn(descriptor, 'value') || !descriptor.enumerable) v.fail('INVALID_INPUT');
      const ref = data(descriptor.value, ['id', 'revision']);
      v.text(ref.id, 128);
      if (!Number.isSafeInteger(ref.revision) || (ref.revision as number) < 1 || ids.has(ref.id)) v.fail('INVALID_INPUT');
      ids.add(ref.id); refs.push({ id: ref.id, revision: ref.revision as number });
    }
    v.text(query, 256);
    if (Buffer.byteLength(query, 'utf8') > 1024 || Buffer.from(query, 'utf8').toString('utf8') !== query
      || !Number.isSafeInteger(limit) || limit < 1 || limit > 4) v.fail('INVALID_INPUT');
    let calls = 0, observedAsOf = -1, observedAccess: object | null = null, nativeResult: readonly SourceRef[] | null = null;
    const result = this.#tx(accessMarker => {
      if (++calls !== 1) v.fail('PUBLISHED_SEARCH_UNCONFIRMED');
      observedAccess = accessMarker;
      const asOf = this.#clock.wall();
      if (!Number.isSafeInteger(asOf) || asOf < 0) v.fail('INVALID_INPUT');
      observedAsOf = asOf;
      const scope = this.#epoch(run);
      if (scope.runtimeEpoch !== run.runtimeEpoch) v.fail('STALE_RUN');
      this.#activeArtifactMetadata(scope, run.artifactId, asOf);
      this.#retrievalSnapshotAt(scope, refs, asOf);
      const rows = refs.length === 0 ? [] : this.#all(`SELECT n.id,n.revision FROM nodes n WHERE n.scope_id=?
        AND (${refs.map(() => '(n.id=? AND n.revision=?)').join(' OR ')})
        AND (instr(n.search_text,?)>0 OR EXISTS (
          SELECT 1 FROM memory_fts WHERE node_id=n.id AND memory_fts MATCH ?))
        ORDER BY n.created_at,n.id LIMIT ?`, scope.id, ...refs.flatMap(ref => [ref.id, ref.revision]),
      query, '"' + query.replaceAll('"', '""') + '"', limit);
      nativeResult = Object.freeze(rows.map(row => Object.freeze({ id: row.id as string, revision: row.revision as number })));
      return nativeResult;
    }, true);
    // First confirm the native result before consulting the return-time clock.
    if (calls !== 1 || nativeResult === null || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('PUBLISHED_SEARCH_UNCONFIRMED');
    const returnedAt = this.#clock.wall();
    if (!Number.isSafeInteger(returnedAt) || returnedAt < observedAsOf) v.fail('PUBLISHED_SEARCH_CLOCK_ROLLBACK');
    // The clock may call back or revoke sources. Reconfirm after it; no callbacks follow.
    if (calls !== 1 || nativeResult === null || result !== nativeResult
      || observedAccess !== this.#accessMarker || this.#poisoned) v.fail('PUBLISHED_SEARCH_UNCONFIRMED');
    return result;
  }
  search(epoch: Epoch, query: string, limit = 20, asOf?: number): MemoryRecord[] {
    v.text(query, 256);
    if (!Number.isSafeInteger(limit) || limit < 1 || limit > 100) v.fail('INVALID_INPUT');
    return this.#tx(() => {
      const time = asOf ?? this.#clock.wall(); v.timestamp(time);
      const scope = this.#epoch(epoch);
      // unicode61 FTS plus literal substring handles Chinese without pretending
      // tokenization is semantic retrieval. Filter validity BEFORE the result limit.
      const rows = this.#db.prepare(`SELECT n.id,n.revision FROM nodes n WHERE n.scope_id=? AND n.type='memory'
        AND n.status='active' AND (n.valid_from IS NULL OR n.valid_from<=?) AND (n.valid_to IS NULL OR n.valid_to>?)
        AND (instr(n.search_text,?)>0 OR n.id IN (SELECT node_id FROM memory_fts WHERE memory_fts MATCH ?))
        ORDER BY n.created_at,n.id`).iterate(scope.id, time, time, query, '"' + query.replaceAll('"','""') + '"');
      const result: MemoryRecord[] = [];
      for (const row of rows) {
        const record = this.#record(scope, { id:row.id as string, revision:row.revision as number }, time);
        if (record) result.push(record);
        if (result.length >= limit) break;
      }
      return result;
    }, true);
  }
  #projection(scope: Scope, row: Row): ProjectionChange {
    const ref = { id:row.node_id as string, revision:row.node_revision as number };
    const record = this.#record(scope, ref, this.#clock.wall());
    return record ? { outboxId:row.id as number, operation:'upsert', record }
      : { outboxId:row.id as number, operation:'remove', ref };
  }
  projectionBatch(epoch: Epoch): ProjectionChange[] {
    if (this.#schema >= 2) v.fail('FANOUT_LEGACY_ACK_DISABLED');
    return this.#tx(() => {
      const scope = this.#epoch(epoch);
      // The projection consumer calls this on a cadence even without new events.
      // Crossing a validity boundary (including an ancestor's) produces a new delta.
      for (const row of this.#all("SELECT id,revision,projection_visible FROM nodes WHERE scope_id=? AND type='memory' AND status='active'", scope.id)) {
        const visible = Number(this.#record(scope, { id:row.id as string, revision:row.revision as number }, this.#clock.wall()) !== null);
        if (visible !== row.projection_visible) {
          this.#run("UPDATE outbox SET status='revoked' WHERE node_id=? AND status='pending'", row.id as string);
          this.#run("INSERT INTO outbox(scope_id,node_id,node_revision,status) VALUES (?,?,?,'pending')", scope.id, row.id as string, row.revision as number);
          this.#run('UPDATE nodes SET projection_visible=? WHERE id=?', visible, row.id as string);
        }
      }
      return this.#all("SELECT * FROM outbox WHERE scope_id=? AND status='pending' ORDER BY id LIMIT 100", scope.id)
        .map(row => this.#projection(scope, row));
    });
  }
  acknowledgeProjection(epoch: Epoch, change: ProjectionChange): void {
    if (this.#schema >= 2) v.fail('FANOUT_LEGACY_ACK_DISABLED');
    this.#tx(() => {
      const scope = this.#epoch(epoch);
      const row = this.#one('SELECT * FROM outbox WHERE id=? AND scope_id=?', change.outboxId, scope.id);
      if (!row || row.status === 'revoked') v.fail('STALE_PROJECTION');
      const ref = change.operation === 'upsert' ? change.record : change.ref;
      if (ref.id !== row.node_id || ref.revision !== row.node_revision) v.fail('STALE_PROJECTION');
      if (this.#projection(scope, row).operation !== change.operation) v.fail('STALE_PROJECTION');
      this.#run("UPDATE outbox SET status='acked' WHERE id=?", change.outboxId);
    });
  }

  #invalidate(scope: Scope, rootId?: string): void {
    const rows = rootId === undefined ? this.#all("SELECT id FROM nodes WHERE scope_id=? AND status='active'", scope.id)
      : this.#all(`WITH RECURSIVE affected(id) AS (SELECT ? UNION SELECT d.child_id FROM dependencies d JOIN affected a ON d.parent_id=a.id)
        SELECT id FROM affected`, rootId);
    for (const row of rows) {
      this.#run("UPDATE nodes SET status='revoked',body=NULL,search_text='',projection_visible=0 WHERE id=? AND scope_id=?", row.id as string, scope.id);
      this.#run('DELETE FROM memory_fts WHERE node_id=?', row.id as string);
      this.#run("UPDATE outbox SET status='revoked' WHERE node_id=?", row.id as string);
      const node = this.#node(scope.id, row.id as string);
      if (node.type === 'memory') this.#run("INSERT INTO outbox(scope_id,node_id,node_revision,status) VALUES (?,?,?,'pending')", scope.id, node.id as string, node.revision as number);
    }
    // Validate frozen refs after propagation, including training ancestors.
    for (const table of ['jobs','artifacts'] as const) {
      const pending = this.#all(`SELECT * FROM ${table} WHERE scope_id=? AND status!='revoked'`, scope.id);
      for (const row of pending) {
        let invalid = rootId === undefined;
        try { this.#validateRefs(scope, JSON.parse(row.refs as string)); }
        catch (error) { if (!(error instanceof v.CoreError)) throw error; invalid = true; }
        if (invalid) this.#run(`UPDATE ${table} SET status='revoked',${table === 'jobs' ? 'draft' : 'manifest'}=NULL WHERE id=?`, row.id as string);
      }
    }
    this.#run('UPDATE scopes SET runtime_epoch=runtime_epoch+1 WHERE id=?', scope.id);
  }
  #ledger(scope: Scope, target: string | null, reason: string): void {
    this.#run('INSERT INTO revocations(scope_id,target_id,generation,reason,recorded_at) VALUES (?,?,?,?,?)',
      scope.id, target, scope.generation, reason, this.#clock.wall());
  }
  revoke(epoch: Epoch, ref: SourceRef): void {
    this.#tx(() => {
      const scope = this.#epoch(epoch); const node = this.#node(scope.id, ref.id);
      if (node.revision !== ref.revision) v.fail('STALE_SOURCE');
      if (node.status === 'revoked') return;
      this.#invalidate(scope, ref.id); this.#ledger(scope, ref.id, 'source_revoked');
    });
  }
  reviseEvent(epoch: Epoch, ref: SourceRef, input: Evidence): SourceRef {
    return this.#tx(() => {
      const scope = this.#epoch(epoch); const node = this.#valid(scope, ref);
      if (node.type !== 'event') v.fail('WRONG_SOURCE_KIND');
      if (input.traceSource !== undefined || (JSON.parse(node.body as string) as Evidence).traceSource !== undefined) v.fail('PERCEPTUAL_SOURCE_IMMUTABLE');
      const evidence = v.evidence(input, scope.subjectId);
      this.#invalidate(scope, ref.id);
      this.#run("UPDATE nodes SET status='active',revision=revision+1,body=? WHERE id=?", JSON.stringify(evidence), ref.id);
      this.#ledger(scope, ref.id, 'source_corrected');
      return { id:ref.id, revision:ref.revision+1 };
    });
  }
  purge(epoch: Epoch): Scope {
    return this.#tx(() => {
      const scope = this.#epoch(epoch); this.#invalidate(scope);
      this.#run('UPDATE scopes SET generation=generation+1 WHERE id=?', scope.id);
      const next = this.#scope(scope.id); this.#ledger(next, null, 'scope_purged'); return next;
    });
  }
  setLearningConsent(epoch: Epoch, allowed: boolean): Scope {
    if (typeof allowed !== 'boolean') v.fail('INVALID_INPUT');
    return this.#tx(() => {
      const scope = this.#epoch(epoch);
      if (scope.learningAllowed === allowed) return scope;
      this.#run('UPDATE scopes SET learning_allowed=?,consent_revision=consent_revision+1,runtime_epoch=runtime_epoch+1 WHERE id=?', Number(allowed), scope.id);
      this.#run("UPDATE jobs SET status='revoked',draft=NULL WHERE scope_id=? AND status='pending'", scope.id);
      this.#run("UPDATE artifacts SET status='revoked',manifest=NULL WHERE scope_id=?", scope.id);
      const next = this.#scope(scope.id); this.#ledger(next, null, 'learning_consent_changed'); return next;
    });
  }
  #artifact(scope: Scope, id: string, asOf?: number): Row {
    const row = this.#one('SELECT * FROM artifacts WHERE id=? AND scope_id=?', id, scope.id);
    if (!row) v.fail('ARTIFACT_NOT_FOUND');
    this.#epoch(this.#epochFrom(row));
    if (!scope.learningAllowed || row.status === 'revoked') v.fail('ARTIFACT_REVOKED');
    this.#validateRefs(scope, JSON.parse(row.refs as string), asOf); return row;
  }
  registerArtifact(epoch: Epoch, jobId: string, token: string, manifest: { sha256: string; implementation: string }): Receipt {
    v.object(manifest);
    if (!/^[a-f0-9]{64}$/.test(manifest.sha256)) v.fail('INVALID_INPUT'); v.text(manifest.implementation, 256);
    return this.#tx(() => {
      const job = this.#job(epoch, jobId);
      if (job.kind !== 'training') v.fail('WRONG_JOB_KIND');
      const receipt = this.#receipt(job, token);
      if (receipt) {
        const prior = this.#one('SELECT manifest FROM artifacts WHERE id=?', receipt.id)!;
        if (prior.manifest !== null && prior.manifest !== JSON.stringify({ sha256:manifest.sha256, implementation:manifest.implementation })) v.fail('IDEMPOTENCY_CONFLICT');
        return receipt;
      }
      const scope = this.#jobGuard(job); this.#lease(job, token);
      const id = randomUUID();
      this.#run("INSERT INTO artifacts VALUES (?,?,?,?,?,?,'registered')", id, scope.id, scope.generation, scope.consentRevision,
        job.refs as string, JSON.stringify({ sha256:manifest.sha256, implementation:manifest.implementation }));
      this.#run("UPDATE jobs SET status='published',result_id=? WHERE id=?", id, jobId);
      return { id, currentStatus:'active' };
    });
  }
  activateArtifact(epoch: Epoch, id: string): RunTicket {
    return this.#tx(() => {
      const scope = this.#epoch(epoch); this.#artifact(scope, id);
      if (this.#artifact(scope, id).status === 'active') return this.#runTicket(scope, id);
      this.#run("UPDATE artifacts SET status='registered' WHERE scope_id=? AND status='active'", scope.id);
      this.#run("UPDATE artifacts SET status='active' WHERE id=?", id);
      this.#run('UPDATE scopes SET runtime_epoch=runtime_epoch+1 WHERE id=?', scope.id);
      return this.#runTicket(this.#scope(scope.id), id);
    });
  }
  #runTicket(scope: Scope, artifactId: string | null): RunTicket {
    return { id:scope.id, generation:scope.generation, consentRevision:scope.consentRevision, runtimeEpoch:scope.runtimeEpoch, artifactId };
  }
  beginRun(epoch: Epoch, artifactId: string | null = null): RunTicket {
    return this.#tx(() => {
      const scope = this.#epoch(epoch);
      if (artifactId !== null && this.#artifact(scope, artifactId).status !== 'active') v.fail('ARTIFACT_NOT_ACTIVE');
      return this.#runTicket(scope, artifactId);
    });
  }
  validateRun(ticket: RunTicket): void {
    this.#tx(() => {
      const scope = this.#epoch(ticket);
      if (scope.runtimeEpoch !== ticket.runtimeEpoch) v.fail('STALE_RUN');
      if (ticket.artifactId !== null && this.#artifact(scope, ticket.artifactId).status !== 'active') v.fail('ARTIFACT_NOT_ACTIVE');
    }, true);
  }
  diagnostics(): { node: string; sqlite: string; schema: number; integrity: boolean; foreignKeys: boolean } {
    return this.#access(() => ({ node:process.version, sqlite:this.#one('SELECT sqlite_version() AS v')!.v as string, schema:this.#schema,
      integrity:this.#one('PRAGMA integrity_check')!.integrity_check === 'ok', foreignKeys:this.#all('PRAGMA foreign_key_check').length === 0 }));
  }
  #fanoutRequired(): DurableFanout { if (!this.#fanout) v.fail('FANOUT_SCHEMA_REQUIRED'); return this.#fanout; }
  registerConsumer(id: string, epoch: Epoch, profile: FanoutProfile, required = false): ConsumerHandle {
    return this.#tx(() => this.#fanoutRequired().register(id, epoch, profile, required));
  }
  bindConsumer(id: string, epoch: Epoch): ConsumerHandle { return this.#tx(() => this.#fanoutRequired().bind(id, epoch)); }
  applyConsumers(handles: ConsumerHandle[]): ConsumerStatus[] { return this.#tx(() => this.#fanoutRequired().apply(handles)); }
  readConsumer(handle: ConsumerHandle): ConsumerProjection {
    // A crossed TTL barrier must stay durable even when the subsequent stale
    // projection read is refused. Both transactions remain in one access guard.
    return this.#access(() => {
      const asOf = this.#transaction(() => { const fanout = this.#fanoutRequired(); fanout.sweep(); return fanout.time(); }, false);
      return this.#transaction(() => this.#fanoutRequired().read(handle), true, 'source', asOf);
    });
  }
  pauseConsumer(handle: ConsumerHandle): void { this.#tx(() => this.#fanoutRequired().pause(handle)); }
  resetConsumer(id: string, epoch: Epoch): ConsumerHandle { return this.#tx(() => this.#fanoutRequired().reset(id, epoch)); }
  resumeConsumer(id: string, epoch: Epoch): ConsumerHandle { return this.resetConsumer(id, epoch); }
  consumerStatus(id: string): ConsumerStatus { return this.#tx(() => this.#fanoutRequired().status(id), true); }
  invalidationJournal(): JournalBatch[] { return this.#tx(() => this.#fanoutRequired().journal(), true); }
  sweepConsumers(): { changed: boolean; head: number } { return this.#tx(() => this.#fanoutRequired().sweep()); }
  pruneJournal(retainBatches: number): { floor: number; removed: number; resetConsumers: string[] } {
    return this.#tx(() => this.#fanoutRequired().prune(retainBatches));
  }
  close(): void { this.#accessMarker = {}; if (this.#accessDepth) v.fail('DURABLE_ACCESS_BUSY'); this.#assertCloseAllowed?.(); this.#db.close(); }
}
