import { types } from 'node:util';
import type { Job } from './contracts.ts';
import { MemoryStore } from './store.ts';
import { TrainingJournal, type TrainingJournalObservation } from './training-journal.ts';
import { tjCounter, tjHash, tjId } from './training-journal-format.ts';
import type { TrainingEvent } from './training-journal-format.ts';
import { inspectTrainingArtifactVersion } from './training-artifact-version.ts';
import type { TrainingVersionRequest } from './training-artifact-version.ts';
import { copyJson } from './wf1-json.ts';

export type SyntheticTrainingPlan = Readonly<{
  executionMode: 'SYNTHETIC_FIXTURE'; runId: string; attemptId: string; runnerId: string;
  job: Job; datasetDigest: string; splitDigest: string; tokenizerDigest: string;
  configDigest: string; evaluationPolicyDigest: string; plannedSteps: string;
  inputVersion: TrainingVersionRequest; outputKind: 'ADAPTER' | 'PLASTIC_SNAPSHOT';
}>;
export type PrepareTrainingInput = SyntheticTrainingPlan & Readonly<{ leaseToken: string }>;
export type PreparedTraining = Readonly<{ executionMode: 'SYNTHETIC_FIXTURE'; requestDigest: string; inputVersionDigest: string }>;
export type TrainingAttemptHandle = Readonly<{ executionMode: 'SYNTHETIC_FIXTURE'; runId: string; attemptId: string; jobId: string; requestDigest: string }>;
export type SyntheticTrainingOutcome = 'COMPLETED' | 'FAILED' | 'ABORTED' | 'UNKNOWN';
export type SyntheticCheckpointInput = Readonly<{
  version: TrainingVersionRequest; parentVersionDigest: string; weightsDigest: string;
  optimizerDigest: string; rngDigest: string; dataPositionDigest: string; completedSteps: string;
  datasetDigest: string; tokenizerDigest: string; configDigest: string;
}>;
export type SyntheticCheckpoint = SyntheticCheckpointInput & Readonly<{
  executionMode: 'SYNTHETIC_FIXTURE'; assurance: 'NOT_AUTHENTICATED'; weights: 'NOT_VERIFIED';
  resume: 'NOT_ADMITTED'; snapshotConsistency: 'NOT_VERIFIED'; runId: string; attemptId: string; jobId: string;
  requestDigest: string; versionDigest: string; checkpointDigest: string;
}>;
export type SyntheticVersionCandidate = Readonly<{
  executionMode: 'SYNTHETIC_FIXTURE'; assurance: 'NOT_AUTHENTICATED'; weights: 'NOT_VERIFIED';
  admission: 'UNCONFIRMED'; activation: 'NOT_PERFORMED';
  checkpoint: SyntheticCheckpoint; versionRequest: TrainingVersionRequest;
  manifest: Readonly<Parameters<MemoryStore['registerArtifact']>[3]>;
}>;
/** Trusted fixture callbacks, not a sandbox for arbitrary trainer code. No real backend belongs here. */
export type SyntheticTrainingOperation = {
  started: Promise<void>; result: Promise<{ outcome: SyntheticTrainingOutcome }>; settled: Promise<void>;
  cancel(): void; checkpoint(): Promise<SyntheticCheckpointInput>;
};
export type SyntheticTrainer = {
  executionMode: 'SYNTHETIC_FIXTURE'; runnerId: string;
  submit(plan: SyntheticTrainingPlan): SyntheticTrainingOperation;
};
type State = 'NOT_STARTED' | 'RUNNING' | SyntheticTrainingOutcome | 'REFUSED';
export type TrainingAttemptStatus = Readonly<{
  executionMode: 'SYNTHETIC_FIXTURE'; assurance: 'NOT_AUTHENTICATED'; realTrainingPerformed: false;
  state: State; physical: 'NOT_SUBMITTED' | 'HELD' | 'SETTLED'; cancelRequested: boolean;
  usable: boolean; journalFenced: boolean;
}>;
export class TrainAdapterLifecycleError extends Error {
  readonly code: string;
  constructor(code: string) { super(code); this.name = 'TrainAdapterLifecycleError'; this.code = code; }
}
function fail(code: string): never { throw new TrainAdapterLifecycleError(code); }
const digest = (v: string): string => { if (typeof v !== 'string' || !/^[a-f0-9]{64}$/.test(v)) fail('TA_INPUT'); return v; };
function freeze<T>(v: T): T {
  if (v !== null && typeof v === 'object') { for (const child of Object.values(v)) freeze(child); Object.freeze(v); }
  return v;
}
const json = (v: unknown): string => JSON.stringify(copyJson(v));
const owners = new WeakSet<MemoryStore>();
type Prepared = { plan: SyntheticTrainingPlan; token: string; digest: string; versionDigest: string };
type Attempt = {
  prepared: Prepared; handle: TrainingAttemptHandle; sequence: number; state: State;
  physical: 'NOT_SUBMITTED' | 'HELD' | 'SETTLED'; cancelRequested: boolean; valid: boolean;
  operation: SyntheticTrainingOperation | null; checkpoint: Promise<SyntheticCheckpoint> | null;
  checkpointValue: SyntheticCheckpoint | null; candidate: SyntheticVersionCandidate | null;
};

/** A bounded synthetic owner; durable history remains in the existing TJ0 journal.
 * A new owner cannot infer physical settlement from any nonempty TJ0 history. */
export class SyntheticTrainAdapter {
  #recovery: 'EMPTY' | 'UNKNOWN';
  get recovery(): 'EMPTY' | 'UNKNOWN' { return this.#recovery; }
  #store: MemoryStore; #journal: TrainingJournal; #trainer: SyntheticTrainer;
  #prepared = new WeakMap<object, Prepared>(); #handles = new WeakMap<object, Attempt>();
  #jobs = new Map<string, Attempt>(); #occupied: Attempt | null = null;
  #events: number; #fenced = false; #busy = false;
  constructor(store: MemoryStore, journal: TrainingJournal, trainer: SyntheticTrainer) {
    if (owners.has(store)) fail('TA_OWNER');
    if (trainer.executionMode !== 'SYNTHETIC_FIXTURE') fail('TA_INPUT'); tjId(trainer.runnerId);
    const status = journal.status();
    this.#recovery = status.events === 0 && status.recovery === 'COMPLETE' && !status.openedReadOnly ? 'EMPTY' : 'UNKNOWN';
    this.#store = store; this.#journal = journal; this.#trainer = { ...trainer, submit: trainer.submit.bind(trainer) };
    this.#events = status.events; owners.add(store);
  }
  #exclusive<T>(fn: () => T): T {
    if (this.#busy) fail('TA_REENTRANT'); this.#busy = true;
    try { return fn(); } finally { this.#busy = false; }
  }
  #current(p: Prepared): void { this.#store.validateTrainingJobLease(p.plan.job, p.token); }
  #record(handle: TrainingAttemptHandle): Attempt { const r = this.#handles.get(handle); if (!r) fail('TA_HANDLE'); return r; }
  #terminal(r: Attempt): boolean { return r.state !== 'NOT_STARTED' && r.state !== 'RUNNING'; }
  #append(r: Attempt, kind: TrainingEvent['kind'], data: TrainingEvent['data']): void {
    try {
      if (this.#fenced || this.#journal.status().events !== this.#events) fail('TA_JOURNAL_FENCED');
      const p = r.prepared.plan, sequence = String(r.sequence + 1);
      const result = this.#journal.append(JSON.stringify({ version: 1, executionMode: 'SYNTHETIC_FIXTURE', datasetOrigin: 'SYNTHETIC',
        runId: p.runId, attemptId: p.attemptId, runnerId: p.runnerId, jobId: p.job.id,
        eventId: 'train-adapter-' + sequence, sequence, kind, data }));
      if (result.duplicate) fail('TA_JOURNAL_FENCED'); r.sequence++; this.#events++;
    } catch (error) { this.#fenced = true; r.valid = false; throw error; }
  }
  #finish(r: Attempt, outcome: SyntheticTrainingOutcome | 'REFUSED'): void {
    if (this.#terminal(r)) return;
    if (r.state === 'NOT_STARTED' && outcome !== 'REFUSED') outcome = 'UNKNOWN';
    try { this.#append(r, 'TERMINAL', { outcome }); r.state = outcome; }
    catch { r.state = 'UNKNOWN'; }
  }
  #cancel(r: Attempt): void {
    if (r.cancelRequested) return; r.cancelRequested = true;
    this.#finish(r, 'UNKNOWN');
    try { r.operation?.cancel(); } catch { this.#finish(r, 'UNKNOWN'); }
  }
  #refresh(r: Attempt): boolean {
    if (!r.valid || this.#fenced) return false;
    try { this.#current(r.prepared); return true; }
    catch { r.valid = false; this.#finish(r, 'UNKNOWN'); this.#cancel(r); return false; }
  }
  #watch<T>(r: Attempt, promise: Promise<T>, success: (v: T) => void, failure: () => void): void {
    const deliver = (fn: () => void) => {
      try { this.#exclusive(fn); } catch { r.valid = false; this.#finish(r, 'UNKNOWN'); }
    };
    void promise.then(v => deliver(() => success(v)), () => deliver(failure));
  }
  prepare(raw: PrepareTrainingInput): PreparedTraining {
    return this.#exclusive(() => {
      const input = copyJson(raw) as unknown as PrepareTrainingInput;
      if (input.executionMode !== 'SYNTHETIC_FIXTURE' || input.runnerId !== this.#trainer.runnerId ||
        !['ADAPTER', 'PLASTIC_SNAPSHOT'].includes(input.outputKind) || input.inputVersion.operation !== 'ACTIVATE') fail('TA_INPUT');
      tjId(input.runId); tjId(input.attemptId); tjId(input.runnerId); tjCounter(input.plannedSteps);
      if (BigInt(input.plannedSteps) < 1n || typeof input.leaseToken !== 'string') fail('TA_INPUT');
      for (const value of [input.datasetDigest, input.splitDigest, input.tokenizerDigest, input.configDigest, input.evaluationPolicyDigest]) digest(value);
      const version = inspectTrainingArtifactVersion(input.inputVersion);
      if (version.review !== 'REVIEWABLE_DECLARATIONS' || version.versionDigest === null) fail('TA_VERSION');
      const { leaseToken, ...data } = input;
      const plan = freeze(data), p: Prepared = { plan, token: leaseToken, digest: tjHash(json(data)), versionDigest: version.versionDigest };
      this.#current(p);
      const handle: PreparedTraining = Object.freeze({ executionMode: 'SYNTHETIC_FIXTURE', requestDigest: p.digest, inputVersionDigest: p.versionDigest });
      this.#prepared.set(handle, p); return handle;
    });
  }
  run(handle: PreparedTraining): TrainingAttemptHandle {
    // Synchronous submit/authority callbacks may repeat the already consumed handle.
    // They may observe that same handle, but cannot acquire another launch slot.
    if (this.#busy) {
      const p = this.#prepared.get(handle); if (!p) fail('TA_HANDLE');
      const prior = this.#jobs.get(p.plan.job.id); if (!prior) fail('TA_REENTRANT');
      if (prior.prepared.digest !== p.digest || prior.prepared.token !== p.token) fail('TA_CONFLICT');
      return prior.handle;
    }
    return this.#exclusive(() => {
      const p = this.#prepared.get(handle); if (!p) fail('TA_HANDLE');
      const prior = this.#jobs.get(p.plan.job.id);
      if (prior) {
        if (prior.prepared.digest !== p.digest || prior.prepared.token !== p.token) fail('TA_CONFLICT');
        this.#refresh(prior); return prior.handle;
      }
      if (this.#recovery === 'UNKNOWN') fail('TA_RECOVERY_UNKNOWN');
      if (this.#fenced) fail('TA_JOURNAL_FENCED'); if (this.#occupied) fail('TA_OCCUPIED');
      if (this.#jobs.size >= 64) fail('TA_LIMIT'); this.#current(p);
      const plan = p.plan;
      const out: TrainingAttemptHandle = Object.freeze({ executionMode: 'SYNTHETIC_FIXTURE', runId: plan.runId,
        attemptId: plan.attemptId, jobId: plan.job.id, requestDigest: p.digest });
      const r: Attempt = { prepared: p, handle: out, sequence: 0, state: 'NOT_STARTED', physical: 'NOT_SUBMITTED',
        cancelRequested: false, valid: true, operation: null, checkpoint: null, checkpointValue: null, candidate: null };
      this.#jobs.set(plan.job.id, r); this.#handles.set(out, r); this.#occupied = r;
      try {
        this.#append(r, 'INTENT', { purpose: 'Synthetic TrainAdapter lifecycle', requestDigest: p.digest,
          datasetDigest: plan.datasetDigest, modelDigest: p.versionDigest, parentAttemptId: null, seed: null, plannedSteps: plan.plannedSteps });
        this.#current(p);
      } catch {
        r.valid = false; this.#finish(r, this.#fenced ? 'UNKNOWN' : 'REFUSED'); this.#occupied = null; return out;
      }
      // From this boundary onward a thrown submit or lost ACK cannot refund the slot.
      r.physical = 'HELD';
      try {
        const op = this.#trainer.submit(plan); r.operation = op;
        if (!types.isPromise(op.started) || !types.isPromise(op.result) || !types.isPromise(op.settled) ||
          typeof op.cancel !== 'function' || typeof op.checkpoint !== 'function') fail('TA_OPERATION');
        this.#watch(r, op.started, () => {
          if (this.#terminal(r)) return;
          if (!this.#refresh(r)) return;
          try { this.#append(r, 'STARTED', {}); r.state = 'RUNNING'; } catch { this.#finish(r, 'UNKNOWN'); this.#cancel(r); }
        }, () => this.#finish(r, 'UNKNOWN'));
        this.#watch(r, op.result, rawResult => {
          if (this.#terminal(r)) return;
          if (!this.#refresh(r)) return;
          let result: { outcome: SyntheticTrainingOutcome };
          try {
            result = copyJson(rawResult) as unknown as typeof result;
            if (Object.keys(result).length !== 1 || !['COMPLETED', 'FAILED', 'ABORTED', 'UNKNOWN'].includes(result.outcome)) fail('TA_RESULT');
          } catch { this.#finish(r, 'UNKNOWN'); return; }
          this.#finish(r, result.outcome);
        }, () => this.#finish(r, 'UNKNOWN'));
        this.#watch(r, op.settled, () => { r.physical = 'SETTLED'; if (this.#occupied === r) this.#occupied = null; },
          () => { r.valid = false; this.#finish(r, 'UNKNOWN'); });
        this.#refresh(r);
      } catch { this.#finish(r, 'UNKNOWN'); }
      return out;
    });
  }
  cancel(handle: TrainingAttemptHandle): TrainingAttemptStatus {
    return this.#exclusive(() => { const r = this.#record(handle); this.#cancel(r); this.#refresh(r); return this.#status(r); });
  }
  status(handle: TrainingAttemptHandle): TrainingAttemptStatus {
    return this.#exclusive(() => { const r = this.#record(handle); this.#refresh(r); return this.#status(r); });
  }
  #status(r: Attempt): TrainingAttemptStatus {
    return Object.freeze({ executionMode: 'SYNTHETIC_FIXTURE', assurance: 'NOT_AUTHENTICATED', realTrainingPerformed: false,
      state: r.state, physical: r.physical, cancelRequested: r.cancelRequested,
      usable: r.valid && !r.cancelRequested && !this.#fenced && !['UNKNOWN', 'REFUSED', 'FAILED', 'ABORTED'].includes(r.state), journalFenced: this.#fenced });
  }
  checkpoint(handle: TrainingAttemptHandle): Promise<SyntheticCheckpoint> {
    return this.#exclusive(() => {
      const r = this.#record(handle);
      if (!this.#refresh(r) || r.cancelRequested || !['RUNNING', 'COMPLETED'].includes(r.state)) fail('TA_CHECKPOINT_STATE');
      if (r.checkpoint) return r.checkpoint;
      // One explicit checkpoint request per attempt. A failed request is not silently retried.
      r.checkpoint = Promise.resolve().then(() => {
        if (!this.#refresh(r) || r.cancelRequested) fail('TA_CHECKPOINT_STATE');
        return r.operation!.checkpoint();
      }).then(raw => this.#exclusive(() => {
        if (!this.#refresh(r) || r.cancelRequested || !['RUNNING', 'COMPLETED'].includes(r.state)) fail('TA_CHECKPOINT_STATE');
        const c = copyJson(raw) as unknown as SyntheticCheckpointInput, p = r.prepared, plan = p.plan;
        for (const v of [c.parentVersionDigest, c.weightsDigest, c.optimizerDigest, c.rngDigest, c.dataPositionDigest,
          c.datasetDigest, c.tokenizerDigest, c.configDigest]) digest(v);
        tjCounter(c.completedSteps);
        if (BigInt(c.completedSteps) > BigInt(plan.plannedSteps) || c.parentVersionDigest !== p.versionDigest ||
          c.datasetDigest !== plan.datasetDigest || c.tokenizerDigest !== plan.tokenizerDigest || c.configDigest !== plan.configDigest ||
          c.version.operation !== 'ACTIVATE' || json(c.version.baseline) !== json(plan.inputVersion.baseline) ||
          json(c.version.current) !== json(plan.inputVersion.target)) fail('TA_CHECKPOINT_BINDING');
        const checked = inspectTrainingArtifactVersion(c.version);
        if (checked.review !== 'REVIEWABLE_DECLARATIONS' || checked.versionDigest === null) fail('TA_CHECKPOINT_VERSION');
        const before = plan.inputVersion.target, after = c.version.target;
        if (plan.outputKind === 'ADAPTER') {
          const a = c.version.adapters.find(x => x.digest === after.adapterDigest);
          if (!a || a.digest === before.adapterDigest || a.plasticSnapshotDigest !== before.plasticSnapshotDigest ||
            a.parentAdapterDigest !== before.adapterDigest || a.weightsDigest !== c.weightsDigest) fail('TA_CHECKPOINT_BINDING');
        } else {
          const s = c.version.snapshots.find(x => x.digest === after.plasticSnapshotDigest);
          if (!s || after.adapterDigest !== null || s.parentSnapshotDigest !== before.plasticSnapshotDigest ||
            s.absorbedAdapterDigest !== before.adapterDigest || s.weightsDigest !== c.weightsDigest) fail('TA_CHECKPOINT_BINDING');
        }
        const bound = { ...c, executionMode: 'SYNTHETIC_FIXTURE' as const, assurance: 'NOT_AUTHENTICATED' as const,
          weights: 'NOT_VERIFIED' as const, resume: 'NOT_ADMITTED' as const, snapshotConsistency: 'NOT_VERIFIED' as const, runId: plan.runId, attemptId: plan.attemptId,
          jobId: plan.job.id, requestDigest: p.digest, versionDigest: checked.versionDigest };
        const receipt = freeze({ ...bound, checkpointDigest: tjHash(json(bound)) });
        this.#current(p); this.#append(r, 'ARTIFACT', { artifactDigest: receipt.checkpointDigest, artifactKind: 'CHECKPOINT' });
        if (!this.#refresh(r) || r.cancelRequested) fail('TA_CHECKPOINT_STATE');
        r.checkpointValue = receipt;
        return receipt;
      }));
      return r.checkpoint;
    });
  }
  /** Explicit metadata export by the original owner, not registration or activation.
   * Object identity binds the already returned checkpoint; serialized copies are not capabilities. */
  exportVersionCandidate(handle: TrainingAttemptHandle, checkpoint: SyntheticCheckpoint): SyntheticVersionCandidate {
    return this.#exclusive(() => {
      const r = this.#record(handle);
      if (r.checkpointValue === null || r.checkpointValue !== checkpoint) fail('TA_CHECKPOINT_OWNER');
      const current = (): void => {
        if (!this.#refresh(r) || r.cancelRequested || r.state !== 'COMPLETED' || r.physical !== 'SETTLED') fail('TA_EXPORT_STATE');
        let observation: TrainingJournalObservation;
        try {
          if (this.#fenced) fail('TA_JOURNAL_FENCED');
          observation = this.#journal.observeCurrentness();
          if (observation.events !== this.#events) fail('TA_JOURNAL_FENCED');
        } catch (error) { this.#fenced = true; r.valid = false; throw error; }
        // The journal's authority callback can synchronously revoke Store sources.
        // Check again after its last callback, including before a cached return.
        if (!this.#refresh(r)) fail('TA_EXPORT_STATE');
        // Store access guards can in turn access the journal. Finish without callbacks.
        if (!this.#journal.isCurrentObservation(observation)) {
          this.#fenced = true; r.valid = false; fail('TA_JOURNAL_FENCED');
        }
      };
      current();
      if (r.candidate) return r.candidate;
      const candidate: SyntheticVersionCandidate = freeze({ executionMode: 'SYNTHETIC_FIXTURE',
        assurance: 'NOT_AUTHENTICATED', weights: 'NOT_VERIFIED', admission: 'UNCONFIRMED', activation: 'NOT_PERFORMED',
        checkpoint, versionRequest: checkpoint.version,
        manifest: { sha256: checkpoint.versionDigest, implementation: 'synthetic-train-adapter' } });
      this.#append(r, 'ARTIFACT', { artifactDigest: checkpoint.versionDigest, artifactKind: 'EXPORT' });
      // A committed declaration survives a lost permission/lease; it cannot authorize another export.
      current();
      r.candidate = candidate;
      return candidate;
    });
  }
}
