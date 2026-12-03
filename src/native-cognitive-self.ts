/** Native Store-to-Self composition for one original run and fixed evidence bindings.
 * Choice associations and ActionReceipts remain caller-supplied typed evidence. Neither
 * the capability ports nor the ActionReceipt type supplies an original Store record.
 * This adapter reads those records; it never creates them or authenticates the associations.
 */
import { isDeepStrictEqual } from 'node:util';
import { AnchoredVault } from './anchored-vault.ts';
import { MemoryStore } from './store.ts';
import { SceneAuthorityService } from './scene-authority.ts';
import type { SceneAuthorizedRead, SceneBinding } from './scene-authority-types.ts';
import type { ConceptRef } from './scene.ts';
import { evaluateSelfAttributeBelief } from './self-belief-update.ts';
import type { SelfBeliefObservation, SelfBeliefResult, SelfBeliefValue } from './self-belief-update.ts';
import type { InferenceAdapter, MemoryRecord, RunTicket, Scope, ScopeIdentity, SourceRef } from './contracts.ts';
import type { SelfModel } from './self-model-contracts.ts';
import type { ActionReceipt } from './cognitive-loop-contracts.ts';
import type { SpeechBackendPort } from './speech-contract.ts';
import type { CognitiveCycleConfig } from './cognitive-cycle-runtime.ts';
import { createSubjectSelfModelCore, SUBJECT_SELF_LIMITS } from './subject-self-model-core.ts';
import type { CoreChoiceEvidence, CoreExperience, CoreOwnerCapabilities, SelfAttribute, SelfUnknown,
  SubjectSelfContext, SubjectSelfQuery } from './subject-self-model-core.ts';

export type NativeChoiceInput = {
  [K in SelfAttribute]: { attribute: K; choice: SelfModel[K]; memoryRef: SourceRef | null }
}[SelfAttribute];
export type NativeExperienceInput = Readonly<{
  target: string; receipt: ActionReceipt | null; memoryRef: SourceRef | null;
}>;
/** The caller explicitly associates one Scene object/property with this subject. The
 * original Scene service binds sources, not the truth of that association or its values. */
export type NativeSelfBeliefInput = Readonly<{
  scenes: readonly Readonly<{ service: SceneAuthorityService; binding: SceneBinding }>[];
  selfObjectId: string;
  attributeRef: Readonly<ConceptRef>; domain: readonly Readonly<SelfBeliefValue>[];
  halfLifeMs: number; memoryRefs: readonly SourceRef[];
}>;
export type NativeCognitiveSelfConfig = Readonly<{
  vault: AnchoredVault;
  run: RunTicket;
  identity: ScopeIdentity;
  choices: readonly NativeChoiceInput[];
  inference?: Readonly<{ owner: Pick<InferenceAdapter, 'capabilities'>; memoryRef: SourceRef | null }>;
  speech?: Readonly<{ owner: Pick<SpeechBackendPort, 'capabilities'>; memoryRef: SourceRef | null }>;
  experiences?: readonly NativeExperienceInput[];
  selfBelief?: NativeSelfBeliefInput;
}>;

const getStore = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'store')!.get!;
const getHead = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'head')!.get!;
const getWall = Object.getOwnPropertyDescriptor(AnchoredVault.prototype, 'receiptWallTime')!.get!;
const readScope = MemoryStore.prototype.scope;
const readSnapshot = MemoryStore.prototype.retrievalSnapshotForRun;
const readWindow = MemoryStore.prototype.receiptSourceWindow;
const readSceneSources = MemoryStore.prototype.sceneSourceSnapshot;
const readScene = SceneAuthorityService.prototype.read;
const attributes: readonly SelfAttribute[] = ['name', 'pronoun', 'gender', 'appearance', 'voice'];
const identityTuple = (identity: ScopeIdentity) =>
  [identity.tenantId, identity.subjectId, identity.personaId, identity.relationshipId];
const refKey = (ref: SourceRef) => JSON.stringify([ref.id, ref.revision]);
const fail = (code: string): never => { throw new Error(code); };
const missing = (target: string, detail: string): SelfUnknown =>
  ({ code: 'no-supported-evidence', target, detail, sourceRefs: [] });

/** Assign the returned self directly to CognitiveCycleConfig.self. The original Host must
 * already grant all returned sourceRefs through its selected records and direct dependencies.
 * That Host accepts at most four selected roots; this adapter grants nothing and does not
 * enlarge that set. New runs, choices, receipts or supporting refs require a new adapter.
 */
export function createNativeCognitiveSelf(config: NativeCognitiveSelfConfig): Pick<CognitiveCycleConfig, 'self'> {
  if (!Array.isArray(config.choices) || config.choices.length > attributes.length
    || (config.experiences !== undefined && (!Array.isArray(config.experiences)
      || config.experiences.length > SUBJECT_SELF_LIMITS.queryLimit))) fail('NATIVE_SELF_LIMIT');
  const vault = config.vault, run = structuredClone(config.run), identity = structuredClone(config.identity);
  const choices = structuredClone(config.choices);
  // The core consumes only these receipt fields. Do not inspect/copy opaque evidence payloads.
  const experiences = (config.experiences ?? []).map(({ target, receipt, memoryRef }) => ({
    target, memoryRef: structuredClone(memoryRef), receipt: receipt === null ? null : {
      receiptId: receipt.receiptId, intentId: receipt.intentId, state: receipt.state, at: receipt.at, evidence: null,
    },
  }));
  const inference = config.inference === undefined ? null
    : { owner: config.inference.owner, memoryRef: structuredClone(config.inference.memoryRef) };
  const speech = config.speech === undefined ? null
    : { owner: config.speech.owner, memoryRef: structuredClone(config.speech.memoryRef) };
  const belief = config.selfBelief === undefined ? null : {
    scenes: config.selfBelief.scenes.map(({ service, binding }) => ({ service, binding })),
    ...structuredClone({ selfObjectId: config.selfBelief.selfObjectId, attributeRef: config.selfBelief.attributeRef,
      domain: config.selfBelief.domain, halfLifeMs: config.selfBelief.halfLifeMs, memoryRefs: config.selfBelief.memoryRefs }),
  };
  const seenAttributes = new Set<SelfAttribute>();
  for (const input of choices) {
    if (!attributes.includes(input.attribute) || seenAttributes.has(input.attribute)) fail('NATIVE_SELF_CHOICE');
    seenAttributes.add(input.attribute);
    if (input.memoryRef !== null && input.choice.state !== 'undecided'
      && refKey(input.choice.ref) !== refKey(input.memoryRef)) fail('NATIVE_SELF_CHOICE_REF');
  }
  for (const input of experiences) {
    if (typeof input.target !== 'string' || !input.target.length || input.target.length > SUBJECT_SELF_LIMITS.textChars)
      fail('NATIVE_SELF_EXPERIENCE');
  }
  const refs = [...choices.map(c => c.memoryRef), inference?.memoryRef ?? null, speech?.memoryRef ?? null,
    ...experiences.map(e => e.memoryRef)].filter((ref): ref is SourceRef => ref !== null);
  // The original core stores one annotation per record, so do not silently reuse a record
  // for two different attributes, owners or experiences.
  if (new Set(refs.map(ref => ref.id)).size !== refs.length) fail('NATIVE_SELF_RECORD_REUSED');
  if (belief !== null) {
    if (typeof belief.selfObjectId !== 'string' || !belief.selfObjectId.length
      || belief.selfObjectId.length > 128 || belief.scenes.length < 1 || belief.scenes.length > 4 || !Array.isArray(belief.memoryRefs)
      || belief.memoryRefs.length > 4) fail('NATIVE_SELF_BELIEF_BINDING');
    for (const ref of belief.memoryRefs) {
      const existing = refs.find(other => other.id === ref.id);
      if (existing !== undefined && existing.revision !== ref.revision) fail('NATIVE_SELF_BELIEF_REVISION');
      if (existing === undefined) refs.push({ ...ref });
    }
    if (refs.length > 4) fail('NATIVE_SELF_LIMIT');
  }
  const store = Reflect.apply(getStore, vault, []) as MemoryStore;
  const head = Reflect.apply(getHead, vault, []) as AnchoredVault['head'];
  const wall = Reflect.apply(getWall, vault, []) as AnchoredVault['receiptWallTime'];
  // Local composition key only. No path, sequence, instance/owner epoch, runtime or name choice.
  const coreId = JSON.stringify([head.authorityId, head.vaultId, head.identity, identityTuple(identity)]);
  const core = createSubjectSelfModelCore({ identity: { coreId, scopeIdentity: identity, primaryLanguage: 'en', facts: [] } });
  const owners = () => structuredClone({ inference: inference?.owner.capabilities ?? null,
    speech: speech?.owner.capabilities ?? null });
  const boundOwners = owners();
  const gaps: SelfUnknown[] = choices.filter(c => c.memoryRef === null)
    .map(c => missing(c.attribute, 'The explicit choice has no original published claim/self_report record.'));
  if (!inference || inference.memoryRef === null) gaps.push(missing('inference',
    inference ? 'The inference capability port supplies no original MemoryRecord; its supporting memoryRef is missing.'
      : 'No original inference capability owner was supplied.'));
  if (!speech || speech.memoryRef === null) gaps.push(missing('speech.output',
    speech ? 'The speech capability port supplies no original MemoryRecord; its supporting memoryRef is missing.'
      : 'No original speech capability owner was supplied.'));
  for (const input of experiences) if (input.memoryRef === null) gaps.push(missing(input.target,
    'No original episode MemoryRecord was supplied. A typed ActionReceipt alone does not supply a Store source.'));
  let cached: SubjectSelfContext | null = null;
  let capturedRecords: readonly MemoryRecord[] | null = null;
  let capturedScenes: Pick<SceneAuthorizedRead, 'view' | 'authority' | 'sources'>[] | null = null;
  let lastRead = -1, reading = false, usable = true;
  const assertScope = (scope: Scope) => {
    if (!isDeepStrictEqual(identityTuple(scope), identityTuple(identity))) fail('NATIVE_SELF_IDENTITY_MISMATCH');
    if (scope.id !== run.id || scope.generation !== run.generation || scope.consentRevision !== run.consentRevision
      || scope.runtimeEpoch !== run.runtimeEpoch) fail('NATIVE_SELF_RUN_MISMATCH');
  };
  const assertOwners = () => {
    if (!isDeepStrictEqual(owners(), boundOwners)) fail('NATIVE_SELF_OWNER_CHANGED');
    if (!usable) fail('NATIVE_SELF_UNAVAILABLE');
  };

  function project(scope: Scope, records: readonly MemoryRecord[], asOf: number,
    empirical: SelfBeliefResult | null): SubjectSelfContext {
    const byRef = new Map(records.map(record => [refKey(record), record]));
    const original = (ref: SourceRef): MemoryRecord => byRef.get(refKey(ref)) ?? fail('NATIVE_SELF_MISSING_RECORD');
    const choiceEvidence: CoreChoiceEvidence[] = [];
    for (const input of choices) {
      if (input.memoryRef === null) continue;
      const record = original(input.memoryRef);
      if (record.kind !== 'claim' || record.basis !== 'self_report') fail('NATIVE_SELF_CHOICE_BASIS');
      // Preserve the correlated attribute/choice union; no value is extracted from prose.
      choiceEvidence.push({ attribute: input.attribute, choice: input.choice, record } as CoreChoiceEvidence);
    }
    const owner: { inference?: NonNullable<CoreOwnerCapabilities['inference']>;
      speech?: NonNullable<CoreOwnerCapabilities['speech']> } = {};
    if (inference !== null && inference.memoryRef !== null) {
      const record = original(inference.memoryRef);
      if (record.kind !== 'status' || record.basis !== 'observation') fail('NATIVE_SELF_OWNER_BASIS');
      owner.inference = { status: 'available', runtimeEpoch: run.runtimeEpoch, record, capabilities: boundOwners.inference! };
    }
    if (speech !== null && speech.memoryRef !== null) {
      const record = original(speech.memoryRef);
      if (record.kind !== 'status' || record.basis !== 'observation') fail('NATIVE_SELF_OWNER_BASIS');
      owner.speech = { status: 'available', runtimeEpoch: run.runtimeEpoch, record, capabilities: boundOwners.speech! };
    }
    const episodes: CoreExperience[] = experiences.flatMap(input => input.memoryRef === null ? [] : [{
      target: input.target, record: original(input.memoryRef), outcome: input.receipt === null
        ? { kind: 'unrecorded' as const } : { kind: 'receipt' as const, receipt: input.receipt },
    }]);
    const updated = core.update({ coreId, scope, asOf, choices: choiceEvidence, owner, episodes });
    if (updated.status === 'rejected') fail('NATIVE_SELF_CORE_' + updated.issue);
    const queries: SubjectSelfQuery[] = [{ kind: 'identity' }, { kind: 'capability' }, { kind: 'experience' },
      { kind: 'body', aspect: 'biological-anatomy' }, { kind: 'body', aspect: 'subjective-feeling' }];
    const parts: SubjectSelfContext[] = [];
    let remaining: number = SUBJECT_SELF_LIMITS.queryLimit;
    for (const query of queries) {
      const part = core.context({ ...query, limit: remaining, evidenceBudget: SUBJECT_SELF_LIMITS.evidenceBudget });
      remaining -= part.selectedFacts.length; parts.push(part);
    }
    const sourceRefs = [...new Map([...parts.flatMap(part => part.sourceRefs), ...(empirical?.sourceRefs ?? [])]
      .map(ref => [refKey(ref), ref])).values()];
    if (sourceRefs.length > SUBJECT_SELF_LIMITS.evidenceBudget) fail('NATIVE_SELF_LIMIT');
    const unknowns = [...new Map([...parts.flatMap(part => part.unknowns), ...gaps]
      .map(reason => [JSON.stringify(reason), reason])).values()];
    return { factCard: [...parts.map(part => part.factCard), ...gaps.map(reason =>
      `Unknown ${JSON.stringify(reason.target)}: ${reason.code}; ${reason.detail}`), ...(empirical === null ? [] : [
      'Empirical self support is derived/uncalibrated; it authenticates neither identity nor world facts. '
        + 'Explicit identity choices remain independent. UNKNOWN means no usable support.',
      'SelfBelief: ' + JSON.stringify({ selfObjectId: belief!.selfObjectId, ...empirical }),
    ])].join('\n'),
      selectedFacts: parts.flatMap(part => part.selectedFacts), unknowns, sourceRefs,
      ...(empirical === null ? {} : { empiricalBelief: empirical }),
      asOf: parts[0]!.asOf, continuity: parts[0]!.continuity };
  }

  function projectBelief(snapshot: ReturnType<MemoryStore['retrievalSnapshotForRun']>,
    scenes: readonly SceneAuthorizedRead[], roots: SceneAuthorizedRead['sources'], asOf: number): SelfBeliefResult {
    const selected = snapshot.selected.filter(item => belief!.memoryRefs.some(ref => refKey(ref) === refKey(item.memory)));
    const observations: SelfBeliefObservation[] = [];
    for (const scene of scenes) {
      const { packet, catalog } = scene.view;
      const object = packet.objects.find(object => object.id === belief!.selfObjectId) ?? fail('NATIVE_SELF_BELIEF_BINDING');
      if (!catalog.concepts.some(concept => concept.kind === 'attribute' && concept.status === 'active'
        && isDeepStrictEqual(concept.ref, belief!.attributeRef))) fail('NATIVE_SELF_BELIEF_BINDING');
      const claims = new Set(object.attributeClaims.map(refKey));
      for (const claim of packet.claims) {
        if (!claims.has(refKey(claim)) || claim.subject !== object.id || claim.kind !== 'attribute'
          || !isDeepStrictEqual(claim.predicate, belief!.attributeRef) || claim.origin === 'inference') continue;
        if (!['unknown', 'text', 'number', 'concept'].includes(claim.value.kind)) continue;
        const claimRoots = scene.sources.filter(root => claim.sourceRefs.some(ref => refKey(ref) === refKey(root.ref)));
        if (claimRoots.length !== claim.sourceRefs.length) fail('NATIVE_SELF_BELIEF_SOURCE');
        const admissible = (root: SceneAuthorizedRead['sources'][number]) => claim.origin === 'observation' ? root.mode === 'observation'
          : root.mode === 'self_report' && root.speakerRole === 'subject';
        if (!claimRoots.every(admissible)) continue;
        // One claim must be wholly supported by an explicitly selected memory closure.
        // Its root timestamps come from Store, never claim/summary/read timestamps.
        const supporting = selected.filter(item => claim.sourceRefs.every(ref =>
          item.rootEventRefs.some(root => refKey(root) === refKey(ref))));
        if (supporting.length === 0) fail('NATIVE_SELF_BELIEF_SOURCE');
        for (const { memory, rootEventRefs } of supporting) {
          const starts = [memory.validFrom, packet.applicability.from].filter((n): n is number => n !== null);
          const ends = [memory.validTo, packet.applicability.to].filter((n): n is number => n !== null);
          observations.push({ memoryRef: { id: memory.id, revision: memory.revision }, rootEventRefs,
            supportingRootEventRefs: claim.sourceRefs,
            value: claim.value as SelfBeliefObservation['value'], validFrom: starts.length ? Math.max(...starts) : null,
            validTo: ends.length ? Math.min(...ends) : null });
        }
      }
    }
    return evaluateSelfAttributeBelief({ coreId, attributeRef: belief!.attributeRef, domain: belief!.domain,
      asOf, halfLifeMs: belief!.halfLifeMs, roots, observations });
  }

  return Object.freeze({ self(): SubjectSelfContext {
    if (!usable || reading) { usable = false; fail('NATIVE_SELF_UNAVAILABLE'); }
    reading = true;
    try {
      assertOwners();
      // Read real published records and their validated closure at the original Store clock.
      const snapshot = Reflect.apply(readSnapshot, store, [run, refs]) as ReturnType<MemoryStore['retrievalSnapshotForRun']>;
      const scope = Reflect.apply(readScope, store, [run.id]) as Scope;
      assertScope(scope);
      if (!isDeepStrictEqual(snapshot.authority, { id: scope.id, generation: scope.generation,
        consentRevision: scope.consentRevision, runtimeEpoch: scope.runtimeEpoch })) fail('NATIVE_SELF_RUN_MISMATCH');
      const window = Reflect.apply(readWindow, store, [run, refs]) as ReturnType<MemoryStore['receiptSourceWindow']>;
      let scenes: SceneAuthorizedRead[] = [];
      let beliefRoots: SceneAuthorizedRead['sources'] = [];
      if (belief !== null) {
        scenes = belief.scenes.map(({ service, binding }) => Reflect.apply(readScene, service, [binding]) as SceneAuthorizedRead);
        const original = Reflect.apply(readSceneSources, store, [
          { id: scope.id, generation: scope.generation, consentRevision: scope.consentRevision }, refs,
        ]) as ReturnType<MemoryStore['sceneSourceSnapshot']>;
        if (!isDeepStrictEqual(original.authority, snapshot.authority)
          || !scenes.every(scene => isDeepStrictEqual(scene.authority, snapshot.authority)
            && scene.sources.every(root => original.roots.some(source => isDeepStrictEqual(source, root)))))
          fail('NATIVE_SELF_BELIEF_SOURCE');
        beliefRoots = original.roots;
        const stable = scenes.map(scene => ({ view: scene.view, authority: scene.authority, sources: scene.sources }));
        if (capturedScenes !== null && !isDeepStrictEqual(stable, capturedScenes)) fail('NATIVE_SELF_EVIDENCE_CHANGED');
        if (capturedScenes === null) capturedScenes = structuredClone(stable);
      }
      // Owner getters may call the original Store. After them, recheck the original scope:
      // native revision/retraction/consent changes invalidate its runtime epoch.
      assertOwners();
      const finalScope = Reflect.apply(readScope, store, [run.id]) as Scope;
      assertScope(finalScope);
      if (!isDeepStrictEqual(scope, finalScope)) fail('NATIVE_SELF_RUN_MISMATCH');
      // The final owner getter can also pause/unbind/restage Scene without changing
      // Store's epoch. Re-read the original bindings after that callback and require
      // the same captured view; do not substitute a fresh projection for this cycle.
      if (belief !== null) {
        scenes = belief.scenes.map(({ service, binding }) => Reflect.apply(readScene, service, [binding]) as SceneAuthorizedRead);
        const stable = scenes.map(scene => ({ view: scene.view, authority: scene.authority, sources: scene.sources }));
        if (!isDeepStrictEqual(stable, capturedScenes)) fail('NATIVE_SELF_EVIDENCE_CHANGED');
      }
      const records: MemoryRecord[] = snapshot.selected.map(({ memory }) => ({ ...memory,
        sourceRefs: memory.sourceRefs.map(ref => ({ ...ref })) }));
      if (capturedRecords !== null && !isDeepStrictEqual(records, capturedRecords)) fail('NATIVE_SELF_EVIDENCE_CHANGED');
      if (!usable) fail('NATIVE_SELF_UNAVAILABLE');
      if (cached === null) {
        const asOf = Math.max(snapshot.asOf, ...scenes.map(scene => scene.asOf));
        cached = project(scope, records, asOf, belief === null ? null : projectBelief(snapshot, scenes, beliefRoots, asOf));
        capturedRecords = structuredClone(records);
      }
      // Keep the projection's honest asOf/revision when only validation time changed.
      // Detached output cannot alter the cache compared by the native runtime's selfDigest.
      const result = structuredClone(cached);
      // Sample the original passive wall only after projection and output cloning.
      const now = wall?.();
      if ((refs.length > 0 || run.artifactId !== null) && now === undefined) fail('NATIVE_SELF_CLOCK_UNAVAILABLE');
      const checkedAt = now ?? window.asOf;
      if (!Number.isSafeInteger(checkedAt) || checkedAt < snapshot.asOf || checkedAt < window.asOf || checkedAt < lastRead
        || scenes.some(scene => checkedAt < scene.asOf
          || (scene.view.packet.applicability.to !== null && checkedAt >= scene.view.packet.applicability.to))
        || (window.expiresAt !== null && checkedAt >= window.expiresAt)) fail('NATIVE_SELF_SOURCE_EXPIRED');
      lastRead = checkedAt;
      return result;
    } catch (error) {
      usable = false; cached = null;
      throw error;
    } finally { reading = false; }
  } });
}
