import type { RunTicket, SourceRef } from './contracts.ts';
import type { AnchoredPublishedMemoryLiveDeliveryHost } from './anchored-published-memory-live-choice-host.ts';
import type { PublishedMemoryLiveChoiceConfig } from './published-memory-live-choice-host.ts';
import type { WorkingStateRole, WorkingStateSelection, WorkingStateSlots } from './private-working-state.ts';
import { captureDialogueRecords, captureToolRecordRef } from './memory-trace.ts';
import type { DialogueRecordRef, MemoryTrace, ToolRecordRef } from './memory-trace.ts';
import { MemoryStore } from './store.ts';
import { CoreError } from './validation.ts';
import { canonical, copyJson, fields, integer, list, oneOf } from './wf1-json.ts';

export type PerceptualMemoryChoiceInput = Readonly<{
  store: MemoryStore; run: Readonly<RunTicket>;
  host: Pick<AnchoredPublishedMemoryLiveDeliveryHost, 'replaceContextGrant' | 'select'>;
  record: ToolRecordRef;
  itemRoles: readonly Readonly<{ itemId: number; role: WorkingStateRole }>[];
  disclosure: NonNullable<PublishedMemoryLiveChoiceConfig['contextGrant']['disclosure']>;
}>;
export type PerceptualMemoryChoice = Readonly<{
  sourceRef: Readonly<SourceRef>; refs: readonly Readonly<SourceRef>[]; slots: WorkingStateSlots;
  select(): WorkingStateSelection;
}>;
export type DialogueMemoryChoiceInput = Readonly<Omit<PerceptualMemoryChoiceInput, 'record'> & { records: readonly DialogueRecordRef[] }>;
export type DialogueMemoryChoice = Readonly<Omit<PerceptualMemoryChoice, 'sourceRef'> & { sourceRefs: readonly Readonly<SourceRef>[] }>;
type Choice = PerceptualMemoryChoice | DialogueMemoryChoice;
type Grant = PublishedMemoryLiveChoiceConfig['contextGrant'];
const staleChoices = new WeakMap<Choice, () => Choice | null>();
/** Drop only objectively stale roots of this same current Host grant, retaining the original item roles. */
export function narrowStalePerceptualChoice(choice: Choice): Choice | null {
  const narrow = staleChoices.get(choice);
  requireChoice(narrow, 'OWNER_REQUIRED');
  return narrow();
}
const roles = ['goal', 'adoptedConclusion', 'openQuestion', 'nextStep'] as const;
const native = MemoryStore.prototype;
function requireChoice(ok: unknown, code: string): asserts ok {
  if (!ok) throw new Error('PERCEPTUAL_MEMORY_CHOICE_' + code);
}

/** Explicit trusted composition for one already-approved native publication and the original
 * Host of the same Store/run. It is a grant replacement, not a model instruction or approval.
 * No memory body, queue or duplicate receipt is retained. V5 still requires its own RECALL
 * before a later model request can consume the selected statements; a PWS role is not a read.
 * Correction/revocation fences the old run. A trusted owner must explicitly open a new
 * run/Host and bind its approved replacement; this helper never renews that authority. */
export function bindPerceptualMemoryChoice(input: PerceptualMemoryChoiceInput): PerceptualMemoryChoice {
  return activate([prepareChoice(input, 'record')], false) as PerceptualMemoryChoice;
}
/** Same original Host/Store binding for a native whole-dialogue V2 publication.
 * Full locators address the original approved receipt; caller-supplied refs cannot replace it. */
export function bindDialogueMemoryChoice(input: DialogueMemoryChoiceInput): DialogueMemoryChoice {
  return activate([prepareChoice(input, 'records')], false) as DialogueMemoryChoice;
}
/** Trusted day owner supplies exact already-published items. Resolve every original receipt before a single grant change. */
export function bindEpisodeMemoryChoice(base: Pick<PerceptualMemoryChoiceInput, 'store' | 'run' | 'host' | 'disclosure'>,
  items: readonly Readonly<{ trace: MemoryTrace; itemId: number; role: WorkingStateRole }>[]): DialogueMemoryChoice {
  requireChoice(items.length >= 1 && items.length <= 4 && new Set(items.map(i => i.role)).size === items.length, 'ITEM_ROLES');
  const parts = items.map(({ trace, itemId, role }) => {
    const itemRoles = [{ itemId, role }];
    return trace.version === 1 ? prepareChoice({ ...base, record: trace.source, itemRoles }, 'record')
      : prepareChoice({ ...base, records: trace.sources, itemRoles }, 'records');
  });
  return activate(parts, true) as DialogueMemoryChoice;
}
function prepareChoice(input: PerceptualMemoryChoiceInput | DialogueMemoryChoiceInput, key: 'record' | 'records') {
  const c = fields(input, ['store', 'run', 'host', key, 'itemRoles', 'disclosure']);
  const data = fields(copyJson({ run: c.run, [key]: c[key], itemRoles: c.itemRoles, disclosure: c.disclosure }),
    ['run', key, 'itemRoles', 'disclosure']);
  const run = Object.freeze(data.run as unknown as RunTicket);
  const record = key === 'record' ? captureToolRecordRef(data.record) : null;
  const records = key === 'records' ? captureDialogueRecords(data.records) : null;
  const disclosure = oneOf(data.disclosure, ['NONE', 'BOUND_ROUTE'] as const);
  const selected = list(data.itemRoles, 4, 1).map(value => {
    const item = fields(value, ['itemId', 'role']);
    return Object.freeze({ itemId: integer(item.itemId, 0, 15), role: oneOf(item.role, roles) });
  });
  requireChoice(new Set(selected.map(item => item.role)).size === selected.length, 'DUPLICATE_ROLE');
  const store = c.store as MemoryStore, host = c.host as PerceptualMemoryChoiceInput['host'];
  function resolve() {
    native.validateRun.call(store, run);
    const receipt = records === null ? native.readPerceptualMemoryReceipt.call(store, run, record!)
      : native.readDialogueMemoryReceipt.call(store, run, records);
    requireChoice(receipt !== null, 'NOT_PUBLISHED');
    requireChoice(receipt.currentStatus === 'active', 'REVOKED');
    const slots: Record<WorkingStateRole, SourceRef | null> = { goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null };
    const refs: Readonly<SourceRef>[] = [];
    for (const item of selected) {
      const result = receipt.results.find(result => result.itemId === item.itemId);
      requireChoice(result !== undefined, 'ITEM_NOT_APPROVED');
      requireChoice(result.currentStatus === 'active', 'REVOKED');
      const ref = Object.freeze({ ...result.ref });
      slots[item.role] = ref;
      if (!refs.some(prior => prior.id === ref.id && prior.revision === ref.revision)) refs.push(ref);
    }
    const snapshot = native.retrievalSnapshotForRun.call(store, run, refs);
    requireChoice(snapshot.selected.length === refs.length, 'SOURCE_UNAVAILABLE');
    for (const item of snapshot.selected) {
      // The native once-key intentionally omits content/time. Bind the full original locator
      // through the published trace, so another digest at the same once-key cannot be selected.
      if ('sourceRef' in receipt) {
        requireChoice(item.memory.trace !== undefined && item.memory.trace.version === 1 && canonical(item.memory.trace.source) === canonical(record)
          && item.memory.sourceRefs.some(ref => canonical(ref) === canonical(receipt.sourceRef)), 'SOURCE_MISMATCH');
      } else {
        requireChoice(item.memory.trace?.version === 2 && canonical(item.memory.trace.sources) === canonical(records)
          && canonical(item.memory.sourceRefs.map(ref => canonical(ref)).sort()) === canonical(receipt.sourceRefs.map(ref => canonical(ref)).sort()),
        'SOURCE_MISMATCH');
      }
    }
    return Object.freeze({ ...('sourceRef' in receipt ? { sourceRef: receipt.sourceRef } : { sourceRefs: receipt.sourceRefs }),
      refs: Object.freeze(refs), slots: Object.freeze(slots) });
  }
  return { store, run, host, disclosure, record, records, selected, resolve };
}
function activate(parts: readonly ReturnType<typeof prepareChoice>[], combined: boolean, narrowFrom?: Grant): Choice {
  const { store, run, host, disclosure } = parts[0]!;
  const replace = host.replaceContextGrant.bind(host), select = host.select.bind(host);
  function resolve() {
    const resolved = parts.map(part => part.resolve());
    if (!combined) return resolved[0]!;
    const slots: Record<WorkingStateRole, SourceRef | null> = { goal: null, adoptedConclusion: null, openQuestion: null, nextStep: null };
    const roots = new Map<string, Readonly<SourceRef>>(), memories = new Map<string, Readonly<SourceRef>>();
    for (const entry of resolved) {
      for (const root of 'sourceRefs' in entry ? entry.sourceRefs : [entry.sourceRef]) roots.set(canonical(root), root);
      for (const item of entry.refs) memories.set(canonical(item), item);
      for (const role of roles) if (entry.slots[role]) slots[role] = entry.slots[role];
    }
    return Object.freeze({ sourceRefs: Object.freeze([...roots.values()]), refs: Object.freeze([...memories.values()]), slots: Object.freeze(slots) });
  }
  const bound = resolve();
  const granted = Object.freeze({ purpose: 'PUBLISHED_MEMORY_FOR_EXPLICIT_LIVE_CHOICE' as const, refs: bound.refs,
    read: true as const, choiceUse: true as const, disclosure });
  if (narrowFrom === undefined) replace(granted); else replace(granted, narrowFrom);
  const choice = Object.freeze({ ...bound, select() {
    const current = resolve();
    requireChoice(canonical(current) === canonical(bound), 'SOURCE_CHANGED');
    // Replacing the grant here would clear the original runtime's completed RECALL.
    // The Host rechecks its current grant, source closure and opaque selection lifetime.
    return select(bound.slots);
  } });
  staleChoices.set(choice, () => {
    const retained = new Set<string>();
    for (const ref of bound.refs) {
      try { native.retrievalSnapshotForRun.call(store, run, [ref]); retained.add(canonical(ref)); }
      catch (error) { if (!(error instanceof CoreError) || error.code !== 'STALE_SOURCE') throw error; }
    }
    requireChoice(retained.size < bound.refs.length, 'NO_STALE_SOURCE');
    if (!retained.size) { replace({ ...granted, refs: [] }, granted); return null; }
    const remaining = parts.flatMap(part => {
      const itemRoles = part.selected.filter(item => retained.has(canonical(bound.slots[item.role])));
      if (!itemRoles.length) return [];
      const base = { store, run, host, disclosure, itemRoles };
      return [part.record ? prepareChoice({ ...base, record: part.record }, 'record')
        : prepareChoice({ ...base, records: part.records! }, 'records')];
    });
    return activate(remaining, combined, granted);
  });
  return choice;
}
