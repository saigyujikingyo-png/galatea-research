import type { Epoch, SourceRef } from './contracts.ts';
import { CurationService } from './curation.ts';
import type { CurationPolicy, CurationRequest } from './curation-rules.ts';
import { canonical, frozenCopy, type CurationSnapshot, type Frozen } from './curation-types.ts';
import { validateMultimodalObservation, type MultimodalObservationValidation } from './multimodal-observation.ts';
import type { MemoryStore } from './store.ts';
import { fail } from './validation.ts';

export const MULTIMODAL_LEARNING_LIMITS = Object.freeze({ parents:16, inputBytes:131_072, textBytes:4_096, exportBytes:1_048_576 });
type CheckedObservation = Extract<MultimodalObservationValidation, { ok:true }>;
export type MultimodalLearningSelection = { epoch:Epoch; publishedRef:SourceRef; policy:CurationPolicy };
export type MultimodalLearningView = Frozen<{
  version:1; kind:'multimodal_learning_proposal'; status:'QUARANTINED'; checkedAsOf:number;
  execution:'NOT_AUTHORIZED'; trainingReady:false; exportKind:'RAM_DECLARATION_ONLY';
  mediaBytes:'NOT_VERIFIED'; modelExecution:'NOT_VERIFIED'; parentClosure:'DECLARATIONS_CHECKED_ONLY';
  observation:CheckedObservation; parents:CheckedObservation[];
  curation:ReturnType<CurationService['revalidate']>;
}>;
export type MultimodalLearningProposal = Readonly<{
  read():MultimodalLearningView;
  exportJson():string;
  close():void;
}>;

function checked(raw:string, asOf:number):CheckedObservation {
  const result = validateMultimodalObservation(raw, asOf);
  if (!result.ok) fail(result.code);
  return result;
}

const referenceSet = (refs:readonly SourceRef[]) => new Set(refs.map(ref => canonical(ref)));
const contains = (child:readonly SourceRef[], parent:readonly SourceRef[]) => {
  const available = referenceSet(child);
  return parent.every(ref => available.has(canonical(ref)));
};

function verifyLineage(observation:CheckedObservation, parents:CheckedObservation[], snapshot:CurationSnapshot):void {
  const roots = snapshot.selected[0]!.rootEventRefs, declared = observation.declaration.sourceRefs;
  if (roots.length !== declared.length || !contains(roots, declared)) fail('MULTIMODAL_LEARNING_SOURCE_MISMATCH');
  const nodes = [observation, ...parents], byId = new Map(nodes.map(node => [node.declaration.id, node]));
  if (nodes.length !== byId.size) fail('MULTIMODAL_LEARNING_PARENT_DUPLICATE');
  const authority = snapshot.authority;
  for (const node of nodes) {
    const epoch = node.declaration.epoch;
    if (epoch.id !== authority.id || epoch.generation !== authority.generation || epoch.consentRevision !== authority.consentRevision)
      fail('MULTIMODAL_LEARNING_EPOCH_MISMATCH');
    if (!contains(roots, node.declaration.sourceRefs)) fail('MULTIMODAL_LEARNING_PARENT_ROOTS');
  }
  const visiting = new Set<string>(), visited = new Set<string>();
  const visit = (node:CheckedObservation):void => {
    const declaration = node.declaration;
    if (visiting.has(declaration.id)) fail('MULTIMODAL_LEARNING_PARENT_CYCLE');
    if (visited.has(declaration.id)) return;
    visiting.add(declaration.id);
    for (const reference of declaration.provenance.parents) {
      const parent = byId.get(reference.id);
      if (!parent) fail('MULTIMODAL_LEARNING_PARENT_MISSING');
      if (parent.sha256 !== reference.sha256) fail('MULTIMODAL_LEARNING_PARENT_DIGEST');
      if (!contains(declaration.sourceRefs, parent.declaration.sourceRefs)) fail('MULTIMODAL_LEARNING_PARENT_ROOTS');
      if (parent.declaration.provenance.kind === 'reconstructed' && declaration.provenance.kind !== 'reconstructed')
        fail('MULTIMODAL_LEARNING_RECONSTRUCTION_DOWNGRADE');
      visit(parent);
    }
    visiting.delete(declaration.id); visited.add(declaration.id);
  };
  visit(observation);
  if (visited.size !== nodes.length) fail('MULTIMODAL_LEARNING_PARENT_UNUSED');
}

export function proposeMultimodalLearning(
  store:MemoryStore, selection:MultimodalLearningSelection, rawObservation:string, rawParents:readonly string[] = [],
):MultimodalLearningProposal {
  if (!Array.isArray(rawParents) || rawParents.length > MULTIMODAL_LEARNING_LIMITS.parents) fail('MULTIMODAL_LEARNING_LIMIT');
  const inputs = [rawObservation, ...rawParents];
  if (inputs.some(raw => typeof raw !== 'string')) fail('INVALID_INPUT');
  if (inputs.reduce((bytes, raw) => bytes + Buffer.byteLength(raw, 'utf8'), 0) > MULTIMODAL_LEARNING_LIMITS.inputBytes)
    fail('MULTIMODAL_LEARNING_LIMIT');
  const owned = frozenCopy(selection), epoch = { ...owned.epoch }, published = { ...owned.publishedRef };
  const current = () => store.curationSnapshot(epoch, [published]);
  const snapshot = current(), observation = checked(inputs[0]!, snapshot.asOf);
  const parents = inputs.slice(1).map(raw => checked(raw, snapshot.asOf));
  verifyLineage(observation, parents, snapshot);
  const literal = observation.declaration.evidence.literalText;
  if (Buffer.byteLength(literal, 'utf8') > MULTIMODAL_LEARNING_LIMITS.textBytes) fail('MULTIMODAL_LEARNING_LIMIT');
  const request:CurationRequest = { version:1, rows:snapshot.selected[0]!.rootEventRefs.map((_, rootIndex) => ({
    memoryIndex:0, rootIndex, variant:'summary', language:'unknown', split:'quarantine', derivedText:literal,
    annotation:{ origin:'synthetic', claimKey:null, polarity:'unspecified', condition:null,
      quotation:'unknown', quotationSubject:null, uncertain:true },
  })) };
  const payload = canonical(request);
  if (Buffer.byteLength(payload, 'utf8') > 65_536) fail('MULTIMODAL_LEARNING_LIMIT');
  const service = new CurationService(store, owned.policy), binding = service.bind({ epoch, publishedRefs:[published] });
  try {
    const candidate = service.lint(binding, payload).candidate;
    let closed = false;
    const read = ():MultimodalLearningView => {
      if (closed) fail('MULTIMODAL_LEARNING_CLOSED');
      const latest = current(), refreshed = checked(inputs[0]!, latest.asOf);
      const refreshedParents = inputs.slice(1).map(raw => checked(raw, latest.asOf));
      verifyLineage(refreshed, refreshedParents, latest);
      const curation = service.revalidate(binding, candidate);
      return frozenCopy({ version:1, kind:'multimodal_learning_proposal', status:'QUARANTINED', checkedAsOf:latest.asOf,
        execution:'NOT_AUTHORIZED', trainingReady:false, exportKind:'RAM_DECLARATION_ONLY',
        mediaBytes:'NOT_VERIFIED', modelExecution:'NOT_VERIFIED', parentClosure:'DECLARATIONS_CHECKED_ONLY',
        observation:refreshed, parents:refreshedParents, curation });
    };
    return Object.freeze({ read, exportJson:() => {
      const output = canonical(read());
      if (Buffer.byteLength(output, 'utf8') > MULTIMODAL_LEARNING_LIMITS.exportBytes) fail('MULTIMODAL_LEARNING_LIMIT');
      return output;
    }, close:() => { if (!closed) { closed = true; service.unbind(binding); } } });
  } catch (error) { service.unbind(binding); throw error; }
}
