import { AnchoredSelectedTextControlError } from './anchored-selected-text-control.ts';
import type { Receipt, SourceRef } from './contracts.ts';
import type { TextInstance } from './text-instance-launcher.ts';

export type TextInstanceMemoryApproval = Readonly<{
  kind: 'PUBLISHED_REFERENCE';
  approval: Readonly<Receipt>;
  memoryRef: Readonly<SourceRef>;
}> | Readonly<{
  kind: 'REFERENCE_UNAVAILABLE';
  approval: Readonly<Receipt>;
  memoryRef: null;
  reason: 'NOT_RECALLED' | 'RECORD_MISMATCH' | 'RECALL_REFUSED';
  recallCode: AnchoredSelectedTextControlError['code'] | null;
}>;

export function approveTextInstanceMemory(instance: TextInstance,
  input: Parameters<TextInstance['approveQuote']>[0],
  lookup: Parameters<TextInstance['recall']>[0]): TextInstanceMemoryApproval {
  const approval = instance.approveQuote(input);
  const sourceRef = { id: input.sourceRef.id, revision: input.sourceRef.revision }, exactText = input.exactText;
  let records: ReturnType<TextInstance['recall']>;
  try { records = instance.recall(lookup); }
  catch (error) {
    if (!(error instanceof AnchoredSelectedTextControlError)) throw error;
    return Object.freeze({ kind: 'REFERENCE_UNAVAILABLE', approval, memoryRef: null,
      reason: 'RECALL_REFUSED', recallCode: error.code });
  }
  const matches = records.filter(record => record.id === approval.id);
  if (matches.length === 0) return Object.freeze({ kind: 'REFERENCE_UNAVAILABLE', approval, memoryRef: null,
    reason: 'NOT_RECALLED', recallCode: null });
  const memory = matches[0]!;
  if (matches.length !== 1 || approval.currentStatus !== 'active' || memory.id === sourceRef.id
    || memory.scopeId !== instance.descriptor.scopeId || memory.kind !== 'episode' || memory.basis !== 'quotation'
    || memory.statement !== exactText || memory.validFrom !== null || memory.validTo !== null
    || memory.sourceRefs.length !== 1 || memory.sourceRefs[0]!.id !== sourceRef.id
    || memory.sourceRefs[0]!.revision !== sourceRef.revision) {
    return Object.freeze({ kind: 'REFERENCE_UNAVAILABLE', approval, memoryRef: null,
      reason: 'RECORD_MISMATCH', recallCode: null });
  }
  return Object.freeze({ kind: 'PUBLISHED_REFERENCE', approval,
    memoryRef: Object.freeze({ id: memory.id, revision: memory.revision }) });
}
