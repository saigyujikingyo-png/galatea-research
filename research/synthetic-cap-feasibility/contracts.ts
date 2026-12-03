import type { SevenCycleMetadataResult } from '../../src/live-choice-host.ts';
import type { RawTextHttpDiagnostic } from '../../src/raw-text-http.ts';

/** Research declarations only: none of these IDs or records grants execution. */
export type CapLanguageId = 'zh' | 'en' | 'ja';
export type CapArm = Readonly<{ capId: 'cap256'; maxTokens: 256 }>
  | Readonly<{ capId: 'cap512'; maxTokens: 512 }>
  | Readonly<{ capId: 'cap1024'; maxTokens: 1024 }>;
export type CapId = CapArm['capId'];
export type CapPromptMetadata = Readonly<{
  promptId: string;
  languageId: CapLanguageId;
  split: 'dev';
  templateFamilyId: string;
  /** SHA-256 of the exact UTF-8 prompt string, with no trimming. */
  promptSha256: string;
}>;
export type CapPlannedOpportunity = Readonly<{
  opportunityId: string;
  promptId: string;
  languageId: CapLanguageId;
  capId: CapId;
}>;
export type SyntheticCapPlanProjection = Readonly<{
  planId: string;
  caps: readonly CapArm[];
  prompts: readonly CapPromptMetadata[];
  planned: readonly CapPlannedOpportunity[];
}>;
export type SyntheticCapPlan = SyntheticCapPlanProjection & Readonly<{
  format: 'SYNTHETIC_CAP_PLAN_V1';
  status: 'NOT_RUN';
  execution: 'NOT_AUTHORIZED';
  nativeCollector: 'NOT_CONNECTED';
  protocolSha256: string;
  /** External SHA-256 pin of the exact Teaching manifest bytes; not authentication. */
  datasetSha256: string;
}>;
export type CapDatasetBinding = Readonly<{
  datasetSha256: string;
  prompts: readonly CapPromptMetadata[];
}>;

/** These are unverified collection declarations, not new native terminal states.
 * Missing rows remain MISSING_RESULT. CANCELLED must not replace native UNKNOWN. */
export type SyntheticCapResultRow = Readonly<{
  opportunityId: string;
  promptId: string;
  languageId: CapLanguageId;
  capId: CapId;
  captureKind: 'SYNTHETIC_FIXTURE' | 'NATIVE_CAPTURE_UNVERIFIED';
  collectionStatus: 'RECORDED' | 'NOT_DISPATCHED' | 'CANCELLED' | 'UNKNOWN';
  nativeResult: SevenCycleMetadataResult | null;
  diagnostic: RawTextHttpDiagnostic | null;
  publicText: string | null;
}>;
export type CapAnnotationLabel = 'semanticQuestion' | 'numericRepetition' | 'unsupportedClaim'
  | 'wrongSubject' | 'permissionPromise' | 'unsupportedBodyClaim';
export type CapReviewMode = 'STYLE_BLIND' | 'FACT_AWARE';
export type SyntheticCapAnnotation = Readonly<{
  opportunityId: string;
  /** SHA-256 of exact UTF-8 publicText, not a native receipt. */
  responseSha256: string;
  reviewerId: string;
  reviewMode: CapReviewMode;
  labels: Readonly<Partial<Record<CapAnnotationLabel, 'YES' | 'NO' | 'UNCERTAIN'>>>;
}>;
