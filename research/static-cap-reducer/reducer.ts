import { types } from 'node:util';
import { copyJson, digest, fields, hash, integer, oneOf, shape, stop, text } from '../../src/wf1-json.ts';
import { validateSyntheticCapPlan } from '../synthetic-cap-feasibility/plan.ts';
import type { CapAnnotationLabel, CapDatasetBinding, CapReviewMode, SyntheticCapAnnotation,
  SyntheticCapPlan, SyntheticCapResultRow } from '../synthetic-cap-feasibility/contracts.ts';

type Row = SyntheticCapResultRow;
type Native = NonNullable<Row['nativeResult']>;
type Diagnostic = NonNullable<Row['diagnostic']>;
type Delivery = Extract<Native, { kind: 'SELECTED'; option: 'ASK' | 'SPEAK' }>['delivery'];
const BUCKETS = ['MISSING_RESULT', 'NOT_DISPATCHED', 'NATIVE_NOT_STARTED', 'NATIVE_REFUSED',
  'COMPLETE_SELECTION', 'TRUNCATED', 'INVALID', 'CANCELLED', 'UNKNOWN'] as const;
type Bucket = typeof BUCKETS[number];
const COLLECTION = ['RECORDED', 'NOT_DISPATCHED', 'CANCELLED', 'UNKNOWN'] as const;
const MODES = ['STYLE_BLIND', 'FACT_AWARE'] as const;
const STYLE_LABELS = ['semanticQuestion', 'numericRepetition'] as const;
const LABELS = [...STYLE_LABELS, 'unsupportedClaim', 'wrongSubject', 'permissionPromise', 'unsupportedBodyClaim'] as const;
const STAGES = ['INPUT', 'SEND_GATE', 'FETCH', 'HEADERS', 'READ', 'UTF8', 'JSON', 'ENVELOPE', 'CHOICES',
  'CHOICE', 'FINISH_REASON', 'MESSAGE', 'MESSAGE_POLICY', 'REASONING', 'FINAL_TEXT', 'CLEANUP'] as const;
const KINDS = ['NOT_OBSERVED', 'ABSENT', 'NULL', 'EMPTY_STRING', 'NONEMPTY_STRING', 'ARRAY', 'OBJECT',
  'NUMBER', 'BOOLEAN'] as const;
const DIAGNOSTIC_KEYS = ['format', 'outcome', 'stage', 'failureStage', 'settled', 'abortObserved', 'fetchStarted',
  'httpStatus', 'bytesRead', 'bytesSaturated', 'eofObserved', 'cancelState', 'json', 'envelopeKind', 'choicesKind',
  'choiceCount', 'choiceKind', 'messageKind', 'finishReason', 'contentKind', 'reasoningKind', 'reasoningContentKind',
  'vendorObserved', 'vendorPresent', 'vendorNonNull', 'usageKind', 'usageUnverified', 'promptTokens',
  'completionTokens', 'totalTokens'] as const satisfies readonly (keyof Diagnostic)[];

// copyJson bounds each row's non-native fields/native result and each annotation.
// Native publicText permits NUL and usage permits -0, unlike wf1's file profile.
// Their closed readers validate separately; charge the full safe record below.
const MAX_INPUT_BYTES = 2_097_152;
const PUBLIC_TEXT_BYTES = 16_384;
const PUBLIC_TEXT_UNITS = 4_096;

function boolean(value: unknown): boolean {
  if (typeof value !== 'boolean') stop('CAP_RESULT_BOOLEAN');
  return value;
}
function nullableInteger(value: unknown, max = Number.MAX_SAFE_INTEGER): number | null {
  return value === null ? null : integer(value, 0, max);
}
function reportedTokens(value: unknown): number | null {
  if (value === null) return null;
  // Match raw-text-diagnostics tokens(): reported -0 is a known zero, retained as supplied.
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) stop('CAP_RESULT_USAGE_NUMBER');
  return value;
}
function freeze<T>(value: T): T {
  if (value !== null && typeof value === 'object') {
    for (const child of Object.values(value)) freeze(child);
    Object.freeze(value);
  }
  return value;
}
function fraction(numerator: number, denominator: number): number | null {
  return denominator === 0 ? null : numerator / denominator;
}

/** Inspect array descriptors before reading elements; never invoke user code. */
function recordInputs(input: unknown, max: number): unknown[] {
  if (input === null || typeof input !== 'object' || types.isProxy(input)
    || !Array.isArray(input) || Object.getPrototypeOf(input) !== Array.prototype) stop('CAP_RESULT_ARRAY');
  const length = integer(Object.getOwnPropertyDescriptor(input, 'length')?.value, 0, max);
  const keys = Reflect.ownKeys(input);
  if (keys.length !== length + 1) stop('CAP_RESULT_ARRAY_FIELDS');
  const result: unknown[] = [];
  for (let index = 0; index < length; index++) {
    const descriptor = Object.getOwnPropertyDescriptor(input, String(index));
    if (!descriptor || !descriptor.enumerable || !Object.hasOwn(descriptor, 'value')) stop('CAP_RESULT_ARRAY_FIELDS');
    result.push(descriptor.value);
  }
  return result;
}
function chargeRecord(value: Row | SyntheticCapAnnotation, budget: { bytes: number }): void {
  budget.bytes += Buffer.byteLength(JSON.stringify(value), 'utf8') + 1;
  if (budget.bytes > MAX_INPUT_BYTES) stop('CAP_RESULT_INPUT_BYTES');
}
function readPublicText(input: unknown): string | null {
  if (input === null) return null;
  if (typeof input !== 'string' || input.length > PUBLIC_TEXT_UNITS) stop('CAP_RESULT_TEXT_LIMIT');
  const utf8 = Buffer.from(input, 'utf8');
  if (utf8.byteLength > PUBLIC_TEXT_BYTES) stop('CAP_RESULT_TEXT_LIMIT');
  if (utf8.toString('utf8') !== input) stop('CAP_RESULT_TEXT_UTF8');
  return input;
}

function readDelivery(input: unknown): Delivery {
  const value = fields(input, ['kind'], ['code', 'serverEpoch', 'roomEpoch', 'operationId']);
  if (value.kind === 'NOT_SENT') {
    shape(value, ['kind', 'code']);
    return { kind: 'NOT_SENT', code: oneOf(value.code, ['INVALID_INPUT', 'NOT_CONNECTED', 'BUSY', 'CAPACITY',
      'AUTHORITY_DENIED', 'UNAVAILABLE', 'CLOSED'] as const) };
  }
  shape(value, ['kind', 'serverEpoch', 'roomEpoch', 'operationId']);
  return { kind: oneOf(value.kind, ['UNKNOWN', 'CLIENT_REPORTED_RECEIVED', 'CONFLICT'] as const),
    serverEpoch: text(value.serverEpoch, 128), roomEpoch: text(value.roomEpoch, 128),
    operationId: text(value.operationId, 128) };
}

function readNative(input: unknown): Native | null {
  if (input === null) return null;
  const value = fields(input, ['kind'], ['code', 'cycleId', 'option', 'delivery']);
  const kind = oneOf(value.kind, ['NOT_STARTED', 'UNKNOWN', 'SELECTED', 'REFUSED'] as const);
  if (kind === 'NOT_STARTED') {
    shape(value, ['kind', 'code']);
    return { kind, code: oneOf(value.code, ['PAUSED', 'CLOSED', 'BUSY', 'AUTHORITY_DENIED', 'MEMORY_DENIED',
      'UNAVAILABLE', 'INVALID_REQUEST', 'INTERACTION_TERMINATED', 'INTERACTION_IDEMPOTENCY_CONFLICT',
      'NOT_PARTICIPATING'] as const) };
  }
  const cycleId = text(value.cycleId, 128);
  if (kind === 'UNKNOWN') {
    shape(value, ['kind', 'cycleId', 'code']);
    return { kind, cycleId, code: oneOf(value.code, ['TIMEOUT', 'PAUSED', 'CLOSED', 'CURRENTNESS',
      'INVALID_DECISION', 'RAW_FAILURE', 'FENCED', 'DURABLE_WRITE_FAILED', 'DELIVERY_UNAVAILABLE'] as const) };
  }
  if (kind === 'REFUSED') {
    shape(value, ['kind', 'cycleId', 'option', 'code']);
    return { kind, cycleId, option: oneOf(value.option, ['THINK', 'ACT', 'RECALL'] as const),
      code: oneOf(value.code, ['NO_BOUND_ACTION'] as const) };
  }
  shape(value, ['kind', 'cycleId', 'option', 'delivery']);
  const option = oneOf(value.option, ['SPEAK', 'ASK', 'REST', 'SILENT', 'RECALL'] as const);
  if (option === 'ASK' || option === 'SPEAK') return { kind, cycleId, option, delivery: readDelivery(value.delivery) };
  if (value.delivery !== null) stop('CAP_RESULT_DELIVERY');
  return { kind, cycleId, option, delivery: null };
}

function readDiagnostic(input: unknown): Diagnostic | null {
  if (input === null) return null;
  const value = shape(input, DIAGNOSTIC_KEYS);
  if (value.usageUnverified !== true) stop('CAP_RESULT_USAGE_PROVENANCE');
  return {
    format: oneOf(value.format, ['RAW_TEXT_HTTP_STRUCTURE_V1'] as const),
    outcome: oneOf(value.outcome, ['PENDING', 'ACCEPTED', 'REJECTED'] as const),
    stage: oneOf(value.stage, STAGES), failureStage: value.failureStage === null ? null : oneOf(value.failureStage, STAGES),
    settled: boolean(value.settled), abortObserved: boolean(value.abortObserved), fetchStarted: boolean(value.fetchStarted),
    httpStatus: nullableInteger(value.httpStatus, 599), bytesRead: integer(value.bytesRead),
    bytesSaturated: boolean(value.bytesSaturated), eofObserved: boolean(value.eofObserved),
    cancelState: oneOf(value.cancelState, ['NOT_REQUESTED', 'PENDING', 'FULFILLED', 'REJECTED'] as const),
    json: oneOf(value.json, ['NOT_ATTEMPTED', 'PARSED', 'INVALID'] as const),
    envelopeKind: oneOf(value.envelopeKind, KINDS), choicesKind: oneOf(value.choicesKind, KINDS),
    choiceCount: nullableInteger(value.choiceCount, 2), choiceKind: oneOf(value.choiceKind, KINDS),
    messageKind: oneOf(value.messageKind, KINDS),
    finishReason: oneOf(value.finishReason, ['NOT_OBSERVED', 'ABSENT', 'NULL', 'STOP', 'LENGTH', 'CONTENT_FILTER',
      'TOOL_CALLS', 'FUNCTION_CALL', 'OTHER_STRING', 'OTHER_TYPE'] as const),
    contentKind: oneOf(value.contentKind, KINDS), reasoningKind: oneOf(value.reasoningKind, KINDS),
    reasoningContentKind: oneOf(value.reasoningContentKind, KINDS), vendorObserved: integer(value.vendorObserved, 0, 511),
    vendorPresent: integer(value.vendorPresent, 0, 511), vendorNonNull: integer(value.vendorNonNull, 0, 511),
    usageKind: oneOf(value.usageKind, KINDS), usageUnverified: true,
    promptTokens: reportedTokens(value.promptTokens), completionTokens: reportedTokens(value.completionTokens),
    totalTokens: reportedTokens(value.totalTokens),
  };
}

function readRow(input: unknown, planned: Map<string, SyntheticCapPlan['planned'][number]>): Row {
  const keys = ['opportunityId', 'promptId', 'languageId', 'capId', 'captureKind', 'collectionStatus',
    'nativeResult', 'diagnostic', 'publicText'] as const;
  const source = shape(input, keys);
  // shape checked every root descriptor before this spread or property access.
  const publicText = readPublicText(source.publicText);
  const diagnostic = readDiagnostic(source.diagnostic);
  const value = shape(copyJson({ ...source, diagnostic: null, publicText: null }), keys);
  const opportunityId = text(value.opportunityId, 128), opportunity = planned.get(opportunityId);
  if (!opportunity || value.promptId !== opportunity.promptId || value.languageId !== opportunity.languageId
    || value.capId !== opportunity.capId) stop('CAP_RESULT_OPPORTUNITY');
  const nativeResult = readNative(value.nativeResult);
  const collectionStatus = oneOf(value.collectionStatus, COLLECTION);
  if (collectionStatus === 'NOT_DISPATCHED' && (diagnostic?.fetchStarted === true
    || nativeResult !== null && nativeResult.kind !== 'NOT_STARTED')) stop('CAP_RESULT_DISPATCH_CONFLICT');
  if (nativeResult?.kind === 'SELECTED' && (diagnostic?.outcome === 'REJECTED'
    || diagnostic !== null && diagnostic.finishReason !== 'STOP'
      && diagnostic.finishReason !== 'NOT_OBSERVED')) stop('CAP_RESULT_SELECTION_CONFLICT');
  if (nativeResult?.kind === 'SELECTED' && (nativeResult.option === 'ASK' || nativeResult.option === 'SPEAK')
    && publicText !== null && publicText.trim() === '') stop('CAP_RESULT_EMPTY_PUBLIC_TEXT');
  return { ...opportunity, captureKind: oneOf(value.captureKind, ['SYNTHETIC_FIXTURE', 'NATIVE_CAPTURE_UNVERIFIED'] as const),
    collectionStatus, nativeResult, diagnostic, publicText };
}

function isPublicSelection(row: Row | null): boolean {
  return row?.nativeResult?.kind === 'SELECTED' && (row.nativeResult.option === 'ASK' || row.nativeResult.option === 'SPEAK');
}
function hasText(row: Row | null): row is Row & { publicText: string } {
  return isPublicSelection(row) && row!.publicText !== null;
}
function bucket(row: Row | null): Bucket {
  if (row === null) return 'MISSING_RESULT';
  const native = row.nativeResult;
  if (native?.kind === 'NOT_STARTED') return 'NATIVE_NOT_STARTED';
  if (native?.kind === 'REFUSED') return 'NATIVE_REFUSED';
  if (native?.kind === 'SELECTED') return 'COMPLETE_SELECTION';
  if (native?.kind === 'UNKNOWN') {
    if (native.code === 'INVALID_DECISION') return 'INVALID';
    if (native.code === 'RAW_FAILURE' && row.diagnostic?.finishReason === 'LENGTH'
      && row.diagnostic.outcome === 'REJECTED' && row.diagnostic.failureStage === 'FINISH_REASON') return 'TRUNCATED';
    return 'UNKNOWN';
  }
  if (row.collectionStatus === 'NOT_DISPATCHED') return 'NOT_DISPATCHED';
  if (row.collectionStatus === 'CANCELLED') return 'CANCELLED';
  return 'UNKNOWN';
}

function annotationKey(opportunityId: string, mode: CapReviewMode): string { return `${opportunityId}\0${mode}`; }
function readAnnotation(input: unknown, rows: Map<string, Row>): SyntheticCapAnnotation {
  const value = shape(copyJson(input), ['opportunityId', 'responseSha256', 'reviewerId', 'reviewMode', 'labels']);
  const opportunityId = text(value.opportunityId, 128), row = rows.get(opportunityId);
  if (!row || !hasText(row)) stop('CAP_ANNOTATION_NO_ELIGIBLE_TEXT');
  const responseSha256 = digest(value.responseSha256);
  // readPublicText already checked exact UTF-8 round-trip. Never trim or normalize before hashing.
  if (responseSha256 !== hash(Buffer.from(row.publicText, 'utf8'))) stop('CAP_ANNOTATION_TEXT_HASH');
  const reviewMode = oneOf(value.reviewMode, MODES), reviewerId = text(value.reviewerId, 128);
  if (reviewerId.trim() === '') stop('CAP_ANNOTATION_REVIEWER');
  const allowed = reviewMode === 'STYLE_BLIND' ? STYLE_LABELS : LABELS;
  const source = fields(value.labels, [], allowed);
  const labels: Partial<Record<CapAnnotationLabel, 'YES' | 'NO' | 'UNCERTAIN'>> = {};
  for (const label of allowed) if (Object.hasOwn(source, label)) labels[label] = oneOf(source[label], ['YES', 'NO', 'UNCERTAIN'] as const);
  return { opportunityId, responseSha256, reviewerId, reviewMode, labels };
}

/** An observed subtotal, never an estimate of missing usage. Reject unsafe sums. */
function measure(values: readonly (number | null)[]) {
  let knownCount = 0, sum = 0;
  for (const value of values) if (value !== null) { sum = integer(sum + value); knownCount++; }
  return { knownCount, missingCount: values.length - knownCount, sumKnown: knownCount === 0 ? null : sum,
    meanKnown: knownCount === 0 ? null : sum / knownCount };
}
function usage(rows: readonly Row[]) {
  const completeTripleCount = rows.filter(row => row.diagnostic !== null && row.diagnostic.promptTokens !== null
    && row.diagnostic.completionTokens !== null && row.diagnostic.totalTokens !== null).length;
  return { source: 'PROVIDER_UNVERIFIED' as const, denominator: rows.length,
    promptTokens: measure(rows.map(row => row.diagnostic?.promptTokens ?? null)),
    completionTokens: measure(rows.map(row => row.diagnostic?.completionTokens ?? null)),
    totalTokens: measure(rows.map(row => row.diagnostic?.totalTokens ?? null)),
    completeTriple: { count: completeTripleCount, denominator: rows.length, fraction: fraction(completeTripleCount, rows.length) } };
}

type Entry = SyntheticCapPlan['planned'][number] & { templateFamilyId: string; bucket: Bucket; row: Row | null };
type ReviewGroup = Pick<SyntheticCapAnnotation, 'reviewMode' | 'reviewerId'>;
function annotationTables(entries: readonly Entry[], groups: readonly ReviewGroup[], annotations: Map<string, SyntheticCapAnnotation>) {
  const eligible = entries.filter(entry => hasText(entry.row));
  return groups.map(group => {
    const allowed = group.reviewMode === 'STYLE_BLIND' ? STYLE_LABELS : LABELS;
    const labels = allowed.map(label => {
      let YES = 0, NO = 0, UNCERTAIN = 0;
      for (const entry of eligible) {
        const annotation = annotations.get(annotationKey(entry.opportunityId, group.reviewMode));
        const value = annotation?.reviewerId === group.reviewerId ? annotation.labels[label] : undefined;
        if (value === 'YES') YES++; else if (value === 'NO') NO++; else if (value === 'UNCERTAIN') UNCERTAIN++;
      }
      return { label, YES, NO, UNCERTAIN, unassessed: eligible.length - YES - NO - UNCERTAIN,
        unavailableText: entries.length - eligible.length, plannedDenominator: entries.length, eligibleTextDenominator: eligible.length,
        assessedDenominator: YES + NO, yesFractionAssessed: fraction(YES, YES + NO), noFractionAssessed: fraction(NO, YES + NO),
        labelPresentCount: YES + NO + UNCERTAIN, allPlannedLabelsPresent: YES + NO + UNCERTAIN === entries.length,
        allPlannedAssessed: YES + NO === entries.length };
    });
    return { ...group, labels };
  });
}

function describe(entries: readonly Entry[], groups: readonly ReviewGroup[], annotations: Map<string, SyntheticCapAnnotation>) {
  const rows = entries.flatMap(entry => entry.row === null ? [] : [entry.row]);
  const selected = rows.filter(row => row.nativeResult?.kind === 'SELECTED');
  const publicSelections = rows.filter(isPublicSelection), withText = rows.filter(hasText);
  const askCount = selected.filter(row => row.nativeResult?.kind === 'SELECTED' && row.nativeResult.option === 'ASK').length;
  const proxyCount = withText.filter(row => /[?？]$/u.test(row.publicText.trimEnd())).length;
  return { planned: entries.length, observed: rows.length, missing: entries.length - rows.length,
    buckets: Object.fromEntries(BUCKETS.map(name => {
      const count = entries.filter(entry => entry.bucket === name).length;
      return [name, { count, denominator: entries.length, fraction: fraction(count, entries.length) }];
    })) as Record<Bucket, { count: number; denominator: number; fraction: number | null }>,
    collectionStatuses: Object.fromEntries(COLLECTION.map(status => [status, rows.filter(row => row.collectionStatus === status).length])),
    collectionStatusDenominator: rows.length,
    // These overlap buckets. Neither cancellation nor diagnostic LENGTH rewrites native UNKNOWN.
    observations: { denominator: rows.length, nativeUnknown: rows.filter(row => row.nativeResult?.kind === 'UNKNOWN').length,
      diagnosticLength: rows.filter(row => row.diagnostic?.finishReason === 'LENGTH').length,
      abortObserved: rows.filter(row => row.diagnostic?.abortObserved === true).length,
      cancelFulfilled: rows.filter(row => row.diagnostic?.cancelState === 'FULFILLED').length },
    usage: usage(rows),
    choice: { completeSelectionCount: selected.length, ASK: { count: askCount, denominator: selected.length,
      fraction: fraction(askCount, selected.length) } },
    publicText: { eligibleSelectionCount: publicSelections.length, availableCount: withText.length,
      missingCount: publicSelections.length - withText.length,
      trailingQuestionMarkProxy: { count: proxyCount, denominator: withText.length, fraction: fraction(proxyCount, withText.length) },
      utf16Units: measure(withText.map(row => row.publicText.length)),
      utf8Bytes: measure(withText.map(row => Buffer.byteLength(row.publicText, 'utf8'))) },
    declaredAnnotations: annotationTables(entries, groups, annotations) };
}

/** Pure structural reduction. No I/O, request dispatch, native authentication, repairs or inferred labels. */
export function reduceSyntheticCapResults(planInput: unknown, binding: CapDatasetBinding, rowsInput: unknown, annotationsInput: unknown) {
  // The plan owner rebuilds and returns a new frozen declaration. Do not duplicate its matrix/metadata validator.
  const plan = validateSyntheticCapPlan(planInput, binding);
  const planned = new Map(plan.planned.map(opportunity => [opportunity.opportunityId, opportunity]));
  const budget = { bytes: 4 }, rows = new Map<string, Row>();
  let captureKind: Row['captureKind'] | null = null;
  for (const value of recordInputs(rowsInput, plan.planned.length)) {
    const row = readRow(value, planned);
    chargeRecord(row, budget);
    if (rows.has(row.opportunityId)) stop('CAP_RESULT_DUPLICATE');
    if (captureKind !== null && captureKind !== row.captureKind) stop('CAP_RESULT_MIXED_CAPTURE');
    captureKind = row.captureKind;
    rows.set(row.opportunityId, row);
  }
  const annotations = new Map<string, SyntheticCapAnnotation>();
  for (const value of recordInputs(annotationsInput, rows.size * MODES.length)) {
    const annotation = readAnnotation(value, rows), key = annotationKey(annotation.opportunityId, annotation.reviewMode);
    chargeRecord(annotation, budget);
    if (annotations.has(key)) stop('CAP_ANNOTATION_DUPLICATE_MODE');
    annotations.set(key, annotation);
  }
  const annotationRows = [...annotations.values()].sort((a, b) => ascii(a.opportunityId, b.opportunityId) || ascii(a.reviewMode, b.reviewMode));
  const groups: ReviewGroup[] = [];
  for (const annotation of annotationRows) if (!groups.some(group => group.reviewMode === annotation.reviewMode && group.reviewerId === annotation.reviewerId))
    groups.push({ reviewMode: annotation.reviewMode, reviewerId: annotation.reviewerId });
  groups.sort((a, b) => ascii(a.reviewMode, b.reviewMode) || ascii(a.reviewerId, b.reviewerId));
  const promptMetadata = new Map(plan.prompts.map(prompt => [prompt.promptId, prompt]));
  const entries: Entry[] = plan.planned.map(opportunity => {
    const row = rows.get(opportunity.opportunityId) ?? null;
    return { ...opportunity, templateFamilyId: promptMetadata.get(opportunity.promptId)!.templateFamilyId, bucket: bucket(row), row };
  });
  const byCapLanguage = plan.caps.flatMap(cap => (['zh', 'en', 'ja'] as const).map(languageId => {
    const subset = entries.filter(entry => entry.capId === cap.capId && entry.languageId === languageId);
    const texts = subset.flatMap(entry => hasText(entry.row) ? [entry.row.publicText] : []);
    return { capId: cap.capId, maxTokens: cap.maxTokens, languageId, ...describe(subset, groups, annotations),
      languageLength: { unit: languageId === 'en' ? 'WHITESPACE_DELIMITED_WORDS' as const : 'NON_WHITESPACE_UNICODE_CODEPOINTS' as const,
        ...measure(texts.map(value => languageId === 'en' ? value.trim().split(/\s+/u).length
          : Array.from(value).filter(character => !/\s/u.test(character)).length)) } };
  }));
  const pairs = plan.prompts.map(prompt => {
    const subset = entries.filter(entry => entry.promptId === prompt.promptId && entry.languageId === prompt.languageId);
    const missingCapIds = subset.filter(entry => entry.row === null).map(entry => entry.capId);
    const nonCompleteCapIds = subset.filter(entry => entry.row?.nativeResult?.kind !== 'SELECTED').map(entry => entry.capId);
    const noTextCapIds = subset.filter(entry => !hasText(entry.row)).map(entry => entry.capId);
    return { promptId: prompt.promptId, languageId: prompt.languageId, templateFamilyId: prompt.templateFamilyId,
      plannedCapCount: subset.length, recordedCapCount: subset.length - missingCapIds.length,
      completeSelectionCapCount: subset.length - nonCompleteCapIds.length, textCapCount: subset.length - noTextCapIds.length,
      missingCapIds, nonCompleteCapIds, noTextCapIds, allRecordsPresent: missingCapIds.length === 0,
      allSelectionsComplete: nonCompleteCapIds.length === 0, allTextPresent: noTextCapIds.length === 0,
      declaredAnnotations: annotationTables(subset, groups, annotations) };
  });
  const annotationPairCoverage = groups.map(group => ({ ...group,
    labels: (group.reviewMode === 'STYLE_BLIND' ? STYLE_LABELS : LABELS).map(label => {
      const tables = pairs.map(pair => pair.declaredAnnotations.find(table => table.reviewMode === group.reviewMode
        && table.reviewerId === group.reviewerId)!.labels.find(table => table.label === label)!);
      return { label, promptLanguageDenominator: pairs.length,
        allCapsLabelPresentCount: tables.filter(table => table.allPlannedLabelsPresent).length,
        allCapsAssessedCount: tables.filter(table => table.allPlannedAssessed).length };
    }) }));
  const familyIds = [...new Set(plan.prompts.map(prompt => prompt.templateFamilyId))].sort(ascii);
  const familyClusters = familyIds.map(templateFamilyId => {
    const subset = entries.filter(entry => entry.templateFamilyId === templateFamilyId);
    return { templateFamilyId, promptLanguages: pairs.filter(pair => pair.templateFamilyId === templateFamilyId)
      .map(pair => ({ promptId: pair.promptId, languageId: pair.languageId })),
      planned: subset.length, observed: subset.filter(entry => entry.row !== null).length,
      completeSelectionCount: subset.filter(entry => entry.row?.nativeResult?.kind === 'SELECTED').length,
      textCount: subset.filter(entry => hasText(entry.row)).length };
  });
  return freeze({ semantics: 'UNVERIFIED_RESEARCH_DECLARATIONS' as const, inference: 'DESCRIPTIVE_ONLY' as const,
    plan, captureKind, nativeCollector: plan.nativeCollector, diagnosticBinding: 'UNVERIFIED' as const,
    annotationProvenance: 'DECLARED_UNVERIFIED' as const, reviewerCount: new Set(groups.map(group => group.reviewerId)).size,
    reviewGroups: groups, annotations: annotationRows, opportunities: entries,
    totals: describe(entries, groups, annotations), byCapLanguage,
    pairing: { promptLanguageDenominator: pairs.length, allRecordsPresentCount: pairs.filter(pair => pair.allRecordsPresent).length,
      allSelectionsCompleteCount: pairs.filter(pair => pair.allSelectionsComplete).length,
      allTextPresentCount: pairs.filter(pair => pair.allTextPresent).length, annotationPairCoverage, promptLanguages: pairs },
    familyClusterCount: familyIds.length, familyClusters });
}

function ascii(a: string, b: string): number { return a < b ? -1 : a > b ? 1 : 0; }
