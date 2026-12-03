/** V1 observation data only. These types do not issue native objects, register sources or authorize work. */
import type { RunTicket } from './contracts.ts';
import type { AnchoredLiveDeliveryResult, SevenCycleMetadataResult } from './live-choice-host.ts';
import type { RawTextHttpDiagnostic } from './raw-text-diagnostics.ts';
import type { RawImageInputSummary } from './raw-image-content.ts';
import type { RawTextRequestRecipe } from './raw-text-http.ts';
import type { RawTextPort } from './raw-text-http.ts';
import type { InboxIdentity } from './text-instance-inbox-journal.ts';

/** Frozen before the original call. The existing native request ID remains the once identity. */
export type SevenObservationIntent = Readonly<{
  planId: string; protocolSha256: string; datasetSha256: string;
  opportunityId: string; promptId: string; languageId: 'zh' | 'en' | 'ja'; promptSha256: string;
  capId: 'cap256' | 'cap512' | 'cap1024'; maxTokens: 256 | 512 | 1024; nativeRequestId: string;
}>;

/** A snapshot of one actual factory port / original Promise pair, never the latest diagnostic. */
export type RawTextRequestObservation = Readonly<{
  requestId: string | null;
  /** The original bounded JSON.stringify result, without headers; null for image requests. Never reconstructed JSON. */
  actualBodyUtf8: string | null;
  /** Image-only diagnostics deliberately exclude pixels, URLs and prompt text. Absent for legacy text. */
  imageInput?: RawImageInputSummary;
  actualRequestRecipe?: Readonly<{ model:string; stream:boolean; maxTokens:number; requestRecipe?:RawTextRequestRecipe }>;
  actualBodyUtf8Sha256: string | null; actualBodyUtf8Bytes: number | null; actualMaxTokens: number | null;
  /** Complete HTTP response bytes at natural EOF only; a partial/saturated prefix is not a full body. */
  responseBodySha256: string | null; responseBodyBytes: number | null;
  /** The accepted RawTextPort content string, not the HTTP envelope or decoded host public text. */
  returnedContentUtf8Sha256: string | null; returnedContentUtf8Bytes: number | null;
  sendGate: 'NOT_REACHED' | 'PASSED' | 'REJECTED';
  /** Local invocation of post/fetch only. Not a socket-write or backend-execution receipt. */
  postInvocationCount: 0 | 1;
  /** Observed by the original Promise's existing settlement observer, independently of diagnostic.settled. */
  settlement: 'NOT_OBSERVED' | 'OBSERVED';
  diagnostic: RawTextHttpDiagnostic | null;
}>;

/** Implemented by raw-text-http's private port/Promise registry. No wrapper registration API. */
export type RawTextRequestObservationReader = (
  port: RawTextPort, originalPromise: Promise<string>,
) => RawTextRequestObservation | null;
/** Anchored uses its private rawView -> original port map, then the same factory reader. */
export type AnchoredRawTextRequestObservationReader = RawTextRequestObservationReader;

export type SevenObservationRouteGeneration = Readonly<{
  serverEpoch: string; roomEpoch: string; senderId: string; channelId: string; fence: number;
}>;
/** Internal return from the original host/composition. It cannot mint a public native observation. */
export type SevenHostReturnObservation = Readonly<{
  nativeResult: SevenCycleMetadataResult;
  /** Exact text from actual offer entry; null when no offer was entered. Not a delivery assertion. */
  publicText: string | null;
  raw: RawTextRequestObservation | null;
  rawBinding: 'BOUND' | 'NOT_ENTERED' | 'UNBOUND';
  run: Readonly<RunTicket>;
  routeGeneration: SevenObservationRouteGeneration;
  /** Original total-only reads: call entry and HOST_RETURN, respectively. No reserve or refresh. */
  callsConsumedBefore: number | null; callsConsumedAfter: number | null;
  physicalPendingAtHostReturn: boolean | null;
}>;

/** The launcher alone issues these objects. A TS assertion, clone or JSON does not enter its private registry. */
declare const nativeSevenObservationBrand: unique symbol;
export type NativeSevenOpportunityObservation = Readonly<{ [nativeSevenObservationBrand]: true }>;
export type NativeSevenObservationSnapshot = Readonly<{
  format: 'NATIVE_SEVEN_OBSERVATION_V1'; asOf: 'HOST_RETURN'; designConditions: 'NOT_EVALUATED';
  /** Every observed native logical return, including UNKNOWN and NOT_STARTED, is RECORDED. */
  collectionStatus: 'RECORDED';
  association: 'BOUND' | 'UNBOUND';
  associationFailure: 'INVALID_INTENT' | 'REQUEST_ID_MISMATCH' | 'SOURCE_UNAVAILABLE' | null;
  intent: SevenObservationIntent | null;
  source: Readonly<{
    instanceId: string; run: Readonly<RunTicket>; routeGeneration: SevenObservationRouteGeneration;
    selectedInbox: InboxIdentity | null;
  }>;
  nativeResult: SevenCycleMetadataResult;
  publicText: string | null;
  raw: RawTextRequestObservation | null; rawBinding: 'BOUND' | 'NOT_ENTERED' | 'UNBOUND';
  callsConsumedBefore: number | null; callsConsumedAfter: number | null;
  physicalPendingAtHostReturn: boolean | null;
  durableReservedForRequest: 'UNKNOWN';
}>;
/** Ordinary consider has its own exact result type; ENTER/REST are not seven-choice metadata. */
export type ConsiderHostReturnObservation = Readonly<{
  nativeResult: AnchoredLiveDeliveryResult;
  /** Actual offer-entry text only, not proof of delivery or attention. */
  publicText: string | null;
  raw: RawTextRequestObservation | null; rawBinding: 'BOUND' | 'NOT_ENTERED' | 'UNBOUND';
  run: Readonly<RunTicket>; routeGeneration: SevenObservationRouteGeneration;
  callsConsumedBefore: number | null; callsConsumedAfter: number | null;
  physicalPendingAtHostReturn: boolean | null;
}>;
declare const nativeConsiderObservationBrand: unique symbol;
export type NativeConsiderObservation = Readonly<{ [nativeConsiderObservationBrand]: true }>;
export type NativeConsiderObservationSnapshot = Readonly<{
  format: 'NATIVE_CONSIDER_OBSERVATION_V1'; asOf: 'HOST_RETURN'; designConditions: 'NOT_EVALUATED';
  collectionStatus: 'RECORDED';
  /** Safely copied input ID, or null. Even a valid ID on an early refusal does not establish a
   * native cycle or dispatch; only nativeResult/raw describe what actually happened. */
  nativeRequestId: string | null;
  source: Readonly<{
    instanceId: string; run: Readonly<RunTicket>; routeGeneration: SevenObservationRouteGeneration;
  }>;
  nativeResult: AnchoredLiveDeliveryResult;
  publicText: string | null;
  raw: RawTextRequestObservation | null; rawBinding: 'BOUND' | 'NOT_ENTERED' | 'UNBOUND';
  callsConsumedBefore: number | null; callsConsumedAfter: number | null;
  physicalPendingAtHostReturn: boolean | null;
  durableReservedForRequest: 'UNKNOWN';
}>;

/** Implemented in text-instance-launcher. Reads only its internally issued object identity. */
export type NativeSevenObservationReader = (
  observation: unknown,
) => NativeSevenObservationSnapshot | null;
