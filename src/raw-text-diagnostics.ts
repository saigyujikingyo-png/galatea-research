// Internal observation of already-parsed JSON. No provider objects or strings
// are retained; these fields never participate in response acceptance.
export const RAW_TEXT_HTTP_DIAGNOSTIC_MAX_BYTES = 2048;
export const RAW_TEXT_VLLM_ENVELOPE_FIELDS = Object.freeze([
  'prompt_logprobs','prompt_token_ids','prompt_text','kv_transfer_params','ec_transfer_params','metrics',
] as const);
export const RAW_TEXT_VLLM_CHOICE_FIELDS = Object.freeze(['stop_reason','token_ids','routed_experts'] as const);

type ValueKind = 'NOT_OBSERVED' | 'ABSENT' | 'NULL' | 'EMPTY_STRING' | 'NONEMPTY_STRING' |
  'ARRAY' | 'OBJECT' | 'NUMBER' | 'BOOLEAN';
export type RawTextHttpStage = 'INPUT' | 'SEND_GATE' | 'FETCH' | 'HEADERS' | 'READ' | 'UTF8' | 'JSON' |
  'ENVELOPE' | 'CHOICES' | 'CHOICE' | 'FINISH_REASON' | 'MESSAGE' | 'MESSAGE_POLICY' | 'REASONING' | 'FINAL_TEXT' | 'CLEANUP';
type FinishReason = 'NOT_OBSERVED' | 'ABSENT' | 'NULL' | 'STOP' | 'LENGTH' | 'CONTENT_FILTER' |
  'TOOL_CALLS' | 'FUNCTION_CALL' | 'OTHER_STRING' | 'OTHER_TYPE';
export type RawTextHttpDiagnostic = Readonly<{
  format:'RAW_TEXT_HTTP_STRUCTURE_V1';
  outcome:'PENDING' | 'ACCEPTED' | 'REJECTED'; stage:RawTextHttpStage; failureStage:RawTextHttpStage | null;
  settled:boolean; abortObserved:boolean; fetchStarted:boolean; httpStatus:number | null;
  bytesRead:number; bytesSaturated:boolean; eofObserved:boolean;
  cancelState:'NOT_REQUESTED' | 'PENDING' | 'FULFILLED' | 'REJECTED';
  json:'NOT_ATTEMPTED' | 'PARSED' | 'INVALID';
  envelopeKind:ValueKind; choicesKind:ValueKind; choiceCount:number | null; choiceKind:ValueKind;
  messageKind:ValueKind; finishReason:FinishReason; contentKind:ValueKind; reasoningKind:ValueKind;
  reasoningContentKind:ValueKind; vendorObserved:number; vendorPresent:number; vendorNonNull:number;
  usageKind:ValueKind; usageUnverified:true; promptTokens:number | null; completionTokens:number | null; totalTokens:number | null;
}>;
export type RawTextDiagnosticState = { -readonly [K in keyof RawTextHttpDiagnostic]:RawTextHttpDiagnostic[K] };

export function createRawTextDiagnosticState():RawTextDiagnosticState {
  return {
    format:'RAW_TEXT_HTTP_STRUCTURE_V1', outcome:'PENDING', stage:'INPUT', failureStage:null,
    settled:false, abortObserved:false, fetchStarted:false, httpStatus:null,
    bytesRead:0, bytesSaturated:false, eofObserved:false, cancelState:'NOT_REQUESTED', json:'NOT_ATTEMPTED',
    envelopeKind:'NOT_OBSERVED', choicesKind:'NOT_OBSERVED', choiceCount:null, choiceKind:'NOT_OBSERVED',
    messageKind:'NOT_OBSERVED', finishReason:'NOT_OBSERVED', contentKind:'NOT_OBSERVED', reasoningKind:'NOT_OBSERVED',
    reasoningContentKind:'NOT_OBSERVED', vendorObserved:0, vendorPresent:0, vendorNonNull:0,
    usageKind:'NOT_OBSERVED', usageUnverified:true, promptTokens:null, completionTokens:null, totalTokens:null,
  };
}

function kind(value:unknown):ValueKind {
  if (value === undefined) return 'ABSENT';
  if (value === null) return 'NULL';
  if (typeof value === 'string') return value.length === 0 ? 'EMPTY_STRING' : 'NONEMPTY_STRING';
  if (Array.isArray(value)) return 'ARRAY';
  if (typeof value === 'object') return 'OBJECT';
  if (typeof value === 'number') return 'NUMBER';
  if (typeof value === 'boolean') return 'BOOLEAN';
  return 'NOT_OBSERVED';
}
// Only called with values from the original JSON.parse, not injected objects.
function object(value:unknown):Record<string, unknown> | undefined {
  return typeof value === 'object' && value !== null && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}
function own(value:Record<string, unknown>, key:string):unknown {
  return Object.hasOwn(value, key) ? value[key] : undefined;
}
function tokens(value:unknown):number | null {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : null;
}
function finish(value:unknown):FinishReason {
  if (value === undefined) return 'ABSENT';
  if (value === null) return 'NULL';
  switch (value) {
    case 'stop': return 'STOP';
    case 'length': return 'LENGTH';
    case 'content_filter': return 'CONTENT_FILTER';
    case 'tool_calls': return 'TOOL_CALLS';
    case 'function_call': return 'FUNCTION_CALL';
    default: return typeof value === 'string' ? 'OTHER_STRING' : 'OTHER_TYPE';
  }
}
function vendor(state:RawTextDiagnosticState, value:Record<string, unknown>, keys:readonly string[], offset:number):void {
  for (let index = 0; index < keys.length; index++) {
    const bit = 1 << (offset + index), key = keys[index]!;
    state.vendorObserved |= bit;
    if (Object.hasOwn(value, key)) {
      state.vendorPresent |= bit;
      if (value[key] !== null) state.vendorNonNull |= bit;
    }
  }
}

export function observeRawTextJson(state:RawTextDiagnosticState, parsed:unknown):void {
  state.envelopeKind = kind(parsed);
  const envelope = object(parsed);
  if (!envelope) return;
  vendor(state, envelope, RAW_TEXT_VLLM_ENVELOPE_FIELDS, 0);
  const usageValue = own(envelope, 'usage');
  state.usageKind = kind(usageValue);
  const usage = object(usageValue);
  if (usage) {
    state.promptTokens = tokens(own(usage, 'prompt_tokens'));
    state.completionTokens = tokens(own(usage, 'completion_tokens'));
    state.totalTokens = tokens(own(usage, 'total_tokens'));
  }
  const choices = own(envelope, 'choices');
  state.choicesKind = kind(choices);
  if (!Array.isArray(choices)) return;
  state.choiceCount = Math.min(choices.length, 2);
  if (choices.length !== 1) return;
  state.choiceKind = kind(choices[0]);
  const choice = object(choices[0]);
  if (!choice) return;
  vendor(state, choice, RAW_TEXT_VLLM_CHOICE_FIELDS, RAW_TEXT_VLLM_ENVELOPE_FIELDS.length);
  state.finishReason = finish(own(choice, 'finish_reason'));
  const messageValue = own(choice, 'message');
  state.messageKind = kind(messageValue);
  const message = object(messageValue);
  if (!message) return;
  state.contentKind = kind(own(message, 'content'));
  state.reasoningKind = kind(own(message, 'reasoning'));
  state.reasoningContentKind = kind(own(message, 'reasoning_content'));
}

export function rawTextDiagnosticFailure(state:RawTextDiagnosticState | undefined):void {
  if (state) {
    state.outcome = 'REJECTED';
    state.failureStage ??= state.stage;
  }
}
