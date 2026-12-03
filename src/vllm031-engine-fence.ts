import { fail } from './validation.ts';

export function refuseUnboundVllm031Write(): never {
  return fail('RAW_TEXT_SEND_DENIED');
}

export function createUnboundVllm031Transport(generation: AbortSignal) {
  return Object.freeze({ generation, prepare: async (_route: unknown): Promise<null> => null });
}
