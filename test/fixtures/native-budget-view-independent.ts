import assert from 'node:assert/strict';
import type { TestContext } from 'node:test';
import { createChatHttpService } from '../../src/chat-http-service.ts';
import type { LiveAuthority, LiveBinding, LivePhase } from '../../src/chat-live-transport.ts';
import type { RunTicket } from '../../src/contracts.ts';
import { InteractionResources, RequestBudget } from '../../src/interaction.ts';
import { createLinuxMemoryAdmission } from '../../src/linux-memory-admission.ts';
import { createLiveChoiceHost } from '../../src/live-choice-host.ts';
import type { RawTextPort } from '../../src/raw-text-http.ts';

// Native modules, synthetic authority/clock/raw boundary. No listener, sockets, model,
// Store or real credentials. This fixture does not authenticate a deployed authority.
type Phase = LivePhase | 'DECIDE';
type PermitName = 'calls' | 'transport' | 'neural';
type Limits = ConstructorParameters<typeof RequestBudget>[0];
type Hooks = {
  authority?: (binding: LiveBinding, phase: Phase) => LiveAuthority;
  budgetClock?: () => void;
  hostClock?: () => void;
  reserve?: (requestId?: string) => void;
};
const run: RunTicket = Object.freeze({
  id: 'synthetic-native-budget-run', generation: 3, consentRevision: 2, runtimeEpoch: 7, artifactId: null,
});
const tick = (): Promise<void> => new Promise(resolve => setImmediate(resolve));
export async function waitForNativeBudgetFixture(predicate: () => boolean): Promise<void> {
  const deadline = performance.now() + 2000;
  while (!predicate()) {
    assert(performance.now() < deadline, 'synthetic native budget boundary did not settle');
    await tick();
  }
}

export function nativeBudgetFixture(context: TestContext, options: { limits?: Limits; timeoutMs?: number } = {}) {
  const time = { budget: 1000, host: 1000 };
  const hooks: Hooks = {};
  const observed = {
    authorityPhases: [] as Phase[],
    reserveAttempts: [] as (string | undefined)[],
    rawInvocations: [] as string[],
    admittedDispatches: [] as string[],
    finalGateResults: [] as boolean[],
    unexpectedRawCalls: 0,
    memoryReads: 0,
  };
  const budget = new RequestBudget(options.limits ?? { total: 5, hourly: 2, daily: 3 },
    () => { hooks.budgetClock?.(); return time.budget; },
    { initialTotal: 0, reserve(requestId) { observed.reserveAttempts.push(requestId); hooks.reserve?.(requestId); } });
  const resources = new InteractionResources(budget);
  const memory = createLinuxMemoryAdmission({ minimumAvailableBytes: 1024, maxSampleAgeMs: 1000 }, {
    platform: 'linux', clock: () => time.host,
    readMeminfo: () => { observed.memoryReads++; return 'MemTotal: 8388608 kB\nMemAvailable: 4194304 kB\n'; },
  });
  const service = createChatHttpService({
    publicOrigin: 'https://synthetic-native-budget.invalid',
    sender: { id: 'synthetic-budget-sender', displayName: 'Synthetic sender' },
    channel: { id: 'synthetic-budget-channel', displayName: 'Synthetic channel' },
    clock: { monotonic: () => time.host, wall: () => 1_790_000_000_000 },
  });
  const steps: Array<() => Promise<string>> = [];
  const settleOwned: Array<() => void> = [];
  const permitLogicalResults: Array<Promise<void>> = [];
  const raw: RawTextPort = Object.freeze({
    generate(input: Parameters<RawTextPort['generate']>[0]): Promise<string> {
      observed.rawInvocations.push(input.requestId);
      const admitted = input.validateBeforeSend() === true;
      observed.finalGateResults.push(admitted);
      if (!admitted) return Object.freeze(Promise.reject(new Error('SYNTHETIC_NATIVE_SEND_DENIED')));
      observed.admittedDispatches.push(input.requestId);
      const step = steps.shift();
      if (step) return step();
      observed.unexpectedRawCalls++;
      return Object.freeze(Promise.reject(new Error('UNEXPECTED_SYNTHETIC_NATIVE_DISPATCH')));
    },
  });
  const host = createLiveChoiceHost({
    service, run, routeLease: 'synthetic-native-budget-route', raw, resources, memory,
    timeoutMs: options.timeoutMs ?? 1000,
    clock: () => { hooks.hostClock?.(); return time.host; },
    readCurrent(binding, phase) {
      observed.authorityPhases.push(phase);
      return hooks.authority?.(binding, phase) ?? { kind: 'current', binding };
    },
  });
  const encode = (choice: string, text?: string): string => JSON.stringify({
    version: 1, choice, ...(text === undefined ? {} : { text }),
  });
  const answer = (choice: string, text?: string): void => {
    steps.push(() => Object.freeze(Promise.resolve(encode(choice, text))));
  };
  const holdChoice = (choice: string, text?: string) => {
    let started = false;
    let settle!: () => void;
    const physical = Object.freeze(new Promise<string>(resolve => { settle = () => resolve(encode(choice, text)); }));
    settleOwned.push(settle);
    steps.push(() => { started = true; return physical; });
    return { get started() { return started; }, settle };
  };
  const holdPermit = (name: PermitName) => {
    const controller = new AbortController();
    let settle!: () => void;
    const physical = new Promise<void>(resolve => { settle = resolve; });
    settleOwned.push(settle);
    const logical = resources[name].run(controller.signal, () => physical);
    permitLogicalResults.push(logical.then(() => {}, () => {}));
    return { controller, logical, settle };
  };
  context.after(async () => {
    for (const name of Object.keys(hooks) as Array<keyof Hooks>) delete hooks[name];
    for (const settle of settleOwned) settle();
    host.close(); service.owner.close(); memory.close();
    await Promise.all(permitLogicalResults);
    await waitForNativeBudgetFixture(() =>
      !resources.calls.active && !resources.transport.active && !resources.neural.active);
    assert.equal(observed.unexpectedRawCalls, 0, 'observation unexpectedly dispatched raw work');
  });
  return { host, service, resources, budget, memory, time, hooks, observed, answer, holdChoice, holdPermit };
}
