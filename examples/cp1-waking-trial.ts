/** Assemble the native operator for one explicitly selected waking session. */
import { createCp1LocalBindings } from '../src/cp1-local-bindings.ts';
import type { Cp1LocalBindings, Cp1LocalBindingsConfig } from '../src/cp1-local-bindings.ts';
import type { WorkingStateSlots } from '../src/private-working-state.ts';
import { fields } from '../src/wf1-json.ts';
import { withWakingAffectProfile } from './cp1-waking-affect-profile.ts';
import type { WakingAffectProfile } from './cp1-waking-affect-profile.ts';
import { openWakingMemory, withWakingMemory } from './cp1-waking-memory-profile.ts';
import type { WakingMemoryCarry, WakingMemoryOptions, WakingMemorySelection } from './cp1-waking-memory-profile.ts';
import type { WakingMemoryPorts } from './cp1-waking-memory-ports.ts';
import { withWakingTurnMemory } from './cp1-waking-turn-memory.ts';

type EpisodeOptions = Readonly<{ episodes: readonly WakingMemorySelection[] }>;
type StartupCarry = WakingMemoryOptions | EpisodeOptions;
type EpisodeCarry = Readonly<{ status: 'EPISODES_BOUND'; slots: WorkingStateSlots; hostUse: 'NOT_OBSERVED' }>;

export type WakingTrialOptions<Carry extends StartupCarry = WakingMemoryOptions> = Readonly<{
  affect: WakingAffectProfile;
  /** This session owns its memory ports from entry through close, including failed construction. */
  memoryPorts: WakingMemoryPorts;
  carry: Carry;
  formation: Parameters<typeof withWakingTurnMemory>[1];
}>;

/** Explicit startup locators are rechecked together by the current day owner. */
function bindStartupCarry<C extends StartupCarry>(bindings: Cp1LocalBindings, carry: C):
  C extends EpisodeOptions ? EpisodeCarry : WakingMemoryCarry;
function bindStartupCarry(bindings: Cp1LocalBindings, carry: StartupCarry) {
  fields(carry, [], ['day', 'choose', 'maxPages', 'episodes']);
  if ('day' in carry) return openWakingMemory(bindings, carry).carry;
  fields(carry, ['episodes']);
  const day = bindings.perceptualMemory?.dayRecall;
  if (!day) throw new Error('WAKING_MEMORY_DAY_PORT_REQUIRED');
  const { slots } = day.bindEpisodes({ items: carry.episodes });
  return Object.freeze({ status: 'EPISODES_BOUND', slots, hostUse: 'NOT_OBSERVED' });
}

export async function createWakingTrialBindings<Carry extends StartupCarry>(base: Cp1LocalBindingsConfig,
  ports: Parameters<typeof createCp1LocalBindings>[1], options: WakingTrialOptions<Carry>) {
  const memoryPorts = options.memoryPorts;
  let native: Cp1LocalBindings | undefined;
  try {
    if (options.affect.spec.kind !== 'physiology-value' || base.perception.taskFeedback !== true)
      throw new Error('WAKING_TRIAL_PHYSIOLOGY_AND_TASK_REQUIRED');
    if (base.perceptualMemory !== undefined) throw new Error('WAKING_TRIAL_MEMORY_ALREADY_CONFIGURED');
    const config = withWakingMemory(withWakingAffectProfile({ ...base, perceptualMemory: memoryPorts.perceptualMemory },
      options.affect, () => native?.perception.currentTaskGoal?.() ?? null));
    native = createCp1LocalBindings(config, ports);
    const carry = bindStartupCarry(native, options.carry);
    const turn = withWakingTurnMemory(native, options.formation);
    let closing: Promise<void> | undefined;
    async function dispose() {
      // Start native cancellation before awaiting the pending formation or its CPU encoder.
      try { await turn.bindings.close(); }
      finally {
        try { await turn.idle(); }
        finally { await memoryPorts.close(); }
      }
    }
    const bindings: Cp1LocalBindings = Object.freeze(Object.create(Object.getPrototypeOf(turn.bindings), {
      ...Object.getOwnPropertyDescriptors(turn.bindings),
      close: { value: () => closing ??= dispose(), enumerable: true },
    }));
    return Object.freeze({ bindings, carry, memory: Object.freeze({ status: turn.status, idle: turn.idle }) });
  } catch (error) {
    try { await native?.close(); }
    finally { await memoryPorts.close(); }
    throw error;
  }
}
