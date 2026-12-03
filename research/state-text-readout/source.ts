import { BackgroundState } from '../../src/background-state.ts';
import type { BackgroundContext } from '../../src/background-state.ts';
import { CoreError } from '../../src/validation.ts';
import { createSyntheticFixture } from '../retrieval-baseline/fixture.ts';
import { projectDiagnosticPriors } from '../state-ablation-offline/compare.ts';
import type { Arm } from '../state-ablation-offline/fixtures.ts';
import { EXPECTED_CONTEXT, PROBES } from './cases.ts';
import type { Probe } from './cases.ts';

/** Actual native RAM sources; controls below are synthetic fault injection, never user data. */
export class SyntheticStateSource {
  readonly probe: Probe;
  readonly arm: Arm;
  readonly #fixture = createSyntheticFixture([{ root: 0, statement: 'SYNTHETIC readout history', validTo: 1_000_000 }]);
  readonly #ticket = this.#fixture.store.beginRun(this.#fixture.scope);
  readonly #cancel = new AbortController();
  readonly #state: BackgroundState;
  #now = 0;
  #missing = false;
  #bodyPressure: number | null = 0.4;
  #budgetPressure: number | null = 0.25;
  #closed = false;
  constructor(probe: Probe, arm: Arm) {
    if (!PROBES.includes(probe) || !['no-state', 'explicit-state'].includes(arm)) {
      this.#fixture.close(); throw new Error('INVALID_SYNTHETIC_SOURCE');
    }
    this.probe = probe; this.arm = arm;
    this.#state = new BackgroundState(this.#fixture.store, this.#fixture.scope, {
      clock: () => this.#now, ablation: arm === 'no-state' ? 'no-state' : 'none', maxEvents: 2, maxSources: 1,
    });
    this.#state.setContext(EXPECTED_CONTEXT);
    this.#now = 1_000;
    this.#state.recordOutcome({ id: 'synthetic-history', origin: 'external-observation',
      ref: this.#fixture.refs[0]!, outcome: probe.outcome });
    this.#now = 60_000;
    if (probe.reset) { this.#now = 90_000; this.#state.reset(); this.#now = 120_000; }
  }
  get signal(): AbortSignal { return this.#cancel.signal; }
  read() {
    if (this.#closed) throw new CoreError('RESEARCH_SOURCE_CLOSED');
    const view = this.#state.read();
    // Reset clears latent influence, not this experiment's original source dependency.
    this.#fixture.store.validateRun(this.#ticket);
    if (!this.#fixture.store.read(this.#fixture.scope, this.#fixture.refs[0]!)) throw new CoreError('RESEARCH_SOURCE_EXPIRED');
    if (this.#missing || this.#bodyPressure === null || this.#budgetPressure === null) return null;
    return {
      context: view.context, paused: view.paused,
      restBias: projectDiagnosticPriors(view.latent.withdrawal, this.#bodyPressure, this.#budgetPressure).restBias,
      generation: view.generation, bindingId: view.bindingId, atMonotonicMs: view.atMonotonicMs,
    };
  }
  setContext(context: BackgroundContext): void {
    this.#cancel.abort();
    this.#state.setContext(context);
  }
  pause(): void { this.#cancel.abort(); this.#state.pause(); }
  setMissing(input: 'readout' | 'body' | 'budget' = 'readout'): void {
    if (input === 'body') this.#bodyPressure = null;
    else if (input === 'budget') this.#budgetPressure = null;
    else this.#missing = true;
    this.#cancel.abort();
  }
  expire(): void { this.#fixture.setWall(1_000_000); this.#cancel.abort(); }
  revoke(context?: BackgroundContext): void {
    this.#fixture.store.revoke(this.#fixture.scope, this.#fixture.refs[0]!);
    this.#cancel.abort();
    // Deliberate counterexample: the native guard refuses before applying this context.
    if (context !== undefined) this.#state.setContext(context);
  }
  close(): void {
    if (this.#closed) return;
    this.#closed = true; this.#cancel.abort(); this.#fixture.close();
  }
}
