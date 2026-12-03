import { AttentionFlow } from './flow.ts';
import { planReturn } from './reinspection.ts';
import { PendingEpisodes, samePointer } from './resume.ts';
import type { ClaimPointer } from './resume.ts';
import { arms } from './reinspection-cases.ts';
import type { Arm, CaseDecisions, Decision, Feedback, View } from './reinspection-cases.ts';

export function replayCase(view: View, environment: Feedback): CaseDecisions {
  if (environment.id !== view.id) throw Error('input and environment belong to different cases');
  function decide(arm: Arm): Decision {
    const memory = new PendingEpisodes(), flow = new AttentionFlow(view.topics ?? 3);
    let offered = view.offered.slice();
    const changes = [...environment.revisions].sort((a,b) => a.at-b.at);
    function applyChange(change: Feedback['revisions'][number]) {
      const next = change.replacement;
      if (next && (next.key !== change.key || next.order !== change.order || next.at !== change.at ||
          !next.replaces || !samePointer(next.replaces,change.prior))) throw Error('inconsistent explicit correction');
      const changed = change.replacement
        ? memory.mark(change.replacement, flow.at(change.at).situation)
        : memory.close(change.key, change.order, change.prior);
      if (!changed) return;
      offered = offered.filter(item => !samePointer(item,change.prior));
      if (change.replacement) offered.push(change.replacement.pointer);
    }
    const knownChanges = changes.filter(change => change.at <= view.at);
    const events = [
      ...view.samples.map(sample => ({at:sample.receivedAt, apply:() => flow.observe(sample)})),
      ...view.marks.map(mark => ({at:mark.at, apply:() => memory.mark(mark,flow.at(mark.at).situation)})),
      ...knownChanges.map(change => ({at:change.at, apply:() => applyChange(change)}))
    ].sort((a,b) => a.at-b.at);
    for (const event of events) if (event.at <= view.at) event.apply();
    const originallyOffered = offered.slice();
    const situation = flow.at(view.at).situation;
    let applied = knownChanges.length;
    function applyChangesUntil(time: number) {
      while (applied < changes.length && changes[applied]!.at <= time) applyChange(changes[applied++]!);
    }
    let pointer: ClaimPointer|null = null;
    let feature: string|null = null, usedReading = false, waitMs = 0;
    if (arm === 'cue' || arm === 'context') {
      pointer = memory.select(view.cues, situation, view.at, arm);
    } else {
      const plan = planReturn(memory, {id:view.id, at:view.at, cues:view.cues, situation,
        offered, features:view.features}, arm);
      if (plan.kind === 'ready') pointer = plan.pointer;
      else {
        feature = plan.feature;
        // Only this question's measured outcome goes to the policy. No answer arrives on timeout.
        const answer = environment.responses
          .filter(entry => entry.feature === plan.feature && entry.measuredAt >= view.at && entry.receivedAt >= entry.measuredAt)
          .sort((a,b) => a.receivedAt-b.receivedAt)[0];
        const now = Math.min(answer?.receivedAt ?? plan.deadline, plan.deadline);
        applyChangesUntil(now);
        waitMs = now-view.at;
        const observed = answer && answer.receivedAt < plan.deadline ? {...answer, request:view.id} : null;
        const result = plan.finish(now, offered, observed);
        pointer = result.pointer;
        usedReading = result.usedReading;
      }
    }
    // Compare all choices at the same downstream source-availability cut; no future change entered the planning step.
    applyChangesUntil(view.at+1200);
    if (pointer && !offered.some(item => samePointer(item,pointer!))) pointer = null;
    if (pointer && !originallyOffered.some(item => samePointer(item,pointer!))) pointer = null;
    return {pointer,feature,usedReading,waitMs};
  }
  return {id:view.id, arms:Object.fromEntries(arms.map(arm => [arm,decide(arm)])) as CaseDecisions['arms']};
}
