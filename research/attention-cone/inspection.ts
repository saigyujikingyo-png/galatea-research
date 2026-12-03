/** An internal hypothesis may propose a discriminating observation without supplying its result. */
export type InspectionQuestion = Readonly<{ kind: 'inspect'; origin: 'rehearsal'; action: number; expectedBits: number }>;

function binaryEntropy(p: number): number {
  if (!Number.isFinite(p) || p < 0 || p > 1) throw Error('invalid observation likelihood');
  return p === 0 || p === 1 ? 0 : -p * Math.log2(p) - (1-p) * Math.log2(1-p);
}
export function proposeInspection(p: readonly number[], likelihoodByAction: readonly (readonly number[])[],
  costBits: number): InspectionQuestion | null {
  const sum = p.reduce((s, w) => s+w, 0);
  if (p.length === 0 || p.some(v => !Number.isFinite(v) || v < 0) || Math.abs(sum - 1) > 1e-6
    || !Number.isFinite(costBits) || costBits < 0) throw Error('invalid inspection prior or cost');
  let best: InspectionQuestion | null = null;
  for (const [action, likelihood] of likelihoodByAction.entries()) {
    if (likelihood.length !== p.length) throw Error('inspection hypothesis count');
    let yes = 0, conditionalEntropy = 0;
    for (const [i, rate] of likelihood.entries()) {
      conditionalEntropy += (p[i]! / sum) * binaryEntropy(rate);
      yes += (p[i]! / sum) * rate;
    }
    const bits = binaryEntropy(Math.min(1, Math.max(0, yes))) - conditionalEntropy;
    if (bits > (best?.expectedBits ?? costBits) + 1e-12) {
      best = { kind: 'inspect', origin: 'rehearsal', action, expectedBits: bits };
    }
  }
  return best;
}
