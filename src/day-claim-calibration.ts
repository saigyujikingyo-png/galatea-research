/** Estimated on 72 disjoint synthetic examples before independent evaluation.
 * Each development case has one cited range. The event is literal containment within an approved range, conditional on
 * successfully reading the identified original. See research/claim-source-calibration/CONTAINMENT.md. */
export function estimateDayClaimQuote(citedRanges: number, matchingRanges: number, longerRanges: number): number | null {
  if (!Number.isSafeInteger(citedRanges) || !Number.isSafeInteger(matchingRanges) || !Number.isSafeInteger(longerRanges)
    || citedRanges !== 1 || matchingRanges < 0 || longerRanges < 0 || matchingRanges + longerRanges > citedRanges) return null;
  if (matchingRanges > 0) return 13 / 14;
  return longerRanges > 0 ? 13 / 38 : 1 / 26;
}
