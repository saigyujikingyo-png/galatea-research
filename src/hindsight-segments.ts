import { integer, list } from './wf1-json.ts';

/** Offsets into the pinned chronological list of original turns. */
export function captureSegmentStarts(value: unknown, count: number): readonly number[] {
  const starts = list(value, count, 2).map(item => integer(item, 0, count - 1));
  if (starts[0] !== 0 || starts.some((turn, index) => index > 0 && turn <= starts[index - 1]!))
    throw new Error('NIGHT_SEGMENT_BOUNDARY');
  return Object.freeze(starts);
}

/** A direct quotation must cover the words of the claim in one original span.
 * Preserve full lexical tokens, including decimals. The independent audit still
 * decides speaker, negation, modality and what surrounding words establish. */
export function directlyQuotesStatement(statement: string, language: string, originals: readonly string[],
  spans: readonly Readonly<{ turn: number; start: number; end: number }>[]): boolean {
  const tokenizer = new Intl.Segmenter(language === 'mixed' ? 'en' : language, { granularity: 'word' });
  const claim = statement.trim().replace(/[.。]$/u, '');
  if (!claim) return false;
  return spans.some(span => {
    const original = originals[span.turn]!;
    const tokens = tokenizer.segment(original);
    let start = original.indexOf(claim, span.start);
    while (start >= 0 && start + claim.length <= span.end) {
      const end = start + claim.length;
      const last = tokens.containing(end - 1)!;
      if (tokens.containing(start)!.index === start && last.index + last.segment.length === end) return true;
      start = original.indexOf(claim, start + 1);
    }
    return false;
  });
}
