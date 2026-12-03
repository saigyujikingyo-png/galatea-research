/** Fixed engineering unit conversion, not calibrated physiological bounds.
 * Raw producer records, masks, ages and physical sample identities remain unchanged. */
export const LIVE_N2_INPUT_UNITS = 'physical-units-v1';
export type N2UnitGroup = 'native19' | 'B12' | 'D6' | 'E64' | 'T15';
export const N2_B12_UNIT_CENTERS = Object.freeze([0, 0, 0, 0, -28, 0, 0, 0, 0, 0, 0, 4.5]);
export const N2_B12_UNIT_SCALES = Object.freeze([12, 12, 12, 12, 5, 5, 5, 5, 2, 1, 1, 1.5]);
const DIMENSIONS = Object.freeze({ native19: 19, B12: 12, D6: 6, E64: 64, T15: 15 });

/** Called after native schema validation. Mask before centering; never clip. */
export function scaleN2MaskedValue(group: N2UnitGroup, index: number, value: number, mask: boolean): number {
  if (!Object.hasOwn(DIMENSIONS, group) || !Number.isInteger(index) || index < 0 || index >= DIMENSIONS[group]
    || typeof value !== 'number' || !Number.isFinite(value) || typeof mask !== 'boolean') throw new Error('N2_INPUT_UNITS');
  if (!mask) return 0;
  const result = group === 'B12' ? (value - N2_B12_UNIT_CENTERS[index]!) / N2_B12_UNIT_SCALES[index]! : value;
  if (!Number.isFinite(result)) throw new Error('N2_INPUT_UNITS');
  return result;
}
