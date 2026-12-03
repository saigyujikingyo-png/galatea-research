// @ts-check

const MAX_ITEMS = 32;
const MAX_ID_UTF16 = 128;
const MAX_RECORD_BYTES = 32768;
const MAX_PREFIX_ITEMS = 4;
const MAX_PACKAGE_BYTES = 2048;

/**
 * @typedef {{id: string, score: number, prefixCoverage: number, serializedRecordBytes: number}} PrefixItem
 * @typedef {"ABSTAIN_EMPTY" | "BUDGET_BLOCKED" | "ABSTAIN_ZERO_SCORE" | "ABSTAIN_ZERO_COVERAGE"} EmptyStatus
 * @typedef {{status: "SELECTED" | EmptyStatus, prefixCount: number, ids: string[], declaredPackageBytes: number | null}} PrefixResult
 */

export class PrefixInputError extends Error {
  /** @param {string} message */
  constructor(message) {
    super(message);
    this.name = "PrefixInputError";
  }
}

/**
 * Accept only the fixed own enumerable data fields of an ordinary record.
 * @param {unknown} value
 * @param {string[]} fields
 * @param {string} label
 * @returns {Record<string, unknown>}
 */
function requireRecord(value, fields, label) {
  if (value === null || typeof value !== "object" ||
      Object.getPrototypeOf(value) !== Object.prototype) {
    throw new PrefixInputError(label + " must be an ordinary record");
  }
  if (Reflect.ownKeys(value).length !== fields.length) {
    throw new PrefixInputError(label + " has unexpected fields");
  }
  for (const field of fields) {
    const descriptor = Object.getOwnPropertyDescriptor(value, field);
    if (!descriptor || !descriptor.enumerable || !("value" in descriptor)) {
      throw new PrefixInputError(label + "." + field + " must be an enumerable data field");
    }
  }
  return /** @type {Record<string, unknown>} */ (value);
}

/** @param {string} value */
function isWellFormedUtf16(value) {
  for (let i = 0; i < value.length; i += 1) {
    const unit = value.charCodeAt(i);
    if (unit >= 0xd800 && unit <= 0xdbff) {
      const next = value.charCodeAt(i + 1);
      if (i + 1 === value.length || next < 0xdc00 || next > 0xdfff) return false;
      i += 1;
    } else if (unit >= 0xdc00 && unit <= 0xdfff) {
      return false;
    }
  }
  return true;
}

/**
 * Validate every row before any selection decision; copy only scalar metadata.
 * @param {unknown} input
 * @returns {PrefixItem[]}
 */
function readItems(input) {
  const record = requireRecord(input, ["version", "items"], "input");
  if (record.version !== 1) throw new PrefixInputError("version must be 1");
  const items = record.items;
  if (!Array.isArray(items) || Object.getPrototypeOf(items) !== Array.prototype ||
      items.length > MAX_ITEMS || Reflect.ownKeys(items).length !== items.length + 1) {
    throw new PrefixInputError("items must be an ordinary dense array of at most 32 rows");
  }

  /** @type {PrefixItem[]} */
  const validated = [];
  /** @type {Set<string>} */
  const ids = new Set();
  let previousScore = 1;
  let previousCoverage = 0;
  for (let i = 0; i < items.length; i += 1) {
    const descriptor = Object.getOwnPropertyDescriptor(items, String(i));
    if (!descriptor || !descriptor.enumerable || !("value" in descriptor)) {
      throw new PrefixInputError("items must have only enumerable data indices and length");
    }
    const item = requireRecord(
      descriptor.value,
      ["id", "score", "prefixCoverage", "serializedRecordBytes"],
      "items[" + i + "]",
    );
    const { id, score, prefixCoverage, serializedRecordBytes } = item;
    if (typeof id !== "string" || id.length < 1 || id.length > MAX_ID_UTF16 ||
        id.trim().length === 0 || !isWellFormedUtf16(id) || ids.has(id)) {
      throw new PrefixInputError("each id must be unique, nonblank, well-formed UTF-16 of length 1..128");
    }
    if (typeof score !== "number" || !Number.isFinite(score) ||
        score < 0 || score > 1 || score > previousScore) {
      throw new PrefixInputError("scores must be finite in [0,1] and nonincreasing");
    }
    if (typeof prefixCoverage !== "number" || !Number.isFinite(prefixCoverage) ||
        prefixCoverage < 0 || prefixCoverage > 1 || prefixCoverage < previousCoverage) {
      throw new PrefixInputError("prefixCoverage must be finite in [0,1] and nondecreasing");
    }
    if (typeof serializedRecordBytes !== "number" || !Number.isInteger(serializedRecordBytes) ||
        serializedRecordBytes < 2 || serializedRecordBytes > MAX_RECORD_BYTES) {
      throw new PrefixInputError("serializedRecordBytes must be an integer in [2,32768]");
    }
    ids.add(id);
    previousScore = score;
    previousCoverage = prefixCoverage;
    validated.push({ id, score, prefixCoverage, serializedRecordBytes });
  }
  return validated;
}

/**
 * @param {EmptyStatus} status
 * @returns {PrefixResult}
 */
function emptyResult(status) {
  return { status, prefixCount: 0, ids: [], declaredPackageBytes: null };
}

/**
 * Frozen coverage-plateau-prefix-v1, for already-parsed ordinary inert JSON data.
 * Arbitrary hostile JavaScript objects and proxies are outside this boundary.
 * @param {unknown} input
 * @returns {PrefixResult}
 */
export function selectCoveragePlateauPrefix(input) {
  const items = readItems(input);
  if (items.length === 0) return emptyResult("ABSTAIN_EMPTY");

  const packageBytesByCount = [2];
  let feasibleCount = 0;
  while (feasibleCount < items.length && feasibleCount < MAX_PREFIX_ITEMS) {
    const nextBytes = packageBytesByCount[feasibleCount] +
      items[feasibleCount].serializedRecordBytes + (feasibleCount === 0 ? 0 : 1);
    if (nextBytes > MAX_PACKAGE_BYTES) break;
    packageBytesByCount.push(nextBytes);
    feasibleCount += 1;
  }
  if (feasibleCount === 0) return emptyResult("BUDGET_BLOCKED");
  if (items[0].score === 0) return emptyResult("ABSTAIN_ZERO_SCORE");

  const finalCoverage = items[feasibleCount - 1].prefixCoverage;
  if (finalCoverage === 0) return emptyResult("ABSTAIN_ZERO_COVERAGE");

  let prefixCount = 1;
  while (items[prefixCount - 1].prefixCoverage !== finalCoverage) prefixCount += 1;
  const boundaryScore = items[prefixCount - 1].score;
  while (prefixCount < feasibleCount && items[prefixCount].score === boundaryScore) {
    prefixCount += 1;
  }

  return {
    status: "SELECTED",
    prefixCount,
    ids: items.slice(0, prefixCount).map((item) => item.id),
    declaredPackageBytes: packageBytesByCount[prefixCount],
  };
}
