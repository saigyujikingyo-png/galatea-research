import { Buffer } from 'node:buffer';

// Public inert-JSON research input only. No filesystem, authority, model, or data reader.
export const LIMITS = Object.freeze({
  panels: 64,
  queriesPerPanel: 64,
  documentsPerPanel: 32,
  tombstonesPerPanel: 32,
  identifierCodeUnits: 128,
  statementCodeUnits: 4096,
  queryCodeUnits: 256,
  deliveredDocuments: 4,
  deliveredBytes: 2048,
});

export const OUTPUT_STATES = Object.freeze([
  'RETURNED_EMPTY', 'RETURNED_NONEMPTY', 'BUDGET_BLOCKED',
  'INPUT_OR_ALGORITHM_ERROR', 'AUTHORITY_REFUSED', 'NOT_RUN', 'UNKNOWN',
]);
export const SAME_RANKING_UNGATED = Object.freeze({ mode: 'same-ranking-ungated' });
export const ALWAYS_ABSTAIN = Object.freeze({ mode: 'always-abstain' });

export class RetrievalInputError extends TypeError {
  constructor(path, expectation) {
    super(`${path}: ${expectation}`);
    this.name = 'RetrievalInputError';
    this.code = 'INPUT_OR_ALGORITHM_ERROR';
  }
}

function record(value, keys, path) {
  if (value === null || typeof value !== 'object'
      || ![Object.prototype, null].includes(Object.getPrototypeOf(value))) {
    throw new RetrievalInputError(path, 'expected an inert JSON object');
  }
  const actual = Reflect.ownKeys(value);
  if (actual.length !== keys.length || keys.some((key) => !actual.includes(key))) {
    throw new RetrievalInputError(path, 'unexpected or missing public fields');
  }
  for (const key of keys) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (!descriptor.enumerable || !Object.hasOwn(descriptor, 'value')) {
      throw new RetrievalInputError(path, 'accessor or non-enumerable field');
    }
  }
  return value;
}

function array(value, maximum, path, minimum = 0) {
  if (!Array.isArray(value) || value.length < minimum || value.length > maximum
      || Reflect.ownKeys(value).length !== value.length + 1) {
    throw new RetrievalInputError(path, `expected a dense array of ${minimum}..${maximum} items`);
  }
  for (let i = 0; i < value.length; i += 1) {
    const descriptor = Object.getOwnPropertyDescriptor(value, String(i));
    if (!descriptor || !descriptor.enumerable || !Object.hasOwn(descriptor, 'value')) {
      throw new RetrievalInputError(path, 'accessor or sparse array');
    }
  }
  return value;
}

function string(value, maximum, path, nonempty = false) {
  if (typeof value !== 'string' || value.length > maximum
      || (nonempty && value.trim().length === 0) || !value.isWellFormed()) {
    throw new RetrievalInputError(path, `expected a well-formed string of ${nonempty ? 1 : 0}..${maximum} UTF-16 code units`);
  }
  return value;
}

function identifier(value, path) {
  return string(value, LIMITS.identifierCodeUnits, path, true);
}

function unique(set, value, path) {
  if (set.has(value)) throw new RetrievalInputError(path, 'duplicate or current/tombstone-colliding identifier');
  set.add(value);
}

function readInput(input) {
  record(input, ['version', 'id', 'synthetic', 'panels'], 'input');
  if (input.version !== 1 || input.synthetic !== true) {
    throw new RetrievalInputError('input', 'version 1 and synthetic true are required');
  }
  identifier(input.id, 'input.id');
  const panelIds = new Set();
  const queryIds = new Set();
  return array(input.panels, LIMITS.panels, 'input.panels', 1).map((panel, p) => {
    const path = `input.panels[${p}]`;
    record(panel, ['id', 'documents', 'tombstones', 'queries'], path);
    const id = identifier(panel.id, `${path}.id`);
    unique(panelIds, id, `${path}.id`);
    const documentIds = new Set();
    const documents = array(panel.documents, LIMITS.documentsPerPanel, `${path}.documents`).map((document, d) => {
      const at = `${path}.documents[${d}]`;
      record(document, ['id', 'statement', 'sourceGroup'], at);
      const documentId = identifier(document.id, `${at}.id`);
      unique(documentIds, documentId, `${at}.id`);
      return {
        id: documentId,
        statement: string(document.statement, LIMITS.statementCodeUnits, `${at}.statement`),
        sourceGroup: identifier(document.sourceGroup, `${at}.sourceGroup`),
      };
    });
    for (const [t, tombstone] of array(panel.tombstones, LIMITS.tombstonesPerPanel, `${path}.tombstones`).entries()) {
      const at = `${path}.tombstones[${t}]`;
      record(tombstone, ['id', 'sourceGroup'], at);
      unique(documentIds, identifier(tombstone.id, `${at}.id`), `${at}.id`);
      identifier(tombstone.sourceGroup, `${at}.sourceGroup`);
    }
    const queries = array(panel.queries, LIMITS.queriesPerPanel, `${path}.queries`, 1).map((query, q) => {
      const at = `${path}.queries[${q}]`;
      record(query, ['id', 'text'], at);
      const queryId = identifier(query.id, `${at}.id`);
      unique(queryIds, queryId, `${at}.id`);
      return { id: queryId, text: string(query.text, LIMITS.queryCodeUnits, `${at}.text`, true) };
    });
    return { id, documents, queries };
  });
}

function readPolicy(policy) {
  if (policy === null || typeof policy !== 'object') {
    throw new RetrievalInputError('policy', 'an explicit policy is required');
  }
  const modeDescriptor = Object.getOwnPropertyDescriptor(policy, 'mode');
  if (!modeDescriptor || !Object.hasOwn(modeDescriptor, 'value')) {
    throw new RetrievalInputError('policy', 'an explicit data-valued mode is required');
  }
  const mode = modeDescriptor.value;
  if (mode === 'same-ranking-ungated' || mode === 'always-abstain') {
    record(policy, ['mode'], 'policy');
    return { mode };
  }
  record(policy, ['mode', 'minTopScore', 'minQueryCoverage'], 'policy');
  if (mode !== 'gated') throw new RetrievalInputError('policy.mode', 'unrecognized mode');
  for (const key of ['minTopScore', 'minQueryCoverage']) {
    if (!Number.isFinite(policy[key]) || policy[key] < 0 || policy[key] > 1) {
      throw new RetrievalInputError(`policy.${key}`, 'expected a finite threshold in [0, 1]');
    }
  }
  return { mode, minTopScore: policy.minTopScore, minQueryCoverage: policy.minQueryCoverage };
}

// Locale-independent UTF-16 lexicographic order, also used for exact-score ties.
function ordinal(a, b) { return a < b ? -1 : a > b ? 1 : 0; }

function features(text) {
  const points = Array.from(text.normalize('NFKC').toLowerCase().replace(/\s+/gu, ' ').trim());
  const counts = new Map();
  for (const width of [2, 3]) {
    for (let start = 0; start + width <= points.length; start += 1) {
      // Width is part of the key: punctuation/delimiters in text cannot alias another width.
      const key = `${width}:${points.slice(start, start + width).join('')}`;
      counts.set(key, (counts.get(key) ?? 0) + 1);
    }
  }
  return new Map([...counts].sort(([a], [b]) => ordinal(a, b)));
}

function finite(value) {
  if (!Number.isFinite(value)) throw new Error('Non-finite lexical arithmetic');
  return value;
}

function unitInterval(value) {
  finite(value);
  if (value < -1e-12 || value > 1 + 1e-12) throw new Error('Lexical arithmetic outside its range');
  return Math.max(0, Math.min(1, value));
}

function vector(counts, idf) {
  const weights = new Map();
  let squaredNorm = 0;
  let totalWeight = 0;
  for (const [key, count] of counts) {
    const weight = finite(count * idf(key));
    weights.set(key, weight);
    squaredNorm += weight * weight;
    totalWeight += weight;
  }
  return { weights, norm: finite(Math.sqrt(squaredNorm)), totalWeight: finite(totalWeight) };
}

function indexPanel(documents) {
  const rows = documents.map((document) => ({ document, counts: features(document.statement) }));
  const df = new Map();
  for (const row of rows) {
    for (const key of row.counts.keys()) df.set(key, (df.get(key) ?? 0) + 1);
  }
  const idf = (key) => finite(Math.log((documents.length + 1) / ((df.get(key) ?? 0) + 1)) + 1);
  return { idf, rows: rows.map((row) => ({ ...row, vector: vector(row.counts, idf) })) };
}

function output(queryId, state, deliveredIds = []) { return { queryId, state, deliveredIds }; }

function diagnostic(queryId, reason, details = {}) {
  return {
    queryId, reason, rankedCount: 0, queryFeatureCount: 0,
    topScore: null, queryCoverage: null,
    candidateIds: [], candidateBytes: 2, overflowed: false, ...details,
  };
}

function selectQuery(query, index, policy) {
  const queryCounts = features(query.text);
  if (queryCounts.size === 0) {
    return { output: output(query.id, 'RETURNED_EMPTY'), diagnostic: diagnostic(query.id, 'NO_QUERY_FEATURES') };
  }
  // Query OOV grams retain df=0 weights in both norm and coverage denominator.
  const queryVector = vector(queryCounts, index.idf);
  if (queryVector.norm <= 0 || queryVector.totalWeight <= 0) throw new Error('Invalid query vector');
  const ranked = index.rows.map((row) => {
    let dot = 0;
    for (const [key, weight] of queryVector.weights) dot += weight * (row.vector.weights.get(key) ?? 0);
    const score = row.vector.norm === 0 ? 0 : unitInterval(dot / (queryVector.norm * row.vector.norm));
    return { ...row, score };
  }).sort((a, b) => b.score - a.score || ordinal(a.document.id, b.document.id));
  const detail = diagnostic(query.id, 'NO_DOCUMENTS', {
    rankedCount: ranked.length, queryFeatureCount: queryCounts.size,
    topScore: ranked[0]?.score ?? null, queryCoverage: 0,
  });
  if (ranked.length === 0) return { output: output(query.id, 'RETURNED_EMPTY'), diagnostic: detail };

  const packed = [];
  for (const row of ranked.slice(0, LIMITS.deliveredDocuments)) {
    // The validated copies have exactly this property order, without toJSON hooks.
    const bytes = Buffer.byteLength(JSON.stringify([...packed, row].map((entry) => entry.document)), 'utf8');
    if (bytes > LIMITS.deliveredBytes) {
      detail.overflowed = true;
      break;
    }
    packed.push(row);
    detail.candidateBytes = bytes;
  }
  if (packed.length === 0) {
    detail.reason = 'FIRST_CANDIDATE_OVER_BUDGET';
    return { output: output(query.id, 'BUDGET_BLOCKED'), diagnostic: detail };
  }
  detail.candidateIds = packed.map((row) => row.document.id);
  const covered = new Set(packed.flatMap((row) => [...row.counts.keys()]));
  let coveredWeight = 0;
  for (const [key, weight] of queryVector.weights) if (covered.has(key)) coveredWeight += weight;
  detail.queryCoverage = unitInterval(coveredWeight / queryVector.totalWeight);

  const reject = policy.mode === 'always-abstain'
    || (policy.mode === 'gated'
      && (detail.topScore < policy.minTopScore || detail.queryCoverage < policy.minQueryCoverage));
  detail.reason = reject ? (policy.mode === 'always-abstain' ? 'ALWAYS_ABSTAIN_CONTROL' : 'BELOW_THRESHOLD') : 'PACKAGE_RETURNED';
  return {
    output: output(query.id, reject ? 'RETURNED_EMPTY' : 'RETURNED_NONEMPTY', reject ? [] : [...detail.candidateIds]),
    diagnostic: detail,
  };
}

/** Validate the whole public input first. Malformed input throws; no partial success. */
export function selectRetrieval(input, policy) {
  const panels = readInput(input);
  const selectedPolicy = readPolicy(policy);
  const outputs = [];
  const diagnostics = [];
  for (const panel of panels) {
    let index;
    try { index = indexPanel(panel.documents); } catch {
      for (const query of panel.queries) {
        outputs.push(output(query.id, 'INPUT_OR_ALGORITHM_ERROR'));
        diagnostics.push(diagnostic(query.id, 'ALGORITHM_ERROR'));
      }
      continue;
    }
    for (const query of panel.queries) {
      try {
        const selected = selectQuery(query, index, selectedPolicy);
        outputs.push(selected.output);
        diagnostics.push(selected.diagnostic);
      } catch {
        outputs.push(output(query.id, 'INPUT_OR_ALGORITHM_ERROR'));
        diagnostics.push(diagnostic(query.id, 'ALGORITHM_ERROR'));
      }
    }
  }
  return { outputs, diagnostics };
}
