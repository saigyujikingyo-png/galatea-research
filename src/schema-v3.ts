import type { DatabaseSync } from 'node:sqlite';
import { createHmac } from 'node:crypto';
import { SCHEMA_V2_SQL } from './schema-v2.ts';
import { fail } from './validation.ts';

// Append columns without rebuilding jobs or disturbing schema2's fanout triggers.
// Explicit non-NULL/type predicates are required: SQLite CHECK accepts NULL.
export const SCHEMA_V3_ADDITION = `
ALTER TABLE jobs ADD COLUMN batch_sha256 TEXT;
ALTER TABLE jobs ADD COLUMN batch_count INTEGER CHECK (
 (batch_sha256 IS NULL AND batch_count IS NULL) OR
 (kind='memory' AND batch_sha256 IS NOT NULL AND typeof(batch_sha256)='text'
  AND length(batch_sha256)=64 AND batch_sha256 NOT GLOB '*[^0-9a-f]*'
  AND batch_count IS NOT NULL AND typeof(batch_count)='integer' AND batch_count BETWEEN 1 AND 16
  AND draft IS NULL AND result_id IS NULL)
);
CREATE TABLE memory_batch_results (
 job_id TEXT NOT NULL REFERENCES jobs(id),
 ordinal INTEGER NOT NULL CHECK(ordinal BETWEEN 0 AND 15),
 output_index INTEGER NOT NULL CHECK(output_index BETWEEN 0 AND 15),
 memory_id TEXT NOT NULL UNIQUE REFERENCES nodes(id),
 memory_revision INTEGER NOT NULL CHECK(memory_revision=1),
 PRIMARY KEY(job_id,ordinal), UNIQUE(job_id,output_index)
) STRICT;
`;
export const SCHEMA_V3_SQL = SCHEMA_V2_SQL + SCHEMA_V3_ADDITION;

/** Structural history validation, not a live read gate. Revoked/expired nodes and
 * a subsequently revised source are legitimate retained history. No body copies. */
export function validateMemoryBatchImage(db: DatabaseSync): void {
  const bad = (): never => fail('MEMORY_BATCH_CORRUPT');
  const key = db.prepare("SELECT value FROM meta WHERE key='ledger_key'").get()?.value;
  if (typeof key !== 'string' || !/^[a-f0-9]{64}$/.test(key)) bad();
  if (db.prepare(`SELECT 1 FROM memory_batch_results r LEFT JOIN jobs j ON j.id=r.job_id
    WHERE j.id IS NULL OR j.batch_sha256 IS NULL LIMIT 1`).get()) bad();
  for (const job of db.prepare('SELECT * FROM jobs WHERE batch_sha256 IS NOT NULL OR batch_count IS NOT NULL').all()) {
    if (job.kind !== 'memory' || typeof job.batch_sha256 !== 'string' || !/^[a-f0-9]{64}$/.test(job.batch_sha256)
      || typeof job.batch_count !== 'number' || !Number.isInteger(job.batch_count) || job.batch_count < 1 || job.batch_count > 16
      || job.draft !== null || job.result_id !== null || typeof job.refs !== 'string'
      || !['pending','published','revoked'].includes(job.status as string)) bad();
    let refs: unknown;
    try { refs = JSON.parse(job.refs as string); } catch { bad(); }
    const multi = typeof job.id === 'string' && job.id.startsWith('dialogue-v2:');
    if (!Array.isArray(refs) || refs.length < 1 || refs.length > (multi ? 32 : 1)) bad();
    const checked = (refs as unknown[]).map(value => {
      const ref = value as { id?: unknown; revision?: unknown } | null;
      if (!ref || typeof ref !== 'object' || Object.keys(ref).sort().join(',') !== 'id,revision'
        || typeof ref.id !== 'string' || !Number.isSafeInteger(ref.revision) || (ref.revision as number) < 1) bad();
      const source = db.prepare('SELECT * FROM nodes WHERE id=?').get(ref!.id as string);
      if (!source || source.type !== 'event' || source.scope_id !== job.scope_id
        || source.generation !== job.generation || (source.revision as number) < (ref!.revision as number)) bad();
      if (multi && source!.body !== null) {
        let body: { traceSource?: { version?: unknown } };
        try { body = JSON.parse(source!.body as string); } catch { bad(); }
        if (body!.traceSource?.version !== 2) bad();
      }
      return { id: ref!.id as string, revision: ref!.revision as number };
    });
    if (new Set(checked.map(r => r.id)).size !== checked.length) bad();
    const selectedId = (multi ? 'dialogue-v2:' : 'selected-v1:') + createHmac('sha256', key as string)
      .update(JSON.stringify([job.scope_id, checked])).digest('hex');
    if (job.id !== selectedId) bad();
    const rows = db.prepare('SELECT * FROM memory_batch_results WHERE job_id=? ORDER BY ordinal').all(job.id as string);
    if (job.status === 'pending' ? rows.length !== 0 : job.status === 'published'
      ? rows.length !== job.batch_count : rows.length !== 0 && rows.length !== job.batch_count) bad();
    let previous = -1;
    for (const [ordinal, row] of rows.entries()) {
      if (row.ordinal !== ordinal || typeof row.output_index !== 'number' || !Number.isInteger(row.output_index)
        || row.output_index <= previous || row.output_index > 15 || row.memory_revision !== 1) bad();
      previous = row.output_index as number;
      const node = db.prepare('SELECT * FROM nodes WHERE id=?').get(row.memory_id as string);
      if (!node || node.type !== 'memory' || node.scope_id !== job.scope_id || node.revision !== row.memory_revision
        || node.generation !== job.generation || node.consent_revision !== job.consent_revision) bad();
      const dependencies = db.prepare('SELECT parent_id,parent_revision FROM dependencies WHERE child_id=?').all(row.memory_id as string);
      if (dependencies.length !== checked.length || checked.some(ref => !dependencies.some(d =>
        d.parent_id === ref.id && d.parent_revision === ref.revision))) bad();
    }
  }
}
