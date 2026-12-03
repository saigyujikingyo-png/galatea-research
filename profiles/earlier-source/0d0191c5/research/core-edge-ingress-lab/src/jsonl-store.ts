/** Durable append-only record port. In Core these are Store tables (SQLite, like safety-ledger.ts); here a JSONL
 * file with fsync per record, or RAM for unit tests. The port itself is classified per instance at each
 * `createJsonlStore` call site (G-1): her own state (OWN_STATE) or a labelled dev record (DEV_BYPASS). */
import { closeSync, existsSync, fsyncSync, mkdirSync, openSync, readFileSync, writeSync } from 'node:fs';
import { dirname } from 'node:path';

export type RecordStore<T> = Readonly<{ append(entry: T): void; all(): readonly T[]; size(): number }>;

export function createMemoryStore<T>(): RecordStore<T> {
  const rows: T[] = [];
  return Object.freeze({
    append: (entry: T) => { rows.push(structuredClone(entry)); },
    all: () => Object.freeze(rows.map(row => structuredClone(row))),
    size: () => rows.length,
  });
}

/** Reopening the same path recovers every fsynced record; a torn last line (crash mid-write) is refused, not guessed. */
export function createJsonlStore<T>(path: string): RecordStore<T> {
  const rows: T[] = [];
  // @boundary inout PORT jsonl-store
  if (existsSync(path)) {
    // @boundary inout PORT jsonl-store
    const raw = readFileSync(path, 'utf8');
    const lines = raw.split('\n');
    if (lines.at(-1) !== '') throw new Error('JSONL_TORN_TAIL');
    for (const line of lines.slice(0, -1)) rows.push(JSON.parse(line) as T);
  // @boundary inout PORT jsonl-store
  } else mkdirSync(dirname(path), { recursive: true });
  return Object.freeze({
    append: (entry: T) => {
      const line = JSON.stringify(entry) + '\n';
      // @boundary inout PORT jsonl-store
      const fd = openSync(path, 'a');
      // @boundary inout PORT jsonl-store
      try { writeSync(fd, line); fsyncSync(fd); } finally { closeSync(fd); }
      rows.push(JSON.parse(line) as T);
    },
    all: () => Object.freeze(rows.map(row => structuredClone(row))),
    size: () => rows.length,
  });
}
