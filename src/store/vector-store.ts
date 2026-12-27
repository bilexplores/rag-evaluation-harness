import { mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import type { Chunk, EmbeddedChunk, ScoredChunk } from '../types.js';

export function cosine(a: number[], b: number[]): number {
  if (a.length !== b.length) throw new Error(`vector length mismatch: ${a.length} vs ${b.length}`);
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  if (normA === 0 || normB === 0) return 0;
  return dot / (Math.sqrt(normA) * Math.sqrt(normB));
}

export interface SerializedIndex {
  version: 1;
  dimensions: number;
  embedder: string;
  chunks: EmbeddedChunk[];
}

/** In-memory vector index with JSON persistence. Small enough to keep in memory by design. */
export class VectorStore {
  private entries: EmbeddedChunk[];

  constructor(
    readonly dimensions: number,
    readonly embedder: string = 'unknown',
    entries: EmbeddedChunk[] = [],
  ) {
    this.entries = entries;
  }

  get size(): number {
    return this.entries.length;
  }

  add(chunks: Chunk[], vectors: number[][]): void {
    if (chunks.length !== vectors.length) throw new Error('every chunk needs exactly one vector');
    for (const vector of vectors) {
      if (vector.length !== this.dimensions) {
        throw new Error(`expected ${this.dimensions}-dimensional vectors, got ${vector.length}`);
      }
    }
    chunks.forEach((chunk, index) => {
      const existing = this.entries.findIndex((entry) => entry.id === chunk.id);
      const embedded: EmbeddedChunk = { ...chunk, vector: vectors[index] };
      if (existing >= 0) this.entries[existing] = embedded;
      else this.entries.push(embedded);
    });
  }

  all(): EmbeddedChunk[] {
    return this.entries;
  }

  /** Search with vectors kept, for callers that need to compare candidates with each other. */
  searchEntries(query: number[], k: number): { chunk: EmbeddedChunk; score: number }[] {
    return this.entries
      .map((entry) => ({ chunk: entry, score: cosine(query, entry.vector) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, Math.max(0, k));
  }

  search(query: number[], k: number): ScoredChunk[] {
    return this.searchEntries(query, k).map(({ chunk, score }) => {
      const { vector: _vector, ...rest } = chunk;
      return { chunk: rest, score };
    });
  }

  toJSON(): SerializedIndex {
    return { version: 1, dimensions: this.dimensions, embedder: this.embedder, chunks: this.entries };
  }

  static fromJSON(data: unknown): VectorStore {
    const value = data as Partial<SerializedIndex>;
    if (!value || value.version !== 1) throw new Error('index file is not a version 1 index');
    if (!Number.isInteger(value.dimensions) || (value.dimensions ?? 0) <= 0) throw new Error('index has no dimensions');
    if (!Array.isArray(value.chunks)) throw new Error('index has no chunks');
    for (const chunk of value.chunks) {
      if (!chunk || typeof chunk.id !== 'string' || typeof chunk.text !== 'string' || !Array.isArray(chunk.vector)) {
        throw new Error('index contains a malformed chunk');
      }
      if (chunk.vector.length !== value.dimensions) throw new Error(`chunk ${chunk.id} has the wrong vector size`);
    }
    return new VectorStore(value.dimensions as number, value.embedder ?? 'unknown', value.chunks as EmbeddedChunk[]);
  }

  async save(filePath: string): Promise<void> {
    await mkdir(path.dirname(path.resolve(filePath)), { recursive: true });
    await writeFile(filePath, `${JSON.stringify(this.toJSON())}\n`, 'utf8');
  }

  static async load(filePath: string): Promise<VectorStore> {
    const raw = await readFile(filePath, 'utf8');
    return VectorStore.fromJSON(JSON.parse(raw));
  }
}
