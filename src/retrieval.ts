import type { Embedder } from './embeddings/embedder.js';
import { cosine, type VectorStore } from './store/vector-store.js';
import type { EmbeddedChunk, ScoredChunk } from './types.js';

export interface RetrieveOptions {
  k?: number;
  /** Set to a value between 0 and 1 to re-rank with maximal marginal relevance. */
  mmrLambda?: number;
}

/**
 * Maximal marginal relevance: pick results that are relevant to the query but not near
 * duplicates of each other. Useful when several chunks say the same thing.
 */
export function maximalMarginalRelevance(
  candidates: { chunk: EmbeddedChunk; score: number }[],
  k: number,
  lambda: number,
): { chunk: EmbeddedChunk; score: number }[] {
  const pool = [...candidates];
  const selected: { chunk: EmbeddedChunk; score: number }[] = [];
  while (selected.length < k && pool.length > 0) {
    let bestIndex = 0;
    let bestValue = -Infinity;
    for (let i = 0; i < pool.length; i++) {
      let maxSimilarity = 0;
      for (const chosen of selected) {
        maxSimilarity = Math.max(maxSimilarity, cosine(pool[i].chunk.vector, chosen.chunk.vector));
      }
      const value = lambda * pool[i].score - (1 - lambda) * maxSimilarity;
      if (value > bestValue) {
        bestValue = value;
        bestIndex = i;
      }
    }
    selected.push(pool.splice(bestIndex, 1)[0]);
  }
  return selected;
}

export class Retriever {
  constructor(
    private readonly store: VectorStore,
    private readonly embedder: Embedder,
  ) {}

  async retrieve(question: string, options: RetrieveOptions = {}): Promise<ScoredChunk[]> {
    const k = Math.max(1, options.k ?? 3);
    const query = await this.embedder.embedQuery(question);
    const lambda = options.mmrLambda;
    if (lambda === undefined || lambda === null) {
      return this.store.search(query, k);
    }
    if (!(lambda >= 0 && lambda <= 1)) throw new Error('mmrLambda must be between 0 and 1');
    const candidates = this.store.searchEntries(query, Math.min(this.store.size, Math.max(k * 4, k)));
    return maximalMarginalRelevance(candidates, k, lambda).map(({ chunk, score }) => {
      const { vector: _vector, ...rest } = chunk;
      return { chunk: rest, score };
    });
  }
}
