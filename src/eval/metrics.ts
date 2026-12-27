import { contentWords } from '../embeddings/hashing.js';

/** Share of the top-k results that come from a relevant document. */
export function precisionAtK(retrievedDocIds: string[], relevantDocs: string[], k: number): number {
  const top = retrievedDocIds.slice(0, k);
  if (top.length === 0) return 0;
  const relevant = new Set(relevantDocs);
  const hits = top.filter((docId) => relevant.has(docId)).length;
  return hits / Math.min(k, top.length);
}

/** Share of the relevant documents that appear at least once in the top-k results. */
export function recallAtK(retrievedDocIds: string[], relevantDocs: string[], k: number): number {
  if (relevantDocs.length === 0) return 0;
  const top = new Set(retrievedDocIds.slice(0, k));
  const found = relevantDocs.filter((docId) => top.has(docId)).length;
  return found / relevantDocs.length;
}

/** 1 / rank of the first relevant result, or 0 when none is relevant. */
export function reciprocalRank(retrievedDocIds: string[], relevantDocs: string[]): number {
  const relevant = new Set(relevantDocs);
  const index = retrievedDocIds.findIndex((docId) => relevant.has(docId));
  return index === -1 ? 0 : 1 / (index + 1);
}

/** Normalised discounted cumulative gain with binary relevance. */
export function ndcgAtK(retrievedDocIds: string[], relevantDocs: string[], k: number): number {
  const relevant = new Set(relevantDocs);
  // Relevance is per document, so several chunks from one document count once here.
  const uniqueDocIds = [...new Set(retrievedDocIds)].slice(0, k);
  const gains: number[] = uniqueDocIds.map((docId) => (relevant.has(docId) ? 1 : 0));
  const dcg = gains.reduce((sum, gain, index) => sum + gain / Math.log2(index + 2), 0);
  const idealCount = Math.min(relevantDocs.length, k);
  let idcg = 0;
  for (let i = 0; i < idealCount; i++) idcg += 1 / Math.log2(i + 2);
  return idcg === 0 ? 0 : dcg / idcg;
}

export function mean(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((sum, value) => sum + value, 0) / values.length;
}

/** Share of the reference answer's content words that appear in the answer. */
export function referenceOverlap(answer: string, reference: string): number {
  const referenceWords = [...new Set(contentWords(reference))];
  if (referenceWords.length === 0) return 0;
  const answerWords = new Set(contentWords(answer));
  return referenceWords.filter((word) => answerWords.has(word)).length / referenceWords.length;
}

export function round(value: number, digits = 3): number {
  const factor = 10 ** digits;
  return Math.round(value * factor) / factor;
}
