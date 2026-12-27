import type { Embedder } from './embedder.js';

const STOPWORDS = new Set([
  'a', 'an', 'and', 'are', 'as', 'at', 'be', 'been', 'but', 'by', 'can', 'could', 'did', 'do', 'does',
  'for', 'from', 'had', 'has', 'have', 'how', 'i', 'if', 'in', 'into', 'is', 'it', 'its', 'may',
  'me', 'might', 'must', 'my', 'no', 'not', 'of', 'on', 'or', 'our', 'should', 'so', 'than', 'that',
  'the', 'their', 'them', 'then', 'there', 'these', 'they', 'this', 'to', 'was', 'we', 'were', 'what',
  'when', 'where', 'which', 'who', 'whom', 'why', 'will', 'with', 'would', 'you', 'your',
]);

/**
 * Very small suffix stripper. It is not a stemmer in the linguistic sense; it exists so that
 * "approve" matches "approves" and "expense" matches "expenses", which matters when the only
 * signal is exact word overlap. Both sides of a comparison use the same function, so an
 * over-eager cut is harmless as long as it is consistent.
 */
function stem(token: string): string {
  if (token.length <= 4) return token;
  if (token.endsWith('ies') && token.length > 5) return `${token.slice(0, -3)}y`;
  if (token.endsWith('ing') && token.length > 6) return token.slice(0, -3);
  if (token.endsWith('ed') && token.length > 5) return token.slice(0, -2);
  if (token.endsWith('s') && !token.endsWith('ss')) return token.slice(0, -1);
  return token;
}

export function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9@._-]+/g, ' ')
    .split(/\s+/)
    .filter((token) => token.length > 0)
    .map(stem);
}

export function contentWords(text: string): string[] {
  return contentTokens(tokenize(text));
}

function contentTokens(tokens: string[]): string[] {
  const content = tokens.filter((token) => !STOPWORDS.has(token) && token.length > 1);
  return content.length > 0 ? content : tokens;
}

/** FNV-1a: small, fast, and identical in every process, which matters for a persisted index. */
function fnv1a(value: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < value.length; i++) {
    hash ^= value.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash >>> 0;
}

/**
 * Deterministic, offline embedding: hashed bag of words plus hashed bigrams, L2 normalised.
 *
 * This is not a semantic model. It matches on words and word pairs, which is enough for a
 * corpus that names its own concepts, and it means the tests and the demo run with no API key
 * and no downloads. See the README for what it cannot do.
 */
export class HashingEmbedder implements Embedder {
  readonly name = 'hashing';
  readonly dimensions: number;

  constructor(dimensions = 512) {
    if (!Number.isInteger(dimensions) || dimensions < 32) throw new Error('dimensions must be an integer of at least 32');
    this.dimensions = dimensions;
  }

  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((text) => this.vectorize(text));
  }

  async embedQuery(text: string): Promise<number[]> {
    return this.vectorize(text);
  }

  vectorize(text: string): number[] {
    const tokens = contentTokens(tokenize(text));
    const vector = new Array<number>(this.dimensions).fill(0);

    const termFrequency = new Map<string, number>();
    for (const token of tokens) termFrequency.set(token, (termFrequency.get(token) ?? 0) + 1);
    for (const [token, count] of termFrequency) {
      vector[fnv1a(token) % this.dimensions] += 1 + Math.log(count);
    }
    for (let i = 0; i + 1 < tokens.length; i++) {
      const bigram = `${tokens[i]}_${tokens[i + 1]}`;
      vector[fnv1a(bigram) % this.dimensions] += 0.5;
    }

    let norm = 0;
    for (const value of vector) norm += value * value;
    norm = Math.sqrt(norm);
    if (norm > 0) {
      for (let i = 0; i < vector.length; i++) vector[i] /= norm;
    }
    return vector;
  }
}
