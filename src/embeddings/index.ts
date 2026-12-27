import type { Embedder } from './embedder.js';
import { HashingEmbedder } from './hashing.js';
import { OpenAiEmbedder } from './openai.js';

export type { Embedder } from './embedder.js';
export { HashingEmbedder, tokenize } from './hashing.js';
export { OpenAiEmbedder } from './openai.js';

export interface EmbedderOptions {
  /** "hashing" (default, offline) or "openai" (needs OPENAI_API_KEY). */
  provider?: string;
  dimensions?: number;
  apiKey?: string;
}

export function createEmbedder(options: EmbedderOptions = {}): Embedder {
  const provider = options.provider ?? 'hashing';
  if (provider === 'hashing') return new HashingEmbedder(options.dimensions ?? 512);
  if (provider === 'openai') {
    const apiKey = options.apiKey ?? process.env['OPENAI_API_KEY'];
    if (!apiKey) throw new Error('The openai embedder needs OPENAI_API_KEY (or an apiKey option)');
    return new OpenAiEmbedder(apiKey);
  }
  throw new Error(`Unknown embedder "${provider}". Use "hashing" or "openai".`);
}
