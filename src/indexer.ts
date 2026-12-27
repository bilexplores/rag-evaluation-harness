import { chunkDocuments, embeddingText, type ChunkOptions } from './chunking.js';
import type { Embedder } from './embeddings/embedder.js';
import { VectorStore } from './store/vector-store.js';
import type { Chunk, Document } from './types.js';

export interface IndexResult {
  store: VectorStore;
  chunks: Chunk[];
}

/** Chunk the corpus, embed every chunk and put the result in a vector store. */
export async function buildIndex(
  documents: Document[],
  embedder: Embedder,
  chunkOptions: ChunkOptions = {},
): Promise<IndexResult> {
  const chunks = chunkDocuments(documents, chunkOptions);
  const vectors = await embedder.embed(chunks.map(embeddingText));
  const store = new VectorStore(embedder.dimensions, embedder.name);
  store.add(chunks, vectors);
  return { store, chunks };
}
