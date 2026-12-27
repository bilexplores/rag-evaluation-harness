/** rag-evaluation-harness: a retrieval service and the harness that scores it. */

export type {
  Answer,
  Chunk,
  Citation,
  Document,
  EmbeddedChunk,
  EvalQuestion,
  EvalReport,
  QuestionResult,
  ScoredChunk,
} from './types.js';

export { loadCorpus } from './corpus/loader.js';
export { chunkDocument, chunkDocuments, splitSentences, embeddingText, DEFAULT_CHUNK_OPTIONS, type ChunkOptions } from './chunking.js';
export { HashingEmbedder, OpenAiEmbedder, createEmbedder, tokenize, type Embedder, type EmbedderOptions } from './embeddings/index.js';
export { VectorStore, cosine, type SerializedIndex } from './store/vector-store.js';
export { Retriever, maximalMarginalRelevance, type RetrieveOptions } from './retrieval.js';
export { buildIndex, type IndexResult } from './indexer.js';
export { answerQuestion, extractiveAnswer, llmAnswer, verifyAnswer, ABSTENTION, type AnswerOptions, type FaithfulnessReport } from './answer/index.js';
export { precisionAtK, recallAtK, reciprocalRank, ndcgAtK, referenceOverlap, mean } from './eval/metrics.js';
export { parseDataset, loadDataset } from './eval/dataset.js';
export { runEvaluation, formatReport, type RunOptions } from './eval/runner.js';
export { createApp, type AppOptions } from './server.js';
