/** Shared types for the retrieval service and its evaluation harness. */

export interface Document {
  id: string;
  title: string;
  text: string;
  source?: string;
}

export interface Chunk {
  /** Stable across runs for the same corpus and chunking options: `${docId}#${index}`. */
  id: string;
  docId: string;
  docTitle: string;
  index: number;
  text: string;
  /** Character offsets in the source document. */
  start: number;
  end: number;
  wordCount: number;
}

export interface EmbeddedChunk extends Chunk {
  vector: number[];
}

export interface ScoredChunk {
  chunk: Chunk;
  score: number;
}

export interface Citation {
  /** 1-based marker used in the answer text, e.g. [2]. */
  marker: number;
  chunkId: string;
  docId: string;
  docTitle: string;
  snippet: string;
}

export interface Answer {
  text: string;
  citations: Citation[];
  /** True when the system decided the documents do not answer the question. */
  abstained: boolean;
  provider: string;
}

export interface EvalQuestion {
  id: string;
  question: string;
  /** Document ids that contain the answer. Empty for questions the corpus cannot answer. */
  relevantDocs: string[];
  reference?: string;
  answerable: boolean;
}

export interface QuestionResult {
  id: string;
  question: string;
  answerable: boolean;
  retrievedDocIds: string[];
  retrievedChunkIds: string[];
  answer: Answer;
  faithfulness: number;
  unsupportedSentences: string[];
  precisionAtK: number;
  recallAtK: number;
  reciprocalRank: number;
  ndcgAtK: number;
  citationAccuracy: number;
  referenceOverlap: number;
  abstained: boolean;
  correctAbstention: boolean;
}

export interface EvalReport {
  k: number;
  questionCount: number;
  config: {
    embedder: string;
    chunkSize: number;
    overlap: number;
    answerProvider: string;
    mmrLambda: number | null;
  };
  retrieval: {
    precisionAtK: number;
    recallAtK: number;
    mrr: number;
    ndcgAtK: number;
  };
  answers: {
    faithfulness: number;
    citationAccuracy: number;
    referenceOverlap: number;
    abstentionRate: number;
    correctAbstentionRate: number;
  };
  perQuestion: QuestionResult[];
}
