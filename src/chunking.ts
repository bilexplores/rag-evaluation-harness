import type { Chunk, Document } from './types.js';

export interface ChunkOptions {
  /** Soft limit on words per chunk. A single long sentence may exceed it. */
  maxWords?: number;
  /** Words of context repeated at the start of the next chunk. */
  overlapWords?: number;
}

export const DEFAULT_CHUNK_OPTIONS: Required<ChunkOptions> = { maxWords: 110, overlapWords: 20 };

interface Sentence {
  text: string;
  start: number;
  end: number;
}

function wordCount(text: string): number {
  const words = text.split(/\s+/).filter(Boolean);
  return words.length;
}

/** Split text into sentences, keeping character offsets so chunks can quote exactly. */
export function splitSentences(text: string): Sentence[] {
  const sentences: Sentence[] = [];
  const pattern = /[^.!?\n]+(?:[.!?]+["')\]]*)?/g;
  let match: RegExpExecArray | null;
  while ((match = pattern.exec(text)) !== null) {
    const raw = match[0];
    const trimmed = raw.trim();
    if (!trimmed) continue;
    const leading = raw.length - raw.trimStart().length;
    sentences.push({ text: trimmed, start: match.index + leading, end: match.index + raw.length });
  }
  return sentences;
}

/**
 * Split one document into overlapping chunks of whole sentences.
 * Chunk ids are `${docId}#${index}`, which stays stable for a given document and chunking.
 */
export function chunkDocument(document: Document, options: ChunkOptions = {}): Chunk[] {
  const maxWords = Math.max(20, options.maxWords ?? DEFAULT_CHUNK_OPTIONS.maxWords);
  const overlapWords = Math.max(0, Math.min(options.overlapWords ?? DEFAULT_CHUNK_OPTIONS.overlapWords, maxWords - 1));

  const sentences = splitSentences(document.text);
  const chunks: Chunk[] = [];
  let current: Sentence[] = [];
  let words = 0;

  const flush = (): void => {
    if (current.length === 0) return;
    const start = current[0].start;
    const end = current[current.length - 1].end;
    const index = chunks.length;
    chunks.push({
      id: `${document.id}#${index}`,
      docId: document.id,
      docTitle: document.title,
      index,
      text: document.text.slice(start, end).trim(),
      start,
      end,
      wordCount: words,
    });

    const overlap: Sentence[] = [];
    let overlapCount = 0;
    for (let i = current.length - 1; i >= 0 && overlapCount < overlapWords; i--) {
      const sentenceWords = wordCount(current[i].text);
      if (overlap.length > 0 && overlapCount + sentenceWords > overlapWords) break;
      overlap.unshift(current[i]);
      overlapCount += sentenceWords;
    }
    current = overlap;
    words = overlapCount;
  };

  for (const sentence of sentences) {
    const sentenceWords = wordCount(sentence.text);
    if (words > 0 && words + sentenceWords > maxWords) {
      flush();
    }
    current.push(sentence);
    words += sentenceWords;
  }
  if (current.length > 0 && words > 0) {
    // Flush the tail, but only if it adds something beyond the overlap carried in.
    const start = current[0].start;
    const end = current[current.length - 1].end;
    const alreadyCovered = chunks.length > 0 && chunks[chunks.length - 1].end >= end;
    if (!alreadyCovered) {
      const index = chunks.length;
      chunks.push({
        id: `${document.id}#${index}`,
        docId: document.id,
        docTitle: document.title,
        index,
        text: document.text.slice(start, end).trim(),
        start,
        end,
        wordCount: words,
      });
    }
  }
  return chunks;
}

/**
 * Chunk ids are built from the document id, so two documents that share one would be
 * indistinguishable in the results and in a citation. Fail loudly instead of storing both.
 */
export function assertUniqueDocumentIds(documents: Document[]): void {
  const seen = new Set<string>();
  for (const document of documents) {
    if (seen.has(document.id)) {
      throw new Error(
        `duplicate document id "${document.id}": chunk ids are built from it, so two documents with the same id cannot be told apart in the results`,
      );
    }
    seen.add(document.id);
  }
}

export function chunkDocuments(documents: Document[], options: ChunkOptions = {}): Chunk[] {
  assertUniqueDocumentIds(documents);
  return documents.flatMap((document) => chunkDocument(document, options));
}

/** Text that is embedded for a chunk. The document title is included to keep context. */
export function embeddingText(chunk: Chunk): string {
  return `${chunk.docTitle}\n${chunk.text}`;
}
