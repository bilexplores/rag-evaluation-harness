import { splitSentences } from '../chunking.js';
import { contentWords } from '../embeddings/hashing.js';
import type { Answer, ScoredChunk } from '../types.js';

export interface SentenceVerdict {
  sentence: string;
  supported: boolean;
  /** Share of the sentence's content words that appear in the cited context. */
  coverage: number;
  reason?: string;
}

export interface FaithfulnessReport {
  /** Share of answer sentences that are supported by the context they cite. */
  faithfulness: number;
  supported: number;
  total: number;
  sentences: SentenceVerdict[];
}

const MIN_COVERAGE = 0.8;

/**
 * Check an answer against the context it was given. This is a lexical check: a sentence is
 * supported when its content words appear in the chunks it cites and every number it states
 * appears there too. It catches invented facts and invented numbers; it does not understand
 * paraphrase or negation, so a low score is a reason to look, not a verdict.
 */
export function verifyAnswer(answer: Answer, chunks: ScoredChunk[]): FaithfulnessReport {
  if (answer.abstained) {
    return { faithfulness: 1, supported: 0, total: 0, sentences: [] };
  }

  const textById = new Map(chunks.map((scored) => [scored.chunk.id, scored.chunk.text]));
  const allContext = chunks.map((scored) => scored.chunk.text).join('\n');
  const sentences = splitSentences(answer.text).filter(
    (sentence) => contentWords(sentence.text.replace(/\[\d+\]/g, ' ')).length > 0,
  );
  const verdicts: SentenceVerdict[] = sentences.map((sentence) => {
    const markers = [...sentence.text.matchAll(/\[(\d+)\]/g)].map((match) => Number(match[1]));
    const citedIds = markers
      .map((marker) => answer.citations.find((citation) => citation.marker === marker)?.chunkId)
      .filter((id): id is string => typeof id === 'string');
    const support = citedIds.length > 0 ? citedIds.map((id) => textById.get(id) ?? '').join('\n') : allContext;
    const supportWords = new Set(contentWords(support));
    const sentenceWords = contentWords(sentence.text.replace(/\[\d+\]/g, ' '));
    const missing = sentenceWords.filter((word) => !supportWords.has(word));
    const coverage = sentenceWords.length === 0 ? 1 : 1 - missing.length / sentenceWords.length;

    const numbers = sentence.text.replace(/\[\d+\]/g, ' ').match(/\d+(?:[.,]\d+)*/g) ?? [];
    const missingNumbers = numbers.filter((number) => !support.includes(number));

    const supported = coverage >= MIN_COVERAGE && missingNumbers.length === 0;
    let reason: string | undefined;
    if (!supported) {
      reason =
        missingNumbers.length > 0
          ? `number not in the cited context: ${missingNumbers.join(', ')}`
          : `words not in the cited context: ${missing.slice(0, 6).join(', ')}`;
    }
    return { sentence: sentence.text, supported, coverage, reason };
  });

  const supported = verdicts.filter((verdict) => verdict.supported).length;
  return {
    faithfulness: verdicts.length === 0 ? 1 : supported / verdicts.length,
    supported,
    total: verdicts.length,
    sentences: verdicts,
  };
}
