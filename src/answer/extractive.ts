import { splitSentences } from '../chunking.js';
import { contentWords } from '../embeddings/hashing.js';
import type { Answer, Citation, ScoredChunk } from '../types.js';

export interface ExtractiveOptions {
  maxSentences?: number;
  /** Share of the question's weighted words a sentence must contain to be used. */
  minCoverage?: number;
}

const ABSTENTION = 'The provided documents do not answer this question.';

function abstain(provider: string): Answer {
  return { text: ABSTENTION, citations: [], abstained: true, provider };
}

interface Candidate {
  text: string;
  chunkIndex: number;
  position: number;
  order: number;
  score: number;
  coverage: number;
}

/**
 * Build an answer out of sentences that already exist in the retrieved chunks, with a citation
 * for each sentence. Nothing is generated, so the answer cannot contain a claim that is not in
 * the context; when no sentence covers the question, it says so instead of guessing.
 */
export function extractiveAnswer(question: string, chunks: ScoredChunk[], options: ExtractiveOptions = {}): Answer {
  const maxSentences = Math.max(1, options.maxSentences ?? 3);
  const minCoverage = options.minCoverage ?? 0.5;
  const queryTokens = [...new Set(contentWords(question))];
  if (chunks.length === 0 || queryTokens.length === 0) return abstain('extractive');

  const sentenceLists: string[][] = [];
  const chunkWordSets: Set<string>[] = [];
  chunks.forEach((scored) => {
    const sentences = splitSentences(scored.chunk.text).map((sentence) => sentence.text);
    sentenceLists.push(sentences);
    chunkWordSets.push(new Set(contentWords(scored.chunk.text)));
  });

  const idf = new Map<string, number>();
  for (const token of queryTokens) {
    const documentFrequency = chunkWordSets.filter((words) => words.has(token)).length;
    idf.set(token, Math.log(1 + (chunks.length + 1) / (documentFrequency + 1)));
  }
  // Words the retrieved context never uses cannot be matched by any sentence, so they are left
  // out of the score. A question whose words appear nowhere in the context is not answerable
  // from it, and the answerer says so.
  const usableTokens = queryTokens.filter((token) => chunkWordSets.some((words) => words.has(token)));
  if (usableTokens.length === 0) return abstain('extractive');
  const totalWeight = usableTokens.reduce((sum, token) => sum + (idf.get(token) ?? 0), 0);

  const candidates: Candidate[] = [];
  const seenSentences = new Set<string>();
  let order = 0;
  chunks.forEach((scored, chunkIndex) => {
    sentenceLists[chunkIndex].forEach((text, position) => {
      const key = text.replace(/\s+/g, ' ').toLowerCase();
      // Overlapping chunks repeat sentences; keep the first (highest-ranked) copy only.
      if (seenSentences.has(key)) return;
      seenSentences.add(key);
      const words = new Set(contentWords(text));
      let matched = 0;
      for (const token of usableTokens) {
        if (words.has(token)) matched += idf.get(token) ?? 0;
      }
      const coverage = totalWeight > 0 ? matched / totalWeight : 0;
      candidates.push({
        text,
        chunkIndex,
        position,
        order: order++,
        score: coverage + 0.15 * Math.max(0, scored.score),
        coverage,
      });
    });
  });

  const chosen = candidates
    .filter((candidate) => candidate.coverage >= minCoverage)
    .sort((a, b) => b.score - a.score)
    .slice(0, maxSentences)
    .sort((a, b) => a.order - b.order);

  if (chosen.length === 0) return abstain('extractive');

  // If a chosen sentence names the topic but carries no number, the sentence after it usually
  // holds the deadline or amount the question asked for. Pull it in when there is room.
  const chosenKeys = new Set(chosen.map((candidate) => `${candidate.chunkIndex}:${candidate.position}`));
  const expanded = [...chosen];
  for (const candidate of chosen) {
    if (expanded.length >= maxSentences) break;
    if (/\d/.test(candidate.text)) continue;
    const nextText = sentenceLists[candidate.chunkIndex][candidate.position + 1];
    const nextKey = `${candidate.chunkIndex}:${candidate.position + 1}`;
    if (!nextText || chosenKeys.has(nextKey) || !/\d/.test(nextText)) continue;
    chosenKeys.add(nextKey);
    expanded.push({ ...candidate, text: nextText, position: candidate.position + 1, order: candidate.order + 0.5 });
  }
  expanded.sort((a, b) => a.order - b.order);

  const citations: Citation[] = [];
  const markerForChunk = new Map<string, number>();
  const parts: string[] = [];
  for (const candidate of expanded) {
    const scored = chunks[candidate.chunkIndex];
    let marker = markerForChunk.get(scored.chunk.id);
    if (marker === undefined) {
      marker = citations.length + 1;
      markerForChunk.set(scored.chunk.id, marker);
      citations.push({
        marker,
        chunkId: scored.chunk.id,
        docId: scored.chunk.docId,
        docTitle: scored.chunk.docTitle,
        snippet: scored.chunk.text.slice(0, 180),
      });
    }
    parts.push(`${candidate.text} [${marker}]`);
  }

  return { text: parts.join(' '), citations, abstained: false, provider: 'extractive' };
}

export { ABSTENTION };
