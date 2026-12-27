import type { ScoredChunk, Answer } from '../types.js';
import { extractiveAnswer, type ExtractiveOptions } from './extractive.js';
import { llmAnswer, type LlmAnswerOptions } from './llm.js';

export interface AnswerOptions extends ExtractiveOptions, LlmAnswerOptions {
  provider?: 'extractive' | 'openai';
}

/** Answer from the retrieved context. Falls back to the extractive answerer when no key is set. */
export async function answerQuestion(question: string, chunks: ScoredChunk[], options: AnswerOptions = {}): Promise<Answer> {
  if ((options.provider ?? 'extractive') === 'openai') {
    const answer = await llmAnswer(question, chunks, options);
    if (answer) return answer;
  }
  return extractiveAnswer(question, chunks, options);
}

export { extractiveAnswer, ABSTENTION } from './extractive.js';
export { llmAnswer } from './llm.js';
export { verifyAnswer, type FaithfulnessReport, type SentenceVerdict } from './verifier.js';
