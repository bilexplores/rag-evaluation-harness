import { answerQuestion, type AnswerOptions } from '../answer/index.js';
import { verifyAnswer } from '../answer/verifier.js';
import { DEFAULT_CHUNK_OPTIONS, type ChunkOptions } from '../chunking.js';
import type { Embedder } from '../embeddings/embedder.js';
import { buildIndex } from '../indexer.js';
import { Retriever } from '../retrieval.js';
import type { Document, EvalQuestion, EvalReport, QuestionResult } from '../types.js';
import { mean, ndcgAtK, precisionAtK, reciprocalRank, recallAtK, referenceOverlap, round } from './metrics.js';

export interface RunOptions {
  documents: Document[];
  questions: EvalQuestion[];
  embedder: Embedder;
  k?: number;
  chunkOptions?: ChunkOptions;
  mmrLambda?: number;
  answerOptions?: AnswerOptions;
}

/**
 * Run every labelled question through the same pipeline a user would hit: retrieve, answer,
 * then score the answer against the context it cited and against the labels.
 */
export async function runEvaluation(options: RunOptions): Promise<EvalReport> {
  const k = Math.max(1, options.k ?? 3);
  const chunkOptions = {
    maxWords: options.chunkOptions?.maxWords ?? DEFAULT_CHUNK_OPTIONS.maxWords,
    overlapWords: options.chunkOptions?.overlapWords ?? DEFAULT_CHUNK_OPTIONS.overlapWords,
  };
  const { store } = await buildIndex(options.documents, options.embedder, chunkOptions);
  const retriever = new Retriever(store, options.embedder);

  const perQuestion: QuestionResult[] = [];
  for (const question of options.questions) {
    const retrieved = await retriever.retrieve(question.question, { k, mmrLambda: options.mmrLambda });
    const answer = await answerQuestion(question.question, retrieved, options.answerOptions ?? {});
    const faithfulness = verifyAnswer(answer, retrieved);

    const retrievedDocIds = retrieved.map((scored) => scored.chunk.docId);
    const citedDocIds = answer.citations.map((citation) => citation.docId);
    const citationAccuracy =
      citedDocIds.length === 0
        ? question.answerable
          ? 0
          : 1
        : citedDocIds.filter((docId) => question.relevantDocs.includes(docId)).length / citedDocIds.length;

    perQuestion.push({
      id: question.id,
      question: question.question,
      answerable: question.answerable,
      retrievedDocIds,
      retrievedChunkIds: retrieved.map((scored) => scored.chunk.id),
      answer,
      faithfulness: faithfulness.faithfulness,
      unsupportedSentences: faithfulness.sentences.filter((sentence) => !sentence.supported).map((sentence) => sentence.sentence),
      precisionAtK: precisionAtK(retrievedDocIds, question.relevantDocs, k),
      recallAtK: recallAtK(retrievedDocIds, question.relevantDocs, k),
      reciprocalRank: reciprocalRank(retrievedDocIds, question.relevantDocs),
      ndcgAtK: ndcgAtK(retrievedDocIds, question.relevantDocs, k),
      citationAccuracy,
      referenceOverlap: question.reference ? referenceOverlap(answer.text, question.reference) : question.answerable ? 0 : 1,
      abstained: answer.abstained,
      correctAbstention: question.answerable ? !answer.abstained : answer.abstained,
    });
  }

  const answerable = perQuestion.filter((result) => result.answerable);
  const retrieval = {
    precisionAtK: round(mean(answerable.map((result) => result.precisionAtK))),
    recallAtK: round(mean(answerable.map((result) => result.recallAtK))),
    mrr: round(mean(answerable.map((result) => result.reciprocalRank))),
    ndcgAtK: round(mean(answerable.map((result) => result.ndcgAtK))),
  };

  return {
    k,
    questionCount: perQuestion.length,
    config: {
      embedder: options.embedder.name,
      chunkSize: chunkOptions.maxWords,
      overlap: chunkOptions.overlapWords,
      answerProvider: perQuestion[0]?.answer.provider ?? (options.answerOptions?.provider ?? 'extractive'),
      mmrLambda: options.mmrLambda ?? null,
    },
    retrieval,
    answers: {
      faithfulness: round(mean(perQuestion.map((result) => result.faithfulness))),
      citationAccuracy: round(mean(perQuestion.map((result) => result.citationAccuracy))),
      referenceOverlap: round(mean(perQuestion.map((result) => result.referenceOverlap))),
      abstentionRate: round(perQuestion.filter((result) => result.abstained).length / perQuestion.length),
      correctAbstentionRate: round(mean(perQuestion.map((result) => (result.correctAbstention ? 1 : 0)))),
    },
    perQuestion,
  };
}

export function formatReport(report: EvalReport): string {
  const lines: string[] = [];
  lines.push(
    `Evaluated ${report.questionCount} questions with k=${report.k}, embedder=${report.config.embedder}, ` +
      `chunk=${report.config.chunkSize} words (${report.config.overlap} overlap), answerer=${report.config.answerProvider}` +
      `${report.config.mmrLambda !== null ? `, mmr=${report.config.mmrLambda}` : ''}`,
  );
  lines.push('');
  lines.push('id        P@k    R@k    RR     faith  abstained  question');
  for (const result of report.perQuestion) {
    lines.push(
      [
        result.id.padEnd(9),
        result.precisionAtK.toFixed(2).padEnd(6),
        result.recallAtK.toFixed(2).padEnd(6),
        result.reciprocalRank.toFixed(2).padEnd(6),
        result.faithfulness.toFixed(2).padEnd(6),
        String(result.abstained).padEnd(10),
        result.question.length > 60 ? `${result.question.slice(0, 57)}...` : result.question,
      ].join(' '),
    );
  }
  lines.push('');
  lines.push(`Retrieval: precision@${report.k} ${report.retrieval.precisionAtK}, recall@${report.k} ${report.retrieval.recallAtK}, MRR ${report.retrieval.mrr}, nDCG@${report.k} ${report.retrieval.ndcgAtK}`);
  lines.push(`Answers:   faithfulness ${report.answers.faithfulness}, citation accuracy ${report.answers.citationAccuracy}, reference overlap ${report.answers.referenceOverlap}`);
  lines.push(`Abstention: rate ${report.answers.abstentionRate}, correct ${report.answers.correctAbstentionRate}`);
  return lines.join('\n');
}
