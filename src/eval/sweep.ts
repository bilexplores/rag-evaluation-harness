import type { AnswerOptions } from '../answer/index.js';
import type { Embedder } from '../embeddings/embedder.js';
import type { Document, EvalQuestion, EvalReport } from '../types.js';
import { runEvaluation } from './runner.js';

export interface SweepOptions {
  documents: Document[];
  questions: EvalQuestion[];
  embedder: Embedder;
  /** Values of k to compare. */
  ks?: number[];
  /** MMR lambdas to compare; null means plain cosine similarity. */
  mmrLambdas?: (number | null)[];
  /** Chunk sizes in words to compare. */
  chunkWordSizes?: number[];
  /** Words of overlap between chunks, held fixed across the sweep. */
  overlapWords?: number;
  answerOptions?: AnswerOptions;
}

export interface SweepRow {
  k: number;
  mmrLambda: number | null;
  chunkWords: number;
  report: EvalReport;
}

/**
 * Run the evaluation once per configuration, so a change can be judged against the
 * alternatives instead of in isolation. Each configuration rebuilds the index, because the
 * chunk size is one of the axes and a stale index would silently compare the wrong thing.
 */
export async function runSweep(options: SweepOptions): Promise<SweepRow[]> {
  const ks = options.ks && options.ks.length > 0 ? options.ks : [1, 3, 5];
  const mmrLambdas = options.mmrLambdas && options.mmrLambdas.length > 0 ? options.mmrLambdas : [null];
  const chunkWordSizes =
    options.chunkWordSizes && options.chunkWordSizes.length > 0 ? options.chunkWordSizes : [110];

  const rows: SweepRow[] = [];
  for (const chunkWords of chunkWordSizes) {
    for (const k of ks) {
      for (const mmrLambda of mmrLambdas) {
        const report = await runEvaluation({
          documents: options.documents,
          questions: options.questions,
          embedder: options.embedder,
          k,
          mmrLambda: mmrLambda ?? undefined,
          chunkOptions: { maxWords: chunkWords, overlapWords: options.overlapWords },
          answerOptions: options.answerOptions,
        });
        rows.push({ k, mmrLambda, chunkWords, report });
      }
    }
  }
  return rows;
}

function cell(value: number): string {
  return value.toFixed(2);
}

/** One line per configuration, with the metrics that move when the configuration changes. */
export function formatSweep(rows: SweepRow[]): string {
  const header = [
    'k'.padEnd(4),
    'mmr'.padEnd(6),
    'chunk'.padEnd(7),
    'P@k'.padEnd(6),
    'R@k'.padEnd(6),
    'MRR'.padEnd(6),
    'nDCG'.padEnd(6),
    'faith'.padEnd(6),
    'cite'.padEnd(6),
    'overlap'.padEnd(8),
    'abstain',
  ].join(' ');

  const lines = rows.map((row) =>
    [
      String(row.k).padEnd(4),
      (row.mmrLambda === null ? '-' : row.mmrLambda.toFixed(2)).padEnd(6),
      String(row.chunkWords).padEnd(7),
      cell(row.report.retrieval.precisionAtK).padEnd(6),
      cell(row.report.retrieval.recallAtK).padEnd(6),
      cell(row.report.retrieval.mrr).padEnd(6),
      cell(row.report.retrieval.ndcgAtK).padEnd(6),
      cell(row.report.answers.faithfulness).padEnd(6),
      cell(row.report.answers.citationAccuracy).padEnd(6),
      cell(row.report.answers.referenceOverlap).padEnd(8),
      cell(row.report.answers.correctAbstentionRate),
    ].join(' '),
  );

  return [
    `${rows.length} configurations over ${rows[0]?.report.questionCount ?? 0} questions, embedder=${rows[0]?.report.config.embedder ?? 'unknown'}`,
    '',
    header,
    ...lines,
  ].join('\n');
}
