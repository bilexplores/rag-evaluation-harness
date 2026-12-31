import type { EvalReport } from '../types.js';

/** The numbers worth comparing between two runs. All of them are "higher is better". */
export const COMPARED_METRICS: { key: string; label: string; read: (report: EvalReport) => number }[] = [
  { key: 'precision', label: 'precision@k', read: (report) => report.retrieval.precisionAtK },
  { key: 'recall', label: 'recall@k', read: (report) => report.retrieval.recallAtK },
  { key: 'mrr', label: 'mrr', read: (report) => report.retrieval.mrr },
  { key: 'ndcg', label: 'ndcg@k', read: (report) => report.retrieval.ndcgAtK },
  { key: 'faithfulness', label: 'faithfulness', read: (report) => report.answers.faithfulness },
  { key: 'citation', label: 'citation accuracy', read: (report) => report.answers.citationAccuracy },
  { key: 'overlap', label: 'reference overlap', read: (report) => report.answers.referenceOverlap },
  { key: 'correct-abstention', label: 'correct abstention', read: (report) => report.answers.correctAbstentionRate },
];

export interface MetricComparison {
  key: string;
  label: string;
  baseline: number;
  current: number;
  delta: number;
}

export interface Comparison {
  baseline: EvalReport;
  current: EvalReport;
  metrics: MetricComparison[];
  /** Metrics that fell by more than the tolerance. */
  regressions: MetricComparison[];
}

/** Reject a file that is not an evaluation report, so a typo does not look like a comparison. */
export function assertEvalReport(value: unknown, name: string): EvalReport {
  if (typeof value !== 'object' || value === null) throw new Error(`${name} is not an evaluation report object`);
  const candidate = value as Partial<EvalReport>;
  for (const field of ['retrieval', 'answers', 'perQuestion'] as const) {
    if (typeof candidate[field] !== 'object' || candidate[field] === null) {
      throw new Error(`${name} has no ${field}; run eval --json <file> to produce one`);
    }
  }
  if (typeof candidate.questionCount !== 'number' || !Array.isArray(candidate.perQuestion)) {
    throw new Error(`${name} has no questionCount or perQuestion list; run eval --json <file> to produce one`);
  }
  return candidate as EvalReport;
}

function questionIds(report: EvalReport): string[] {
  return report.perQuestion.map((result) => result.id).sort();
}

/**
 * Compare two runs of the same labelled questions. Reports over different question sets are
 * refused: the numbers would move for a reason that has nothing to do with the change.
 */
export function compareReports(baseline: EvalReport, current: EvalReport, tolerance = 0): Comparison {
  const before = questionIds(baseline);
  const after = questionIds(current);
  if (before.length !== after.length || before.some((id, index) => id !== after[index])) {
    throw new Error(
      `the reports answer different questions (${baseline.questionCount} vs ${current.questionCount}), so their numbers are not comparable`,
    );
  }

  const metrics = COMPARED_METRICS.map(({ key, label, read }) => {
    const baselineValue = read(baseline);
    const currentValue = read(current);
    return { key, label, baseline: baselineValue, current: currentValue, delta: Number((currentValue - baselineValue).toFixed(4)) };
  });

  const regressions = metrics.filter((metric) => metric.delta < -Math.abs(tolerance));
  return { baseline, current, metrics, regressions };
}

function signed(value: number): string {
  if (value === 0) return '0.00';
  return `${value > 0 ? '+' : ''}${value.toFixed(2)}`;
}

export function formatComparison(comparison: Comparison, tolerance = 0): string {
  const { baseline, current } = comparison;
  const config = (report: EvalReport): string =>
    `k=${report.k} chunk=${report.config.chunkSize}${report.config.mmrLambda === null ? '' : ` mmr=${report.config.mmrLambda}`}`;
  const lines: string[] = [];
  lines.push(`baseline: ${config(baseline)}`);
  lines.push(`current:  ${config(current)}`);
  if (baseline.k !== current.k) lines.push('note: the two runs used different k, so the k-dependent numbers are not like for like');
  lines.push('');
  lines.push('metric               baseline  current   change');
  for (const metric of comparison.metrics) {
    lines.push(
      [
        metric.label.padEnd(20),
        metric.baseline.toFixed(2).padEnd(9),
        metric.current.toFixed(2).padEnd(9),
        signed(metric.delta),
      ].join(' '),
    );
  }
  if (tolerance > 0) lines.push('', `drops of ${tolerance} or less are treated as noise`);
  return lines.join('\n');
}

export function formatRegressions(regressions: MetricComparison[]): string {
  return regressions
    .map((metric) => `${metric.label} fell from ${metric.baseline.toFixed(2)} to ${metric.current.toFixed(2)} (${signed(metric.delta)})`)
    .join('\n')
    .concat('\n');
}
