import type { EvalReport } from '../types.js';

/** Metrics that can be given a floor. All of them are "higher is better". */
export const GATE_METRICS = [
  'precision',
  'recall',
  'mrr',
  'ndcg',
  'faithfulness',
  'citation',
  'overlap',
  'correct-abstention',
] as const;

export type GateMetric = (typeof GATE_METRICS)[number];

export interface MetricFloor {
  metric: GateMetric;
  minimum: number;
}

export interface GateFailure {
  metric: GateMetric;
  minimum: number;
  actual: number;
}

/** The value a floor is checked against. Abstention is checked as "correct abstention". */
export function metricValue(report: EvalReport, metric: GateMetric): number {
  switch (metric) {
    case 'precision':
      return report.retrieval.precisionAtK;
    case 'recall':
      return report.retrieval.recallAtK;
    case 'mrr':
      return report.retrieval.mrr;
    case 'ndcg':
      return report.retrieval.ndcgAtK;
    case 'faithfulness':
      return report.answers.faithfulness;
    case 'citation':
      return report.answers.citationAccuracy;
    case 'overlap':
      return report.answers.referenceOverlap;
    case 'correct-abstention':
      return report.answers.correctAbstentionRate;
  }
}

/**
 * Parse `precision=0.6,faithfulness=1`. Unknown names and values outside 0..1 are errors rather
 * than silently ignored, because a gate that quietly checks nothing is worse than no gate.
 */
export function parseFloors(spec: string): MetricFloor[] {
  const floors: MetricFloor[] = [];
  for (const part of spec.split(',')) {
    const token = part.trim();
    if (token === '') continue;
    const separator = token.indexOf('=');
    if (separator <= 0) {
      throw new Error(`--fail-under expects metric=value pairs, not "${token}"`);
    }
    const name = token.slice(0, separator).trim();
    const metric = GATE_METRICS.find((candidate) => candidate === name);
    if (!metric) {
      throw new Error(`--fail-under does not know the metric "${name}"; use one of ${GATE_METRICS.join(', ')}`);
    }
    const minimum = Number(token.slice(separator + 1).trim());
    if (!Number.isFinite(minimum) || minimum < 0 || minimum > 1) {
      throw new Error(`--fail-under wants a number between 0 and 1 for ${metric}, not "${token}"`);
    }
    floors.push({ metric, minimum });
  }
  if (floors.length === 0) throw new Error('--fail-under needs at least one metric=value pair');
  return floors;
}

/** Every floor the report misses. An empty list means the run passed the gate. */
export function checkFloors(report: EvalReport, floors: MetricFloor[]): GateFailure[] {
  return floors
    .map((floor) => ({ metric: floor.metric, minimum: floor.minimum, actual: metricValue(report, floor.metric) }))
    .filter((failure) => failure.actual < failure.minimum - 1e-9);
}

export function formatGateFailures(failures: GateFailure[]): string {
  return failures
    .map((failure) => `${failure.metric} ${failure.actual.toFixed(2)} is below the floor ${failure.minimum.toFixed(2)}`)
    .join('\n')
    .concat('\n');
}
