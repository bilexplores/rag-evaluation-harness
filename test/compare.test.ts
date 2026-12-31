import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCorpus } from '../src/corpus/loader.js';
import { HashingEmbedder } from '../src/embeddings/hashing.js';
import { assertEvalReport, compareReports, formatComparison, formatRegressions } from '../src/eval/compare.js';
import { loadDataset } from '../src/eval/dataset.js';
import { runEvaluation } from '../src/eval/runner.js';
import type { EvalReport } from '../src/types.js';
import { CORPUS_DIR, DATASET } from './helpers.js';

const embedder = new HashingEmbedder(512);
const documents = await loadCorpus(CORPUS_DIR);
const questions = await loadDataset(DATASET);
const atK1 = await runEvaluation({ documents, questions, embedder, k: 1 });
const atK3 = await runEvaluation({ documents, questions, embedder, k: 3 });

test('a comparison reports the change for every metric', () => {
  const comparison = compareReports(atK1, atK3);
  const precision = comparison.metrics.find((metric) => metric.key === 'precision');
  assert.ok(precision);
  assert.equal(precision.baseline, 1);
  assert.equal(precision.current, atK3.retrieval.precisionAtK);
  assert.ok(precision.delta < 0, 'three chunks are less precise than one on this corpus');
  assert.equal(comparison.metrics.length, 8);
});

test('a run compared with itself has no regressions', () => {
  const comparison = compareReports(atK3, atK3);
  assert.deepEqual(comparison.regressions, []);
  assert.ok(comparison.metrics.every((metric) => metric.delta === 0));
});

test('a drop larger than the tolerance is a regression, a smaller one is noise', () => {
  assert.equal(compareReports(atK1, atK3, 0).regressions.length, 1);
  assert.deepEqual(compareReports(atK1, atK3, 0.5).regressions, []);
});

test('reports over different question sets are refused', () => {
  const fewer: EvalReport = { ...atK3, questionCount: 1, perQuestion: atK3.perQuestion.slice(0, 1) };
  assert.throws(() => compareReports(atK3, fewer), /different questions/);
});

test('a file that is not an evaluation report is refused by name', () => {
  assert.throws(() => assertEvalReport({}, '--baseline'), /--baseline has no retrieval/);
  assert.throws(() => assertEvalReport({ retrieval: {}, answers: {}, perQuestion: [] }, '--current'), /questionCount/);
});

test('the table shows both runs, the change and a k mismatch', () => {
  const text = formatComparison(compareReports(atK1, atK3));
  assert.match(text, /baseline: k=1/);
  assert.match(text, /current:  k=3/);
  assert.match(text, /different k/);
  assert.match(text, /^metric\s+baseline\s+current\s+change/m);
  assert.match(text, /precision@k\s+1\.00\s+0\.\d\d\s+-\d\.\d\d/);
});

test('a regression line names both values', () => {
  const line = formatRegressions([{ key: 'precision', label: 'precision@k', baseline: 0.8, current: 0.5, delta: -0.3 }]);
  assert.match(line, /^precision@k fell from 0\.80 to 0\.50 \(-0\.30\)\n$/);
});
