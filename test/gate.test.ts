import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCorpus } from '../src/corpus/loader.js';
import { HashingEmbedder } from '../src/embeddings/hashing.js';
import { loadDataset } from '../src/eval/dataset.js';
import { checkFloors, formatGateFailures, metricValue, parseFloors } from '../src/eval/gate.js';
import { runEvaluation } from '../src/eval/runner.js';
import { CORPUS_DIR, DATASET } from './helpers.js';

const embedder = new HashingEmbedder(512);
const documents = await loadCorpus(CORPUS_DIR);
const questions = await loadDataset(DATASET);
const report = await runEvaluation({ documents, questions, embedder, k: 3 });

test('a spec becomes floors', () => {
  assert.deepEqual(parseFloors('precision=0.55, faithfulness=1'), [
    { metric: 'precision', minimum: 0.55 },
    { metric: 'faithfulness', minimum: 1 },
  ]);
});

test('an unknown metric is an error, not a silent no-op', () => {
  assert.throws(() => parseFloors('precison=0.5'), /does not know the metric "precison"/);
});

test('a floor outside 0..1 is an error', () => {
  assert.throws(() => parseFloors('precision=90'), /between 0 and 1/);
});

test('an empty spec is an error', () => {
  assert.throws(() => parseFloors('  '), /at least one metric/);
});

test('a floor the run meets passes', () => {
  assert.deepEqual(checkFloors(report, parseFloors('precision=0.5')), []);
});

test('a floor the run misses is reported with the value it got', () => {
  const failures = checkFloors(report, parseFloors('precision=0.9,faithfulness=1'));
  assert.equal(failures.length, 1);
  assert.deepEqual(failures[0], {
    metric: 'precision',
    minimum: 0.9,
    actual: report.retrieval.precisionAtK,
  });
});

test('a failure reads as a sentence with both numbers', () => {
  const line = formatGateFailures([{ metric: 'precision', minimum: 0.9, actual: 0.61 }]);
  assert.match(line, /^precision 0\.61 is below the floor 0\.90\n$/);
});

test('the abstention floor checks correct abstention, not the abstention rate', () => {
  assert.equal(metricValue(report, 'correct-abstention'), report.answers.correctAbstentionRate);
});
