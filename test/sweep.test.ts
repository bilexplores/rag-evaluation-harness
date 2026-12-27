import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCorpus } from '../src/corpus/loader.js';
import { HashingEmbedder } from '../src/embeddings/hashing.js';
import { loadDataset } from '../src/eval/dataset.js';
import { runEvaluation } from '../src/eval/runner.js';
import { formatSweep, runSweep } from '../src/eval/sweep.js';
import { CORPUS_DIR, DATASET } from './helpers.js';

const embedder = new HashingEmbedder(512);
const documents = await loadCorpus(CORPUS_DIR);
const questions = await loadDataset(DATASET);

test('a sweep evaluates every combination once', async () => {
  const rows = await runSweep({
    documents,
    questions,
    embedder,
    ks: [1, 3],
    mmrLambdas: [null, 0.6],
    chunkWordSizes: [110, 60],
  });
  assert.equal(rows.length, 8);
  assert.equal(new Set(rows.map((row) => `${row.k}|${row.mmrLambda}|${row.chunkWords}`)).size, 8);
  assert.ok(rows.every((row) => row.report.questionCount === questions.length));
});

test('a single-configuration sweep matches a plain evaluation', async () => {
  const rows = await runSweep({ documents, questions, embedder, ks: [3], mmrLambdas: [null], chunkWordSizes: [110] });
  const single = await runEvaluation({ documents, questions, embedder, k: 3 });
  assert.deepEqual(rows[0].report.retrieval, single.retrieval);
  assert.deepEqual(rows[0].report.answers, single.answers);
});

test('the sweep shows the precision ceiling of a single chunk', async () => {
  const rows = await runSweep({ documents, questions, embedder, ks: [1, 3] });
  const one = rows.find((row) => row.k === 1);
  const three = rows.find((row) => row.k === 3);
  assert.equal(one?.report.retrieval.precisionAtK, 1);
  assert.ok((three?.report.retrieval.precisionAtK ?? 1) < 1);
});

test('the table has a header and one line per configuration', async () => {
  const rows = await runSweep({ documents, questions, embedder, ks: [1, 3] });
  const lines = formatSweep(rows).trimEnd().split('\n');
  assert.equal(lines.length, 3 + rows.length);
  assert.match(lines[0], /^2 configurations over 12 questions/);
  assert.match(lines[2], /^k\s+mmr\s+chunk\s+P@k/);
});

test('a missing MMR value is printed as plain similarity', async () => {
  const rows = await runSweep({ documents, questions, embedder, ks: [3] });
  assert.match(formatSweep(rows).split('\n')[3], /^3\s+-\s+110/);
});
