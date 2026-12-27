import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCorpus } from '../src/corpus/loader.js';
import { HashingEmbedder } from '../src/embeddings/hashing.js';
import { loadDataset } from '../src/eval/dataset.js';
import { formatReport, runEvaluation } from '../src/eval/runner.js';
import { CORPUS_DIR, DATASET } from './helpers.js';

const documents = await loadCorpus(CORPUS_DIR);
const questions = await loadDataset(DATASET);

test('the sample corpus and dataset load', () => {
  assert.equal(documents.length, 6);
  assert.equal(questions.length, 12);
  assert.equal(questions.filter((question) => !question.answerable).length, 1);
});

test('the harness reports retrieval and answer numbers', async () => {
  const report = await runEvaluation({ documents, questions, embedder: new HashingEmbedder(512), k: 3 });
  assert.equal(report.questionCount, 12);
  assert.equal(report.k, 3);
  assert.equal(report.config.chunkSize, 110);
  assert.ok(report.retrieval.recallAtK >= 0.9, `recall ${report.retrieval.recallAtK}`);
  assert.ok(report.retrieval.mrr >= 0.9, `mrr ${report.retrieval.mrr}`);
  assert.ok(report.retrieval.precisionAtK > 0.4, `precision ${report.retrieval.precisionAtK}`);
  assert.ok(report.answers.faithfulness >= 0.9, `faithfulness ${report.answers.faithfulness}`);
  assert.ok(report.answers.citationAccuracy >= 0.9, `citation accuracy ${report.answers.citationAccuracy}`);
  assert.ok(report.answers.referenceOverlap >= 0.8, `reference overlap ${report.answers.referenceOverlap}`);
  assert.equal(report.answers.correctAbstentionRate, 1);
});

test('the unanswerable question is declined, not guessed', async () => {
  const report = await runEvaluation({ documents, questions, embedder: new HashingEmbedder(512), k: 3 });
  const unanswerable = report.perQuestion.find((result) => result.id === 'q12');
  assert.ok(unanswerable);
  assert.equal(unanswerable.abstained, true);
  assert.equal(unanswerable.correctAbstention, true);
  assert.deepEqual(unanswerable.answer.citations, []);
});

test('a smaller k is more precise', async () => {
  const k1 = await runEvaluation({ documents, questions, embedder: new HashingEmbedder(512), k: 1 });
  const k3 = await runEvaluation({ documents, questions, embedder: new HashingEmbedder(512), k: 3 });
  assert.equal(k1.retrieval.precisionAtK, 1);
  assert.ok(k1.retrieval.precisionAtK > k3.retrieval.precisionAtK);
});

test('every answerable question gets a citation from a labelled document', async () => {
  const report = await runEvaluation({ documents, questions, embedder: new HashingEmbedder(512), k: 3 });
  for (const result of report.perQuestion.filter((entry) => entry.answerable)) {
    assert.ok(result.answer.citations.length > 0, `${result.id} has no citation`);
    const question = questions.find((entry) => entry.id === result.id);
    assert.ok(question);
    for (const citation of result.answer.citations) {
      assert.ok(question.relevantDocs.includes(citation.docId), `${result.id} cites ${citation.docId}`);
    }
  }
});

test('the report prints as a table with the aggregate numbers', async () => {
  const report = await runEvaluation({ documents, questions, embedder: new HashingEmbedder(512), k: 3 });
  const text = formatReport(report);
  assert.match(text, /Retrieval: precision@3/);
  assert.match(text, /Answers: {3}faithfulness/);
  assert.match(text, /q01/);
});
