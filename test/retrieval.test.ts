import assert from 'node:assert/strict';
import test from 'node:test';
import { loadCorpus } from '../src/corpus/loader.js';
import { HashingEmbedder } from '../src/embeddings/hashing.js';
import { buildIndex } from '../src/indexer.js';
import { Retriever, maximalMarginalRelevance } from '../src/retrieval.js';
import { CORPUS_DIR } from './helpers.js';

const embedder = new HashingEmbedder(512);
const documents = await loadCorpus(CORPUS_DIR);
const { store } = await buildIndex(documents, embedder);
const retriever = new Retriever(store, embedder);

test('the index covers the sample corpus', () => {
  assert.equal(store.size > 0, true);
  assert.equal(new Set(store.all().map((chunk) => chunk.docId)).size, documents.length);
});

test('questions retrieve the document that answers them', async () => {
  const cases: [string, string][] = [
    ['How long do I have to submit an expense claim?', 'expenses'],
    ['How quickly must a P1 incident be acknowledged?', 'oncall'],
    ['When does the deployment freeze start?', 'deployment'],
    ['What is the hotel cap per night in Europe?', 'travel'],
    ['What is the learning budget per year?', 'onboarding'],
  ];
  for (const [question, expected] of cases) {
    const results = await retriever.retrieve(question, { k: 3 });
    assert.equal(results[0].chunk.docId, expected, question);
  }
});

test('retrieval respects k and returns scores in order', async () => {
  const results = await retriever.retrieve('expense claim receipts', { k: 2 });
  assert.equal(results.length, 2);
  assert.ok(results[0].score >= results[1].score);
});

test('k larger than the index returns everything once', async () => {
  const results = await retriever.retrieve('on-call rotation', { k: store.size + 10 });
  assert.equal(results.length, store.size);
  assert.equal(new Set(results.map((result) => result.chunk.id)).size, store.size);
});

test('maximal marginal relevance picks distinct chunks', async () => {
  const query = await embedder.embedQuery('expense claim receipts');
  const candidates = store.searchEntries(query, 6);
  const selected = maximalMarginalRelevance(candidates, 3, 0.5);
  assert.equal(selected.length, 3);
  assert.equal(new Set(selected.map((entry) => entry.chunk.id)).size, 3);
});

test('the retriever rejects a bad mmr lambda', async () => {
  await assert.rejects(() => retriever.retrieve('anything', { mmrLambda: 2 }), /between 0 and 1/);
});
