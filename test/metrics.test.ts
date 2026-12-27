import assert from 'node:assert/strict';
import test from 'node:test';
import { mean, ndcgAtK, precisionAtK, recallAtK, reciprocalRank, referenceOverlap } from '../src/eval/metrics.js';

test('precision counts hits in the top k', () => {
  assert.equal(precisionAtK(['a', 'b', 'c'], ['a'], 3), 1 / 3);
  assert.equal(precisionAtK(['a', 'a', 'b'], ['a'], 3), 2 / 3);
  assert.equal(precisionAtK([], ['a'], 3), 0);
  assert.equal(precisionAtK(['a'], ['a'], 5), 1);
});

test('recall counts relevant documents found', () => {
  assert.equal(recallAtK(['a', 'b'], ['a', 'b'], 2), 1);
  assert.equal(recallAtK(['a', 'c'], ['a', 'b'], 2), 0.5);
  assert.equal(recallAtK(['a'], [], 2), 0);
});

test('reciprocal rank uses the first relevant result', () => {
  assert.equal(reciprocalRank(['a', 'b'], ['b']), 0.5);
  assert.equal(reciprocalRank(['x', 'y'], ['b']), 0);
  assert.equal(reciprocalRank(['a'], ['a']), 1);
});

test('ndcg is 1 for a perfect ranking and lower otherwise', () => {
  assert.equal(ndcgAtK(['a', 'b'], ['a', 'b'], 2), 1);
  assert.equal(ndcgAtK(['a', 'a', 'b'], ['a'], 3), 1);
  const imperfect = ndcgAtK(['x', 'a'], ['a'], 2);
  assert.ok(imperfect > 0 && imperfect < 1);
  assert.equal(ndcgAtK(['x'], ['a'], 1), 0);
});

test('mean and reference overlap', () => {
  assert.equal(mean([1, 0.5, 0]), 0.5);
  assert.equal(mean([]), 0);
  // Seven content words in the reference, six of them in the answer.
  assert.ok(Math.abs(referenceOverlap('submit an expense claim within 30 days', 'Submit an expense claim within 30 days of the purchase.') - 6 / 7) < 1e-9);
  assert.equal(referenceOverlap('something else entirely', 'Submit an expense claim within 30 days.'), 0);
});
