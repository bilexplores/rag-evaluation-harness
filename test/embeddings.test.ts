import assert from 'node:assert/strict';
import test from 'node:test';
import { cosine } from '../src/store/vector-store.js';
import { HashingEmbedder, contentWords, tokenize } from '../src/embeddings/hashing.js';

const embedder = new HashingEmbedder(256);

test('the same text always gives the same vector', async () => {
  const first = await embedder.embedQuery('expense claim within thirty days');
  const second = await embedder.embedQuery('expense claim within thirty days');
  assert.deepEqual(first, second);
  assert.equal(first.length, 256);
});

test('vectors are normalised', async () => {
  const vector = await embedder.embedQuery('hotel cap in Europe');
  const norm = Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0));
  assert.ok(Math.abs(norm - 1) < 1e-9);
});

test('related text scores higher than unrelated text', async () => {
  const query = await embedder.embedQuery('How long do I have to submit an expense claim?');
  const relevant = await embedder.embedQuery('Submit an expense claim within 30 days of the purchase.');
  const unrelated = await embedder.embedQuery('The on-call rotation changes every Monday at 10:00.');
  assert.ok(cosine(query, relevant) > cosine(query, unrelated));
  assert.ok(cosine(query, relevant) > 0.3);
});

test('simple suffixes are normalised away', () => {
  assert.deepEqual(contentWords('approves expenses'), contentWords('approve expense'));
  assert.ok(tokenize('Claims').includes('claim'));
});

test('stopwords alone still produce a usable vector', async () => {
  const vector = await embedder.embedQuery('what is it');
  assert.equal(vector.length, 256);
  assert.ok(vector.some((value) => value !== 0));
});

test('the embedder rejects silly dimensions', () => {
  assert.throws(() => new HashingEmbedder(8));
});
