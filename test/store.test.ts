import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { VectorStore, cosine } from '../src/store/vector-store.js';
import type { Chunk } from '../src/types.js';

function chunk(id: string, text: string): Chunk {
  return { id, docId: id.split('#')[0], docTitle: id, index: 0, text, start: 0, end: text.length, wordCount: 1 };
}

test('cosine handles the basics', () => {
  assert.equal(cosine([1, 0], [1, 0]), 1);
  assert.equal(cosine([1, 0], [0, 1]), 0);
  assert.equal(cosine([1, 0], [-1, 0]), -1);
  assert.equal(cosine([0, 0], [1, 1]), 0);
  assert.throws(() => cosine([1], [1, 2]));
});

test('search returns the closest chunk first', () => {
  const store = new VectorStore(2);
  store.add([chunk('a#0', 'a'), chunk('b#0', 'b'), chunk('c#0', 'c')], [
    [1, 0],
    [0.7, 0.7],
    [0, 1],
  ]);
  const results = store.search([1, 0.1], 2);
  assert.equal(results.length, 2);
  assert.equal(results[0].chunk.id, 'a#0');
  assert.ok(results[0].score > results[1].score);
  assert.equal('vector' in results[0].chunk, false);
});

test('adding a chunk with an existing id replaces it', () => {
  const store = new VectorStore(2);
  store.add([chunk('a#0', 'first')], [[1, 0]]);
  store.add([chunk('a#0', 'second')], [[0, 1]]);
  assert.equal(store.size, 1);
  assert.equal(store.all()[0].text, 'second');
});

test('wrong vector sizes are rejected', () => {
  const store = new VectorStore(3);
  assert.throws(() => store.add([chunk('a#0', 'a')], [[1, 0]]));
  assert.throws(() => store.add([chunk('a#0', 'a')], []));
});

test('an index survives a save and load', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'rag-evaluation-harness-'));
  try {
    const store = new VectorStore(2, 'test-embedder');
    store.add([chunk('a#0', 'alpha')], [[1, 0]]);
    const file = path.join(directory, 'nested', 'index.json');
    await store.save(file);
    const loaded = await VectorStore.load(file);
    assert.equal(loaded.size, 1);
    assert.equal(loaded.dimensions, 2);
    assert.equal(loaded.embedder, 'test-embedder');
    assert.deepEqual(loaded.all()[0].vector, [1, 0]);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('malformed index data is rejected with a reason', () => {
  assert.throws(() => VectorStore.fromJSON({ version: 2 }), /version 1/);
  assert.throws(() => VectorStore.fromJSON({ version: 1, dimensions: 2, chunks: [{ id: 'x', text: 'y', vector: [1] }] }), /wrong vector size/);
  assert.throws(() => VectorStore.fromJSON({ version: 1, dimensions: 2, chunks: [{}] }), /malformed chunk/);
});
