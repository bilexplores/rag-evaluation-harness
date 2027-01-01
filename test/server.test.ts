import assert from 'node:assert/strict';
import test from 'node:test';
import { mkdtemp, rm } from 'node:fs/promises';
import type { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { HashingEmbedder } from '../src/embeddings/hashing.js';
import { buildIndex } from '../src/indexer.js';
import { createApp } from '../src/server.js';
import { VectorStore } from '../src/store/vector-store.js';
import { SAMPLE_DOCS } from './helpers.js';

const embedder = new HashingEmbedder(256);
const { store } = await buildIndex(SAMPLE_DOCS, embedder);

async function withServer(run: (base: string) => Promise<void>): Promise<void> {
  const server = createApp({ store, embedder });
  await new Promise<void>((resolve) => server.listen(0, resolve));
  const { port } = server.address() as AddressInfo;
  try {
    await run(`http://127.0.0.1:${port}`);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

test('health reports the index size', async () => {
  await withServer(async (base) => {
    const response = await fetch(`${base}/health`);
    assert.equal(response.status, 200);
    const body = (await response.json()) as { status: string; chunks: number; dimensions: number };
    assert.equal(body.status, 'ok');
    assert.ok(body.chunks > 0);
    assert.equal(body.dimensions, 256);
  });
});

test('query answers from the retrieved chunk and cites it', async () => {
  await withServer(async (base) => {
    const response = await fetch(`${base}/query`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ question: 'Who approves invoices?' }),
    });
    assert.equal(response.status, 200);
    const body = (await response.json()) as {
      answer: string;
      citations: { docId: string }[];
      retrieved: { docId: string }[];
      faithfulness: number;
    };
    assert.match(body.answer, /finance director/i);
    assert.equal(body.citations[0].docId, 'beta');
    assert.equal(body.retrieved[0].docId, 'beta');
    assert.equal(body.faithfulness, 1);
  });
});

test('ingest adds documents to the running index', async () => {
  await withServer(async (base) => {
    const before = (await (await fetch(`${base}/health`)).json()) as { chunks: number };
    const response = await fetch(`${base}/ingest`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        documents: [{ id: 'gamma', title: 'Gamma handbook', text: 'Gamma runs the Friday demo. The demo starts at 15:00.' }],
      }),
    });
    assert.equal(response.status, 200);
    const body = (await response.json()) as { chunks: number; totalChunks: number; persisted: boolean };
    assert.ok(body.chunks > 0);
    assert.equal(body.persisted, false, 'no persist callback was configured, so the response must say so');
    const after = (await (await fetch(`${base}/health`)).json()) as { chunks: number };
    assert.equal(after.chunks, before.chunks + body.chunks);
  });
});

test('bad requests get a clear error', async () => {
  await withServer(async (base) => {
    const missingQuestion = await fetch(`${base}/query`, { method: 'POST', body: '{}' });
    assert.equal(missingQuestion.status, 400);

    const badJson = await fetch(`${base}/query`, { method: 'POST', body: 'not json' });
    assert.equal(badJson.status, 400);

    const noDocuments = await fetch(`${base}/ingest`, { method: 'POST', body: '{}' });
    assert.equal(noDocuments.status, 400);

    const notFound = await fetch(`${base}/nope`);
    assert.equal(notFound.status, 404);
  });
});

test('ingest writes the index back when a persist callback is given', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'rag-evaluation-harness-persist-'));
  const index = path.join(directory, 'index.json');
  try {
    const { store: built } = await buildIndex(SAMPLE_DOCS, embedder);
    await built.save(index);
    const persistedStore = await VectorStore.load(index);
    const before = persistedStore.size;

    const server = createApp({ store: persistedStore, embedder, persistIndex: () => persistedStore.save(index) });
    await new Promise<void>((resolve) => server.listen(0, resolve));
    const { port } = server.address() as AddressInfo;
    try {
      const response = await fetch(`http://127.0.0.1:${port}/ingest`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          documents: [{ id: 'delta', title: 'Delta handbook', text: 'Delta owns the release checklist.' }],
        }),
      });
      assert.equal(response.status, 200);
      const body = (await response.json()) as { chunks: number; persisted: boolean };
      assert.equal(body.persisted, true);

      const reloaded = await VectorStore.load(index);
      assert.equal(reloaded.size, before + body.chunks);
      assert.ok(reloaded.toJSON().chunks.some((chunk) => chunk.docId === 'delta'));
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('a failed write is reported instead of claiming the ingest was saved', async () => {
  const server = createApp({
    store,
    embedder,
    persistIndex: async () => {
      throw new Error('disk is full');
    },
  });
  await new Promise<void>((resolve) => server.listen(0, resolve));
  const { port } = server.address() as AddressInfo;
  try {
    const response = await fetch(`http://127.0.0.1:${port}/ingest`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ documents: [{ id: 'epsilon', title: 'Epsilon', text: 'Epsilon is a test document.' }] }),
    });
    assert.equal(response.status, 500);
    const body = (await response.json()) as { error: string };
    assert.match(body.error, /could not be written: disk is full/);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

test('an ingest with two documents sharing an id is a 400, not a silent duplicate', async () => {
  await withServer(async (base) => {
    const response = await fetch(`${base}/ingest`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        documents: [
          { id: 'same', title: 'First', text: 'The first document.' },
          { id: 'same', title: 'Second', text: 'The second document.' },
        ],
      }),
    });
    assert.equal(response.status, 400);
    const body = (await response.json()) as { error: string };
    assert.match(body.error, /duplicate document id "same"/);
  });
});
