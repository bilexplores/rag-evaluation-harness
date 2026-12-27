import assert from 'node:assert/strict';
import test from 'node:test';
import type { AddressInfo } from 'node:net';
import { HashingEmbedder } from '../src/embeddings/hashing.js';
import { buildIndex } from '../src/indexer.js';
import { createApp } from '../src/server.js';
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
    const body = (await response.json()) as { chunks: number; totalChunks: number };
    assert.ok(body.chunks > 0);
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
