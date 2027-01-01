import { createServer, type IncomingMessage, type Server } from 'node:http';
import { answerQuestion } from './answer/index.js';
import { verifyAnswer } from './answer/verifier.js';
import { chunkDocuments, embeddingText, type ChunkOptions } from './chunking.js';
import type { Embedder } from './embeddings/embedder.js';
import { Retriever } from './retrieval.js';
import type { VectorStore } from './store/vector-store.js';
import type { Document } from './types.js';

export interface AppOptions {
  store: VectorStore;
  embedder: Embedder;
  chunkOptions?: ChunkOptions;
  /** Default number of chunks to retrieve. */
  k?: number;
  /**
   * Called after a successful POST /ingest so the caller can write the index back. Without it
   * ingested documents live only in memory and are lost on restart, which is why the response
   * reports whether they were persisted.
   */
  persistIndex?: () => Promise<void>;
}

const MAX_BODY_BYTES = 1_000_000;

class HttpError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

async function readJson(request: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of request) {
    const buffer = Buffer.from(chunk as Buffer);
    size += buffer.length;
    if (size > MAX_BODY_BYTES) throw new HttpError(413, 'request body is too large');
    chunks.push(buffer);
  }
  if (chunks.length === 0) return {};
  const text = Buffer.concat(chunks).toString('utf8');
  let parsed: unknown;
  try {
    parsed = JSON.parse(text);
  } catch {
    throw new HttpError(400, 'body must be valid JSON');
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) {
    throw new HttpError(400, 'body must be a JSON object');
  }
  return parsed as Record<string, unknown>;
}

function isDocument(value: unknown): value is Document {
  if (typeof value !== 'object' || value === null) return false;
  const candidate = value as Partial<Document>;
  return typeof candidate.id === 'string' && typeof candidate.text === 'string' && typeof candidate.title === 'string';
}

/**
 * HTTP surface: POST /query, POST /ingest, GET /health. Node's http module only, so the
 * service has no framework and no dependency.
 */
export function createApp(options: AppOptions): Server {
  const retriever = new Retriever(options.store, options.embedder);
  const defaultK = options.k ?? 3;

  return createServer(async (request, response) => {
    const send = (status: number, body: unknown): void => {
      response.writeHead(status, { 'content-type': 'application/json; charset=utf-8' });
      response.end(`${JSON.stringify(body)}\n`);
    };

    try {
      const url = new URL(request.url ?? '/', 'http://localhost');

      if (request.method === 'GET' && url.pathname === '/health') {
        send(200, { status: 'ok', chunks: options.store.size, dimensions: options.store.dimensions });
        return;
      }

      if (request.method === 'POST' && url.pathname === '/query') {
        const body = await readJson(request);
        const question = typeof body['question'] === 'string' ? body['question'].trim() : '';
        if (!question) {
          send(400, { error: 'question is required' });
          return;
        }
        const k = Number.isInteger(body['k']) ? Number(body['k']) : defaultK;
        const retrieved = await retriever.retrieve(question, { k });
        const answer = await answerQuestion(question, retrieved, {});
        const faithfulness = verifyAnswer(answer, retrieved);
        send(200, {
          question,
          answer: answer.text,
          abstained: answer.abstained,
          provider: answer.provider,
          citations: answer.citations,
          faithfulness: Number(faithfulness.faithfulness.toFixed(3)),
          retrieved: retrieved.map((scored) => ({
            chunkId: scored.chunk.id,
            docId: scored.chunk.docId,
            score: Number(scored.score.toFixed(4)),
          })),
        });
        return;
      }

      if (request.method === 'POST' && url.pathname === '/ingest') {
        const body = await readJson(request);
        const documents = Array.isArray(body['documents']) ? body['documents'].filter(isDocument) : [];
        if (documents.length === 0) {
          send(400, { error: 'documents[] with id, title and text is required' });
          return;
        }
        let chunks;
        try {
          chunks = chunkDocuments(documents, options.chunkOptions ?? {});
        } catch (error) {
          throw new HttpError(400, (error as Error).message);
        }
        const vectors = await options.embedder.embed(chunks.map(embeddingText));
        options.store.add(chunks, vectors);
        let persisted = false;
        if (options.persistIndex) {
          try {
            await options.persistIndex();
            persisted = true;
          } catch (error) {
            throw new HttpError(
              500,
              `the documents were added in memory but the index could not be written: ${(error as Error).message}`,
            );
          }
        }
        send(200, {
          documents: documents.length,
          chunks: chunks.length,
          totalChunks: options.store.size,
          persisted,
        });
        return;
      }

      send(404, { error: 'not found', routes: ['GET /health', 'POST /query', 'POST /ingest'] });
    } catch (error) {
      if (error instanceof HttpError) {
        send(error.status, { error: error.message });
        return;
      }
      send(500, { error: (error as Error).message });
    }
  });
}
