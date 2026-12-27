import type { Answer, Citation, ScoredChunk } from '../types.js';

export interface LlmAnswerOptions {
  apiKey?: string;
  model?: string;
  baseUrl?: string;
  maxTokens?: number;
}

interface ChatResponse {
  choices: { message: { content: string } }[];
}

const SYSTEM_PROMPT =
  'Answer the question using only the numbered context. Cite every claim with its number in square brackets, like [1]. ' +
  'If the context does not contain the answer, say that the documents do not answer the question. Do not use outside knowledge.';

/**
 * Optional hosted answerer. Returns null when no API key is configured, so the caller can fall
 * back to the extractive answerer. The evaluation harness scores whatever comes back, including
 * claims the context does not support.
 */
export async function llmAnswer(
  question: string,
  chunks: ScoredChunk[],
  options: LlmAnswerOptions = {},
): Promise<Answer | null> {
  const apiKey = options.apiKey ?? process.env['OPENAI_API_KEY'];
  if (!apiKey) return null;
  const model = options.model ?? 'gpt-4o-mini';
  const baseUrl = options.baseUrl ?? 'https://api.openai.com/v1';

  const context = chunks
    .map((scored, index) => `[${index + 1}] ${scored.chunk.docTitle}: ${scored.chunk.text}`)
    .join('\n\n');

  const response = await fetch(`${baseUrl}/chat/completions`, {
    method: 'POST',
    headers: { 'content-type': 'application/json', authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({
      model,
      max_tokens: options.maxTokens ?? 400,
      temperature: 0,
      messages: [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: `Context:\n${context}\n\nQuestion: ${question}` },
      ],
    }),
  });
  if (!response.ok) throw new Error(`Answer request failed: ${response.status} ${await response.text()}`);
  const body = (await response.json()) as ChatResponse;
  const text = body.choices?.[0]?.message?.content?.trim() ?? '';

  const markers = [...new Set([...text.matchAll(/\[(\d+)\]/g)].map((match) => Number(match[1])))].sort((a, b) => a - b);
  const citations: Citation[] = markers
    .filter((marker) => marker >= 1 && marker <= chunks.length)
    .map((marker) => {
      const chunk = chunks[marker - 1].chunk;
      return { marker, chunkId: chunk.id, docId: chunk.docId, docTitle: chunk.docTitle, snippet: chunk.text.slice(0, 180) };
    });
  const abstained = citations.length === 0 && /do not (know|answer)|no (information|mention)|not (covered|mentioned|in the)/i.test(text);

  return { text, citations, abstained, provider: `openai:${model}` };
}
