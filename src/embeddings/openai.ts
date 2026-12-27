import type { Embedder } from './embedder.js';

interface EmbeddingResponse {
  data: { embedding: number[]; index: number }[];
}

/**
 * Optional hosted embeddings. Only used when OPENAI_API_KEY is set and the caller asks for it;
 * nothing in the test suite or the default demo path needs it.
 */
export class OpenAiEmbedder implements Embedder {
  readonly name = 'openai:text-embedding-3-small';
  readonly dimensions = 1536;

  constructor(
    private readonly apiKey: string,
    private readonly model = 'text-embedding-3-small',
    private readonly baseUrl = 'https://api.openai.com/v1',
  ) {
    if (!apiKey) throw new Error('OpenAiEmbedder needs an API key');
  }

  private async request(input: string[]): Promise<number[][]> {
    const response = await fetch(`${this.baseUrl}/embeddings`, {
      method: 'POST',
      headers: { 'content-type': 'application/json', authorization: `Bearer ${this.apiKey}` },
      body: JSON.stringify({ model: this.model, input }),
    });
    if (!response.ok) {
      throw new Error(`Embedding request failed: ${response.status} ${await response.text()}`);
    }
    const body = (await response.json()) as EmbeddingResponse;
    return body.data.sort((a, b) => a.index - b.index).map((item) => item.embedding);
  }

  async embed(texts: string[]): Promise<number[][]> {
    return this.request(texts);
  }

  async embedQuery(text: string): Promise<number[]> {
    const [vector] = await this.request([text]);
    return vector;
  }
}
