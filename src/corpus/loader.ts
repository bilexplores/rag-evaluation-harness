import { readFile, readdir } from 'node:fs/promises';
import path from 'node:path';
import type { Document } from '../types.js';

const TEXT_EXTENSIONS = new Set(['.md', '.markdown', '.txt']);

/** Read every Markdown or text file in a directory as one document per file. */
export async function loadCorpus(directory: string): Promise<Document[]> {
  const entries = await readdir(directory, { withFileTypes: true });
  const files = entries
    .filter((entry) => entry.isFile() && TEXT_EXTENSIONS.has(path.extname(entry.name).toLowerCase()))
    .map((entry) => entry.name)
    .sort();

  const documents: Document[] = [];
  for (const file of files) {
    const raw = await readFile(path.join(directory, file), 'utf8');
    const id = path
      .basename(file, path.extname(file))
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-|-$/g, '');
    const titleMatch = /^#\s+(.+)$/m.exec(raw);
    documents.push({
      id,
      title: titleMatch ? titleMatch[1].trim() : id,
      text: raw.replace(/\r\n/g, '\n').trim(),
      source: path.join(directory, file),
    });
  }
  return documents;
}
