import { readFile } from 'node:fs/promises';
import type { EvalQuestion } from '../types.js';

interface RawQuestion {
  id?: unknown;
  question?: unknown;
  relevantDocs?: unknown;
  reference?: unknown;
  answerable?: unknown;
}

/** Parse one JSON object per line. Blank lines and lines starting with # are ignored. */
export function parseDataset(text: string, source = 'dataset'): EvalQuestion[] {
  const questions: EvalQuestion[] = [];
  text.split(/\r?\n/).forEach((line, index) => {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith('#') || trimmed.startsWith('//')) return;
    let parsed: RawQuestion;
    try {
      parsed = JSON.parse(trimmed) as RawQuestion;
    } catch {
      throw new Error(`${source}:${index + 1}: not valid JSON`);
    }
    if (typeof parsed.question !== 'string' || parsed.question.trim() === '') {
      throw new Error(`${source}:${index + 1}: missing "question"`);
    }
    const relevantDocs = Array.isArray(parsed.relevantDocs)
      ? parsed.relevantDocs.filter((value): value is string => typeof value === 'string')
      : [];
    questions.push({
      id: typeof parsed.id === 'string' && parsed.id !== '' ? parsed.id : `q${questions.length + 1}`,
      question: parsed.question.trim(),
      relevantDocs,
      reference: typeof parsed.reference === 'string' ? parsed.reference : undefined,
      answerable: typeof parsed.answerable === 'boolean' ? parsed.answerable : relevantDocs.length > 0,
    });
  });
  if (questions.length === 0) throw new Error(`${source}: no questions found`);
  return questions;
}

export async function loadDataset(filePath: string): Promise<EvalQuestion[]> {
  return parseDataset(await readFile(filePath, 'utf8'), filePath);
}
