import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
/** dist/test -> project root */
export const ROOT = path.join(here, '..', '..');
export const CORPUS_DIR = path.join(ROOT, 'data', 'corpus');
export const DATASET = path.join(ROOT, 'data', 'eval', 'questions.jsonl');
export const CLI = path.join(here, '..', 'src', 'cli.js');

export const SAMPLE_DOCS = [
  {
    id: 'alpha',
    title: 'Alpha handbook',
    text: 'The alpha team deploys on Tuesday. Deployment requires a green build. Rollback takes five minutes.',
  },
  {
    id: 'beta',
    title: 'Beta handbook',
    text: 'The beta team handles invoices. Invoices are approved by the finance director within ten days.',
  },
];
