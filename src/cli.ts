#!/usr/bin/env node
import { readFile, writeFile } from 'node:fs/promises';
import { answerQuestion } from './answer/index.js';
import { verifyAnswer } from './answer/verifier.js';
import { loadCorpus } from './corpus/loader.js';
import { createEmbedder, type EmbedderOptions } from './embeddings/index.js';
import { loadDataset } from './eval/dataset.js';
import { formatReport, runEvaluation } from './eval/runner.js';
import { assertEvalReport, compareReports, formatComparison, formatRegressions } from './eval/compare.js';
import { checkFloors, formatGateFailures, parseFloors, type MetricFloor } from './eval/gate.js';
import { formatSweep, runSweep } from './eval/sweep.js';
import { buildIndex } from './indexer.js';
import { Retriever } from './retrieval.js';
import { createApp } from './server.js';
import { VectorStore } from './store/vector-store.js';

const USAGE = `rag-evaluation-harness - retrieve from your documents and measure how well it works

Usage:
  rag-evaluation-harness ingest --corpus <dir> --index <file> [options]
  rag-evaluation-harness ask "<question>" --index <file> [options]
  rag-evaluation-harness eval --corpus <dir> --dataset <file> [options]
  rag-evaluation-harness sweep --corpus <dir> --dataset <file> [options]
  rag-evaluation-harness compare --baseline <file> --current <file> [options]
  rag-evaluation-harness serve --index <file> [options]

Options:
  --index <file>        Index file to write or read (default .rag/index.json).
  --corpus <dir>        Directory of .md/.txt documents.
  --dataset <file>      Labelled questions, one JSON object per line.
  --k <n>               Chunks to retrieve (default 3). For sweep: a comma list to compare.
  --mmr <0..1>          Re-rank with maximal marginal relevance. For sweep: a comma list,
                        where "none" keeps plain similarity (default none).
  --chunk-words <n>     Words per chunk (default 110). For sweep: a comma list to compare.
  --overlap-words <n>   Words of overlap between chunks (default 20).
  --embedder <name>     hashing (default, offline) or openai (needs OPENAI_API_KEY).
  --answerer <name>     extractive (default) or openai (needs OPENAI_API_KEY).
  --port <n>            Port for serve (default 8080).
  --json [file]         Print JSON, or write the evaluation report to a file.
  --tolerance <n>       With compare: treat a drop of this size or less as noise (default 0).
  --fail-on-drop        With compare: exit 3 when a metric fell by more than the tolerance.
  --fail-under <spec>   Exit 3 unless the evaluation reaches the floors in <spec>, for example
                        precision=0.55,faithfulness=1. Metrics: precision, recall, mrr, ndcg,
                        faithfulness, citation, overlap, correct-abstention.
  --help                Show this text.
`;

interface Args {
  command?: string;
  positional: string[];
  flags: Map<string, string | true>;
}

function parseArgs(argv: string[]): Args {
  const args: Args = { positional: [], flags: new Map() };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg.startsWith('--')) {
      const [name, inline] = arg.slice(2).split('=');
      if (inline !== undefined) {
        args.flags.set(name, inline);
        continue;
      }
      const next = argv[i + 1];
      if (next && !next.startsWith('--')) {
        args.flags.set(name, next);
        i++;
      } else {
        args.flags.set(name, true);
      }
      continue;
    }
    if (!args.command) args.command = arg;
    else args.positional.push(arg);
  }
  return args;
}

function flagString(args: Args, name: string): string | undefined {
  const value = args.flags.get(name);
  return typeof value === 'string' ? value : undefined;
}

function flagNumber(args: Args, name: string): number | undefined {
  const value = flagString(args, name);
  if (value === undefined) return undefined;
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) throw new Error(`--${name} must be a number`);
  return parsed;
}

function flagNumberList(args: Args, name: string, fallback: number[]): number[] {
  const value = flagString(args, name);
  if (value === undefined) return fallback;
  const parsed = value.split(',').map((part) => Number(part.trim()));
  if (parsed.length === 0 || parsed.some((number) => !Number.isFinite(number) || number <= 0)) {
    throw new Error(`--${name} expects a comma-separated list of positive numbers, not "${value}"`);
  }
  return parsed;
}

function flagMmrList(args: Args, fallback: (number | null)[]): (number | null)[] {
  const value = flagString(args, 'mmr');
  if (value === undefined) return fallback;
  const parsed = value.split(',').map((part) => {
    const token = part.trim();
    if (token === 'none' || token === '') return null;
    const lambda = Number(token);
    if (!Number.isFinite(lambda) || lambda < 0 || lambda > 1) {
      throw new Error(`--mmr expects numbers between 0 and 1 or "none", not "${token}"`);
    }
    return lambda;
  });
  return parsed;
}

function embedderFrom(args: Args) {
  const options: EmbedderOptions = {
    provider: flagString(args, 'embedder') ?? 'hashing',
  };
  return createEmbedder(options);
}

async function commandIngest(args: Args): Promise<void> {
  const corpus = flagString(args, 'corpus');
  if (!corpus) throw new Error('ingest needs --corpus');
  const index = flagString(args, 'index') ?? '.rag/index.json';
  const documents = await loadCorpus(corpus);
  if (documents.length === 0) throw new Error(`no .md or .txt files in ${corpus}`);
  const embedder = embedderFrom(args);
  const { store, chunks } = await buildIndex(documents, embedder, {
    maxWords: flagNumber(args, 'chunk-words'),
    overlapWords: flagNumber(args, 'overlap-words'),
  });
  await store.save(index);
  process.stdout.write(`Indexed ${documents.length} documents into ${chunks.length} chunks with ${embedder.name}; wrote ${index}\n`);
}

async function commandAsk(args: Args): Promise<void> {
  const question = args.positional.join(' ').trim();
  if (!question) throw new Error('ask needs a question');
  const index = flagString(args, 'index') ?? '.rag/index.json';
  const store = await VectorStore.load(index);
  const embedder = embedderFrom(args);
  if (embedder.dimensions !== store.dimensions) {
    throw new Error(`the index was built with ${store.dimensions}-dimensional vectors but ${embedder.name} produces ${embedder.dimensions}`);
  }
  const retriever = new Retriever(store, embedder);
  const retrieved = await retriever.retrieve(question, { k: flagNumber(args, 'k') ?? 3, mmrLambda: flagNumber(args, 'mmr') });
  const answer = await answerQuestion(question, retrieved, { provider: (flagString(args, 'answerer') as 'extractive' | 'openai') ?? 'extractive' });
  const faithfulness = verifyAnswer(answer, retrieved);

  if (args.flags.has('json')) {
    process.stdout.write(`${JSON.stringify({ question, answer, faithfulness }, null, 2)}\n`);
    return;
  }
  process.stdout.write(`${answer.text}\n\n`);
  if (answer.citations.length > 0) {
    process.stdout.write('Sources:\n');
    for (const citation of answer.citations) {
      process.stdout.write(`  [${citation.marker}] ${citation.docTitle} (${citation.chunkId})\n`);
    }
  }
  process.stdout.write(`\nRetrieved: ${retrieved.map((scored) => `${scored.chunk.id} ${scored.score.toFixed(2)}`).join(', ')}\n`);
  process.stdout.write(`Faithfulness of this answer: ${faithfulness.faithfulness.toFixed(2)}\n`);
}

async function commandEval(args: Args): Promise<void> {
  const corpus = flagString(args, 'corpus');
  const dataset = flagString(args, 'dataset');
  if (!corpus || !dataset) throw new Error('eval needs --corpus and --dataset');
  const documents = await loadCorpus(corpus);
  const questions = await loadDataset(dataset);
  const embedder = embedderFrom(args);
  const floors = args.flags.has('fail-under') ? parseFloors(flagString(args, 'fail-under') ?? '') : [];
  const report = await runEvaluation({
    documents,
    questions,
    embedder,
    k: flagNumber(args, 'k') ?? 3,
    mmrLambda: flagNumber(args, 'mmr'),
    chunkOptions: { maxWords: flagNumber(args, 'chunk-words'), overlapWords: flagNumber(args, 'overlap-words') },
    answerOptions: { provider: (flagString(args, 'answerer') as 'extractive' | 'openai') ?? 'extractive' },
  });

  const jsonTarget = flagString(args, 'json');
  if (args.flags.has('json')) {
    const serialized = `${JSON.stringify(report, null, 2)}\n`;
    if (jsonTarget) {
      await writeFile(jsonTarget, serialized, 'utf8');
      process.stdout.write(formatReport(report) + `\n\nReport written to ${jsonTarget}\n`);
    } else {
      process.stdout.write(serialized);
    }
    applyGate(report, floors);
    return;
  }
  process.stdout.write(`${formatReport(report)}\n`);
  applyGate(report, floors);
}

/** Print every missed floor and make the process exit 3, without hiding the report. */
function applyGate(report: Awaited<ReturnType<typeof runEvaluation>>, floors: MetricFloor[]): void {
  if (floors.length === 0) return;
  const failures = checkFloors(report, floors);
  if (failures.length === 0) return;
  process.stderr.write(`${formatGateFailures(failures)}`);
  process.exitCode = 3;
}

async function commandSweep(args: Args): Promise<void> {
  const corpus = flagString(args, 'corpus');
  const dataset = flagString(args, 'dataset');
  if (!corpus || !dataset) throw new Error('sweep needs --corpus and --dataset');
  const documents = await loadCorpus(corpus);
  const questions = await loadDataset(dataset);
  const rows = await runSweep({
    documents,
    questions,
    embedder: embedderFrom(args),
    ks: flagNumberList(args, 'k', [1, 3, 5]),
    mmrLambdas: flagMmrList(args, [null]),
    chunkWordSizes: flagNumberList(args, 'chunk-words', [110]),
    overlapWords: flagNumber(args, 'overlap-words'),
    answerOptions: { provider: (flagString(args, 'answerer') as 'extractive' | 'openai') ?? 'extractive' },
  });

  if (args.flags.has('json')) {
    process.stdout.write(`${JSON.stringify(rows, null, 2)}\n`);
    return;
  }
  process.stdout.write(`${formatSweep(rows)}\n`);
}

async function readReport(file: string, name: string): Promise<ReturnType<typeof assertEvalReport>> {
  let parsed: unknown;
  try {
    parsed = JSON.parse(await readFile(file, 'utf8'));
  } catch (error) {
    throw new Error(`could not read ${name} ${file}: ${(error as Error).message}`);
  }
  return assertEvalReport(parsed, name);
}

async function commandCompare(args: Args): Promise<void> {
  const baselinePath = flagString(args, 'baseline');
  const currentPath = flagString(args, 'current');
  if (!baselinePath || !currentPath) throw new Error('compare needs --baseline and --current');
  const tolerance = flagNumber(args, 'tolerance') ?? 0;
  if (tolerance < 0) throw new Error('--tolerance must not be negative');

  const baseline = await readReport(baselinePath, '--baseline');
  const current = await readReport(currentPath, '--current');
  const comparison = compareReports(baseline, current, tolerance);

  if (args.flags.has('json')) {
    process.stdout.write(`${JSON.stringify(comparison, null, 2)}\n`);
  } else {
    process.stdout.write(`${formatComparison(comparison, tolerance)}\n`);
  }

  if (args.flags.has('fail-on-drop') && comparison.regressions.length > 0) {
    process.stderr.write(`${formatRegressions(comparison.regressions)}`);
    process.exitCode = 3;
  }
}

async function commandServe(args: Args): Promise<void> {
  const index = flagString(args, 'index') ?? '.rag/index.json';
  const store = await VectorStore.load(index);
  const embedder = embedderFrom(args);
  if (embedder.dimensions !== store.dimensions) {
    throw new Error(
      `the index at ${index} was built with ${store.dimensions}-dimensional vectors but ${embedder.name} produces ${embedder.dimensions}`,
    );
  }
  const port = flagNumber(args, 'port') ?? 8080;
  const server = createApp({
    store,
    embedder,
    k: flagNumber(args, 'k') ?? 3,
    persistIndex: () => store.save(index),
  });
  server.listen(port, () => {
    process.stdout.write(
    `rag-evaluation-harness listening on http://localhost:${port} (${store.size} chunks, index ${index})\n`,
  );
  });
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  if (!args.command || args.flags.has('help') || args.command === 'help') {
    process.stdout.write(USAGE);
    return;
  }
  switch (args.command) {
    case 'ingest':
      await commandIngest(args);
      break;
    case 'ask':
      await commandAsk(args);
      break;
    case 'eval':
      await commandEval(args);
      break;
    case 'sweep':
      await commandSweep(args);
      break;
    case 'compare':
      await commandCompare(args);
      break;
    case 'serve':
      await commandServe(args);
      break;
    default:
      process.stderr.write(`Unknown command "${args.command}"\n\n${USAGE}`);
      process.exit(2);
  }
}

// A closed pipe (for example `rag-evaluation-harness ask ... | head`) is not an error worth a stack trace.
process.stdout.on('error', (error: NodeJS.ErrnoException) => {
  if (error.code === 'EPIPE') process.exit(0);
  throw error;
});

main().catch((error: unknown) => {
  process.stderr.write(`rag-evaluation-harness failed: ${(error as Error).message}\n`);
  process.exit(1);
});
