import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { VectorStore } from '../src/store/vector-store.js';
import { CLI, CORPUS_DIR, DATASET } from './helpers.js';

function run(args: string[]): { status: number | null; stdout: string; stderr: string } {
  const result = spawnSync(process.execPath, [CLI, ...args], { encoding: 'utf8' });
  return { status: result.status, stdout: result.stdout, stderr: result.stderr };
}

test('the CLI prints usage', () => {
  const result = run(['--help']);
  assert.equal(result.status, 0);
  assert.match(result.stdout, /rag-evaluation-harness ingest/);
});

test('an unknown command exits with status 2', () => {
  const result = run(['frobnicate']);
  assert.equal(result.status, 2);
  assert.match(result.stderr, /Unknown command/);
});

test('ingest, ask and eval work end to end', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'rag-evaluation-harness-cli-'));
  const index = path.join(directory, 'index.json');
  try {
    const ingest = run(['ingest', '--corpus', CORPUS_DIR, '--index', index]);
    assert.equal(ingest.status, 0, ingest.stderr);
    assert.match(ingest.stdout, /Indexed 6 documents/);

    const ask = run(['ask', 'How long do I have to submit an expense claim?', '--index', index, '--k', '2']);
    assert.equal(ask.status, 0, ask.stderr);
    assert.match(ask.stdout, /within 30 days/);
    assert.match(ask.stdout, /Faithfulness of this answer: 1\.00/);

    const evalRun = run(['eval', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--k', '3', '--json']);
    assert.equal(evalRun.status, 0, evalRun.stderr);
    const report = JSON.parse(evalRun.stdout) as { questionCount: number; retrieval: { recallAtK: number } };
    assert.equal(report.questionCount, 12);
    assert.ok(report.retrieval.recallAtK >= 0.9);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('ask without an index explains what is missing', () => {
  const result = run(['ask', 'anything', '--index', '/nonexistent/index.json']);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /rag-evaluation-harness failed/);
});

test('sweep prints a comparison table', () => {
  const result = run(['sweep', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--k', '1,3']);
  assert.equal(result.status, 0, result.stderr);
  assert.match(result.stdout, /2 configurations over 12 questions/);
  assert.match(result.stdout, /^k\s+mmr\s+chunk/m);
});

test('sweep rejects a list that is not a list of numbers', () => {
  const result = run(['sweep', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--k', '1,abc']);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /--k expects a comma-separated list/);
});

test('sweep rejects an MMR value outside 0..1', () => {
  const result = run(['sweep', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--mmr', 'none,1.5']);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /--mmr expects numbers between 0 and 1/);
});

test('eval exits 3 when a floor is missed', () => {
  const result = run(['eval', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--fail-under', 'precision=0.9']);
  assert.equal(result.status, 3);
  assert.match(result.stderr, /precision \d\.\d\d is below the floor 0\.90/);
  assert.match(result.stdout, /Retrieval: precision@3/);
});

test('eval passes the gate when the floor is met', () => {
  const result = run(['eval', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--fail-under', 'precision=0.5']);
  assert.equal(result.status, 0, result.stderr);
});

test('eval rejects a gate metric it does not know', () => {
  const result = run(['eval', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--fail-under', 'precison=0.5']);
  assert.equal(result.status, 1);
  assert.match(result.stderr, /does not know the metric "precison"/);
});

test('compare prints the change between two reports and gates on a drop', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'rag-evaluation-harness-compare-'));
  const baseline = path.join(directory, 'baseline.json');
  const current = path.join(directory, 'current.json');
  try {
    assert.equal(run(['eval', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--k', '1', '--json', baseline]).status, 0);
    assert.equal(run(['eval', '--corpus', CORPUS_DIR, '--dataset', DATASET, '--k', '3', '--json', current]).status, 0);

    const plain = run(['compare', '--baseline', baseline, '--current', current]);
    assert.equal(plain.status, 0, plain.stderr);
    assert.match(plain.stdout, /precision@k/);

    const gated = run(['compare', '--baseline', baseline, '--current', current, '--fail-on-drop']);
    assert.equal(gated.status, 3);
    assert.match(gated.stderr, /precision@k fell from/);

    const tolerant = run(['compare', '--baseline', baseline, '--current', current, '--tolerance', '0.5', '--fail-on-drop']);
    assert.equal(tolerant.status, 0, tolerant.stderr);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('compare refuses a file that is not a report', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'rag-evaluation-harness-compare-'));
  const bad = path.join(directory, 'bad.json');
  try {
    await writeFile(bad, '{"hello":"world"}\n', 'utf8');
    const result = run(['compare', '--baseline', bad, '--current', bad]);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /has no retrieval/);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});

test('serve refuses an index whose vectors do not match the embedder', async () => {
  const directory = await mkdtemp(path.join(tmpdir(), 'rag-evaluation-harness-serve-'));
  const index = path.join(directory, 'index.json');
  try {
    const store = new VectorStore(8, 'hashing');
    store.add(
      [{ id: 'tiny#0', docId: 'tiny', docTitle: 'Tiny', index: 0, text: 'tiny document', start: 0, end: 13, wordCount: 2 }],
      [[0, 0, 0, 0, 0, 0, 0, 0]],
    );
    await store.save(index);
    const result = run(['serve', '--index', index, '--port', '0']);
    assert.equal(result.status, 1);
    assert.match(result.stderr, /built with 8-dimensional vectors but hashing produces \d+/);
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
