import assert from 'node:assert/strict';
import test from 'node:test';
import { spawnSync } from 'node:child_process';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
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
