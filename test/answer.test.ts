import assert from 'node:assert/strict';
import test from 'node:test';
import { extractiveAnswer, ABSTENTION } from '../src/answer/extractive.js';
import { verifyAnswer } from '../src/answer/verifier.js';
import type { Answer, ScoredChunk } from '../src/types.js';

function scored(id: string, docId: string, text: string, score = 0.5): ScoredChunk {
  return {
    chunk: { id, docId, docTitle: docId, index: 0, text, start: 0, end: text.length, wordCount: text.split(' ').length },
    score,
  };
}

const chunks = [
  scored('expenses#0', 'expenses', 'Submit an expense claim within 30 days of the purchase. Keep receipts for anything above 10 EUR.', 0.6),
  scored('oncall#0', 'oncall', 'A P1 incident must be acknowledged within 5 minutes.', 0.2),
];

test('the extractive answerer quotes the context and cites it', () => {
  const answer = extractiveAnswer('How long do I have to submit an expense claim?', chunks);
  assert.equal(answer.abstained, false);
  assert.match(answer.text, /within 30 days/);
  assert.equal(answer.citations.length, 1);
  assert.equal(answer.citations[0].chunkId, 'expenses#0');
  assert.match(answer.text, /\[1\]/);
});

test('the extractive answerer abstains when the context does not cover the question', () => {
  const answer = extractiveAnswer('What is the capital of France?', chunks);
  assert.equal(answer.abstained, true);
  assert.equal(answer.text, ABSTENTION);
  assert.deepEqual(answer.citations, []);
});

test('repeated sentences from overlapping chunks appear once', () => {
  const overlapping = [
    scored('a#0', 'a', 'The on-call lead owns the incident review.', 0.5),
    scored('a#1', 'a', 'The on-call lead owns the incident review. It must be written within 5 working days.', 0.4),
  ];
  const answer = extractiveAnswer('Who owns the incident review?', overlapping);
  const occurrences = answer.text.split('The on-call lead owns the incident review.').length - 1;
  assert.equal(occurrences, 1);
});

test('a matching sentence without a number pulls in the next one that has it', () => {
  const doc = [scored('oncall#0', 'oncall', 'The on-call lead owns the incident review. It must be written within 5 working days of the incident.', 0.5)];
  const answer = extractiveAnswer('Who owns the incident review and when is it due?', doc);
  assert.match(answer.text, /5 working days/);
});

test('a faithful answer scores 1', () => {
  const answer = extractiveAnswer('How long do I have to submit an expense claim?', chunks);
  const report = verifyAnswer(answer, chunks);
  assert.equal(report.faithfulness, 1);
  assert.equal(report.total > 0, true);
});

test('an invented number is not supported', () => {
  const answer: Answer = {
    text: 'Submit an expense claim within 90 days of the purchase. [1]',
    citations: [{ marker: 1, chunkId: 'expenses#0', docId: 'expenses', docTitle: 'expenses', snippet: '' }],
    abstained: false,
    provider: 'test',
  };
  const report = verifyAnswer(answer, chunks);
  assert.equal(report.faithfulness, 0);
  assert.match(report.sentences[0].reason ?? '', /90/);
});

test('a sentence from outside the context is not supported', () => {
  const answer: Answer = {
    text: 'Submit an expense claim within 30 days. [1] Claims are approved by the chief executive personally. [1]',
    citations: [{ marker: 1, chunkId: 'expenses#0', docId: 'expenses', docTitle: 'expenses', snippet: '' }],
    abstained: false,
    provider: 'test',
  };
  const report = verifyAnswer(answer, chunks);
  assert.equal(report.total, 2);
  assert.equal(report.supported, 1);
  assert.equal(report.faithfulness, 0.5);
});

test('an abstention counts as faithful and has no sentences', () => {
  const answer = extractiveAnswer('What is the capital of France?', chunks);
  const report = verifyAnswer(answer, chunks);
  assert.equal(report.faithfulness, 1);
  assert.equal(report.total, 0);
});
