import assert from 'node:assert/strict';
import test from 'node:test';
import { chunkDocument, chunkDocuments, splitSentences } from '../src/chunking.js';
import type { Document } from '../src/types.js';

const document: Document = {
  id: 'guide',
  title: 'A guide',
  text: [
    'First sentence about onboarding.',
    'Second sentence explains the laptop policy in a little more detail than the first one does.',
    'Third sentence covers the all-hands meeting on Thursday at 16:00.',
    'Fourth sentence is about expenses and the thirty day claim window.',
    'Fifth sentence closes the document with a note about reviews.',
  ].join(' '),
};

test('chunks keep whole sentences and stable ids', () => {
  const chunks = chunkDocument(document, { maxWords: 20, overlapWords: 6 });
  assert.ok(chunks.length >= 2);
  assert.deepEqual(
    chunks.map((chunk) => chunk.id),
    chunks.map((_, index) => `guide#${index}`),
  );
  for (const chunk of chunks) {
    assert.ok(chunk.wordCount <= 20 + 12, `chunk ${chunk.id} has ${chunk.wordCount} words`);
    assert.equal(chunk.text, document.text.slice(chunk.start, chunk.end).trim());
  }
});

test('every sentence ends up in at least one chunk', () => {
  const chunks = chunkDocument(document, { maxWords: 15, overlapWords: 5 });
  const joined = chunks.map((chunk) => chunk.text).join(' ');
  for (const sentence of splitSentences(document.text)) {
    assert.ok(joined.includes(sentence.text), `missing: ${sentence.text}`);
  }
});

test('consecutive chunks overlap', () => {
  const chunks = chunkDocument(document, { maxWords: 18, overlapWords: 8 });
  assert.ok(chunks.length >= 3);
  for (let i = 1; i < chunks.length; i++) {
    assert.ok(chunks[i].start < chunks[i - 1].end, `chunk ${i} does not overlap its predecessor`);
  }
});

test('a document without text produces no chunks', () => {
  assert.deepEqual(chunkDocument({ id: 'empty', title: 'Empty', text: '   ' }), []);
});

test('chunking several documents keeps document ids', () => {
  const chunks = chunkDocuments([
    { id: 'one', title: 'One', text: 'A sentence. Another sentence.' },
    { id: 'two', title: 'Two', text: 'Only one sentence here.' },
  ]);
  assert.deepEqual(
    chunks.map((chunk) => chunk.docId),
    ['one', 'two'],
  );
});

test('sentence splitting keeps offsets that point at the text', () => {
  const text = 'One. Two!  Three?';
  const sentences = splitSentences(text);
  assert.deepEqual(
    sentences.map((sentence) => sentence.text),
    ['One.', 'Two!', 'Three?'],
  );
  for (const sentence of sentences) assert.equal(text.slice(sentence.start, sentence.end), sentence.text);
});

test('two documents with the same id are refused, because chunk ids would collide', () => {
  const documents = [
    { id: 'policy', title: 'Policy (markdown)', text: 'The policy is short.' },
    { id: 'policy', title: 'Policy (text)', text: 'The policy is also short.' },
  ];
  assert.throws(() => chunkDocuments(documents), /duplicate document id "policy"/);
});
