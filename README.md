# rag-evaluation-harness

[![CI](https://github.com/bilexplores/rag-evaluation-harness/actions/workflows/ci.yml/badge.svg)](https://github.com/bilexplores/rag-evaluation-harness/actions/workflows/ci.yml)

A small retrieval-augmented answering service, and a harness that scores it. Ingestion, chunking,
embedding, retrieval and a grounded answer on one side; precision, recall and answer faithfulness
as numbers on the other.

The evaluation is the point. Retrieval demos are everywhere; what is usually missing is a way to
tell whether a change made the answers better or worse. This repository ships a labelled question
set, a metric for each part of the pipeline, and a command that prints the numbers.

TypeScript on Node, no runtime dependencies.

## What it does

- **Ingest** Markdown or text files from a directory into sentence-aware chunks with stable ids
  (`expenses#0`, `expenses#1`, ...). Ids come from the file name, so two files that collapse to the
  same id, such as `policy.md` and `policy.txt`, are refused rather than stored as one ambiguous set
  of chunks.
- **Embed** each chunk. The default embedder is a deterministic hashed bag of words with bigrams,
  so everything runs offline with no API key. OpenAI embeddings are available when a key is set.
- **Retrieve** the top *k* chunks by cosine similarity, optionally re-ranked with maximal marginal
  relevance so near-duplicate chunks do not fill the results.
- **Answer** from the retrieved chunks only. The default answerer is extractive: it quotes
  sentences that exist in the chunks and cites each one. When no sentence covers the question it
  says the documents do not answer it. An optional hosted answerer (OpenAI) can be used instead,
  and the harness scores whatever it produces.
- **Verify** every answer sentence against the chunks it cites, and count the ones that are not
  supported.
- **Evaluate** the whole pipeline against a labelled dataset and print retrieval precision@k,
  recall@k, MRR, nDCG@k, answer faithfulness, citation accuracy, reference overlap and abstention
  accuracy.
- **Compare** configurations: `sweep` runs the same evaluation across a grid of k, MMR and chunk
  sizes and prints the numbers side by side, so a change is judged against the alternatives.
- **Compare two runs**: `compare` reads two saved reports and prints the change per metric, and can
  fail the build when something fell.
- **Serve** the same pipeline over HTTP: `POST /query`, `POST /ingest`, `GET /health`. An ingest
  writes the index back to disk, and the response says whether it did. The server refuses to start
  when the index's vectors do not match the embedder, rather than answering every query with an
  error.

## Install and run

```bash
npm install
npm test                      # builds, then runs the test suite (no network needed)
npm run build

# index the sample corpus
node dist/src/cli.js ingest --corpus data/corpus --index .rag/index.json

# ask a question
node dist/src/cli.js ask "How long do I have to submit an expense claim?" --index .rag/index.json --k 3

# score the pipeline against the labelled questions
node dist/src/cli.js eval --corpus data/corpus --dataset data/eval/questions.jsonl --k 3

# score several configurations at once
node dist/src/cli.js sweep --corpus data/corpus --dataset data/eval/questions.jsonl

# keep a report, then compare a later run against it
node dist/src/cli.js eval --corpus data/corpus --dataset data/eval/questions.jsonl --json baseline.json
node dist/src/cli.js compare --baseline baseline.json --current later.json --fail-on-drop

# serve it; POST /ingest adds documents and writes them back to the index file
node dist/src/cli.js serve --index .rag/index.json --port 8080
```

An `ask` looks like this:

```
$ node dist/src/cli.js ask "How long do I have to submit an expense claim?" --index .rag/index.json
Submit an expense claim within 30 days of the purchase. [1]

Sources:
  [1] Expenses and reimbursement (expenses#0)

Retrieved: expenses#0 0.25, oncall#0 0.12, oncall#1 0.11
Faithfulness of this answer: 1.00
```

## The numbers, and what they mean

`eval` against the included corpus (6 documents, 13 chunks, 12 labelled questions, one of which
the corpus cannot answer):

```
$ node dist/src/cli.js eval --corpus data/corpus --dataset data/eval/questions.jsonl --k 3
Retrieval: precision@3 0.606, recall@3 1, MRR 1, nDCG@3 1
Answers:   faithfulness 1, citation accuracy 1, reference overlap 0.933
Abstention: rate 0.083, correct 1
```

| Metric | Meaning |
| --- | --- |
| precision@k | Share of the retrieved chunks that come from a document labelled relevant. |
| recall@k | Share of the labelled relevant documents that appear in the top k. |
| MRR | 1 / rank of the first relevant chunk. |
| nDCG@k | Ranking quality with binary relevance, counted once per document. |
| faithfulness | Share of answer sentences whose content words and numbers all appear in the chunks the sentence cites. |
| citation accuracy | Share of cited chunks that belong to a labelled relevant document. |
| reference overlap | Share of the reference answer's content words that appear in the answer. |
| correct abstention | The question was answerable and got an answer, or was unanswerable and got a refusal. |

`sweep` produces that comparison in one command. It takes comma-separated lists for `--k`,
`--mmr` (`none` for plain similarity) and `--chunk-words`, and evaluates every combination:

```
$ node dist/src/cli.js sweep --corpus data/corpus --dataset data/eval/questions.jsonl
3 configurations over 12 questions, embedder=hashing

k    mmr    chunk   P@k    R@k    MRR    nDCG   faith  cite   overlap  abstain
1    -      110     1.00   1.00   1.00   1.00   1.00   1.00   0.93     1.00
3    -      110     0.61   1.00   1.00   1.00   1.00   1.00   0.93     1.00
5    -      110     0.42   1.00   1.00   1.00   0.93   0.96   0.93     1.00
```

## Gating a change

`eval` can fail a build when the numbers drop below floors you set:

```bash
node dist/src/cli.js eval --corpus data/corpus --dataset data/eval/questions.jsonl \
  --fail-under precision=0.55,faithfulness=1
```

The report is printed either way, and a missed floor exits 3 with a line naming the metric, the
value it got and the floor it missed. CI runs exactly that command against the sample corpus on
Node 20 and 22, so a change that makes the sample pipeline worse fails the build instead of
waiting to be noticed. That is the difference between a number someone reads and a
regression someone notices. Floors are available for `precision`, `recall`, `mrr`, `ndcg`,
`faithfulness`, `citation`, `overlap` and `correct-abstention`; an unknown metric is an error
rather than a floor that silently checks nothing.

## Comparing two runs

A floor says whether a number is acceptable; it does not say what moved. `compare` reads two
reports written by `eval --json <file>` and prints the change for every metric:

```
$ node dist/src/cli.js compare --baseline baseline.json --current later.json
baseline: k=3 chunk=110
current:  k=3 chunk=110

metric               baseline  current   change
precision@k          0.61      0.61      0.00
recall@k             1.00      1.00      0.00
mrr                  1.00      1.00      0.00
ndcg@k               1.00      1.00      0.00
faithfulness         1.00      1.00      0.00
citation accuracy    1.00      1.00      0.00
reference overlap    0.93      0.93      0.00
correct abstention   1.00      1.00      0.00
```

`--fail-on-drop` exits 3 when a metric fell, naming each one and both values; `--tolerance` sets how
large a drop counts as noise. Two reports over different question sets are refused rather than
compared, because their numbers would move for a reason that has nothing to do with the change.

The numbers move with the configuration, which is the reason for having them:

| Configuration | precision@k | faithfulness |
| --- | --- | --- |
| k=1 | 1.00 | 1.00 |
| k=3 (default) | 0.606 | 1.00 |
| k=5 | 0.418 | 0.931 |
| k=3 with MMR 0.6 | 0.424 | 1.00 |
| k=3, 60-word chunks | 0.636 | 0.958 |

Precision at k=1 is 1.0 by construction: one chunk, always from the right document on this corpus.
It is not evidence of a better system, and the harness says so by also reporting recall and MRR.

Faithfulness is 1.0 for the extractive answerer because every sentence is copied from the context.
That is honest rather than impressive: the metric exists to police the hosted answerer and any
future summarisation step, where a sentence can be invented. `test/answer.test.ts` checks that an
invented number and an invented claim both score as unsupported.

## Dataset format

One JSON object per line in `data/eval/questions.jsonl`:

```json
{"id":"q01","question":"How long do I have to submit an expense claim?","relevantDocs":["expenses"],"reference":"Submit an expense claim within 30 days of the purchase."}
{"id":"q12","question":"What is the capital of France?","relevantDocs":[],"answerable":false}
```

`relevantDocs` are document ids (file names without the extension). `reference` is optional and is
used for the reference-overlap number. `answerable` defaults to `relevantDocs.length > 0`; set it
to false to check that the system declines instead of guessing.

Relevance is labelled per document rather than per chunk so the labels survive a change to chunk
size, which is the parameter most likely to be tuned.

## HTTP API

```bash
curl -s localhost:8080/query -H 'content-type: application/json' \
  -d '{"question":"What is the hotel cap in Europe?","k":3}'
```

```json
{
  "question": "What is the hotel cap in Europe?",
  "answer": "The hotel cap is 180 EUR per night in Europe and 250 EUR per night elsewhere, including breakfast but excluding local taxes. [1]",
  "abstained": false,
  "provider": "extractive",
  "citations": [{"marker":1,"chunkId":"travel#1","docId":"travel","docTitle":"Business travel","snippet":"..."}],
  "faithfulness": 1,
  "retrieved": [{"chunkId":"travel#1","docId":"travel","score":0.31}]
}
```

`POST /ingest` takes `{"documents":[{"id":"...","title":"...","text":"..."}]}` and adds them to the
running index. Bodies are capped at 1 MB.

## What it does not do

- The default embedder is lexical. It matches words and word pairs, not meaning: "time off" and
  "holiday" are different tokens to it. That is why the sample corpus names its own concepts, and
  why the OpenAI embedder exists. With a lexical embedder, expect recall to fall as soon as
  questions stop sharing vocabulary with the documents.
- No OCR, no PDF parsing, no HTML crawling. Input is Markdown or text files.
- No incremental index updates on disk: `/ingest` adds to the in-memory index, and `ingest`
  rewrites the file. No sharding, no approximate nearest neighbour search; search is a linear scan
  with cosine similarity, which is fine for thousands of chunks and wrong for millions.
- No re-ranker model, no query rewriting, no multi-hop retrieval. One question, one retrieval pass.
- The faithfulness check is lexical, not entailment. It catches invented words and numbers; it
  does not catch a sentence that reuses the context's words to say something the context does not
  say, and it will mark a legitimate paraphrase with different vocabulary as unsupported.
- The hosted answerer and embedder are thin `fetch` wrappers. There are no retries, no rate-limit
  handling and no tests that call them, because the tests must run without a key.

## Design notes and trade-offs

**Deterministic embeddings by default.** A hashing embedder means `npm test` and the demo work on a
fresh clone with no key, no model download and no network, and the same input always produces the
same index. The cost is that retrieval quality depends on the question sharing words with the
document, which the harness makes visible instead of hiding.

**Extractive answers.** Quoting sentences cannot hallucinate, and every sentence carries a
citation, so the faithfulness metric has something exact to check. The cost is that answers read
like excerpts and can miss a detail that sits in the next sentence. The small rule that pulls in a
following sentence when the matched one has no number exists because of that, and the effect is
visible in reference overlap.

**Labels at document level.** Chunk ids change when chunk size changes, so chunk-level labels
would make the dataset stale the first time someone tuned the chunker. Document-level labels are
coarser but stay valid; precision still reflects chunk-level crowding.

**One index, one process.** An in-memory store with JSON persistence keeps the whole pipeline
readable in an afternoon. A real deployment would use a vector database, and the `Retriever` and
`VectorStore` split is where that swap would happen.

**Metrics as functions.** Every metric is a pure function with hand-computed tests, so the numbers
can be trusted before they are used to judge a retrieval change.

## Tests

```bash
npm test
```

51 tests: chunking (coverage, overlap, offsets), the hashing embedder (determinism, normalisation,
relatedness), the vector store (ranking, persistence, malformed input), retrieval (right document
first, MMR, k bounds), the extractive answerer (citations, abstention, de-duplication), the
verifier (supported and unsupported claims), the metrics (hand-computed values), the end-to-end
harness (thresholds on the sample corpus), the HTTP server and the CLI. No network, no API key.

## Licence

MIT. See `LICENSE`.
