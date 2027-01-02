# Commit log

One line per day: date, commit subject, and why it was worth doing.

- 2026-12-27 feat(eval): add a sweep command to compare configurations — the comparison table in the README was produced by hand, one command per row.
- 2026-12-28 feat(eval): add --fail-under so a drop below a metric floor fails the run — the numbers were readable but nothing could act on them.
- 2026-12-29 ci: run the suite and the eval gate on Node 20 and 22 — nothing verified a push, and the --fail-under gate had no caller.
- 2026-12-30 fix(server): write the index back after an ingest — POST /ingest added documents in memory only, so a restart silently lost them.
- 2026-12-31 feat(eval): add compare to diff two saved reports per metric — a floor says whether a number is acceptable, not what moved.
- 2027-01-01 fix(chunking): refuse two documents with the same id — chunk ids are built from it, so a.md and a.txt silently became indistinguishable in results and citations.
- 2027-01-02 fix(serve): refuse an index that does not match the embedder — the mismatch only surfaced as a 500 on every query.
