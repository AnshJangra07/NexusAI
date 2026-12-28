# Evidence review for EnterpriseRAG-Bench

Close other processes using the local Qdrant directory before running
`uv run --no-sync python -m evals.evidence.export_sources`.
The default export is under the gitignored evals/data/docs directory. The
--legacy option selects the preserved dense collection. This exporter is
pinned to the original 9535-point snapshot. Keep the archive for later runs.
It contains indexed text, not necessarily complete original documents.
Never infer missing evidence from missing chunks. Check the source if uncertain.

Use smoke.jsonl as a format example only. Its quote comes from a saved V3B
result, so independently review it alongside the other facts before freezing
a benchmark. Review all gold documents without looking at retrieval ranks.
Create one JSON line per answerable question with question_id, reviewed=true,
and facts in dataset order. Copy each fact verbatim. Each alternatives entry
is a list of required {document_id, quote} objects. All quotes within one
alternative must be found, and any one alternative suffices. A fact can
require several documents. Use short, self-contained verbatim passages and
review alternatives for paraphrases. Never accept a bare number as evidence.

Quotes are case-sensitive with whitespace collapsed. Each quote must occur
within one exported passage and one retrieved chunk from its document for
credit. A quote cut across a chunk boundary may be missed. For multi-part
evidence annotate separate meaningful quotes in the same group. The reported
macro recall is the average fraction of facts supported per question.
Hit and full coverage count questions with any and all facts supported.
These are quote coverage diagnostics, not semantic entailment scores.

Run from the repository root with the evaluation Python interpreter:

    python -m evals.evidence.evaluate --deepeval --partial --labels evals/evidence/smoke.jsonl --results evals/reports/retrieval_v3b_results.jsonl --output evals/reports/evidence_smoke.json

Omit --deepeval for the same local scoring logic without DeepEval. For a
baseline omit --partial, supply all reviewed labels, and choose a fresh
output filename. Unanswerable questions are excluded. Compare runs using
identical dataset, labels and source archive hashes. No Groq calls are needed.
