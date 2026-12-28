# Full V3B evidence diagnostic

Use anchors.jsonl for all 64 answerable questions. reviewed.jsonl is the
original 41-question pilot. pending.jsonl is the old suggestions file.
The original dataset stays unchanged. The 20 info_not_found rows belong
in abstention testing.

Run from the repository root after exporting the original sources.

    uv run --no-sync python -m evals.evidence.evaluate --labels evals/evidence/anchors.jsonl --results evals/reports/retrieval_v3b_results.jsonl --output evals/reports/evidence_v3b_full.json

For the optional DeepEval wrapper run the same module with the evaluation
interpreter, --deepeval and a fresh output path. Both modes use the same
deterministic span logic and require no judge calls.

The AI-selected spans are provisional. reviewed means selected for scoring,
not independently approved. Check them against the full original documents
before using regression gates. In particular, composite and aggregate facts
can require many spans and may be impossible at small k. Alternative wording
can support a fact without matching the selected text. The export has 352
unobserved gaps. Keep the original source archive fixed for comparisons.

The 497 scored facts and the 59 answer-only checks in answer_constraints.json
partition the original 556 items. The checks cover prohibited answer claims
and a conditional time-unit conversion. Preserve them for generation tests.
Missed fact numbers are one-based within the scored facts. original_fact_numbers
maps these back to the original dataset, also one-based. Each fact needs one
complete alternative. Each alternative needs every span. Each question has equal
weight in the mean. Full coverage means every selected fact was matched.
Results include per-type metrics and document hits without evidence hits.
The evaluator tolerates LF/CRLF differences in the exported dataset hash.
