# V3B evidence pilot

41 selected questions, 159 source-anchored facts. These are AI-reviewed
pilot labels, not independently validated ground truth. They favor simpler
single-document questions. Keep this subset separate from regression gates.
The remaining 23 questions have 397 facts with unreviewed lexical suggestions
in pending.jsonl. Suggestions can be incomplete or wrong. Inspect the whole
source before accepting an answer, particularly for aggregation or conflicts.

Use the original local export and the questions file with its original line
endings. From the repository root run

    uv run --no-sync python -m evals.evidence.evaluate --partial --labels evals/evidence/reviewed.jsonl --results evals/reports/retrieval_v3b_results.jsonl --output evals/reports/evidence_pilot.json

To finish review, move complete questions into reviewed.jsonl after supplying
each fact's alternatives, removing suggestions, and setting reviewed to true.
Each alternative contains all passages required for that fact. Preserve the
answer_facts order. The start field is a zero-based raw character offset in
the indexed document. It equals source start_index plus the position of the
exact quote in the raw chunk. After all questions are reviewed omit --partial.

The original README describes quote-only mode for labels without start.
Anchored labels use the union of matching character intervals within each
source segment, ignoring whitespace. Non-whitespace text must match exactly.
The original chunk ID is only an alignment hint after text verification.
Unseen gaps between segments, ambiguous matches and changed source content
may prevent alignment. The scorer stops on uncertain mappings. For future
rechunking preserve cleaned source text and offsets before splitting.
An evidence miss may also mean a valid alternative wording was not labeled.
