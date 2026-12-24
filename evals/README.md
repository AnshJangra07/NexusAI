# NexusAI evals

Data: the Confluence subset of
[EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench).
Subset scores are not comparable with the public leaderboard.

```bash
# DeepEval is added per command with --with: `uv add` cannot install it,
# because it needs an older `click` than the app does.

uv run python -m evals.prepare_data --distractors 100   # small first run
uv run python -m evals.ingest
uv run python -m evals.eval_retriever                   # free, no LLM
uv run --with deepeval==4.3.7 python -m evals.eval_generation --limit 2        # uses LLM calls

uv run --with deepeval==4.3.7 python -m evals.run_suite --baseline --limit 10
uv run --with deepeval==4.3.7 python -m evals.run_suite --limit 10 --label "my change"
uv run python -m evals.compare
```

Judge: Groq by default (`GROQ_API_KEY`). To use OpenAI set `EVAL_JUDGE=openai`
in the shell. `EVAL_JUDGE_MODEL` overrides the model.

Add `.deepeval/` to the root `.gitignore`.
