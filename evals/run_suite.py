"""Run retrieval + generation evals and write one snapshot for compare.py.

uv run --with deepeval==4.3.7 python -m evals.run_suite --baseline --limit 10
uv run --with deepeval==4.3.7 python -m evals.run_suite --limit 10 --label "with reranker"
uv run python -m evals.compare
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime

from evals import eval_generation, eval_retriever
from evals.config import MANIFEST_PATH, RESULTS_DIR
from evals.judge import judge_name


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="save as baseline.json")
    parser.add_argument("--label", default="")
    parser.add_argument("--limit", type=int, default=10, help="judged questions per group; 0 = all")
    args = parser.parse_args()

    retrieval = eval_retriever.run()  # free, always on all questions
    metrics = eval_retriever.flat_metrics(retrieval)
    metrics.update(eval_generation.run(args.limit))

    snapshot = {
        "metadata": {
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
            "label": args.label,
            "judge": judge_name(),
            "questions": args.limit or "all",
            "documents": json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["documents"],
            "config": retrieval["config"],
        },
        "metrics": metrics,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / ("baseline.json" if args.baseline else "candidate.json")
    path.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding="utf-8")
    for key in sorted(metrics):
        print(f"  {key:<48} {metrics[key]:.3f}")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
