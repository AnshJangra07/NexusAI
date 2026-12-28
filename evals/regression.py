"""Read-only quality gates for saved retrieval artifacts; no model or API calls."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from statistics import mean

from evals.dataset import DATASET_PATH, load_retrieval_dataset
from evals.thresholds import (
    METRIC_CONTRACT,
    METRICS,
    POLICY_PATH,
    load_policy,
    number,
)

EPSILON = 1e-9


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def index_rows(rows, label):
    indexed = {}
    for row in rows:
        key = row["question_id"]
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"Invalid or duplicate question ID in {label}: {key!r}")
        indexed[key] = row
    return indexed


def score_map(values, label):
    if not isinstance(values, dict) or set(values) != set(METRICS):
        raise ValueError(f"Missing or unexpected metrics in {label}.")
    return {name: number(values[name], f"{label}.{name}", upper=1) for name in METRICS}


def verify_means(scores, question_scores):
    for name in METRICS:
        actual = mean(row[name] for row in question_scores.values())
        if not math.isclose(scores[name], actual, rel_tol=0, abs_tol=EPSILON):
            raise ValueError(f"Aggregate {name} does not match per-question scores.")


def load_run(report_path, results_path, dataset_path=DATASET_PATH):
    """Verify a full matched dataset, DeepEval report and raw retrieval artifact."""
    report = read_json(report_path)
    raw = [
        json.loads(line)
        for line in Path(results_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    gold = {
        q.question_id: {
            "question_type": q.question_type,
            "source_types": sorted(q.source_types),
            "question": q.question,
            "expected_answer": q.expected_answer,
            "relevant_document_ids": sorted(set(q.relevant_document_ids)),
            "answer_facts": list(q.answer_facts),
        }
        for q in load_retrieval_dataset(Path(dataset_path))
    }
    raw_by_id = index_rows(raw, "retrieval artifact")
    cases = index_rows(report["test_results"], "DeepEval report")

    if not gold or set(raw_by_id) != set(gold) or set(cases) != set(gold):
        raise ValueError("Question IDs differ from the full answerable dataset (partial or wrong run).")
    if report["questions_evaluated"] != len(gold):
        raise ValueError("Reported question count does not match dataset.")
    if report.get("metric_contract", METRIC_CONTRACT) != METRIC_CONTRACT:
        raise ValueError("Incompatible retrieval metric contract.")
    raw_hash = file_hash(results_path)
    if "input_sha256" in report and report["input_sha256"] != raw_hash:
        raise ValueError("Report was produced from a different retrieval artifact.")

    question_scores = {}
    latencies = []
    for qid, expected in gold.items():
        source, case = raw_by_id[qid], cases[qid]
        for field in ("question", "question_type", "expected_answer"):
            if source[field] != expected[field] or case[field] != expected[field]:
                raise ValueError(f"Mismatched {field} for {qid}.")
        if sorted(set(source["relevant_document_ids"])) != expected["relevant_document_ids"]:
            raise ValueError(f"Gold document IDs changed for {qid}.")
        if source["answer_facts"] != expected["answer_facts"]:
            raise ValueError(f"Gold answer facts changed for {qid}.")
        top_k = source["top_k"]
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 10:
            raise ValueError(f"Insufficient retrieval depth for {qid}.")
        if not isinstance(source["retrieved_chunks"], list):
            raise ValueError(f"Invalid retrieved chunks for {qid}.")
        latency = number(source["latency_ms"], f"{qid} latency")
        if not math.isclose(
            number(case["latency_ms"], f"{qid} report latency"),
            latency,
            rel_tol=0,
            abs_tol=EPSILON,
        ):
            raise ValueError(f"Report and retrieval latency mismatch for {qid}.")
        latencies.append(latency)
        metrics = {}
        for item in case["metrics"]:
            name = item["name"]
            if name in metrics or item.get("error"):
                raise ValueError(f"Duplicate or failed metric for {qid}: {name}")
            metrics[name] = item["score"]
        question_scores[qid] = score_map(metrics, qid)

    scores = score_map(report["metrics"], "report summary")
    verify_means(scores, question_scores)
    return {
        "schema_version": 1,
        "metric_contract": METRIC_CONTRACT,
        "dataset_fingerprint": canonical_hash(gold),
        "dataset_file_sha256": file_hash(dataset_path),
        "report_sha256": file_hash(report_path),
        "results_sha256": raw_hash,
        "legacy_report_without_input_hash": "input_sha256" not in report,
        "questions_evaluated": len(gold),
        "metrics": scores,
        "question_scores": question_scores,
        "latency_ms": {
            "mean": mean(latencies),
            "p95": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        },
    }


def validate_baseline(baseline, run):
    if baseline.get("schema_version") != 1 or baseline.get("metric_contract") != METRIC_CONTRACT:
        raise ValueError("Unsupported baseline version or metric contract.")
    if baseline.get("dataset_fingerprint") != run["dataset_fingerprint"]:
        raise ValueError("Baseline and current answerable datasets differ.")
    if baseline.get("questions_evaluated") != run["questions_evaluated"]:
        raise ValueError("Baseline question count differs.")
    cases = baseline["question_scores"]
    if set(cases) != set(run["question_scores"]):
        raise ValueError("Baseline and current question IDs differ.")
    for qid, values in cases.items():
        score_map(values, f"baseline.{qid}")
    verify_means(score_map(baseline["metrics"], "baseline"), cases)


def check_run(run, policy, baseline=None):
    checks = []
    for section, blocking in (("minimum", True), ("target", False)):
        for name, threshold in policy[section].items():
            actual = run["metrics"][name]
            checks.append({
                "type": section, "metric": name, "actual": actual,
                "threshold": threshold, "passed": actual + EPSILON >= threshold,
                "blocking": blocking,
            })

    tolerance = policy["regression"]["max_absolute_metric_drop"]
    paired = {}
    if baseline is not None:
        validate_baseline(baseline, run)
        for name in METRICS:
            old = baseline["metrics"][name]
            new = run["metrics"][name]
            checks.append({
                "type": "regression", "metric": name, "actual": new,
                "baseline": old, "delta": new - old, "threshold": max(0.0, old - tolerance),
                "passed": new + EPSILON >= old - tolerance, "blocking": True,
            })
            changes = [
                {
                    "question_id": qid,
                    "baseline": baseline["question_scores"][qid][name],
                    "current": values[name],
                    "delta": values[name] - baseline["question_scores"][qid][name],
                }
                for qid, values in sorted(run["question_scores"].items())
            ]
            paired[name] = {
                "improved": [item for item in changes if item["delta"] > EPSILON],
                "regressed": [item for item in changes if item["delta"] < -EPSILON],
                "unchanged": sum(abs(item["delta"]) <= EPSILON for item in changes),
            }

    latency = run["latency_ms"]["p95"]
    budget = policy["latency"]["p95_max_ms"]
    checks.append({
        "type": "latency", "metric": "p95_ms", "actual": latency,
        "threshold": budget, "passed": latency <= budget,
        "blocking": policy["latency"]["enforce"],
    })
    return {
        "schema_version": 1,
        "passed": all(check["passed"] for check in checks if check["blocking"]),
        "checks": checks,
        "questions_evaluated": run["questions_evaluated"],
        "dataset_fingerprint": run["dataset_fingerprint"],
        "metric_contract": run["metric_contract"],
        "report_sha256": run["report_sha256"],
        "results_sha256": run["results_sha256"],
        "legacy_report_without_input_hash": run["legacy_report_without_input_hash"],
        "baseline_report_sha256": baseline["report_sha256"] if baseline is not None else None,
        "metrics": run["metrics"],
        "latency_ms": run["latency_ms"],
        "paired_question_changes": paired,
    }


def write_json(path, value):
    path = Path(path)
    if path.exists():
        raise ValueError(f"Refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects approved baselines and report history.
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def print_gate(gate):
    print("\nRETRIEVAL QUALITY GATES")
    print("=" * 77)
    print(f"Questions: {gate['questions_evaluated']}")
    if gate["legacy_report_without_input_hash"]:
        print("Legacy report: paired against raw results; no original input hash recorded.")
    for check in gate["checks"]:
        status = "PASS" if check["passed"] else ("FAIL" if check["blocking"] else "MONITOR")
        op = "<=" if check["type"] == "latency" else ">="
        print(
            f"{check['type']:<12} {check['metric']:<15} "
            f"{check['actual']:>9.4f} {op} {check['threshold']:<9.4f} {status}"
        )
    for name, stats in gate["paired_question_changes"].items():
        print(
            f"{name:<15} improved={len(stats['improved'])} "
            f"regressed={len(stats['regressed'])} unchanged={stats['unchanged']}"
        )
    print("Overall:", "PASS" if gate["passed"] else "FAIL")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("freeze", "check"):
        command = commands.add_parser(name)
        command.add_argument("--report", type=Path, required=True)
        command.add_argument("--results", type=Path, required=True)
        command.add_argument("--dataset", type=Path, default=DATASET_PATH)
        command.add_argument("--policy", type=Path, default=POLICY_PATH)
        command.add_argument("--output", type=Path, required=True)
        if name == "check":
            command.add_argument("--baseline", type=Path)
        else:
            command.add_argument("--name", required=True)
    args = parser.parse_args()
    try:
        policy = load_policy(args.policy)
        run = load_run(args.report, args.results, args.dataset)
        baseline = (
            read_json(args.baseline)
            if args.command == "check" and args.baseline is not None
            else None
        )
        gate = check_run(run, policy, baseline)
        gate["policy_sha256"] = file_hash(args.policy)
        print_gate(gate)
        if args.command == "freeze":
            if not gate["passed"]:
                print("Baseline not frozen: minimum quality gates failed.", file=sys.stderr)
                return 1
            run["name"] = args.name
            run["approval_policy_sha256"] = gate["policy_sha256"]
            write_json(args.output, run)
        else:
            write_json(args.output, gate)
        print(f"Saved: {args.output}")
        return 0 if gate["passed"] else 1
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Invalid evaluation input: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
