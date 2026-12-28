"""Prepare an evidence report for MLflow without requiring the DeepEval environment."""
import math
from statistics import mean

KEYS = {f"{name}@{k}" for k in (5, 10)
        for name in ("EvidenceRecall", "EvidenceHit", "FullEvidenceCoverage")}


def prepare_evidence(report):
    details = report["details"]
    n = len(details)
    if not n or n != report["scored"] or n > report["total"]:
        raise ValueError("Evidence question count mismatch")
    if set(report["summary"]) != KEYS:
        raise ValueError("Expected six evidence metrics")
    metrics = {}
    groups = {}
    for row in details.values():
        groups.setdefault(row["question_type"], []).append(row)
        for key in KEYS:
            value = row["metrics"][key]
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"Invalid score for {key}")
    for key in sorted(KEYS):
        value = mean(row["metrics"][key] for row in details.values())
        if not math.isclose(value, report["summary"][key], abs_tol=1e-9):
            raise ValueError(f"Evidence mean mismatch for {key}")
        metrics[key] = value
        for group, rows in groups.items():
            metrics[f"by_type/{group}/{key}"] = mean(row["metrics"][key] for row in rows)
    for k in (5, 10):
        metrics[f"DocumentHitWithoutEvidence@{k}_count"] = sum(
            bool(row["doc_hit"][str(k)]) and not row["metrics"][f"EvidenceHit@{k}"]
            for row in details.values()
        )
    params = dict(questions_evaluated=n, questions_total=report["total"],
                  retrieval_facts=report["retrieval_facts"],
                  answer_constraints=report["answer_constraints"],
                  deepeval=report["deepeval"])
    params.update({f"{key}_sha256": value for key, value in report["sha256"].items()})
    tags = dict(label_status=report["label_status"], diagnostic="true",
                evaluation_status="partial" if report.get("partial") or n < report["total"]
                else "complete")
    return metrics, params, tags
