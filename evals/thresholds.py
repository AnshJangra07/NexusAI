"""Policy shared by DeepEval diagnostics and offline retrieval quality gates."""
from math import isfinite
from pathlib import Path

import yaml

POLICY_PATH = Path(__file__).resolve().parent / "thresholds.yaml"
METRIC_CONTRACT = "document-id-retrieval-v1"
METRICS = (
    "Recall@5", "Recall@10", "Precision@5", "Precision@10",
    "Hit@5", "Hit@10", "MRR@10", "nDCG@10",
)
QUALITY_METRICS = set(METRICS) - {"Precision@5", "Precision@10"}


def number(value, name, *, upper=None):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or value < 0
        or (upper is not None and value > upper)
    ):
        raise ValueError(f"Invalid numeric value: {name}")
    return float(value)


def load_policy(path=POLICY_PATH):
    try:
        policy = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("Invalid threshold YAML.") from exc
    if not isinstance(policy, dict) or policy.get("version") != 1:
        raise ValueError("Unsupported threshold policy version.")
    for section, keys in (
        ("diagnostic", set(METRICS)),
        ("minimum", QUALITY_METRICS),
        ("target", QUALITY_METRICS),
    ):
        values = policy.get(section)
        if not isinstance(values, dict) or set(values) != keys:
            raise ValueError(f"Unexpected metric names in policy section: {section}")
        for name, value in values.items():
            number(value, f"{section}.{name}", upper=1)

    for name in QUALITY_METRICS:
        if policy["target"][name] < policy["minimum"][name]:
            raise ValueError(f"Target below minimum: {name}")

    number(policy["regression"]["max_absolute_metric_drop"], "regression tolerance", upper=1)
    number(policy["latency"]["p95_max_ms"], "p95 latency")
    if policy["latency"]["p95_max_ms"] <= 0 or type(policy["latency"]["enforce"]) is not bool:
        raise ValueError("Invalid latency policy.")
    return policy
