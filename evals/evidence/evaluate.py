"""Score reviewed fact-level quotes against production retrieval JSONL."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from evals.evidence.alignment import SourceMap
from evals.dataset import DATASET_PATH, load_retrieval_dataset
from evals.evidence.export_sources import DEFAULT


def norm(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Expected nonempty text")
    return " ".join(text.split())


def index(path):
    result = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            row = json.loads(line)
            key = row["question_id"]
            if key in result:
                raise ValueError(f"Duplicate question {key}")
            result[key] = row
    return result


CONSTRAINTS = Path(__file__).with_name("answer_constraints.json")


def retrieval_facts(q, exclusions):
    """Keep generation-only checks out of the retrieval denominator."""
    skipped = exclusions.get(q.question_id, [])
    if not isinstance(skipped, list) or len(set(skipped)) != len(skipped):
        raise ValueError("Invalid constraint list")
    if not set(skipped).issubset(q.answer_facts):
        raise ValueError(f"Dataset changed for {q.question_id}")
    if any(not fact.startswith(("The answer must not", "Do not", "The response must not",
                                "If the answer mentions the token TTL in minutes,"))
           for fact in skipped):
        raise ValueError("Only answer constraints can be excluded")
    return [fact for fact in q.answer_facts if fact not in skipped]


def validate(q, label, sources, exclusions=None):
    facts = label["facts"]
    if not facts or [f["fact"] for f in facts] != retrieval_facts(q, exclusions or {}):
        raise ValueError(f"Missing or changed facts for {q.question_id}")
    if label.get("reviewed") is not True:
        raise ValueError(f"Unreviewed evidence for {q.question_id}")
    for fact in facts:
        if not fact["alternatives"]:
            raise ValueError("Missing evidence alternatives")
        for group in fact["alternatives"]:
            if not group:
                raise ValueError("Empty evidence group")
            for span in group:
                doc, quote = span["document_id"], norm(span["quote"])
                if doc not in q.relevant_document_ids or not any(
                        quote in text for text in sources.get(doc, ())):
                    raise ValueError(f"Unverified quote in {q.question_id} / {doc}")


def score(facts, chunks, k, source_map=None):
    ranges = source_map.ranges(chunks[:k]) if source_map else None
    texts = defaultdict(list)
    for chunk in chunks[:k]:
        texts[chunk["document_id"]].append(norm(chunk["content"]))

    def found(span):
        if source_map and "start" in span:
            return source_map.covers(span, ranges)
        quote = norm(span["quote"])
        return any(quote in t for t in texts[span["document_id"]])

    hits = [any(all(found(span) for span in group) for group in f["alternatives"])
            for f in facts]
    return {f"EvidenceRecall@{k}": mean(hits), f"EvidenceHit@{k}": int(any(hits)),
            f"FullEvidenceCoverage@{k}": int(all(hits))}, [
                i for i, hit in enumerate(hits, 1) if not hit]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(dataset, labels, results, archive, partial=False, deepeval=False):
    questions = {q.question_id: q for q in load_retrieval_dataset(dataset)}
    exclusions = json.loads(CONSTRAINTS.read_text(encoding="utf-8"))

    gold, runs = index(labels), index(results)
    if not gold or not gold.keys() <= questions.keys() or not gold.keys() <= runs.keys():
        raise ValueError("Unknown or missing question IDs")
    if not partial and not (questions.keys() == gold.keys() == runs.keys()):
        raise ValueError("Incomplete baseline. Use --partial for a diagnostic subset only.")
    sources = defaultdict(list)
    records = []
    with ZipFile(archive) as z:
        raw = dataset.read_bytes().replace(b"\r\n", b"\n")
        hashes = {hashlib.sha256(b).hexdigest() for b in (raw, raw.replace(b"\n", b"\r\n"))}
        if json.loads(z.read("manifest.json"))["dataset_sha256"] not in hashes:
            raise ValueError("Source export belongs to a different dataset")
        for line in z.open("sources.jsonl"):
            row = json.loads(line)
            records.append(row)
            sources[row["document_id"]].append(norm(row["content"]))
    source_map = SourceMap(records)
    details = {}
    for key, label in gold.items():
        q, run = questions[key], runs[key]
        validate(q, label, sources, exclusions)
        for fact in label["facts"]:
            for group in fact["alternatives"]:
                for span in group:
                    if "start" in span:
                        source_map.locate(span["document_id"], span["start"], span["quote"])
        chunks = run["retrieved_chunks"]
        if (run["question"] != q.question or run["top_k"] < 10
                or set(run["relevant_document_ids"]) != set(q.relevant_document_ids)
                or len(chunks) > run["top_k"]
                or any(c["rank"] != i or not c["document_id"]
                       for i, c in enumerate(chunks, 1))):
            raise ValueError(f"Invalid retrieval row {key}")
        metrics, missed = {}, {}
        for k in (5, 10):
            values, missed[str(k)] = score(label["facts"], chunks, k, source_map)
            metrics.update(values)
        if deepeval:
            from evals.evidence.metrics import measure_case
            metrics = measure_case(q.question, label["facts"], chunks, source_map)
        original = [n for n, fact in enumerate(q.answer_facts, 1)
                    if fact not in exclusions.get(key, [])]
        details[key] = dict(metrics=metrics, missed_fact_numbers=missed,
                            original_fact_numbers=original, question_type=q.question_type,
                            doc_hit={str(k): any(c["document_id"] in q.relevant_document_ids
                                                for c in chunks[:k]) for k in (5, 10)})
    summary = {m: mean(d["metrics"][m] for d in details.values())
               for m in next(iter(details.values()))["metrics"]}
    by_type = {}
    for category in sorted({row["question_type"] for row in details.values()}):
        group = [row for row in details.values() if row["question_type"] == category]
        by_type[category] = dict(count=len(group), metrics={
            name: mean(row["metrics"][name] for row in group) for name in summary
        })
    return dict(summary=summary, by_type=by_type, label_status="AI-selected, pending independent review",
                retrieval_facts=sum(len(x["facts"]) for x in gold.values()),
                answer_constraints=sum(len(exclusions.get(key, [])) for key in gold),
                document_hit_without_evidence={
                    str(k): [key for key, row in details.items()
                             if row["doc_hit"][str(k)] and not row["metrics"][f"EvidenceHit@{k}"]]
                    for k in (5, 10)},
                deepeval=deepeval, partial=partial, diagnostic=True, scored=len(gold), total=len(questions),
                sha256=dict(dataset=digest(dataset), constraints=digest(CONSTRAINTS), labels=digest(labels),
                            results=digest(results), sources=digest(archive)), details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=DEFAULT)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--deepeval", action="store_true")
    args = parser.parse_args()
    report = evaluate(DATASET_PATH, args.labels, args.results, args.sources, args.partial, args.deepeval)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    print(f"Scored {report['scored']}/{report['total']} questions")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
