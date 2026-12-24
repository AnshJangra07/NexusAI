"""Download EnterpriseRAG-Bench data and build a small Confluence subset.

uv run python -m evals.prepare_data                  # gold docs + 1000 random
uv run python -m evals.prepare_data --distractors -1 # every Confluence doc
"""

import argparse
import io
import json
import random
import shutil
import urllib.error
import urllib.request
import zipfile

from evals.config import DATA_DIR, DOCS_DIR, MANIFEST_PATH, QUESTIONS_PATH

REPO = "https://github.com/onyx-dot-app/EnterpriseRAG-Bench"
QUESTIONS_URL = (
    "https://raw.githubusercontent.com/onyx-dot-app/EnterpriseRAG-Bench/main/questions.jsonl"
)
SLICE_URL = REPO + "/releases/latest/download/confluence_slice_{:04d}.zip"


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as response:  # noqa: S310 (fixed https URLs)
        return response.read()


def load_documents() -> dict[str, tuple[str, str]]:
    """Return {dsid: (filename, text)} for all Confluence documents."""
    cache = DATA_DIR / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    documents = {}
    number = 1
    while True:
        path = cache / f"confluence_slice_{number:04d}.zip"
        if not path.exists():
            try:
                print(f"Downloading {path.name} ...")
                path.write_bytes(download(SLICE_URL.format(number)))
            except urllib.error.HTTPError as error:
                if error.code == 404 and number > 1:
                    break
                raise
        with zipfile.ZipFile(io.BytesIO(path.read_bytes())) as archive:
            for member in archive.namelist():
                if not member.endswith(".txt"):
                    continue
                name = member.rsplit("/", 1)[-1]
                dsid = name.split("__", 1)[0]
                documents[dsid] = (name, archive.read(member).decode("utf-8"))
        number += 1
    return documents


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--distractors", type=int, default=1000, help="-1 keeps all documents")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    text = download(QUESTIONS_URL).decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line]
    questions = [
        row
        for row in rows
        if row["source_types"] == ["confluence"] or row["question_type"] == "info_not_found"
    ]
    gold_ids = {doc_id for row in questions for doc_id in row["expected_doc_ids"]}

    documents = load_documents()
    missing = gold_ids - documents.keys()
    if missing:
        raise SystemExit(f"{len(missing)} gold documents not found, e.g. {sorted(missing)[:3]}")

    others = sorted(documents.keys() - gold_ids)
    if args.distractors >= 0:
        # seeded sampling, so everyone gets the same subset
        others = random.Random(args.seed).sample(others, min(args.distractors, len(others)))  # noqa: S311
    selected = sorted(gold_ids | set(others))

    shutil.rmtree(DOCS_DIR, ignore_errors=True)
    DOCS_DIR.mkdir(parents=True)
    for dsid in selected:
        name, text = documents[dsid]
        (DOCS_DIR / name).write_text(text, encoding="utf-8")

    QUESTIONS_PATH.write_text(
        "".join(json.dumps(row) + "\n" for row in questions), encoding="utf-8"
    )
    manifest = {"documents": len(selected), "gold_documents": len(gold_ids), "seed": args.seed}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"{len(questions)} questions, {len(gold_ids)} gold docs, {len(selected)} docs total")


if __name__ == "__main__":
    main()
