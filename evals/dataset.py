
import json
from pathlib import Path

from evals.corpus import active_corpus
from evals.models import GoldenQuestion


DATASET_PATH = (
   Path(__file__).resolve().parent
   / "data"
   / "questions.jsonl"
)


_CORPUS = active_corpus()
if _CORPUS is not None:
   DATASET_PATH = _CORPUS["dataset_path"]


def load_dataset(
   path: Path = DATASET_PATH,
) -> list[GoldenQuestion]:

   questions = []
   seen_ids = set()

   with path.open(encoding="utf-8") as file:

      for line_number, line in enumerate(file, start=1):

         if not line.strip():
               continue

         try:
               row = json.loads(line)

               question = GoldenQuestion(
                  question_id=row["question_id"],
                  question_type=row["question_type"],
                  source_types=tuple(row["source_types"]),
                  question=row["question"],
                  expected_answer=row["gold_answer"],
                  relevant_document_ids=tuple(
                     row["expected_doc_ids"]
                  ),
                  answer_facts=tuple(row["answer_facts"]),
               )

               if question.question_id in seen_ids:
                  raise ValueError("Duplicate question ID.")

               if not question.question.strip():
                  raise ValueError("Empty question.")

               if (
                  question.answerable
                  and not question.relevant_document_ids
               ):
                  raise ValueError(
                     "Answerable question has no relevant documents."
                  )

               seen_ids.add(question.question_id)
               questions.append(question)

         except (KeyError, TypeError, ValueError) as exc:
               raise ValueError(
                  f"Invalid dataset row {line_number}: {exc}"
               ) from exc

   if not questions:
      raise ValueError("Golden dataset is empty.")

   return questions


def load_retrieval_dataset(
   path: Path = DATASET_PATH,
) -> list[GoldenQuestion]:

   return [
      question
      for question in load_dataset(path)
      if question.answerable
      and question.relevant_document_ids
   ]


def load_unanswerable_dataset(
   path: Path = DATASET_PATH,
) -> list[GoldenQuestion]:

   return [
      question
      for question in load_dataset(path)
      if not question.answerable
   ]
