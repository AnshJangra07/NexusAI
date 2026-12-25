
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GoldenQuestion:
   question_id: str
   question_type: str
   source_types: tuple[str, ...]
   question: str
   expected_answer: str
   relevant_document_ids: tuple[str, ...]
   answer_facts: tuple[str, ...]

   @property
   def answerable(self) -> bool:
      return self.question_type != "info_not_found"
