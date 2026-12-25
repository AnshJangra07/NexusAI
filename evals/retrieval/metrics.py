
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class RecallAtKMetric(BaseMetric):

   def __init__(
      self,
      k: int = 5,
      threshold: float = 0.7,
   ):
      if k < 1:
         raise ValueError("k must be positive.")

      if not 0 <= threshold <= 1:
         raise ValueError("Invalid threshold.")

      self.k = k
      self.threshold = threshold
      self.async_mode = False
      self.strict_mode = False
      self.include_reason = True
      self.evaluation_model = None

      self.score = None
      self.reason = None
      self.success = False
      self.error = None

   def measure(
      self,
      test_case: LLMTestCase,
      *args,
      **kwargs,
   ) -> float:

      self.error = None
      self.score = None
      self.success = False

      try:
         metadata = test_case.additional_metadata or {}

         relevant_ids = set(
               metadata["relevant_document_ids"]
         )

         retrieved_ids = metadata[
               "retrieved_document_ids"
         ]

         if not relevant_ids:
               raise ValueError(
                  "Recall requires at least one relevant document."
               )

         top_k = retrieved_ids[:self.k]

         matched_ids = set(top_k) & relevant_ids
         missed_ids = relevant_ids - matched_ids

         self.score = len(matched_ids) / len(relevant_ids)

         self.reason = (
               f"Retrieved {len(matched_ids)} out of "
               f"{len(relevant_ids)} relevant documents "
               f"within the top {self.k} results. "
               f"Missed documents: {sorted(missed_ids)}"
         )

         self.success = self.score >= self.threshold

         return self.score

      except Exception as exc:
         self.error = str(exc)
         self.success = False
         raise

   async def a_measure(
      self,
      test_case: LLMTestCase,
      *args,
      **kwargs,
   ) -> float:

      return self.measure(test_case, *args, **kwargs)

   def is_successful(self) -> bool:
      return (
         self.error is None
         and self.score is not None
         and self.score >= self.threshold
      )

   @property
   def __name__(self):
      return f"Recall@{self.k}"
