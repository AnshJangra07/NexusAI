
import math
from abc import abstractmethod

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase


class RetrievalMetric(BaseMetric):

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
      self.error = None
      self.success = False

   def measure(
      self,
      test_case: LLMTestCase,
      *args,
      **kwargs,
   ) -> float:

      self.score = None
      self.reason = None
      self.error = None
      self.success = False

      try:
         metadata = test_case.additional_metadata or {}

         relevant = set(
               metadata["relevant_document_ids"]
         )

         retrieved = metadata[
               "retrieved_document_ids"
         ][:self.k]

         if not relevant:
               raise ValueError(
                  "No ground-truth documents."
               )

         self.score = self.calculate(
               relevant,
               retrieved,
         )

         matched = relevant.intersection(retrieved)

         self.reason = (
               f"{self.__name__} = {self.score:.4f}. "
               f"Matched documents: {sorted(matched)}. "
               f"Missed documents: "
               f"{sorted(relevant - matched)}."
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

   @abstractmethod
   def calculate(
      self,
      relevant: set[str],
      retrieved: list[str],
   ) -> float:
      raise NotImplementedError


class RecallAtKMetric(RetrievalMetric):

   def calculate(self, relevant, retrieved):
      return len(relevant.intersection(retrieved)) / len(
         relevant
      )

   @property
   def __name__(self):
      return f"Recall@{self.k}"


class PrecisionAtKMetric(RetrievalMetric):

   def calculate(self, relevant, retrieved):
      return len(relevant.intersection(retrieved)) / self.k

   @property
   def __name__(self):
      return f"Precision@{self.k}"


class HitAtKMetric(RetrievalMetric):

   def calculate(self, relevant, retrieved):
      return float(bool(relevant.intersection(retrieved)))

   @property
   def __name__(self):
      return f"Hit@{self.k}"


class MRRAtKMetric(RetrievalMetric):

   def calculate(self, relevant, retrieved):

      for rank, document_id in enumerate(
         retrieved, start=1
      ):
         if document_id in relevant:
               return 1.0 / rank

      return 0.0

   @property
   def __name__(self):
      return f"MRR@{self.k}"


class NDCGAtKMetric(RetrievalMetric):

   def calculate(self, relevant, retrieved):

      dcg = 0.0
      seen = set()

      for rank, document_id in enumerate(
         retrieved, start=1
      ):
         if (
               document_id in relevant
               and document_id not in seen
         ):
               dcg += 1.0 / math.log2(rank + 1)

         seen.add(document_id)

      ideal_count = min(len(relevant), self.k)

      idcg = sum(
         1.0 / math.log2(rank + 1)
         for rank in range(1, ideal_count + 1)
      )

      return dcg / idcg if idcg else 0.0

   @property
   def __name__(self):
      return f"nDCG@{self.k}"
