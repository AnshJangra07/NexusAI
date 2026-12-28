"""Optional DeepEval adapter for the evaluation virtual environment."""
from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase

from evals.evidence.evaluate import score


class EvidenceMetric(BaseMetric):
    def __init__(self, name, k, threshold=1.0, source_map=None):
        self.source_map = source_map
        self.name = name
        self.k = k
        self.threshold = threshold
        self.async_mode = False
        self.strict_mode = False
        self.evaluation_model = None
        self.error = None

    @property
    def __name__(self):
        return f"{self.name}@{self.k}"

    def measure(self, test_case, *args, **kwargs):
        data = test_case.additional_metadata
        values, missed = score(data["facts"], data["chunks"], self.k, self.source_map)
        self.score = float(values[self.__name__])
        self.reason = f"Missed fact numbers: {missed}"
        self.success = self.score >= self.threshold
        return self.score

    async def a_measure(self, test_case, *args, **kwargs):
        return self.measure(test_case)

    def is_successful(self):
        return self.error is None and getattr(self, "success", False)


def measure_case(question, facts, chunks, source_map=None):
    case = LLMTestCase(input=question, actual_output="",
                       retrieval_context=[c["content"] for c in chunks],
                       additional_metadata={"facts": facts, "chunks": chunks})
    metrics = [EvidenceMetric(name, k, source_map=source_map) for k in (5, 10)
               for name in ("EvidenceRecall", "EvidenceHit", "FullEvidenceCoverage")]
    return {m.__name__: m.measure(case) for m in metrics}
