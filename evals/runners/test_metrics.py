
from deepeval import evaluate
from deepeval.test_case import LLMTestCase

from evals.retrieval.metrics import RecallAtKMetric


def main():

    test_case = LLMTestCase(
        input="Sample retrieval question",

        # No generation required for retrieval evaluation.
        actual_output="",

        additional_metadata={
            "relevant_document_ids": [
                "D1",
                "D2",
                "D3",
            ],
            "retrieved_document_ids": [
                "D4",
                "D1",
                "D5",
                "D2",
                "D6",
                "D7",
                "D8",
                "D3",
                "D9",
                "D10",
            ],
        },
    )

    metrics = [
        RecallAtKMetric(k=5, threshold=0.7),
        RecallAtKMetric(k=10, threshold=0.7),
    ]

    evaluate(
        test_cases=[test_case],
        metrics=metrics,
    )


if __name__ == "__main__":
    main()
