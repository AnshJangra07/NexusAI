
import json
import logging

from pydantic import BaseModel

from evals.judge import GroqJudge


class JudgeResponse(BaseModel):

    verdict: str
    reason: str


def main():

    logging.basicConfig(level=logging.INFO)

    judge = GroqJudge()

    print("Judge:", judge.get_model_name())

    response = judge.generate(
        prompt=(
            "Question: What is the capital of India?\n"
            "Answer: New Delhi.\n"
            "Evaluate whether the answer is correct. "
            "Return verdict as yes or no, "
            "along with a short reason."
        ),
        schema=JudgeResponse,
    )

    print("\nJudge response:")

    print(response.model_dump_json(indent=2))

    print("\nUsage:")

    print(
        json.dumps(
            judge.usage_summary(),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
