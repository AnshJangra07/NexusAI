"""Shared LCEL prompt -> scoped provider -> strictly validated Pydantic output."""
from typing import Any

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.outputs import Generation
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel


class StrictPydanticParser(PydanticOutputParser):
    """Reject incomplete JSON, prose and markdown; never repair an invalid answer."""

    def parse_result(self, result: list[Generation], *, partial: bool = False):
        return self.pydantic_object.model_validate_json(result[0].text)


def structured_chain(
    provider: Any, system_prompt: str, response_model: type[BaseModel],
    schema_name: str, *, native: bool = True,
):
    """Keep the existing provider's native schema, retry and timeout policies.

    Router/planner retain their previous JSON-in-text calls; other nodes use
    generate_structured (native schema on supported Groq models).
    """
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{system_prompt}"), ("human", "{user_prompt}"),
    ]).partial(system_prompt=system_prompt)
    schema = response_model.model_json_schema()

    def call_model(value):
        system, user = value.to_messages()
        kwargs = {"system_prompt": system.content, "user_prompt": user.content}
        if native:
            return provider.generate_structured(**kwargs, schema_name=schema_name, schema=schema)
        return provider.generate(**kwargs)

    return (
        prompt | RunnableLambda(call_model, name=schema_name + "_model")
        | StrictPydanticParser(pydantic_object=response_model)
    ).with_config(run_name=schema_name)
