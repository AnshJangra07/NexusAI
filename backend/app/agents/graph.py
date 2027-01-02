from langgraph.graph import END, START, StateGraph

from backend.app.agents.answer_verifier import AnswerVerifier
from backend.app.agents.context_optimizer import ContextOptimizer
from backend.app.agents.evidence_checker import EvidenceChecker
from backend.app.agents.query_analyzer import QueryAnalysis, QueryAnalyzer
from backend.app.agents.query_decomposer import QueryDecomposer
from backend.app.agents.query_refiner import QueryRefiner
from backend.app.agents.state import AgentState, RAGInput
from backend.app.core.exceptions import RetrievalError, VectorStoreError
from backend.app.core.logging import get_logger
from backend.app.generation import GroundedAnswerService
from backend.app.retrieval import RetrievalResult, RetrievalService

logger = get_logger(__name__)


def build_rag_graph(
    *,
    retrieval_service: RetrievalService,
    generation_service: GroundedAnswerService | None,
    query_analyzer: QueryAnalyzer | None = None,
    query_decomposer: QueryDecomposer | None = None,
    evidence_checker: EvidenceChecker | None = None,
    query_refiner: QueryRefiner | None = None,
    context_optimizer: ContextOptimizer | None = None,
    answer_verifier: AnswerVerifier | None = None,
    adaptive: bool = False,
):
    """Compile a scoped LangGraph; the optional suffix is assembled once."""
    if answer_verifier is not None and generation_service is None:
        raise ValueError("Answer verification requires a generation service.")

    if adaptive and (query_analyzer is None or generation_service is None):
        raise ValueError("Adaptive RAG requires routing and generation.")

    async def analyze(state: AgentState) -> dict:
        query, k = retrieval_service.validate_request(query=state["query"], k=state["k"])
        analysis = (
            await query_analyzer.analyze(query) if query_analyzer is not None
            else QueryAnalysis(route="direct", source="disabled")
        )
        return {"query": query, "k": k, "query_analysis": analysis}

    async def plan_retrieval(state: AgentState) -> dict:
        if query_decomposer is None:
            return {"retrieval_queries": (state["query"],), "retrieval_plan_source": "disabled"}
        plan = await query_decomposer.decompose(state["query"])
        return {"retrieval_queries": plan.queries, "retrieval_plan_source": plan.source}

    async def search(state: AgentState, subqueries: tuple[str, ...]) -> RetrievalResult:
        # The scoped service always receives the original document filter.
        return await retrieval_service.retrieve(
            query=state["query"], k=state["k"], document_id=state["document_id"],
            subqueries=subqueries,
        )

    async def retrieve(state: AgentState) -> dict:
        queries = state.get("retrieval_queries", (state["query"],))
        result = await search(state, queries[1:])
        updates = {
            "retrieval_result": result, "retry_attempts": 0,
            "retry_status": "disabled" if query_refiner is None else
                "not_needed" if result.has_context else "pending",
        }
        if adaptive:
            analysis = state["query_analysis"]
            # Only a positive router decision with retrieved context takes the
            # fast path. Failed routing or empty retrieval keeps the full path.
            updates["execution_path"] = (
                "classic" if analysis.route == "direct" and analysis.source == "llm"
                and result.has_context else "agentic"
            )
        return updates

    async def retry_retrieval(state: AgentState) -> dict:
        if query_refiner is None:
            raise RuntimeError("Graph node is not configured: query_refiner.")
        refinement = await query_refiner.refine(state["retrieval_result"])
        updates = {"retry_refinement": refinement}
        if refinement.query is None:
            return {**updates, "retry_status": "skipped"}
        existing = {
            " ".join(q.split()).casefold()
            for q in state.get("retrieval_queries", (state["query"],))
        }
        if refinement.query.casefold() in existing:
            return {**updates, "retry_status": "duplicate"}
        updates.update(retry_queries=(state["query"], refinement.query), retry_attempts=1)
        try:
            result = await search(state, (refinement.query,))
        except (RetrievalError, VectorStoreError) as exc:
            logger.warning("adaptive_retrieval_failed", error_type=type(exc).__name__)
            return {**updates, "retry_status": "retrieval_error"}
        return (
            {**updates, "retrieval_result": result, "retry_status": "recovered"}
            if result.has_context else {**updates, "retry_status": "still_empty"}
        )

    def generation_context(state: AgentState) -> RetrievalResult:
        optimization = state.get("context_optimization")
        return optimization.result if optimization is not None else state["retrieval_result"]

    async def optimize_context(state: AgentState) -> dict:
        if context_optimizer is None:
            raise RuntimeError("Graph node is not configured: context_optimizer.")
        return {"context_optimization": context_optimizer.optimize(
            state["retrieval_result"],
            generation_limit=generation_service.max_context_characters
            if generation_service is not None else None,
        )}

    async def assess_evidence(state: AgentState) -> dict:
        if evidence_checker is None:
            raise RuntimeError("Graph node is not configured: evidence_checker.")
        return {"evidence_assessment": await evidence_checker.assess(generation_context(state))}

    async def generate(state: AgentState) -> dict:
        if generation_service is None:
            raise RuntimeError("Graph node is not configured: generation_service.")
        return {"generated_answer": await generation_service.generate(
            retrieval_result=generation_context(state),
        )}

    async def verify_answer(state: AgentState) -> dict:
        if answer_verifier is None:
            raise RuntimeError("Graph node is not configured: answer_verifier.")
        # Diagnostic only: preserve the original answer and never trigger retries.
        return {"answer_verification": await answer_verifier.verify(state["generated_answer"])}

    builder = StateGraph(AgentState, input_schema=RAGInput)
    builder.add_node("analyze", analyze)
    builder.add_node("plan_retrieval", plan_retrieval)
    builder.add_node("retrieve", retrieve)
    builder.add_edge(START, "analyze")
    builder.add_conditional_edges(
        "analyze", lambda state: state["query_analysis"].route,
        {"direct": "retrieve", "complex": "plan_retrieval"},
    )
    builder.add_edge("plan_retrieval", "retrieve")

    # Keep the configured Agentic suffix intact; Adaptive can skip it for
    # direct questions and use the same raw-context generation as Classic.
    suffix = [
        (name, node)
        for enabled, name, node in (
            (context_optimizer is not None, "optimize_context", optimize_context),
            (evidence_checker is not None, "assess_evidence", assess_evidence),
            (generation_service is not None, "generate", generate),
            (answer_verifier is not None, "verify_answer", verify_answer),
        ) if enabled
    ]
    for name, node in suffix:
        builder.add_node(name, node)
    terminal_path = [name for name, _ in suffix] + [END]
    for source, target in zip(terminal_path, terminal_path[1:], strict=False):
        if adaptive and source == "generate" and target == "verify_answer":
            builder.add_conditional_edges(
                source,
                lambda state: state["execution_path"],
                {"classic": END, "agentic": target},
            )
        else:
            builder.add_edge(source, target)

    next_node = terminal_path[0]
    paths = {"continue": next_node}
    if adaptive:
        paths["fast"] = "generate"
    if query_refiner is not None:
        builder.add_node("retry_retrieval", retry_retrieval)
        builder.add_edge("retry_retrieval", next_node)
        paths["retry"] = "retry_retrieval"

    def after_retrieval(state: AgentState) -> str:
        if query_refiner is not None and not state["retrieval_result"].has_context:
            return "retry"
        return "fast" if state.get("execution_path") == "classic" else "continue"

    if adaptive or query_refiner is not None:
        builder.add_conditional_edges("retrieve", after_retrieval, paths)
    else:
        builder.add_edge("retrieve", next_node)
    return builder.compile()
