from functools import lru_cache
from threading import Lock

from backend.app.core.config import settings
from backend.app.retrieval.reranker import CrossEncoderReranker
from backend.app.retrieval.service import RetrievalService, VectorStoreProtocol

_reranker_lock = Lock()


@lru_cache(maxsize=1)
def _get_reranker(
    model_name: str,
    device: str,
    fp16: bool,
    batch_size: int,
    max_length: int,
) -> CrossEncoderReranker:
    return CrossEncoderReranker(
        model_name=model_name,
        device=device,
        fp16=fp16,
        batch_size=batch_size,
        max_length=max_length,
    )


def get_retrieval_service(*, vector_store: VectorStoreProtocol) -> RetrievalService:
    """Construct the same retrieval pipeline for the API and evaluation."""
    reranker = None
    if settings.retrieval_reranking_enabled:
        with _reranker_lock:
            reranker = _get_reranker(
                settings.reranker_model_name,
                settings.reranker_device,
                settings.reranker_fp16,
                settings.reranker_batch_size,
                settings.reranker_max_length,
            )

    return RetrievalService(
        vector_store=vector_store,
        default_k=settings.retrieval_top_k,
        max_k=20,
        reranker=reranker,
        reranker_candidate_k=settings.reranker_candidate_k,
    )
