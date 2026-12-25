from math import isfinite
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

from langchain_core.documents import Document

from backend.app.core.logging import get_logger

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = get_logger(__name__)


class CrossEncoderReranker:
    """Lazy, shared second-stage relevance model."""

    def __init__(
        self,
        *,
        model_name: str,
        device: str,
        fp16: bool,
        batch_size: int,
        max_length: int,
    ) -> None:
        if fp16 and device != "cuda":
            raise ValueError("FP16 reranking requires CUDA.")

        self.model_name = model_name
        self.device = device
        self.fp16 = fp16
        self.batch_size = batch_size
        self.max_length = max_length
        self._model: CrossEncoder | None = None
        self._lock = Lock()

    def _load_model(self) -> "CrossEncoder":
        # Called only with the instance lock held.
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            if self.device == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA was requested for reranking but is unavailable.")

            model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=self.max_length,
            )
            if self.fp16:
                model.model.half()
            else:
                model.model.float()
            model.model.eval()
            self._model = model

            logger.info(
                "reranker_model_loaded",
                model=self.model_name,
                device=self.device,
                fp16=self.fp16,
            )

        return self._model

    def rerank(self, query: str, documents: list[Document]) -> list[Document]:
        if len(documents) < 2:
            return list(documents)

        import torch

        pairs = [
            (query, " ".join(document.page_content.split()))
            for document in documents
        ]
        started = perf_counter()

        # Avoid concurrent initialization and inference on the same model.
        with self._lock, torch.inference_mode():
            scores = self._load_model().predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )
            values = [float(score) for score in scores]

        if len(values) != len(documents) or not all(map(isfinite, values)):
            raise RuntimeError("Reranker returned invalid relevance scores.")

        ranked = sorted(
            zip(values, documents, strict=True),
            key=lambda item: item[0],
            reverse=True,
        )
        logger.info(
            "document_reranking_completed",
            model=self.model_name,
            candidate_count=len(documents),
            latency_ms=round((perf_counter() - started) * 1000, 2),
        )
        return [document for _, document in ranked]
