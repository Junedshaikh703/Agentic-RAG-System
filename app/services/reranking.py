import logging
import threading
from typing import cast

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

from app.config import settings
from app.models import RetrievedChunk

logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_LOCAL_MODEL_CACHE: dict[str, object] = {}
_VOYAGE_CLIENT_CACHE: dict[str, object] = {}


def clear_reranker_cache() -> None:
    """Clear cached reranker models and clients (mainly for tests)."""
    with _CACHE_LOCK:
        _LOCAL_MODEL_CACHE.clear()
        _VOYAGE_CLIENT_CACHE.clear()


class Reranker:
    def __init__(self) -> None:
        self.backend = settings.reranker_backend
        self._local_model: object | None = None
        self._voyage_client: object | None = None

    def _load_local_model(self) -> object:
        if self._local_model is None:
            model_name = settings.reranker_model
            with _CACHE_LOCK:
                cached = _LOCAL_MODEL_CACHE.get(model_name)
                if cached is None:
                    from sentence_transformers import CrossEncoder

                    cached = CrossEncoder(model_name)
                    _LOCAL_MODEL_CACHE[model_name] = cached
                self._local_model = cached
        return self._local_model

    def _load_voyage_client(self) -> object:
        if self._voyage_client is None:
            if not settings.voyage_api_key:
                raise ValueError("Voyage API key is required for voyage reranker backend")
            api_key = settings.voyage_api_key
            with _CACHE_LOCK:
                cached = _VOYAGE_CLIENT_CACHE.get(api_key)
                if cached is None:
                    import voyageai

                    cached = voyageai.Client(api_key=api_key)
                    _VOYAGE_CLIENT_CACHE[api_key] = cached
                self._voyage_client = cached
        return self._voyage_client

    
    @traceable(name="CrossEncoder_Rerank", run_type="retriever")
    def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        
        top_k = top_k or settings.reranker_initial_top_k
        top_k = min(top_k, len(chunks))

        try:
            if self.backend == "voyage":
                reranked = self._rerank_voyage(query, chunks, top_k)
            else:
                reranked = self._rerank_local(query, chunks, top_k)

            run_tree = get_current_run_tree()
            if run_tree is not None:
                run_tree.extra.setdefault("metadata", {}).update(
                    {
                        "reranker_backend": self.backend,
                        "reranker_model": settings.reranker_model if self.backend != "voyage" else settings.voyage_model,
                        "input_chunk_count": len(chunks),
                        "output_top_k": top_k,
                    }
                )
            return reranked
        except Exception:
            logger.exception("Reranking failed, returning original order")
            return chunks[:top_k]


    def _rerank_local(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        model = self._load_local_model()
        pairs = [[query, chunk.text] for chunk in chunks]
        scores = cast("list[float]", model.predict(pairs))

        scored = [
            RetrievedChunk(
                text=chunk.text,
                source=chunk.source,
                score=float(score),
                page_number=chunk.page_number,
            )
            for chunk, score in zip(chunks, scores, strict=True)
        ]
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored[:top_k]


    def _rerank_voyage(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        client = self._load_voyage_client()
        documents = [chunk.text for chunk in chunks]
        result = client.rerank(
            query=query,
            documents=documents,
            model=settings.voyage_model,
            top_k=top_k,
        )

        # Map results back to RetrievedChunk
        reranked: list[RetrievedChunk] = []
        for item in result.results:
            idx = item.index
            chunk = chunks[idx]
            reranked.append(
                RetrievedChunk(
                    text=chunk.text,
                    source=chunk.source,
                    score=float(item.relevance_score),
                    page_number=chunk.page_number,
                )
            )
        return reranked
