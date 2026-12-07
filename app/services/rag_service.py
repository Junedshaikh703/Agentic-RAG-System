from __future__ import annotations

import json
import threading
from typing import Any

from langsmith import traceable
from loguru import logger

from app.config import settings
from app.models import (
    CRAGEvaluation,
    ChatResponse,
    ResponseMetadata,
    RetrievedChunk,
    RetrievedChunkPreview,
)
from app.security.spotlighting import build_spotlighted_context
from app.security.system_prompt import build_system_prompt
from app.services.crag import classify_evidence, crag_pipeline, grade_chunks
from app.services.embedding_service import embed_texts
from app.services.hyde import HyDERetriever
from app.services.llm_service import generate, generate_with_json
from app.services.query_cache_service import query_cache
from app.services.reranking import Reranker
from app.services.self_reflective import reflect_on_answer, should_regenerate
from app.services.sparse_vector_service import fuse_rrf
from app.services.vector_store import hybrid_search, search, sparse_search

_telemetry_local = threading.local()


def _set_telemetry(data: dict[str, Any]) -> None:
    _telemetry_local.current = data


def _get_telemetry() -> dict[str, Any]:
    return getattr(_telemetry_local, "current", None) or {}

_PLANNER_SYSTEM_PROMPT = """You are an Adaptive Retrieval Planner for a Kubernetes IT-Operations RAG system.
Analyze the incoming user question and select the most appropriate initial retrieval configuration.

Available retrieval parameters:
1. "search_mode":
   - "dense": Best for straightforward, conceptual, or definitional Kubernetes questions (e.g., "What is a Pod?", "How do containers share resources?").
   - "sparse": Best for pure exact-token lookup when semantic context is secondary.
   - "hybrid": Best when the question includes specific technical terms, error codes, camelCase identifiers, CLI flags, or compares multiple Kubernetes objects (e.g., "ErrImagePull", "nodeSelector", "OOMKilled", "StatefulSet vs Deployment", "RBAC").
2. "enable_rerank" (boolean):
   - Set true when precision filtering across candidate chunks is needed (e.g., technical questions, comparisons, troubleshooting, or noise-prone topics).
   - Set false only for very simple, direct concept definitions where dense search alone is sufficient.
3. "enable_hyde" (boolean):
   - Set true ONLY when the user describes a problem, symptom, or goal in everyday/layman language without using standard Kubernetes resource names (vocabulary gap, e.g., "How do I keep my app running if a server dies?", "What stops a tenant from using all the CPU?").
   - Set false when the question already contains Kubernetes technical terms or is ultra-short/vague.
4. "enable_crag" (boolean):
   - Set true ONLY when the question asks about topics outside static Kubernetes documentation (e.g., weather, general science), third-party external tools (e.g., ArgoCD), or latest/specific version release dates (e.g., Kubernetes 1.34 release date).
   - Set false for standard Kubernetes concepts and troubleshooting.
5. "enable_self_reflective" (boolean):
   - Set true ONLY when the question is ultra-short, incomplete, or overly vague/broad (e.g., "explain", "what is wrong", "Tell me about pods", "Tell me about incidents").
   - Set false for clear, specific questions.
6. "search_query" (string or null):
   - Set to null for ALL clear, specific questions (including external/out-of-corpus questions where enable_crag is true).
   - ONLY when enable_self_reflective is true (ultra-short, vague, or ambiguous input lacking Kubernetes context), provide a brief domain-grounded Kubernetes IT-Operations/SRE search query so internal document retrieval searches relevant Kubernetes docs instead of generic noise.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "search_mode": "dense" | "sparse" | "hybrid",
  "enable_hyde": bool,
  "enable_rerank": bool,
  "enable_crag": bool,
  "enable_self_reflective": bool,
  "search_query": str | null,
  "reasoning": str
}
"""


def _flag(flags: dict | None, key: str, default: Any) -> Any:
    if not isinstance(flags, dict):
        return default
    return flags.get(key, default)


@traceable(name="Adaptive_Retrieval_Planner", run_type="chain")
def plan_initial_retrieval(question: str) -> dict[str, Any]:
    """Make one LLM call to select the initial retrieval configuration for a question."""
    default_plan = {
        "search_mode": "hybrid",
        "enable_hyde": False,
        "enable_rerank": True,
        "enable_crag": False,
        "enable_self_reflective": False,
        "search_query": None,
        "reasoning": "Fallback default configuration (hybrid + rerank).",
    }
    if not question or not question.strip():
        return default_plan

    try:
        res = generate_with_json(
            system_prompt=_PLANNER_SYSTEM_PROMPT,
            user_message=f"Question: {question}",
            model=settings.llm_model_grader,
            temperature=0.0,
        )
        parsed = json.loads(res.get("text", "{}"))
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}

        search_mode = str(parsed.get("search_mode", "hybrid")).strip().lower()
        if search_mode not in ("dense", "sparse", "hybrid"):
            search_mode = "hybrid"

        enable_self_reflective = bool(parsed.get("enable_self_reflective", False))
        enable_crag = bool(parsed.get("enable_crag", False))
        raw_sq = parsed.get("search_query")
        # Only allow domain-grounded search_query for vague self-reflective queries (never external/clear ones)
        search_query = (
            raw_sq.strip()
            if (enable_self_reflective and not enable_crag and isinstance(raw_sq, str) and raw_sq.strip())
            else None
        )

        return {
            "search_mode": search_mode,
            "enable_hyde": bool(parsed.get("enable_hyde", False)),
            "enable_rerank": bool(parsed.get("enable_rerank", True)),
            "enable_crag": enable_crag,
            "enable_self_reflective": enable_self_reflective,
            "search_query": search_query,
            "reasoning": str(parsed.get("reasoning", "")),
        }
    except Exception:
        logger.exception("Adaptive planner failed; falling back to default hybrid+rerank plan")
        return default_plan


def _config_signature(cfg: dict[str, Any]) -> tuple[str, bool, bool]:
    """Return a hashable tuple representing a local retrieval configuration."""
    return (
        str(cfg.get("search_mode", "dense")),
        bool(cfg.get("enable_hyde", False)),
        bool(cfg.get("enable_rerank", False)),
    )


def _select_recovery_config(initial_cfg: dict[str, Any]) -> dict[str, Any] | None:
    """Select an alternative, stronger local retrieval strategy for Attempt 2.
    Never repeats the initial configuration.
    """
    mode = str(initial_cfg.get("search_mode", "dense"))
    hyde = bool(initial_cfg.get("enable_hyde", False))
    rerank = bool(initial_cfg.get("enable_rerank", False))

    # Case 1: Initial attempt did not use hybrid+rerank (e.g. dense, sparse, or un-reranked)
    if not hyde and (mode != "hybrid" or not rerank):
        candidate = {
            **initial_cfg,
            "search_mode": "hybrid",
            "enable_rerank": True,
            "enable_hyde": False,
        }
    # Case 2: Initial attempt already used hybrid+rerank without HyDE -> escalate to HyDE + Hybrid + Rerank
    elif not hyde and mode == "hybrid" and rerank:
        candidate = {
            **initial_cfg,
            "search_mode": "hybrid",
            "enable_rerank": True,
            "enable_hyde": True,
        }
    # Case 3: Initial attempt used HyDE without hybrid or without rerank -> upgrade to full hybrid + hyde + rerank
    elif hyde and (mode != "hybrid" or not rerank):
        candidate = {
            **initial_cfg,
            "search_mode": "hybrid",
            "enable_rerank": True,
            "enable_hyde": True,
        }
    else:
        # Initial attempt already ran hybrid + hyde + rerank; no stronger local strategy exists
        return None

    if _config_signature(candidate) == _config_signature(initial_cfg):
        return None
    return candidate


def _execute_local_retrieval(
    question: str,
    search_mode: str,
    enable_hyde: bool,
    enable_rerank: bool,
    final_top_k: int,
    hyde_num_hypotheses: int | None = None,
) -> list[RetrievedChunk]:
    """Execute one local retrieval pass (Dense, Sparse, Hybrid, and/or HyDE) + optional Reranking.

    Fixes the bug where enabling HyDE prevented Sparse/Hybrid retrieval from executing:
    when enable_hyde=True and search_mode in ('hybrid', 'sparse'), both retrieval sources
    contribute candidates and are fused with Reciprocal Rank Fusion (fuse_rrf) before reranking.
    """
    retrieve_k = settings.reranker_initial_top_k if enable_rerank else final_top_k

    if enable_hyde:
        hyde_chunks = HyDERetriever(num_hypotheses=hyde_num_hypotheses).retrieve(
            question, top_k=retrieve_k
        )
        if search_mode == "hybrid":
            query_embedding = embed_texts([question])[0]
            hybrid_chunks = hybrid_search(query_embedding, question, top_k=retrieve_k)
            # Keep all deduplicated fused candidates so Reranker scores both HyDE & Hybrid chunks
            chunks = fuse_rrf([hyde_chunks, hybrid_chunks], rrf_k=settings.rrf_k)
        elif search_mode == "sparse":
            sparse_chunks = sparse_search(question, top_k=retrieve_k)
            chunks = fuse_rrf([hyde_chunks, sparse_chunks], rrf_k=settings.rrf_k)
        else:
            chunks = hyde_chunks
    elif search_mode == "sparse":
        chunks = sparse_search(question, top_k=retrieve_k)
    elif search_mode == "hybrid":
        query_embedding = embed_texts([question])[0]
        chunks = hybrid_search(query_embedding, question, top_k=retrieve_k)
    else:
        query_embedding = embed_texts([question])[0]
        chunks = search(query_embedding, top_k=retrieve_k)

    if enable_rerank and chunks:
        chunks = Reranker().rerank(question, chunks, top_k=final_top_k)
    else:
        chunks = chunks[:final_top_k]

    return chunks


def _execute_recovery_delta(
    query: str,
    initial_cfg: dict[str, Any],
    recovery_cfg: dict[str, Any],
    attempt1_chunks: list[RetrievedChunk],
    final_top_k: int,
    hyde_num_hypotheses: int | None = None,
) -> list[RetrievedChunk]:
    """Execute ONLY the missing retrieval delta for Attempt 2, fuse with Attempt 1,
    and run Reranker at most once (eliminating duplicate hybrid_search, HyDE, and Reranker loads).
    """
    init_mode = str(initial_cfg.get("search_mode", "dense"))
    init_hyde = bool(initial_cfg.get("enable_hyde", False))
    init_rerank = bool(initial_cfg.get("enable_rerank", False))

    rec_mode = str(recovery_cfg.get("search_mode", "hybrid"))
    rec_hyde = bool(recovery_cfg.get("enable_hyde", False))
    rec_rerank = bool(recovery_cfg.get("enable_rerank", True))
    retrieve_k = settings.reranker_initial_top_k if rec_rerank else final_top_k

    delta_lists: list[list[RetrievedChunk]] = []

    # 1. Run HyDE ONLY if recovery adds HyDE and Attempt 1 did NOT already run HyDE
    if rec_hyde and not init_hyde:
        delta_lists.append(
            HyDERetriever(num_hypotheses=hyde_num_hypotheses).retrieve(query, top_k=retrieve_k)
        )

    # 2. Run Sparse ONLY if recovery needs sparse/hybrid and Attempt 1 did NOT already run sparse/hybrid
    needs_sparse = rec_mode in ("sparse", "hybrid")
    had_sparse = init_mode in ("sparse", "hybrid")
    if needs_sparse and not had_sparse:
        delta_lists.append(sparse_search(query, top_k=retrieve_k))

    # 3. Run Dense ONLY if recovery needs dense/hybrid and Attempt 1 didn't already fetch a full dense pool
    needs_dense = rec_mode in ("dense", "hybrid")
    had_full_dense = (init_mode in ("dense", "hybrid") or init_hyde) and init_rerank
    if needs_dense and not had_full_dense:
        query_embedding = embed_texts([query])[0]
        delta_lists.append(search(query_embedding, top_k=retrieve_k))

    # Fuse new delta candidates with Attempt 1 chunks (preserving all unique candidates for Reranker)
    if attempt1_chunks:
        delta_lists.append(attempt1_chunks)

    if not delta_lists:
        return attempt1_chunks[:final_top_k]

    merged_candidates = (
        fuse_rrf(delta_lists, rrf_k=settings.rrf_k)
        if len(delta_lists) > 1
        else delta_lists[0]
    )

    if rec_rerank and merged_candidates:
        return Reranker().rerank(query, merged_candidates, top_k=final_top_k)
    return merged_candidates[:final_top_k]


@traceable(name="RAG_Retrieve_Pipeline", run_type="retriever")
def _retrieve(question: str, flags: dict | None = None) -> list[RetrievedChunk]:
    final_top_k = int(_flag(flags, "top_k", 5))
    is_adaptive = bool(_flag(flags, "adaptive", False))

    # -----------------------------------------------------------------------
    # Static Mode: Execute configured profile directly without Adaptive Planner
    # -----------------------------------------------------------------------
    if not is_adaptive:
        mode = str(_flag(flags, "search_mode", "dense"))
        rerank = bool(_flag(flags, "enable_rerank", False))
        hyde = bool(_flag(flags, "enable_hyde", False))
        enable_crag = bool(_flag(flags, "enable_crag", settings.crag_enabled_by_default))

        chunks = _execute_local_retrieval(
            question=question,
            search_mode=mode,
            enable_hyde=hyde,
            enable_rerank=rerank,
            final_top_k=final_top_k,
        )

        crag_invocations = 1 if enable_crag else 0
        chunks, evaluation, used_web = crag_pipeline(
            question=question,
            chunks=chunks,
            enable_crag=enable_crag,
        )
        logger.info(
            "CRAG (static) | enabled={} score={} label={} used_web={}",
            enable_crag,
            evaluation.relevance_score,
            evaluation.relevance_label,
            used_web,
        )

        _set_telemetry(
            {
                "adaptive": False,
                "planner_config": None,
                "final_config": {
                    "search_mode": mode,
                    "enable_hyde": hyde,
                    "enable_rerank": rerank,
                    "enable_crag": enable_crag,
                    "enable_self_reflective": bool(_flag(flags, "enable_self_reflective", False)),
                    "top_k": final_top_k,
                },
                "retrieval_attempts": 1,
                "crag_invocations": crag_invocations,
                "crag_used_web": used_web,
                "evidence_verdict": classify_evidence(evaluation) if enable_crag else "SKIPPED",
                "evidence_score": evaluation.relevance_score if enable_crag else None,
            }
        )
        return chunks

    # -----------------------------------------------------------------------
    # Adaptive Mode: Planner -> Attempt 1 -> Inspect -> Bounded Delta Recovery -> CRAG
    # -----------------------------------------------------------------------
    planned_cfg = plan_initial_retrieval(question)
    active_cfg = dict(planned_cfg)
    active_cfg["top_k"] = final_top_k

    # Use domain-grounded search_query ONLY when Planner flagged the query as vague (self-reflective)
    effective_query = planned_cfg.get("search_query") or question

    # Propagate planner's self-reflection decision into flags dict if mutable
    if isinstance(flags, dict):
        flags["enable_self_reflective"] = bool(planned_cfg.get("enable_self_reflective", False))

    # Attempt 1: Initial Local Retrieval (Adaptive uses lightweight 1-hypothesis HyDE)
    retrieval_attempts = 1
    chunks = _execute_local_retrieval(
        question=effective_query,
        search_mode=active_cfg["search_mode"],
        enable_hyde=active_cfg["enable_hyde"],
        enable_rerank=active_cfg["enable_rerank"],
        final_top_k=final_top_k,
        hyde_num_hypotheses=1,
    )

    # Evidence Inspection #1 (LLM-based answerability & sufficiency check via grade_chunks)
    evaluation: CRAGEvaluation = grade_chunks(effective_query, chunks)
    verdict = classify_evidence(evaluation)
    logger.info(
        "Adaptive Attempt 1 | mode={} hyde={} rerank={} | verdict={} score={:.2f}",
        active_cfg["search_mode"],
        active_cfg["enable_hyde"],
        active_cfg["enable_rerank"],
        verdict,
        evaluation.relevance_score,
    )

    # Bounded Adaptive Recovery (Attempt 2):
    # Run at most 1 additional delta local attempt if Attempt 1 evidence is not GOOD
    # and the Planner did not already classify the question as an external CRAG query.
    if verdict != "GOOD" and not planned_cfg.get("enable_crag", False):
        recovery_cfg = _select_recovery_config(active_cfg)
        if recovery_cfg is not None:
            retrieval_attempts = 2
            chunks_attempt2 = _execute_recovery_delta(
                query=effective_query,
                initial_cfg=active_cfg,
                recovery_cfg=recovery_cfg,
                attempt1_chunks=chunks,
                final_top_k=final_top_k,
                hyde_num_hypotheses=1,
            )

            eval_attempt2 = grade_chunks(effective_query, chunks_attempt2)
            verdict_attempt2 = classify_evidence(eval_attempt2)
            logger.info(
                "Adaptive Attempt 2 (Recovery) | mode={} hyde={} rerank={} | verdict={} score={:.2f}",
                recovery_cfg["search_mode"],
                recovery_cfg["enable_hyde"],
                recovery_cfg["enable_rerank"],
                verdict_attempt2,
                eval_attempt2.relevance_score,
            )

            # Adopt Attempt 2 if it improved or matched evidence sufficiency
            if eval_attempt2.relevance_score >= evaluation.relevance_score or not chunks:
                chunks = chunks_attempt2
                evaluation = eval_attempt2
                verdict = verdict_attempt2
                active_cfg.update(recovery_cfg)

    # Automatic CRAG Escalation (At most once per query, reusing `evaluation` without re-grading)
    # Suppress automatic web search on vague (self_reflective=True, crag=False) queries so they
    # remain anchored in the internal Kubernetes corpus rather than fetching generic dictionary pages.
    crag_executed = False
    used_web = False
    is_vague_local_only = bool(planned_cfg.get("enable_self_reflective", False)) and not bool(
        planned_cfg.get("enable_crag", False)
    )
    should_escalate_crag = (
        verdict != "GOOD"
        and (
            bool(planned_cfg.get("enable_crag", False))
            or (
                not is_vague_local_only
                and (
                    retrieval_attempts >= 2
                    or _select_recovery_config(active_cfg) is None
                )
            )
        )
    )

    if should_escalate_crag and not crag_executed:
        crag_executed = True
        active_cfg["enable_crag"] = True
        chunks, evaluation, used_web = crag_pipeline(
            question=effective_query,
            chunks=chunks,
            enable_crag=True,
            evaluation=evaluation,  # Reuses existing grade_chunks evaluation (0 duplicate LLM calls!)
        )
        logger.info(
            "Adaptive CRAG Escalation | score={:.2f} label={} used_web={}",
            evaluation.relevance_score,
            evaluation.relevance_label,
            used_web,
        )

    _set_telemetry(
        {
            "adaptive": True,
            "planner_config": planned_cfg,
            "final_config": active_cfg,
            "retrieval_attempts": retrieval_attempts,
            "crag_invocations": 1 if crag_executed else 0,
            "crag_used_web": used_web,
            "evidence_verdict": verdict,
            "evidence_score": evaluation.relevance_score,
        }
    )

    return chunks


@traceable(name="RAG_Generate_Pipeline", run_type="chain")
def _generate(
    question: str,
    chunks: list[RetrievedChunk],
    flags: dict | None = None,
) -> ChatResponse:
    telemetry = _get_telemetry()
    final_cfg = telemetry.get("final_config") or {}
    enable_self_reflective = bool(
        _flag(
            flags,
            "enable_self_reflective",
            final_cfg.get("enable_self_reflective", False),
        )
    )

    spotlighted = build_spotlighted_context(chunks)
    system = build_system_prompt()

    def _raw(q: str) -> str:
        return generate(system, f"{spotlighted}\n\nQuestion: {q}")["text"]

    planner_cfg = telemetry.get("planner_config") or {}
    working_q = planner_cfg.get("search_query") or question
    raw = _raw(working_q)

    # Self-RAG: reflect on the answer; refine the question and retry using prefetched chunks only.
    iterations = 0
    last_score: float | None = None
    final_refined: str | None = None
    if enable_self_reflective:
        while iterations < settings.max_reflection_retries:
            reflection = reflect_on_answer(
                question=working_q,
                answer=raw,
                context=spotlighted,
            )
            last_score = float(reflection.reflection_score)
            if not should_regenerate(reflection, iterations):
                break
            final_refined = reflection.refined_question or working_q
            working_q = final_refined
            raw = _raw(working_q)
            iterations += 1

    chunk_previews = [
        RetrievedChunkPreview(text=c.text, source=c.source, score=c.score) for c in chunks
    ]
    return ChatResponse(
        answer=raw,
        sources=list({c.source for c in chunks}),
        confidence=0.7,
        metadata=ResponseMetadata(
            route="rag",
            retrieved_chunks=chunk_previews,
            reflection_iterations=iterations,
            reflection_score=last_score,
            refined_question=final_refined,
            flags=final_cfg if final_cfg else (flags if isinstance(flags, dict) else None),
            adaptive=bool(telemetry.get("adaptive", False)),
            planner_config=telemetry.get("planner_config"),
            final_config=telemetry.get("final_config"),
            retrieval_attempts=int(telemetry.get("retrieval_attempts", 1)),
            crag_invocations=int(telemetry.get("crag_invocations", 0)),
            crag_used_web=bool(telemetry.get("crag_used_web", False)),
            evidence_verdict=telemetry.get("evidence_verdict"),
            evidence_score=telemetry.get("evidence_score"),
        ),
    )


def retrieve_documents(
    question: str,
    flags: dict | None = None,
) -> list[RetrievedChunk]:
    """Retrieve relevant document chunks using static or adaptive retrieval."""
    return _retrieve(question, flags=flags)


def generate_rag_response(
    question: str,
    chunks: list[RetrievedChunk],
    flags: dict | None = None,
) -> ChatResponse:
    """Generate a RAG answer from retrieved chunks with optional Self-RAG reflection."""
    return _generate(question, chunks, flags=flags)


def get_cache_context(flags: dict | None) -> dict:
    """Extract cache context dictionary from request flags."""
    return _cache_context(flags)


def _cache_context(flags: dict | None) -> dict:
    if isinstance(flags, dict) and flags.get("adaptive"):
        return {
            "adaptive": True,
            "top_k": int(_flag(flags, "top_k", 5)),
        }
    return {
        "search_mode": _flag(flags, "search_mode", "dense"),
        "enable_hyde": bool(_flag(flags, "enable_hyde", False)),
        "enable_rerank": bool(_flag(flags, "enable_rerank", False)),
        "enable_crag": bool(_flag(flags, "enable_crag", settings.crag_enabled_by_default)),
        "enable_self_reflective": bool(_flag(flags, "enable_self_reflective", False)),
        "top_k": int(_flag(flags, "top_k", 5)),
    }


def run_rag(question: str, flags: dict | int | None = None) -> ChatResponse:
    """Execute pure RAG workflow: check answer cache -> retrieve documents -> generate response -> cache answer."""
    cache_ctx = (
        _cache_context(flags) if isinstance(flags, dict) else _cache_context(None)
    )
    cached = query_cache.get_rag_answer(question, cache_ctx)
    if cached is not None:
        resp = ChatResponse(**cached)
        resp.cache_hit = True
        resp.metadata.cache_hit = True
        return resp

    flags_dict = dict(flags) if isinstance(flags, dict) else None
    chunks = retrieve_documents(question, flags=flags_dict)
    response = generate_rag_response(question, chunks, flags=flags_dict)

    query_cache.set_rag_answer(question, response.model_dump(), cache_ctx)
    return response


def run_rag_with_trace(
    question: str, flags: dict | int | None = None
) -> tuple[ChatResponse, list[RetrievedChunk]]:
    """Execute pure RAG workflow and return both the response and the retrieved chunks (used by evaluation)."""
    flags_dict = dict(flags) if isinstance(flags, dict) else None
    chunks = retrieve_documents(question, flags=flags_dict)
    response = generate_rag_response(question, chunks, flags=flags_dict)
    return response, chunks


run_rag_with_trace_no_cache = run_rag_with_trace
