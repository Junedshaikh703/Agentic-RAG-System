import json
import logging

from langsmith import traceable

from app.config import settings
from app.models import CRAGEvaluation, RetrievedChunk
from app.services.llm_service import generate_with_json
from app.services.web_search import search_web

logger = logging.getLogger(__name__)

_GRADING_PROMPT = """You are evaluating whether the retrieved documents provide sufficient evidence to answer the user's question.

User Question: {question}

Retrieved Documents:
{documents}

EVALUATION INSTRUCTIONS:
1. Break down the user's question into all of its requested parts or requirements, and evaluate each part individually against the retrieved documents.
2. Do not give a high score (>= 0.7) just because the documents discuss the same general topic. The documents must contain the actual facts, steps, or details needed to answer the question.
3. If the question asks about a specific identifier, configuration field, error code, version, or example that is missing from the documents, the score MUST be below 0.7 (not GOOD). However, if the documents still provide useful partial or conceptual support for the question, score them in the 0.5-0.69 range rather than below 0.5.

Rate the evidence sufficiency on a scale of 0.0 to 1.0:
- 0.0-0.3 (irrelevant): Documents are off-topic or only share generic keywords without helping answer the question.
- 0.3-0.49 (ambiguous): Documents touch on the topic but lack the core information needed to answer any part of the question reliably.
- 0.5-0.69 (somewhat_relevant): Documents provide partial support (e.g., answer some parts of a multi-part question, or provide relevant conceptual context while missing a specific requested identifier/example).
- 0.7-1.0 (highly_relevant): Documents provide sufficient, reliable evidence to directly and completely answer all parts of the question.

In your "reasoning", briefly state which parts of the question are supported and what (if anything) is missing.

Respond ONLY with a JSON object:
{{"relevance_score": float, "relevance_label": "irrelevant"|"ambiguous"|"somewhat_relevant"|"highly_relevant", "confidence": float, "reasoning": str}}
"""


@traceable(name="CRAG_Grade_Chunks", run_type="chain")
def grade_chunks(question: str, chunks: list[RetrievedChunk]) -> CRAGEvaluation:
    """Grade retrieved chunks for answerability and evidence sufficiency."""
    if not chunks:
        return CRAGEvaluation(
            relevance_score=0.0,
            relevance_label="irrelevant",
            confidence=1.0,
            reasoning="No documents retrieved.",
        )

    documents = "\n\n".join(f"{i + 1}. {chunk.text}" for i, chunk in enumerate(chunks))
    prompt = _GRADING_PROMPT.format(question=question, documents=documents)

    try:
        result = generate_with_json(
            system_prompt="You are a strict evidence sufficiency and answerability evaluator.",
            user_message=prompt,
            model=settings.llm_model_grader,
            temperature=0.0,
        )
        parsed = json.loads(result.get("text", "{}"))
        if isinstance(parsed, list):
            parsed = parsed[0] if parsed and isinstance(parsed[0], dict) else {}
        return CRAGEvaluation(
            relevance_score=float(parsed.get("relevance_score", 0.0)),
            relevance_label=str(parsed.get("relevance_label", "")),
            confidence=float(parsed.get("confidence", 0.0)),
            reasoning=str(parsed.get("reasoning", "")),
        )
    except Exception:
        logger.exception("Failed to grade chunks")
        return CRAGEvaluation(
            relevance_score=0.0,
            relevance_label="error",
            confidence=0.0,
            reasoning="Grading failed due to exception",
        )


def classify_evidence(evaluation: CRAGEvaluation) -> str:
    """Classify CRAGEvaluation into GOOD, UNCERTAIN, or POOR."""
    if evaluation.relevance_label == "error":
        return "UNCERTAIN"
    if evaluation.relevance_score >= settings.crag_relevance_threshold:
        return "GOOD"
    if evaluation.relevance_score >= settings.crag_ambiguous_threshold:
        return "UNCERTAIN"
    return "POOR"


def should_trigger_web_search(evaluation: CRAGEvaluation) -> bool:
    """Return True if web search fallback should be triggered.
    Do not treat a grading exception as proof that local evidence is irrelevant.
    """
    if evaluation.relevance_label == "error":
        return False
    return evaluation.relevance_score < settings.crag_relevance_threshold


@traceable(name="CRAG_Pipeline", run_type="chain")
def crag_pipeline(
    question: str,
    chunks: list[RetrievedChunk],
    enable_crag: bool = True,
    evaluation: CRAGEvaluation | None = None,
) -> tuple[list[RetrievedChunk], CRAGEvaluation, bool]:
    """Execute CRAG grading and optional Tavily web fallback.

    If `evaluation` is already provided by prior evidence inspection, reuses it
    directly to avoid duplicate LLM grading calls.
    """
    if not enable_crag:
        return (
            chunks,
            evaluation
            or CRAGEvaluation(
                relevance_score=1.0,
                relevance_label="skipped",
                confidence=1.0,
                reasoning="CRAG disabled",
            ),
            False,
        )

    if not chunks:
        eval_empty = evaluation or CRAGEvaluation(
            relevance_score=0.0,
            relevance_label="irrelevant",
            confidence=1.0,
            reasoning="No chunks retrieved",
        )
        try:
            web_chunks = search_web(question)
            return (web_chunks, eval_empty, bool(web_chunks))
        except ValueError:
            logger.warning("Web search triggered but Tavily API key not configured")
            return ([], eval_empty, False)

    if evaluation is None:
        evaluation = grade_chunks(question, chunks)

    # Do not trigger web search if grading errored while we already have local chunks
    if evaluation.relevance_label == "error":
        logger.warning("CRAG grading errored; preserving existing local chunks")
        return (chunks, evaluation, False)

    if should_trigger_web_search(evaluation):
        try:
            web_chunks = search_web(question)
        except ValueError:
            logger.warning("Web search triggered but Tavily API key not configured; preserving local chunks")
            return (chunks, evaluation, False)

        if not web_chunks:
            # Preserve local chunks if Tavily failed or returned no results
            logger.warning("Tavily returned no web chunks; preserving local chunks")
            return (chunks, evaluation, False)

        # Separate handling for UNCERTAIN (0.5 <= score < 0.7) vs POOR (< 0.5)
        if evaluation.relevance_score >= settings.crag_ambiguous_threshold:
            # UNCERTAIN / AMBIGUOUS: Preserve top local chunks and combine with web chunks
            keep_local = chunks[: max(1, min(2, len(chunks)))]
            keep_web = web_chunks[: max(1, 5 - len(keep_local))]
            return (keep_local + keep_web, evaluation, True)

        # POOR (< 0.5): Replace with web chunks
        return (web_chunks, evaluation, True)

    return (chunks, evaluation, False)
