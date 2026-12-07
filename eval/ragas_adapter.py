from __future__ import annotations

import logging
import math
import re
import threading
import time
from typing import Any

from datasets import Dataset
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_openai import ChatOpenAI
from ragas import RunConfig, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from app.config import settings
from app.services.embedding_service import embed_texts
from app.services.llm_service import _generate

logger = logging.getLogger(__name__)

METRICS = [
    faithfulness,
    context_precision,
    context_recall,
    answer_relevancy,
]

METRIC_NAMES = ("faithfulness", "context_precision", "context_recall", "answer_relevancy")

# Pacer lock for free-tier Ragas judge calls (Groq 30 RPM => ~2.1s between calls)
_judge_lock = threading.Lock()
_last_judge_call = 0.0
_tpd_exhausted_models: set[str] = set()


def _pace_judge(interval_sec: float) -> None:
    global _last_judge_call
    with _judge_lock:
        now = time.monotonic()
        wait = _last_judge_call + interval_sec - now
        if wait > 0:
            time.sleep(wait)
        _last_judge_call = time.monotonic()


def _clean_judge_content(content: str) -> str:
    """Strip reasoning-model <think>...</think> blocks so Ragas JSON parsers succeed cleanly."""
    cleaned = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    if "<think>" in cleaned:
        cleaned = cleaned.split("<think>", 1)[0].strip()
    return cleaned or content.strip()


class GroqRagasChatModel(BaseChatModel):
    """LangChain BaseChatModel adapter over Groq's OpenAI-compatible API with free-tier rate pacing."""

    model_name: str = settings.ragas_llm_model
    temperature: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "groq-ragas-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Pace requests smoothly to stay within Groq free-tier RPM and TPM limits
        _pace_judge(3.2)
        primary = "openai/gpt-oss-120b" if "llama-3.3" in self.model_name else self.model_name
        models_to_try = list(dict.fromkeys([primary, "openai/gpt-oss-20b", "qwen/qwen3.8-27b"]))
        # Skip models already known to have hit their daily TPD limit (unless all are marked)
        with _judge_lock:
            active_models = [m for m in models_to_try if m not in _tpd_exhausted_models]
        if not active_models:
            active_models = models_to_try

        last_exc: Exception | None = None
        for m in active_models:
            try:
                client = ChatOpenAI(
                    api_key=settings.groq_api_key,  # type: ignore[arg-type]
                    base_url="https://api.groq.com/openai/v1",
                    model=m,
                    temperature=self.temperature,
                    max_retries=1,
                    timeout=60,
                )
                res = client.invoke(messages, stop=stop)
                raw = res.content if isinstance(res.content, str) else str(res.content)
                content = _clean_judge_content(raw)
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])
            except Exception as exc:
                last_exc = exc
                err_text = str(exc).lower()
                if "tokens per day" in err_text or "(tpd)" in err_text:
                    with _judge_lock:
                        _tpd_exhausted_models.add(m)
                    logger.warning("Groq model %s hit daily TPD limit; failing over to next model", m)
                else:
                    time.sleep(2.0)
                continue
        raise RuntimeError(f"Groq Ragas judge failed across models: {last_exc}") from last_exc


class GeminiRagasChatModel(BaseChatModel):
    """LangChain BaseChatModel adapter over app's Gemini client for Ragas evaluation."""

    model_name: str = settings.llm_model_grader
    temperature: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "gemini-ragas-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        # Pace requests to stay smoothly within Gemini free tier (15 RPM => 4.1s)
        _pace_judge(4.1)
        system_parts: list[str] = []
        user_parts: list[str] = []

        for msg in messages:
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            if isinstance(msg, SystemMessage):
                system_parts.append(content)
            else:
                user_parts.append(content)

        system_prompt = "\n\n".join(system_parts) if system_parts else "You are a helpful evaluation judge."
        user_message = "\n\n".join(user_parts)

        res = _generate(
            system_prompt=system_prompt,
            user_message=user_message,
            model=self.model_name,
            temperature=self.temperature,
        )
        message = AIMessage(content=res.get("text", ""))
        return ChatResult(generations=[ChatGeneration(message=message)])


class GeminiRagasEmbeddings(Embeddings):
    """LangChain Embeddings adapter over app's Gemini embedding service for Ragas evaluation."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return embed_texts(texts, model=settings.embedding_model)

    def embed_query(self, text: str) -> list[float]:
        vectors = embed_texts([text], model=settings.embedding_model)
        return vectors[0] if vectors else []


def _get_ragas_llm():
    """Use Groq free API key for Ragas Judge if configured; otherwise fall back to paced Gemini."""
    if settings.groq_api_key and settings.groq_api_key.strip():
        model = "openai/gpt-oss-120b" if "llama-3.3" in settings.ragas_llm_model else settings.ragas_llm_model
        print(f"Using Groq ({model}) as Ragas evaluation judge...")
        return LangchainLLMWrapper(GroqRagasChatModel(model_name=model))

    print(f"GROQ_API_KEY not set — falling back to paced Gemini ({settings.llm_model_grader}) as Ragas judge...")
    return LangchainLLMWrapper(GeminiRagasChatModel(model_name=settings.llm_model_grader))


def _get_ragas_embeddings():
    """Create Ragas-compatible embeddings using Gemini settings (cached via Redis/memory)."""
    return LangchainEmbeddingsWrapper(GeminiRagasEmbeddings())


def build_dataset(rows: list[dict]) -> Dataset:
    return Dataset.from_dict(
        {
            "user_input": [r["question"] for r in rows],
            "response": [r["answer"] for r in rows],
            "retrieved_contexts": [r["contexts"] for r in rows],
            "reference": [r["ground_truth"] for r in rows],
        }
    )


def run(rows: list[dict]) -> list[dict]:
    if not rows:
        return []

    ds = build_dataset(rows)
    result = evaluate(
        ds,
        metrics=METRICS,
        llm=_get_ragas_llm(),
        embeddings=_get_ragas_embeddings(),
        run_config=RunConfig(max_workers=1, timeout=180, max_retries=3),
        show_progress=True,
    )
    raw_records = result.to_pandas().to_dict(orient="records")
    cleaned_records: list[dict] = []
    for rec in raw_records:
        clean_metric: dict[str, float | None] = {}
        for k in METRIC_NAMES:
            val = rec.get(k)
            if isinstance(val, (int, float)) and not math.isnan(float(val)):
                clean_metric[k] = round(float(val), 4)
            else:
                clean_metric[k] = None
        cleaned_records.append(clean_metric)
    return cleaned_records
