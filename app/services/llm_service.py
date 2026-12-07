import contextvars
import logging
import re
import threading
import time

from google import genai
from google.genai import errors, types
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from app.config import settings

logger = logging.getLogger(__name__)

gemini_client = genai.Client(api_key=settings.gemini_api_key)

# Pace Gemini LLM requests to stay comfortably below the 15 RPM Free Tier limit (~4.1s between calls)
LLM_REQUEST_INTERVAL_SECONDS = 4.1
_llm_request_lock = threading.Lock()
_last_llm_request_time = 0.0

_llm_metrics_ctx: contextvars.ContextVar[dict[str, float | int] | None] = contextvars.ContextVar(
    "_llm_metrics_ctx", default=None
)


def _pace_llm_request() -> None:
    """Ensure Gemini LLM API requests are spaced apart and exclude rate-limit pacing from execution latency."""
    global _last_llm_request_time
    with _llm_request_lock:
        now = time.monotonic()
        wait_time = _last_llm_request_time + LLM_REQUEST_INTERVAL_SECONDS - now
        if wait_time > 0:
            time.sleep(wait_time)
            current_metrics = _llm_metrics_ctx.get()
            if current_metrics is not None:
                current_metrics["rate_limit_sleep_ms"] = (
                    float(current_metrics.get("rate_limit_sleep_ms", 0.0)) + (wait_time * 1000.0)
                )
        _last_llm_request_time = time.monotonic()


def reset_llm_metrics() -> None:
    """Reset per-query LLM call and token counters in the current context."""
    _llm_metrics_ctx.set(
        {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "rate_limit_sleep_ms": 0.0,
        }
    )


def get_llm_metrics() -> dict[str, float | int]:
    """Return a copy of the accumulated LLM call and token counters."""
    current = _llm_metrics_ctx.get()
    if current is None:
        return {
            "llm_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "rate_limit_sleep_ms": 0.0,
        }
    return dict(current)


def is_retryable_error(exc: BaseException) -> bool:
    """Retry temporary Gemini API errors (429 rate limits and 503 high-demand spikes)."""
    if isinstance(exc, errors.APIError):
        return exc.code in (429, 500, 502, 503, 504)
    return False


def _wait_for_llm_retry(retry_state) -> float:
    """Respect Gemini's suggested retryDelay on 429/503 errors, and record sleep time."""
    exc = retry_state.outcome.exception()
    delay: float | None = None

    if isinstance(exc, errors.APIError):
        error_message = str(exc)
        delays = re.findall(
            r"retry in\s+([\d.]+)s|retryDelay['\"]?\s*:\s*['\"]([\d.]+)s",
            error_message,
            re.IGNORECASE,
        )
        parsed_delays = [
            float(value)
            for match in delays
            for value in match
            if value
        ]
        if parsed_delays:
            delay = max(parsed_delays) + 1.5
            logger.warning("Gemini requested a retry delay of %.1f seconds", delay)

    if delay is None:
        delay = float(wait_exponential(multiplier=2, min=5, max=45)(retry_state))

    current_metrics = _llm_metrics_ctx.get()
    if current_metrics is not None:
        current_metrics["rate_limit_sleep_ms"] = (
            float(current_metrics.get("rate_limit_sleep_ms", 0.0)) + (delay * 1000.0)
        )

    return delay


@retry(
    retry=retry_if_exception(is_retryable_error),
    stop=stop_after_attempt(8),
    wait=_wait_for_llm_retry,
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
@traceable(name="Gemini_LLM_Generate", run_type="llm")
def _generate(
    system_prompt: str,
    user_message: str,
    model: str,
    temperature: float,
    json_mode: bool = False,
) -> dict:
    """Generate text or structured JSON strictly using the configured Gemini model."""

    _pace_llm_request()

    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        response_mime_type="application/json" if json_mode else None,
    )

    attempt_start = time.monotonic()
    try:
        response = gemini_client.models.generate_content(
            model=model,
            contents=user_message,
            config=config,
        )
    except Exception as exc:
        if is_retryable_error(exc):
            failed_ms = (time.monotonic() - attempt_start) * 1000.0
            current_metrics = _llm_metrics_ctx.get()
            if current_metrics is not None:
                current_metrics["rate_limit_sleep_ms"] = (
                    float(current_metrics.get("rate_limit_sleep_ms", 0.0)) + failed_ms
                )
        raise

    text = response.text or ""

    usage_metadata = response.usage_metadata
    prompt_tokens = usage_metadata.prompt_token_count if usage_metadata else 0
    completion_tokens = usage_metadata.candidates_token_count if usage_metadata else 0
    total_tokens = usage_metadata.total_token_count if usage_metadata else 0

    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }

    current_metrics = _llm_metrics_ctx.get()
    if current_metrics is not None:
        current_metrics["llm_calls"] = int(current_metrics.get("llm_calls", 0)) + 1
        current_metrics["prompt_tokens"] = int(current_metrics.get("prompt_tokens", 0)) + prompt_tokens
        current_metrics["completion_tokens"] = int(current_metrics.get("completion_tokens", 0)) + completion_tokens
        current_metrics["total_tokens"] = int(current_metrics.get("total_tokens", 0)) + total_tokens

    run_tree = get_current_run_tree()
    if run_tree is not None:
        run_tree.extra.setdefault("metadata", {}).update(
            {
                "ls_provider": "google_genai",
                "ls_model_name": model,
                "ls_model_type": "chat",
                "ls_temperature": temperature,
                "json_mode": json_mode,
            }
        )

    return {
        "text": text,
        "usage": usage,
        "usage_metadata": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


def generate(
    system_prompt: str,
    user_message: str,
    model: str | None = None,
    temperature: float = 0.0,
) -> dict:
    """Generate a normal text response."""

    if model is None:
        model = settings.llm_model_answer

    return _generate(
        system_prompt=system_prompt,
        user_message=user_message,
        model=model,
        temperature=temperature,
    )


def generate_with_json(
    system_prompt: str,
    user_message: str,
    model: str | None = None,
    temperature: float = 0.0,
) -> dict:
    """Generate a JSON-formatted response."""

    if model is None:
        model = settings.llm_model_grader

    return _generate(
        system_prompt=system_prompt,
        user_message=user_message,
        model=model,
        temperature=temperature,
        json_mode=True,
    )
