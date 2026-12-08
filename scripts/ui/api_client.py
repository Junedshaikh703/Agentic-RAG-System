"""FastAPI HTTP client with automatic JWT refresh and safe error handling."""

from __future__ import annotations

import time
from typing import Any

import requests
import streamlit as st

DEFAULT_API_URL = "http://localhost:8000"


def get_base_url() -> str:
    return str(st.session_state.get("api_base_url") or DEFAULT_API_URL).rstrip("/")


def _headers(token: str | None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _safe_json(resp: requests.Response) -> Any:
    try:
        return resp.json()
    except Exception:
        return {"detail": resp.text or f"HTTP {resp.status_code}"}


def _refresh_token(base_url: str) -> bool:
    username = st.session_state.get("login_username")
    password = st.session_state.get("login_password")
    if not username or not password:
        return False
    status, payload = login(base_url, username, password)
    if status == 200 and isinstance(payload, dict) and "token" in payload:
        st.session_state["token"] = payload["token"]
        return True
    return False


def api_request(
    method: str,
    base_url: str,
    path: str,
    token: str | None = None,
    json_body: dict[str, Any] | None = None,
    retry_auth: bool = True,
    timeout: int = 300,
) -> tuple[int, Any, float]:
    """Execute an API request and return (status_code, payload, elapsed_ms)."""
    url = f"{base_url.rstrip('/')}{path}"
    t0 = time.perf_counter()
    try:
        resp = requests.request(
            method=method,
            url=url,
            headers=_headers(token),
            json=json_body,
            timeout=timeout,
        )
    except requests.exceptions.ConnectionError:
        return 0, {"detail": f"Could not connect to API at {base_url}. Ensure the FastAPI server is running."}, 0.0
    except requests.exceptions.Timeout:
        return 408, {"detail": "Request timed out while waiting for the API server."}, (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return 0, {"detail": str(exc)}, (time.perf_counter() - t0) * 1000.0

    payload = _safe_json(resp)

    if (
        retry_auth
        and resp.status_code == 401
        and isinstance(payload, dict)
        and payload.get("detail") == "Token has expired"
        and _refresh_token(base_url)
    ):
        t0 = time.perf_counter()
        try:
            resp = requests.request(
                method=method,
                url=url,
                headers=_headers(st.session_state.get("token")),
                json=json_body,
                timeout=timeout,
            )
            payload = _safe_json(resp)
        except Exception as exc:
            return 0, {"detail": str(exc)}, (time.perf_counter() - t0) * 1000.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return resp.status_code, payload, elapsed_ms


def login(base_url: str, username: str, password: str) -> tuple[int, Any]:
    status, payload, _ = api_request(
        "POST",
        base_url,
        "/auth/login",
        json_body={"username": username, "password": password},
        retry_auth=False,
        timeout=15,
    )
    return status, payload


def register(base_url: str, username: str, password: str) -> tuple[int, Any]:
    status, payload, _ = api_request(
        "POST",
        base_url,
        "/auth/register",
        json_body={"username": username, "password": password},
        retry_auth=False,
        timeout=15,
    )
    return status, payload


def submit_query(
    base_url: str,
    token: str,
    body: dict[str, Any],
) -> tuple[int, Any, float]:
    return api_request("POST", base_url, "/query", token=token, json_body=body, timeout=300)


def execute_sql(
    base_url: str,
    token: str,
    query_id: str,
    approved: bool,
) -> tuple[int, Any, float]:
    return api_request(
        "POST",
        base_url,
        "/query/sql/execute",
        token=token,
        json_body={"query_id": query_id, "approved": approved},
        timeout=120,
    )


def get_health(base_url: str) -> tuple[int, Any, float]:
    return api_request("GET", base_url, "/admin/health", retry_auth=False, timeout=12)


def get_cache_stats(base_url: str, token: str) -> tuple[int, Any, float]:
    return api_request("GET", base_url, "/admin/cache/stats", token=token, timeout=12)


def clear_cache(base_url: str, token: str) -> tuple[int, Any, float]:
    return api_request("POST", base_url, "/admin/cache/clear", token=token, timeout=15)
