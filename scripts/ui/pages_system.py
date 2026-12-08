"""Page 4: System Health & Cache — Live Infrastructure & 5-Tier Cache Telemetry."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from ui.api_client import DEFAULT_API_URL, clear_cache, get_base_url, get_cache_stats, get_health
from ui.theme import kicker, page_header, pill, pill_row

_SERVICES = [
    ("postgres", "PostgreSQL", "Operational incident DB & auth store"),
    ("qdrant", "Qdrant Cloud", "Dense vector index (Kubernetes corpus)"),
    ("redis", "Upstash Redis", "Distributed 5-tier query & embedding cache"),
    ("gemini", "Google Gemini", "LLM generation, planner, grading & embeddings"),
    ("tavily", "Tavily Search", "External CRAG web escalation backend"),
]

_CACHE_TIERS = [
    ("embedding", "Embedding Cache"),
    ("rag", "RAG Answer Cache"),
    ("sql_gen", "Text2SQL Gen Cache"),
    ("sql_result", "SQL Result Cache"),
    ("intent_router", "Intent Router Cache"),
]


@st.dialog("Confirm Cache Invalidation")
def _confirm_clear_cache_dialog(base_url: str, token: str) -> None:
    st.markdown(
        "This will flush all Redis and in-memory query caches across all 5 tiers "
        "(`embedding`, `rag`, `sql_gen`, `sql_result`, `intent_router`)."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Confirm Clear", type="primary", width="stretch", key="dlg_confirm_clear"):
            status, payload, _ = clear_cache(base_url, token)
            if status == 200:
                st.session_state["cache_clear_notice"] = ("success", "All cache tiers cleared successfully.")
            else:
                detail = payload.get("detail", f"HTTP {status}") if isinstance(payload, dict) else str(payload)
                st.session_state["cache_clear_notice"] = ("error", f"Cache clear failed: {detail}")
            st.rerun()
    with c2:
        if st.button("Cancel", width="stretch", key="dlg_cancel_clear"):
            st.rerun()


def render_system_page() -> None:
    base_url = get_base_url()
    token = str(st.session_state.get("token") or "")

    health_cache = st.session_state.get("last_health_snapshot")
    overall = (health_cache or {}).get("status")
    status_pill = (
        pill("ALL SYSTEMS OPERATIONAL", tone="success", dot=True, mono=True)
        if overall == "ok"
        else (
            pill("DEGRADED", tone="warning", dot=True, mono=True)
            if overall
            else pill("NOT PROBED YET", tone="neutral", dot=True, mono=True)
        )
    )

    page_header(
        "System Health & Cache",
        "Real-time dependency probes, 5-tier Redis cache telemetry, and FastAPI endpoint controls.",
        right_html=pill_row([status_pill]),
    )

    notice = st.session_state.pop("cache_clear_notice", None)
    if notice:
        level, msg = notice
        if level == "success":
            st.success(msg)
        else:
            st.error(msg)

    # ---------------- Service Health Probes ----------------
    h_left, h_right = st.columns([3.2, 1.0])
    with h_left:
        kicker("Backend Infrastructure Dependencies")
    with h_right:
        if st.button("Refresh Health", width="stretch", icon=":material/refresh:", key="btn_refresh_health"):
            status, payload, elapsed_ms = get_health(base_url)
            if status == 200 and isinstance(payload, dict):
                st.session_state["last_health_snapshot"] = payload
                st.session_state["last_health_ms"] = elapsed_ms
                st.rerun()
            else:
                detail = payload.get("detail", f"HTTP {status}") if isinstance(payload, dict) else str(payload)
                st.error(f"Health probe failed: {detail}")

    # Auto-probe once per session on first visit
    if health_cache is None:
        status, payload, elapsed_ms = get_health(base_url)
        if status == 200 and isinstance(payload, dict):
            health_cache = payload
            st.session_state["last_health_snapshot"] = payload
            st.session_state["last_health_ms"] = elapsed_ms

    cols = st.columns(3, gap="small")
    for idx, (svc_key, name, role) in enumerate(_SERVICES):
        with cols[idx % 3]:
            val = (health_cache or {}).get(svc_key)
            if val is True:
                badge = pill("ONLINE", tone="success", dot=True, mono=True)
            elif val is False:
                badge = pill("OFFLINE", tone="danger", dot=True, mono=True)
            else:
                badge = pill("UNKNOWN", tone="neutral", dot=True, mono=True)

            st.markdown(
                f"""
                <div class="ko-service-card" style="margin-bottom:10px;">
                    <div>
                        <div class="ko-service-name">{html.escape(name)}</div>
                        <div class="ko-service-role">{html.escape(role)}</div>
                    </div>
                    <div>{badge}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if st.session_state.get("last_health_ms"):
        st.caption(f"Last `/admin/health` probe completed in `{st.session_state['last_health_ms']:.0f} ms`.")

    # ---------------- 5-Tier Cache Telemetry ----------------
    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
    cc_left, cc_mid, cc_right = st.columns([2.6, 0.9, 1.0])
    with cc_left:
        kicker("5-Tier Cache Telemetry (Admin)")
    with cc_mid:
        refresh_cache = st.button("Refresh", width="stretch", icon=":material/sync:", key="btn_refresh_cache")
    with cc_right:
        clear_clicked = st.button("Clear All Caches", width="stretch", icon=":material/delete_sweep:", key="btn_clear_cache")

    if clear_clicked:
        _confirm_clear_cache_dialog(base_url, token)

    if refresh_cache or "last_cache_stats" not in st.session_state:
        c_status, c_payload, _ = get_cache_stats(base_url, token)
        st.session_state["last_cache_stats"] = (c_status, c_payload)

    c_status, c_payload = st.session_state.get("last_cache_stats", (0, {}))
    if c_status == 200 and isinstance(c_payload, dict):
        t_cols = st.columns(5, gap="small")
        for idx, (tier_key, label) in enumerate(_CACHE_TIERS):
            tier: dict[str, Any] = c_payload.get(tier_key) or {}
            hits = int(tier.get("hits", 0))
            misses = int(tier.get("misses", 0))
            rate = float(tier.get("hit_rate", 0.0)) * 100.0
            with t_cols[idx]:
                st.metric(label, f"{rate:.1f}%", delta=f"{hits}H / {misses}M", delta_color="off")
    elif c_status == 403:
        with st.container(border=True):
            st.caption(
                "Cache telemetry (`/admin/cache/stats`) requires an **admin** account. "
                "Your current session is authenticated with standard operator permissions."
            )
    else:
        detail = c_payload.get("detail", f"HTTP {c_status}") if isinstance(c_payload, dict) else str(c_payload)
        st.caption(f"Cache stats unavailable: `{detail}`")

    # ---------------- API Connection Settings ----------------
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    kicker("API Endpoint Configuration")
    with st.container(border=True):
        c_url, c_save = st.columns([3.5, 1.0])
        with c_url:
            new_url = st.text_input(
                "FastAPI Base URL",
                value=base_url,
                key="sys_api_url_input",
                placeholder=DEFAULT_API_URL,
            )
        with c_save:
            st.markdown("<div style='height:26px;'></div>", unsafe_allow_html=True)
            if st.button("Apply URL", width="stretch", key="btn_apply_api_url"):
                st.session_state["api_base_url"] = new_url.strip().rstrip("/") or DEFAULT_API_URL
                st.session_state.pop("last_health_snapshot", None)
                st.session_state.pop("last_cache_stats", None)
                st.rerun()

        clean_url = get_base_url()
        st.markdown(
            f"API Documentation: [OpenAPI / Swagger]({clean_url}/docs) · [ReDoc]({clean_url}/redoc) · "
            f"[Health JSON]({clean_url}/admin/health)"
        )
