"""Enterprise Agentic RAG — Streamlit Frontend Entry Point (Crisp Light UI).

Run via:
    .\\.venv\\Scripts\\python.exe -m streamlit run scripts/streamlit_app.py
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

import streamlit as st

# Ensure `scripts/` is on sys.path regardless of working directory or launch mode
_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from ui.api_client import DEFAULT_API_URL, get_base_url, login, register  # noqa: E402
from ui.pages_copilot import render_copilot_page  # noqa: E402
from ui.pages_eval import render_eval_page  # noqa: E402
from ui.pages_governance import render_governance_page  # noqa: E402
from ui.pages_system import render_system_page  # noqa: E402
from ui.theme import APP_SHORT_MARK, APP_TAGLINE, APP_TITLE, inject_theme, kicker, pill  # noqa: E402


def _render_sidebar_brand() -> None:
    st.sidebar.markdown(
        f"""
        <div class="ko-brand">
            <div class="ko-brand-mark">{html.escape(APP_SHORT_MARK)}</div>
            <div>
                <div class="ko-brand-name">{html.escape(APP_TITLE)}</div>
                <div class="ko-brand-sub">Adaptive Agentic RAG</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar_footer(copilot_page: st.Page) -> None:
    with st.sidebar:
        # Clickable session history (restores full split-pane investigation)
        history = st.session_state.get("investigation_history") or []
        if history:
            st.divider()
            kicker(f"Recent Investigations ({len(history)})")
            for idx, item in enumerate(history[:8]):
                q_short = (item.get("question") or "Query").strip()
                if len(q_short) > 34:
                    q_short = q_short[:33] + "…"
                route = str(((item.get("payload") or {}).get("metadata") or {}).get("route") or "rag").upper()
                if st.button(
                    f"{q_short}",
                    key=f"hist_open_{idx}_{item.get('id', idx)}",
                    width="stretch",
                    help=f"{item.get('timestamp', '')} · {route} · {item.get('question', '')}",
                ):
                    st.session_state["active_investigation"] = item
                    st.session_state["pending_copilot_question"] = item.get("question", "")
                    st.switch_page(copilot_page)

        # Operator account strip
        st.divider()
        username = st.session_state.get("login_username") or "Operator"
        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">'
            f'<span style="font-size:0.8rem;font-weight:500;color:#0F172A;overflow:hidden;text-overflow:ellipsis;">'
            f'{html.escape(str(username))}</span>'
            f'{pill("ACTIVE", tone="success", dot=True, mono=True)}'
            f"</div>",
            unsafe_allow_html=True,
        )
        if st.button("Sign Out", width="stretch", icon=":material/logout:", key="btn_sidebar_logout"):
            st.session_state.clear()
            st.rerun()


def _render_sign_in_gate() -> None:
    """Clean, centered enterprise authentication screen (plus offline access to Evaluation Studio)."""
    if st.session_state.get("guest_eval_mode"):
        with st.sidebar:
            _render_sidebar_brand()
            st.caption("Viewing offline benchmark results.")
            if st.button("Back to Sign In", type="primary", width="stretch", icon=":material/login:"):
                st.session_state.pop("guest_eval_mode", None)
                st.rerun()
        render_eval_page()
        return

    _, center, _ = st.columns([1.2, 1.4, 1.2])
    with center:
        st.markdown("<div style='height:24px;'></div>", unsafe_allow_html=True)
        st.markdown(
            f"""
            <div style="text-align:center;margin-bottom:20px;">
                <div class="ko-brand-mark" style="width:40px;height:40px;font-size:0.95rem;margin:0 auto 12px auto;">
                    {html.escape(APP_SHORT_MARK)}
                </div>
                <h1 style="font-size:1.5rem;margin:0;color:#0F172A;">{html.escape(APP_TITLE)}</h1>
                <p style="font-size:0.86rem;color:#64748B;margin:6px 0 0 0;">{html.escape(APP_TAGLINE)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            auth_mode = st.segmented_control(
                "Authentication mode",
                options=["Sign In", "Create Account"],
                default="Sign In",
                key="auth_gate_mode",
                label_visibility="collapsed",
            )
            if not auth_mode:
                auth_mode = "Sign In"

            with st.form("auth_gate_form", border=False):
                username = st.text_input("Operator Email / Username", placeholder="operator@company.local")
                password = st.text_input("Password", type="password", placeholder="Enter password")
                submit_lbl = "Sign In" if auth_mode == "Sign In" else "Create Account"
                submitted = st.form_submit_button(submit_lbl, type="primary", width="stretch")

            if submitted:
                if not username.strip() or not password:
                    st.error("Both username and password are required.")
                else:
                    base_url = get_base_url()
                    if auth_mode == "Sign In":
                        status, payload = login(base_url, username.strip(), password)
                    else:
                        status, payload = register(base_url, username.strip(), password)

                    if status in (200, 201) and isinstance(payload, dict) and payload.get("token"):
                        st.session_state["token"] = payload["token"]
                        st.session_state["login_username"] = username.strip()
                        st.session_state["login_password"] = password
                        st.rerun()
                    else:
                        detail = (
                            payload.get("detail", f"HTTP {status}")
                            if isinstance(payload, dict)
                            else str(payload)
                        )
                        st.error(f"Authentication failed: {detail}")

            with st.expander("API Connection Settings", expanded=False):
                api_url = st.text_input("FastAPI Base URL", value=get_base_url(), placeholder=DEFAULT_API_URL)
                if api_url.strip():
                    st.session_state["api_base_url"] = api_url.strip().rstrip("/")

        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        if st.button(
            "Open Evaluation Studio (Offline Benchmark Viewer)",
            width="stretch",
            icon=":material/analytics:",
            key="btn_guest_eval",
        ):
            st.session_state["guest_eval_mode"] = True
            st.rerun()


def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon=":material/hub:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_theme()

    if not st.session_state.get("token"):
        _render_sign_in_gate()
        return

    copilot_page = st.Page(render_copilot_page, title="Ops Copilot", icon=":material/terminal:", url_path="copilot", default=True)
    eval_page = st.Page(render_eval_page, title="Evaluation Studio", icon=":material/analytics:", url_path="evaluation")
    governance_page = st.Page(render_governance_page, title="SQL Governance", icon=":material/database:", url_path="governance")
    system_page = st.Page(render_system_page, title="System Health & Cache", icon=":material/monitoring:", url_path="system")

    _render_sidebar_brand()
    nav = st.navigation(
        {
            "Workspace": [copilot_page, governance_page],
            "Observability": [eval_page, system_page],
        }
    )
    _render_sidebar_footer(copilot_page)
    nav.run()


if __name__ == "__main__":
    main()
