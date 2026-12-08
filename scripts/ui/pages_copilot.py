"""Page 1: Ops Copilot — Adaptive Agentic RAG & Text2SQL Investigation Workspace."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

import streamlit as st

from ui.api_client import get_base_url, submit_query
from ui.components import render_investigation_view
from ui.theme import kicker, page_header, pill, pill_row

STARTER_PROMPTS: list[dict[str, str]] = [
    {
        "category": "K8s Architecture",
        "title": "Pod resource sharing",
        "question": "How do containers share network and storage resources within a Kubernetes Pod?",
    },
    {
        "category": "Manifest & Spec",
        "title": "imagePullPolicy behavior",
        "question": "What does imagePullPolicy: Always mean in a Pod spec, and when should it be used?",
    },
    {
        "category": "Operational SQL",
        "title": "P1 incident MTTR",
        "question": "What is the average MTTR for P1 incidents grouped by cluster?",
    },
    {
        "category": "Live Web CRAG",
        "title": "Latest K8s release notes",
        "question": "What is the latest Kubernetes 1.34 release date and what major features did it ship?",
    },
]


def _run_question(question: str, body: dict[str, Any]) -> None:
    base_url = get_base_url()
    token = str(st.session_state.get("token") or "")
    if not question.strip():
        st.warning("Enter an operational question before submitting.")
        return

    with st.spinner("Running agentic pipeline…"):
        status, payload, elapsed_ms = submit_query(base_url, token, body)

    record_id = str(uuid.uuid4())[:8]
    record = {
        "id": record_id,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "question": question.strip(),
        "status": status,
        "payload": payload,
        "elapsed_ms": elapsed_ms,
    }
    st.session_state["active_investigation"] = record

    if 200 <= status < 300 and isinstance(payload, dict):
        if payload.get("pending_sql"):
            pending = dict(payload["pending_sql"])
            pending["question"] = question.strip()
            st.session_state["pending_sql"] = pending
        else:
            history = st.session_state.setdefault("investigation_history", [])
            history.insert(0, record)
            st.session_state["investigation_history"] = history[:25]


def render_copilot_page() -> None:
    # Apply any deferred question updates BEFORE st.text_area(key="copilot_question_input") is instantiated
    if "pending_copilot_question" in st.session_state:
        st.session_state["copilot_question_input"] = st.session_state.pop("pending_copilot_question")

    strategy_mode = st.session_state.get("copilot_strategy_mode") or "Adaptive (Auto)"
    header_pills = [
        pill(
            "ADAPTIVE ENGINE" if strategy_mode == "Adaptive (Auto)" else "MANUAL OVERRIDE",
            tone="accent" if strategy_mode == "Adaptive (Auto)" else "warning",
            dot=True,
            mono=True,
        ),
    ]
    if st.session_state.get("pending_sql"):
        header_pills.append(pill("1 PENDING SQL", tone="warning", dot=True, mono=True))

    page_header(
        "Ops Copilot",
        "Query Kubernetes runbooks, manifests, live web references, and operational incident tables with full trace auditability.",
        right_html=pill_row(header_pills),
    )

    # ---------------- Prompt Composer ----------------
    with st.container(border=True):
        c_mode, c_clear = st.columns([3, 1])
        with c_mode:
            mode_choice = st.segmented_control(
                "Retrieval execution mode",
                options=["Adaptive (Auto)", "Manual Strategy"],
                default=strategy_mode,
                key="copilot_strategy_mode",
                label_visibility="collapsed",
            )
            if not mode_choice:
                mode_choice = "Adaptive (Auto)"
        with c_clear:
            if st.session_state.get("active_investigation"):
                if st.button(
                    "New Investigation",
                    width="stretch",
                    icon=":material/add:",
                    key="btn_new_investigation",
                ):
                    st.session_state.pop("active_investigation", None)
                    st.session_state["pending_copilot_question"] = ""
                    st.rerun()

        question = st.text_area(
            "Operational query",
            key="copilot_question_input",
            height=82,
            label_visibility="collapsed",
            placeholder="Ask a Kubernetes engineering question, troubleshooting query, or incident SQL question…",
        )

        # Manual override controls only appear when explicitly requested
        is_adaptive = mode_choice == "Adaptive (Auto)"
        search_mode = "hybrid"
        top_k = 5
        enable_hyde = False
        enable_rerank = True
        enable_crag = True
        enable_self_rag = False

        if not is_adaptive:
            with st.expander("Manual Strategy Overrides", expanded=True):
                r1c1, r1c2, r1c3 = st.columns([1.4, 1.4, 1.2])
                with r1c1:
                    search_mode = st.selectbox(
                        "Search mode",
                        options=["dense", "sparse", "hybrid"],
                        index=2,
                        key="manual_search_mode",
                    )
                with r1c2:
                    top_k = st.slider("Final top_k", min_value=1, max_value=20, value=5, key="manual_top_k")
                with r1c3:
                    st.caption("Pipeline stages")
                    enable_rerank = st.toggle("Cross-Encoder Rerank", value=True, key="manual_rerank")

                r2c1, r2c2, r2c3 = st.columns(3)
                with r2c1:
                    enable_hyde = st.toggle("HyDE (3 hypotheses)", value=False, key="manual_hyde")
                with r2c2:
                    enable_crag = st.toggle("CRAG Web Fallback", value=True, key="manual_crag")
                with r2c3:
                    enable_self_rag = st.toggle("Self-RAG Reflection", value=False, key="manual_self_rag")

        c_hint, c_btn = st.columns([3.4, 1.0])
        with c_hint:
            if is_adaptive:
                st.caption(
                    "Adaptive Planner automatically selects Dense/Hybrid, 1-hypothesis HyDE, Rerank, "
                    "Bounded Delta Recovery, CRAG, or Text2SQL based on query complexity and evidence sufficiency."
                )
            else:
                st.caption(
                    f"Manual override active · search={search_mode} · top_k={top_k} · "
                    f"rerank={enable_rerank} · hyde={enable_hyde} · crag={enable_crag} · self_rag={enable_self_rag}"
                )
        with c_btn:
            run_clicked = st.button(
                "Run Query",
                type="primary",
                width="stretch",
                icon=":material/arrow_forward:",
                key="btn_run_copilot_query",
            )

    if run_clicked:
        body: dict[str, Any] = {
            "question": question,
            "adaptive": is_adaptive,
            "top_k": top_k,
        }
        if not is_adaptive:
            body.update(
                {
                    "search_mode": search_mode,
                    "enable_hyde": enable_hyde,
                    "enable_rerank": enable_rerank,
                    "enable_crag": enable_crag,
                    "enable_self_reflective": enable_self_rag,
                }
            )
        _run_question(question, body)
        st.rerun()

    # ---------------- Active Investigation OR Empty-State Starter Prompts ----------------
    active = st.session_state.get("active_investigation")
    if active and isinstance(active, dict):
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
        render_investigation_view(
            active,
            base_url=get_base_url(),
            token=str(st.session_state.get("token") or ""),
            key_prefix="copilot",
        )
    else:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        kicker("Example Operational Queries")
        cols = st.columns(4, gap="small")
        for idx, item in enumerate(STARTER_PROMPTS):
            with cols[idx]:
                with st.container(border=True):
                    st.markdown(
                        f'<div style="font-size:0.68rem;font-weight:600;text-transform:uppercase;'
                        f'letter-spacing:0.05em;color:#2563EB;margin-bottom:4px;">{item["category"]}</div>'
                        f'<div style="font-size:0.86rem;font-weight:600;color:#0F172A;margin-bottom:6px;">{item["title"]}</div>'
                        f'<div style="font-size:0.78rem;color:#64748B;line-height:1.45;min-height:54px;">{item["question"]}</div>',
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        "Run",
                        key=f"starter_btn_{idx}",
                        width="stretch",
                        icon=":material/play_arrow:",
                    ):
                        st.session_state["pending_copilot_question"] = item["question"]
                        _run_question(
                            item["question"],
                            {"question": item["question"], "adaptive": True, "top_k": 5},
                        )
                        st.rerun()
