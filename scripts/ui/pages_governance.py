"""Page 3: SQL Governance — Pending HITL Approvals & Execution Audit Trail."""

from __future__ import annotations

import html
import pandas as pd
import streamlit as st

from ui.api_client import get_base_url
from ui.components import render_inline_sql_gate
from ui.theme import kicker, page_header, pill, pill_row


def render_governance_page() -> None:
    pending = st.session_state.get("pending_sql")
    audit = st.session_state.get("sql_audit_log") or []

    status_pills = [
        pill(
            "1 PENDING REVIEW" if pending else "0 PENDING",
            tone="warning" if pending else "success",
            dot=True,
            mono=True,
        ),
        pill(f"{len(audit)} DECISIONS THIS SESSION", tone="neutral", mono=True),
    ]
    page_header(
        "SQL Governance",
        "Human-in-the-loop review queue and session audit trail for Text2SQL operational database queries.",
        right_html=pill_row(status_pills),
    )

    kicker("Pending Approval Queue")
    if pending and isinstance(pending, dict):
        render_inline_sql_gate(
            pending_sql=pending,
            base_url=get_base_url(),
            token=str(st.session_state.get("token") or ""),
            question=str(pending.get("question") or "Operational SQL Query"),
            key_prefix="gov",
        )
    else:
        with st.container(border=True):
            st.markdown(
                '<div style="font-size:0.86rem;color:#475569;">'
                "No SQL statements are currently awaiting approval. "
                "When an operator asks a database question in <strong>Ops Copilot</strong>, "
                "the LangGraph interrupt gate pauses execution for review both inline and here."
                "</div>",
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    kicker("Session Decision Audit Trail")
    if not audit:
        st.caption("No SQL approvals or rejections recorded in this session yet.")
        return

    summary_rows = [
        {
            "Time": item.get("timestamp", ""),
            "Decision": item.get("action", "").upper(),
            "Rows": item.get("row_count", 0),
            "Question": (item.get("question") or "")[:72],
            "Query ID": item.get("query_id", "")[:12],
        }
        for item in audit
    ]
    st.dataframe(pd.DataFrame(summary_rows), width="stretch", hide_index=True)

    for idx, item in enumerate(audit[:10]):
        action = item.get("action", "approved")
        tone = "success" if action == "approved" else "danger"
        with st.expander(f"{item.get('timestamp', '')} · {action.upper()} · {(item.get('question') or '')[:64]}", expanded=(idx == 0)):
            st.markdown(
                pill_row([
                    pill(action.upper(), tone=tone, dot=True, mono=True),
                    pill(f"ROWS: {item.get('row_count', 0)}", tone="neutral", mono=True),
                    pill(f"ID: {item.get('query_id', '')[:12]}", tone="neutral", mono=True),
                ]),
                unsafe_allow_html=True,
            )
            st.code(item.get("sql") or "", language="sql")
            if item.get("explanation"):
                st.caption(item["explanation"])
            payload = item.get("payload")
            if isinstance(payload, dict):
                rows = (payload.get("metadata") or {}).get("sql_rows")
                if isinstance(rows, list) and rows:
                    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
                elif payload.get("answer"):
                    st.markdown(f'<div class="ko-answer-prose">{html.escape(payload["answer"])}</div>', unsafe_allow_html=True)
