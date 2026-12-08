"""Reusable enterprise UI components: Execution Stepper, Evidence Inspector, Inline SQL Gate."""

from __future__ import annotations

import html
import json
from datetime import datetime
from typing import Any

import pandas as pd
import streamlit as st

from ui.api_client import execute_sql
from ui.theme import COLORS, kicker, normalize_source_label, pill, pill_row


def _verdict_tone(verdict: str | None) -> str:
    v = (verdict or "").upper()
    if v == "GOOD":
        return "success"
    if v == "UNCERTAIN":
        return "warning"
    if v == "POOR":
        return "danger"
    return "neutral"


def _node_color(tone: str) -> str:
    return {
        "accent": COLORS["accent"],
        "success": COLORS["emerald_fg"],
        "warning": COLORS["amber_fg"],
        "danger": COLORS["rose_fg"],
        "neutral": "#94A3B8",
    }.get(tone, "#94A3B8")


def _format_strategy(cfg: dict[str, Any] | None) -> str:
    if not cfg:
        return "default"
    parts = [str(cfg.get("search_mode", "dense")).capitalize()]
    if cfg.get("enable_hyde"):
        parts.append("HyDE")
    if cfg.get("enable_rerank"):
        parts.append("Rerank")
    if cfg.get("enable_crag"):
        parts.append("CRAG")
    if cfg.get("enable_self_reflective"):
        parts.append("Self-RAG")
    return " + ".join(parts)


def render_execution_stepper(payload: dict[str, Any]) -> None:
    """Render a vertical agentic execution trace timeline from ResponseMetadata."""
    meta = payload.get("metadata") or {}
    cache_hit = bool(payload.get("cache_hit", False))
    route = str(meta.get("route") or "rag").lower()
    is_adaptive = bool(meta.get("adaptive", False))
    planner_cfg = meta.get("planner_config")
    final_cfg = meta.get("final_config") or meta.get("flags")
    attempts = int(meta.get("retrieval_attempts") or 1)
    verdict = meta.get("evidence_verdict")
    ev_score = meta.get("evidence_score")
    crag_invoked = int(meta.get("crag_invocations") or 0)
    crag_web = bool(meta.get("crag_used_web", False))
    refl_iters = int(meta.get("reflection_iterations") or 0)
    refl_score = meta.get("reflection_score")
    refined_q = meta.get("refined_question")
    sql_status = meta.get("sql_execution_status")

    steps: list[tuple[str, str, str, str]] = []
    # Tuple format: (title, badge_label, tone, detail_text)

    if cache_hit:
        steps.append((
            "Semantic / Query Cache",
            "HIT",
            "success",
            f"Served directly from cache (estimated savings {payload.get('cost_saved', '$0.00')}).",
        ))
    else:
        steps.append((
            "Intent Router",
            route.upper(),
            "accent" if route in ("rag", "sql") else "neutral",
            {
                "rag": "Routed to Kubernetes documentation retrieval pipeline.",
                "sql": "Routed to Text2SQL operational database pipeline.",
                "chitchat": "Handled directly without retrieval.",
            }.get(route, f"Dispatched to `{route}` workflow."),
        ))

    if route == "sql":
        if payload.get("pending_sql"):
            steps.append((
                "SQL Governance Gate",
                "AWAITING APPROVAL",
                "warning",
                "Execution paused by LangGraph interrupt pending human review.",
            ))
        else:
            sql_tone = "success" if sql_status == "success" else ("warning" if sql_status == "zero_rows" else "danger")
            row_count = len(meta.get("sql_rows") or [])
            steps.append((
                "SQL Execution",
                (sql_status or "completed").upper(),
                sql_tone,
                f"Read-only query completed ({row_count} row{'s' if row_count != 1 else ''} returned).",
            ))
    elif route == "rag" and not cache_hit:
        if is_adaptive:
            reason = (planner_cfg or {}).get("reasoning") or "Selected initial retrieval configuration."
            grounded_q = (planner_cfg or {}).get("search_query")
            detail = reason
            if grounded_q:
                detail += f" Grounded query: \"{grounded_q}\"."
            steps.append((
                "Adaptive Planner",
                _format_strategy(planner_cfg),
                "accent",
                detail,
            ))
        else:
            steps.append((
                "Static Retrieval Profile",
                _format_strategy(final_cfg),
                "neutral",
                f"Executed configured static strategy (top_k={(final_cfg or {}).get('top_k', 5)}).",
            ))

        if attempts > 1:
            steps.append((
                "Attempt 2 — Delta Recovery",
                _format_strategy(final_cfg),
                "warning",
                "Initial evidence below threshold; ran missing retrieval delta and re-ranked fused pool.",
            ))

        if verdict and verdict != "SKIPPED":
            score_txt = f"{verdict} ({ev_score:.2f})" if isinstance(ev_score, (int, float)) else str(verdict)
            steps.append((
                "Evidence Inspection",
                score_txt,
                _verdict_tone(str(verdict)),
                "LLM answerability & part-by-part sufficiency check across retrieved context.",
            ))

        if crag_invoked > 0 or crag_web:
            steps.append((
                "CRAG Web Escalation",
                "TAVILY USED" if crag_web else "LOCAL KEPT",
                "warning" if crag_web else "neutral",
                "Augmented/replaced insufficient local evidence via Tavily web search."
                if crag_web
                else "Evaluated local evidence; external web fallback not required.",
            ))

        if refl_iters > 0 or (final_cfg or {}).get("enable_self_reflective"):
            refl_badge = f"{refl_iters} RETR{'Y' if refl_iters == 1 else 'IES'}"
            if isinstance(refl_score, (int, float)):
                refl_badge += f" · {refl_score:.2f}"
            detail = (
                f"Refined query to \"{refined_q}\" using prefetched chunks only."
                if refined_q
                else "Verified answer faithfulness against prefetched context."
            )
            steps.append((
                "Self-RAG Reflection",
                refl_badge,
                "success" if refl_iters == 0 else "accent",
                detail,
            ))

    rows_html: list[str] = []
    for title, badge_lbl, tone, detail in steps:
        node_bg = _node_color(tone)
        rows_html.append(
            f'<div class="ko-step">'
            f'<div class="ko-step-rail">'
            f'<span class="ko-step-node" style="background:{node_bg};"></span>'
            f'<span class="ko-step-line"></span>'
            f'</div>'
            f'<div class="ko-step-body">'
            f'<div class="ko-step-head">'
            f'<span class="ko-step-title">{html.escape(title)}</span>'
            f'{pill(badge_lbl, tone=tone, mono=True)}'
            f'</div>'
            f'<div class="ko-step-detail">{html.escape(detail)}</div>'
            f'</div>'
            f'</div>'
        )

    st.markdown(f'<div class="ko-stepper">{"".join(rows_html)}</div>', unsafe_allow_html=True)


def render_evidence_inspector(payload: dict[str, Any]) -> None:
    """Render normalized sources and expandable chunk excerpts."""
    meta = payload.get("metadata") or {}
    chunks = meta.get("retrieved_chunks") or []
    sources = payload.get("sources") or []

    if not chunks and not sources:
        st.caption("No document chunks retrieved for this request.")
        return

    if chunks:
        for idx, ch in enumerate(chunks, 1):
            raw_src = ch.get("source", "unknown")
            label, is_web = normalize_source_label(raw_src)
            score = ch.get("score")
            text = (ch.get("text") or "").strip()
            snippet = text[:210] + ("…" if len(text) > 210 else "")
            origin_pill = pill("WEB", tone="warning", mono=True) if is_web else pill("CORPUS", tone="neutral", mono=True)
            score_str = f"{float(score):.3f}" if isinstance(score, (int, float)) else "—"

            st.markdown(
                f'<div class="ko-source-card">'
                f'<div class="ko-source-head">'
                f'<span class="ko-source-path" title="{html.escape(raw_src)}">[{idx}] {html.escape(label)}</span>'
                f'<span class="ko-source-score">{origin_pill} &nbsp;{score_str}</span>'
                f'</div>'
                f'<div class="ko-source-excerpt">{html.escape(snippet)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with st.expander(f"Inspect full chunk text ({len(chunks)} chunks)", expanded=False):
            for idx, ch in enumerate(chunks, 1):
                label, _ = normalize_source_label(ch.get("source", "unknown"))
                st.markdown(f"**[{idx}] `{label}`** · score `{float(ch.get('score', 0.0)):.4f}`")
                st.markdown(ch.get("text", ""))
                if idx < len(chunks):
                    st.divider()
    elif sources:
        for idx, src in enumerate(sources, 1):
            label, is_web = normalize_source_label(src)
            tag = pill("WEB", tone="warning", mono=True) if is_web else pill("CORPUS", tone="neutral", mono=True)
            st.markdown(
                f'<div class="ko-source-card"><div class="ko-source-head">'
                f'<span class="ko-source-path">[{idx}] {html.escape(label)}</span>{tag}'
                f"</div></div>",
                unsafe_allow_html=True,
            )


def render_security_interception(status: int, payload: Any) -> None:
    """Render a calm enterprise security/validation interception card."""
    detail = ""
    if isinstance(payload, dict):
        raw_detail = payload.get("detail")
        if isinstance(raw_detail, list) and raw_detail:
            detail = str(raw_detail[0].get("msg") or raw_detail[0])
        elif raw_detail:
            detail = str(raw_detail)
        else:
            detail = json.dumps(payload, indent=2)
    else:
        detail = str(payload)

    is_guard = status in (400, 422) and any(
        tok in detail.lower()
        for tok in ("injection", "malicious", "content_blocked", "policy", "validation")
    )
    title = "Security Guardrail Intercepted Request" if is_guard else f"Request Error (HTTP {status or 'OFFLINE'})"
    badge_txt = "POLICY BLOCKED" if is_guard else f"HTTP {status or 'ERR'}"

    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">'
            f'<strong style="font-size:0.95rem;color:#0F172A;">{html.escape(title)}</strong>'
            f'{pill(badge_txt, tone="danger", dot=True, mono=True)}'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown(f"`{detail}`")
        if is_guard:
            st.caption(
                "Input was halted before reaching retrieval or the LLM by the multi-layer security pipeline "
                "(Pydantic Schema Validation / LLM-Guard / Content Moderation)."
            )


def _record_sql_audit(
    query_id: str,
    question: str,
    sql_text: str,
    explanation: str,
    action: str,
    payload: dict[str, Any] | None = None,
) -> None:
    audit = st.session_state.setdefault("sql_audit_log", [])
    rows = ((payload or {}).get("metadata") or {}).get("sql_rows") or []
    audit.insert(
        0,
        {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "query_id": query_id,
            "question": question,
            "sql": sql_text,
            "explanation": explanation,
            "action": action,
            "row_count": len(rows) if isinstance(rows, list) else 0,
            "payload": payload,
        },
    )
    st.session_state["sql_audit_log"] = audit[:30]


def render_inline_sql_gate(
    pending_sql: dict[str, Any],
    base_url: str,
    token: str,
    question: str,
    key_prefix: str = "inline",
) -> None:
    """Render an inline Human-in-the-Loop SQL approval card with instant Approve/Reject actions."""
    query_id = str(pending_sql.get("query_id") or "")
    sql_text = str(pending_sql.get("sql") or "")
    explanation = str(pending_sql.get("explanation") or "")

    with st.container(border=True):
        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:8px;">'
            f'<strong style="font-size:0.95rem;color:#0F172A;">SQL Governance Review Required</strong>'
            f'{pill("PENDING APPROVAL", tone="warning", dot=True, mono=True)}'
            f"</div>",
            unsafe_allow_html=True,
        )
        if explanation:
            st.markdown(
                f'<p style="font-size:0.84rem;color:#475569;margin:0 0 10px 0;">{html.escape(explanation)}</p>',
                unsafe_allow_html=True,
            )
        st.code(sql_text, language="sql")
        st.caption(f"Checkpoint thread: `{query_id}` · Read-only operational query paused prior to database execution.")

        c1, c2, _ = st.columns([1.2, 1.0, 2.0])
        with c1:
            approve_clicked = st.button(
                "Approve & Execute",
                type="primary",
                width="stretch",
                key=f"{key_prefix}_approve_{query_id}",
                icon=":material/check_circle:",
            )
        with c2:
            reject_clicked = st.button(
                "Reject Query",
                type="secondary",
                width="stretch",
                key=f"{key_prefix}_reject_{query_id}",
                icon=":material/cancel:",
            )

        if approve_clicked:
            with st.spinner("Executing approved read-only SQL query…"):
                status, payload, elapsed_ms = execute_sql(base_url, token, query_id, approved=True)
            if 200 <= status < 300 and isinstance(payload, dict):
                _record_sql_audit(query_id, question, sql_text, explanation, "approved", payload)
                st.session_state.pop("pending_sql", None)
                resolved = {
                    "id": query_id,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "question": question,
                    "status": status,
                    "payload": payload,
                    "elapsed_ms": elapsed_ms,
                }
                st.session_state["active_investigation"] = resolved
                history = st.session_state.setdefault("investigation_history", [])
                history.insert(0, resolved)
                st.session_state["investigation_history"] = history[:25]
                st.rerun()
            else:
                render_security_interception(status, payload)

        if reject_clicked:
            with st.spinner("Recording rejection…"):
                status, payload, elapsed_ms = execute_sql(base_url, token, query_id, approved=False)
            if 200 <= status < 300:
                _record_sql_audit(
                    query_id,
                    question,
                    sql_text,
                    explanation,
                    "rejected",
                    payload if isinstance(payload, dict) else None,
                )
                st.session_state.pop("pending_sql", None)
                resolved = {
                    "id": query_id,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "question": question,
                    "status": status,
                    "payload": payload if isinstance(payload, dict) else {"answer": "SQL query rejected by operator."},
                    "elapsed_ms": elapsed_ms,
                }
                st.session_state["active_investigation"] = resolved
                st.rerun()
            else:
                render_security_interception(status, payload)


def _extract_clean_answer(raw_answer: str) -> tuple[str, float | None]:
    """Unwrap structured JSON answers ({'answer': ..., 'confidence': ...}) into clean Markdown prose."""
    text = (raw_answer or "").strip()
    if not text:
        return "_No answer returned._", None

    candidate = text
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) >= 3 and lines[-1].strip().startswith("```"):
            candidate = "\n".join(lines[1:-1]).strip()

    if candidate.startswith("{") and candidate.endswith("}"):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict) and isinstance(parsed.get("answer"), str):
                conf = parsed.get("confidence")
                conf_val = float(conf) if isinstance(conf, (int, float)) else None
                return parsed["answer"].strip(), conf_val
        except Exception:
            pass

    return text, None


def render_investigation_view(
    record: dict[str, Any],
    base_url: str,
    token: str,
    key_prefix: str = "active",
) -> None:
    """Render the synchronized 62% / 38% split-pane investigation workspace."""
    status = int(record.get("status") or 200)
    payload = record.get("payload")
    question = str(record.get("question") or "")
    elapsed_ms = float(record.get("elapsed_ms") or 0.0)

    if status < 200 or status >= 300 or not isinstance(payload, dict):
        render_security_interception(status, payload)
        return

    meta = payload.get("metadata") or {}
    route = str(meta.get("route") or "rag").upper()
    is_adaptive = bool(meta.get("adaptive", False))
    cache_hit = bool(payload.get("cache_hit", False))
    verdict = meta.get("evidence_verdict")
    ev_score = meta.get("evidence_score")
    attempts = int(meta.get("retrieval_attempts") or 1)
    pending_sql = payload.get("pending_sql")

    # Compact status & telemetry header above split-pane
    pills_list = [pill(f"ROUTE: {route}", tone="accent", mono=True)]
    if route == "RAG":
        pills_list.append(
            pill("ADAPTIVE" if is_adaptive else "MANUAL", tone="neutral", mono=True)
        )
    if cache_hit:
        pills_list.append(pill("CACHE HIT", tone="success", dot=True, mono=True))
    if verdict and verdict != "SKIPPED":
        lbl = f"EVIDENCE: {verdict} ({ev_score:.2f})" if isinstance(ev_score, (int, float)) else f"EVIDENCE: {verdict}"
        pills_list.append(pill(lbl, tone=_verdict_tone(str(verdict)), dot=True, mono=True))
    if meta.get("crag_used_web"):
        pills_list.append(pill("WEB AUGMENTED", tone="warning", mono=True))

    st.markdown(
        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:12px;">'
        f'<div style="font-size:0.98rem;font-weight:600;color:#0F172A;">{html.escape(question)}</div>'
        f'{pill_row(pills_list)}'
        f"</div>",
        unsafe_allow_html=True,
    )

    col_main, col_trace = st.columns([1.62, 1.0], gap="medium")

    # ---------------- Left Plane: Answer / Inline SQL Gate / SQL Table ----------------
    with col_main:
        if pending_sql:
            render_inline_sql_gate(pending_sql, base_url, token, question, key_prefix=key_prefix)
        else:
            clean_answer, parsed_conf = _extract_clean_answer(str(payload.get("answer") or ""))
            with st.container(border=True):
                kicker("Synthesized Answer")
                st.markdown(clean_answer)

            gen_sql = meta.get("generated_sql")
            sql_rows = meta.get("sql_rows")
            if gen_sql:
                with st.container(border=True):
                    kicker("Executed SQL Statement & Result Set")
                    st.code(gen_sql, language="sql")
                    if meta.get("sql_explanation"):
                        st.caption(meta["sql_explanation"])
                    if isinstance(sql_rows, list) and sql_rows:
                        df = pd.DataFrame(sql_rows)
                        st.dataframe(df, width="stretch", hide_index=True)
                        st.download_button(
                            "Export CSV",
                            data=df.to_csv(index=False).encode("utf-8"),
                            file_name="query_results.csv",
                            mime="text/csv",
                            key=f"{key_prefix}_dl_csv_{record.get('id', '0')}",
                            icon=":material/download:",
                        )
                    elif meta.get("sql_execution_status") == "zero_rows":
                        st.info("Query executed cleanly and returned 0 rows.")

            # Compact real efficiency strip (no fake hardcoded confidence!)
            lat_txt = f"{elapsed_ms / 1000:.2f} s" if elapsed_ms > 0 else "—"
            ev_txt = (
                f"{ev_score:.2f} ({verdict})"
                if isinstance(ev_score, (int, float)) and verdict
                else (str(verdict) if verdict else "—")
            )
            src_count = len(payload.get("sources") or [])
            llm_calls = meta.get("llm_calls")
            total_tok = meta.get("total_tokens")

            stat_cells = [
                ("Latency", lat_txt),
                ("Attempts", str(attempts)),
                ("Evidence", ev_txt),
                ("Sources", str(src_count)),
            ]
            if isinstance(llm_calls, int):
                stat_cells.append(("LLM Calls", str(llm_calls)))
            if isinstance(total_tok, int):
                stat_cells.append(("Tokens", f"{total_tok:,}"))
            elif payload.get("cost_saved") and payload.get("cost_saved") != "$0.00":
                stat_cells.append(("Cache Saved", str(payload["cost_saved"])))

            cells_html = "".join(
                f'<div class="ko-stat-cell"><div class="ko-stat-label">{html.escape(lbl)}</div>'
                f'<div class="ko-stat-val">{html.escape(val)}</div></div>'
                for lbl, val in stat_cells
            )
            st.markdown(f'<div class="ko-stat-strip">{cells_html}</div>', unsafe_allow_html=True)

    # ---------------- Right Plane: Agent Execution Inspector + Evidence ----------------
    with col_trace:
        with st.container(border=True):
            kicker("Agent Execution Trace")
            render_execution_stepper(payload)

        with st.container(border=True):
            chunk_count = len(meta.get("retrieved_chunks") or [])
            kicker(f"Grounded Evidence ({chunk_count} chunk{'s' if chunk_count != 1 else ''})")
            render_evidence_inspector(payload)

        with st.expander("Raw Telemetry Payload (JSON)", expanded=False):
            def _strip_nulls(val: Any) -> Any:
                if isinstance(val, dict):
                    return {k: _strip_nulls(v) for k, v in val.items() if v is not None}
                if isinstance(val, list):
                    return [_strip_nulls(x) for x in val if x is not None]
                return val

            st.json(_strip_nulls(payload))
