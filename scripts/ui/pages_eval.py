"""Page 2: Evaluation Studio — RAGAS Quality & Adaptive Efficiency Benchmarking."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import _extract_clean_answer
from ui.theme import COLORS, kicker, normalize_source_label, page_header, pill, pill_row

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _list_eval_files() -> list[Path]:
    results_dir = _REPO_ROOT / "eval" / "results"
    if not results_dir.exists():
        return []
    files = [p for p in results_dir.glob("*.json") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files


@st.cache_data(ttl=15)
def _load_eval_json(path_str: str, mtime: float) -> dict[str, Any] | None:
    _ = mtime
    try:
        return json.loads(Path(path_str).read_text(encoding="utf-8"))
    except Exception:
        return None


def _format_run_label(path: Path) -> str:
    data = _load_eval_json(str(path), path.stat().st_mtime)
    if not data:
        return path.name
    profile = data.get("profile", "unknown")
    n_rows = len(data.get("rows", []))
    ts = (data.get("timestamp_utc") or "")[:19].replace("T", " ")
    return f"{profile.upper()} · {n_rows} Qs · {ts} ({path.name})"


def _row_status(row: dict[str, Any]) -> tuple[str, str]:
    ragas = row.get("ragas_metrics") or {}
    faith = ragas.get("faithfulness")
    ans_rel = ragas.get("answer_relevancy")
    forbidden_ok = (row.get("forbidden_check") or {}).get("passed", True)
    if not forbidden_ok:
        return "Forbidden", "danger"
    vals = [v for v in (faith, ans_rel) if isinstance(v, (int, float))]
    if not vals:
        return "Unscored", "neutral"
    score = max(vals)
    if score >= 0.7:
        return "Pass", "success"
    if score >= 0.4:
        return "Partial", "warning"
    return "Fail", "danger"


def _apply_plotly_crisp_layout(fig: go.Figure, height: int = 290, yaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=12, t=28, b=16),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, sans-serif", size=12, color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=None),
        xaxis=dict(showgrid=False, linecolor="#E2E8F0", tickfont=dict(size=11)),
        yaxis=dict(
            title=yaxis_title,
            gridcolor="#F1F5F9",
            zerolinecolor="#E2E8F0",
            tickfont=dict(family="JetBrains Mono, monospace", size=11),
        ),
        barmode="group",
        bargap=0.28,
        bargroupgap=0.1,
    )
    return fig


def _render_efficiency_chart(
    active_agg: dict[str, Any],
    base_agg: dict[str, Any] | None,
    active_label: str,
    base_label: str | None,
) -> None:
    metrics = [
        ("Avg Latency (s)", "avg_latency_ms", 1 / 1000.0),
        ("Avg CPU (s)", "avg_cpu_time_ms", 1 / 1000.0),
        ("LLM Calls / Q", "avg_llm_calls", 1.0),
        ("Tokens / Q (k)", "avg_total_tokens", 1 / 1000.0),
    ]
    names = [m[0] for m in metrics]
    active_vals = [round(float(active_agg.get(k) or 0) * scale, 2) for _, k, scale in metrics]

    fig = go.Figure()
    if base_agg and base_label:
        base_vals = [round(float(base_agg.get(k) or 0) * scale, 2) for _, k, scale in metrics]
        fig.add_trace(
            go.Bar(
                name=base_label,
                x=names,
                y=base_vals,
                marker_color="#CBD5E1",
                text=[f"{v:.2f}" for v in base_vals],
                textposition="outside",
                textfont=dict(family="JetBrains Mono, monospace", size=10, color="#475569"),
            )
        )
    fig.add_trace(
        go.Bar(
            name=active_label,
            x=names,
            y=active_vals,
            marker_color=COLORS["accent"],
            text=[f"{v:.2f}" for v in active_vals],
            textposition="outside",
            textfont=dict(family="JetBrains Mono, monospace", size=10, color="#0F172A"),
        )
    )
    _apply_plotly_crisp_layout(fig, height=295)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def _render_category_chart(
    active_rows: list[dict[str, Any]],
    base_rows: list[dict[str, Any]] | None,
    active_label: str,
    base_label: str | None,
) -> None:
    metric_options = {
        "Latency (s)": ("efficiency_metrics", "latency_ms", 1 / 1000.0),
        "CPU Time (s)": ("efficiency_metrics", "cpu_time_ms", 1 / 1000.0),
        "LLM Calls": ("efficiency_metrics", "llm_calls", 1.0),
        "Total Tokens": ("efficiency_metrics", "total_tokens", 1.0),
        "Faithfulness": ("ragas_metrics", "faithfulness", 1.0),
        "Context Precision": ("ragas_metrics", "context_precision", 1.0),
        "Context Recall": ("ragas_metrics", "context_recall", 1.0),
    }
    chosen = st.selectbox(
        "Category breakdown metric",
        options=list(metric_options.keys()),
        index=0,
        key="eval_cat_metric",
        label_visibility="collapsed",
    )
    bucket_key, field_key, scale = metric_options[chosen]

    def _cat_avgs(rows: list[dict[str, Any]]) -> dict[str, float]:
        grouped: dict[str, list[float]] = {}
        for r in rows:
            cat = str(r.get("demonstrates_feature") or "other")
            val = (r.get(bucket_key) or {}).get(field_key)
            if isinstance(val, (int, float)):
                grouped.setdefault(cat, []).append(float(val) * scale)
        return {k: sum(v) / len(v) for k, v in grouped.items() if v}

    act_map = _cat_avgs(active_rows)
    base_map = _cat_avgs(base_rows) if base_rows else {}
    preferred_order = ["baseline", "hybrid", "rerank", "hyde", "crag", "self_rag", "wild"]
    cats = [c for c in preferred_order if c in act_map or c in base_map]
    for c in sorted(set(act_map) | set(base_map)):
        if c not in cats:
            cats.append(c)

    fig = go.Figure()
    if base_rows and base_label:
        fig.add_trace(
            go.Bar(
                name=base_label,
                x=cats,
                y=[round(base_map.get(c, 0.0), 2) for c in cats],
                marker_color="#CBD5E1",
            )
        )
    fig.add_trace(
        go.Bar(
            name=active_label,
            x=cats,
            y=[round(act_map.get(c, 0.0), 2) for c in cats],
            marker_color=COLORS["accent"],
        )
    )
    _apply_plotly_crisp_layout(fig, height=255, yaxis_title=chosen)
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_eval_page() -> None:
    files = _list_eval_files()
    page_header(
        "Evaluation Studio",
        "Compare RAGAS quality metrics, efficiency savings, and Adaptive Planner decisions across benchmark runs.",
        right_html=pill_row([pill(f"{len(files)} SAVED RUNS", tone="neutral", mono=True)]),
    )

    if not files:
        st.info("No evaluation JSON files found in `eval/results/`. Run `python -m eval.run_ragas --profile adaptive` to generate one.")
        return

    # Smart default: latest run as Active, and latest contrasting profile (`all` if active is `adaptive`) as Baseline
    default_active_idx = 0
    first_data = _load_eval_json(str(files[0]), files[0].stat().st_mtime) or {}
    first_prof = first_data.get("profile")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        active_path = st.selectbox(
            "Active Run",
            options=files,
            index=default_active_idx,
            format_func=_format_run_label,
            key="eval_active_file",
        )

    other_files = [p for p in files if p != active_path]
    prev_options: list[Path | None] = [None] + other_files
    default_prev_idx = 0
    if first_prof == "adaptive":
        for idx, p in enumerate(other_files, start=1):
            d = _load_eval_json(str(p), p.stat().st_mtime) or {}
            if d.get("profile") == "all":
                default_prev_idx = idx
                break

    with c2:
        base_path = st.selectbox(
            "Baseline Comparison",
            options=prev_options,
            index=default_prev_idx,
            format_func=lambda p: "None (single run view)" if p is None else _format_run_label(p),
            key="eval_base_file",
        )

    active_data = _load_eval_json(str(active_path), active_path.stat().st_mtime)
    base_data = _load_eval_json(str(base_path), base_path.stat().st_mtime) if base_path else None
    if not active_data:
        st.error(f"Could not read `{active_path.name}`.")
        return

    agg = active_data.get("aggregate") or {}
    base_agg = (base_data.get("aggregate") or {}) if base_data else None
    rows = active_data.get("rows") or []
    base_rows = (base_data.get("rows") or []) if base_data else None
    active_prof = str(active_data.get("profile") or "active").upper()
    base_prof = str(base_data.get("profile") or "baseline").upper() if base_data else None

    def _delta(key: str, fmt: str = "+.3f", suffix: str = "") -> str | None:
        if not base_agg:
            return None
        c, p = agg.get(key), base_agg.get(key)
        if isinstance(c, (int, float)) and isinstance(p, (int, float)):
            return f"{c - p:{fmt}}{suffix}"
        return None

    def _pct_delta(key: str) -> str | None:
        if not base_agg:
            return None
        c, p = agg.get(key), base_agg.get(key)
        if isinstance(c, (int, float)) and isinstance(p, (int, float)) and p != 0:
            pct = (c - p) / p * 100.0
            return f"{pct:+.1f}%"
        return None

    # ---------------- Executive KPI Strip ----------------
    skipped_list = active_data.get("skipped") or []
    error_skips = [
        s for s in skipped_list
        if isinstance(s, dict) and ("error" in str(s.get("reason", "")).lower())
    ]
    non_rag_skips = len(skipped_list) - len(error_skips)
    total_rag = len(rows) + len(error_skips)
    coverage_delta = (
        f"{len(error_skips)} errors"
        if error_skips
        else f"0 errors · {non_rag_skips} non-RAG"
    )

    kicker("Quality Metrics (RAGAS)")
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Faithfulness", f"{agg.get('faithfulness', 0):.3f}" if isinstance(agg.get("faithfulness"), (int, float)) else "—", delta=_delta("faithfulness"))
    q2.metric("Context Precision", f"{agg.get('context_precision', 0):.3f}" if isinstance(agg.get("context_precision"), (int, float)) else "—", delta=_delta("context_precision"))
    q3.metric("Context Recall", f"{agg.get('context_recall', 0):.3f}" if isinstance(agg.get("context_recall"), (int, float)) else "—", delta=_delta("context_recall"))
    q4.metric("Answer Relevancy", f"{agg.get('answer_relevancy', 0):.3f}" if isinstance(agg.get("answer_relevancy"), (int, float)) else "—", delta=_delta("answer_relevancy"))
    q5.metric(
        "RAG Benchmarked",
        f"{len(rows)} / {total_rag}",
        delta=coverage_delta,
        delta_color="inverse" if error_skips else "off",
        help="RAGAS evaluates the 31 RAG & web-fallback questions. The remaining 9 benchmark questions test SQL, Chitchat, and Security Guardrails (non-RAG).",
    )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
    kicker("Efficiency & Resource Workload")
    e1, e2, e3, e4 = st.columns(4)
    avg_lat = agg.get("avg_latency_ms")
    avg_cpu = agg.get("avg_cpu_time_ms")
    avg_calls = agg.get("avg_llm_calls")
    sum_calls = agg.get("sum_llm_calls")
    avg_tok = agg.get("avg_total_tokens")
    sum_tok = agg.get("sum_total_tokens")

    e1.metric("Avg Latency", f"{avg_lat / 1000:.2f} s" if isinstance(avg_lat, (int, float)) else "—", delta=_pct_delta("avg_latency_ms"), delta_color="inverse")
    e2.metric("Avg CPU Time", f"{avg_cpu / 1000:.2f} s" if isinstance(avg_cpu, (int, float)) else "—", delta=_pct_delta("avg_cpu_time_ms"), delta_color="inverse")
    e3.metric("Avg LLM Calls", f"{avg_calls:.2f} ({sum_calls} total)" if isinstance(avg_calls, (int, float)) else "—", delta=_pct_delta("avg_llm_calls"), delta_color="inverse")
    e4.metric("Avg Tokens", f"{avg_tok:,.0f} ({sum_tok:,} total)" if isinstance(avg_tok, (int, float)) else "—", delta=_pct_delta("avg_total_tokens"), delta_color="inverse")

    # ---------------- Visual Comparison Charts ----------------
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    ch1, ch2 = st.columns(2, gap="medium")
    with ch1:
        with st.container(border=True):
            kicker("Efficiency Comparison (Lower Is Better)")
            _render_efficiency_chart(agg, base_agg, active_prof, base_prof)
    with ch2:
        with st.container(border=True):
            kicker("Per-Category Performance Breakdown")
            _render_category_chart(rows, base_rows, active_prof, base_prof)

    # ---------------- Filterable Results Table ----------------
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    kicker("Per-Question Benchmark Matrix")

    base_by_id = {r["id"]: r for r in (base_rows or []) if r.get("id")}
    features = sorted({str(r.get("demonstrates_feature") or "other") for r in rows})
    statuses = ["Pass", "Partial", "Fail", "Forbidden", "Unscored"]

    f1, f2, f3 = st.columns([2.2, 2.0, 1.0])
    with f1:
        sel_features = st.multiselect("Category", features, default=features, key="eval_flt_feat")
    with f2:
        sel_statuses = st.multiselect("Status", statuses, default=statuses, key="eval_flt_stat")
    with f3:
        only_att2 = st.toggle("Attempt-2 only", value=False, key="eval_flt_att2")

    table_records: list[dict[str, Any]] = []
    for r in rows:
        st_lbl, _ = _row_status(r)
        feat = str(r.get("demonstrates_feature") or "other")
        eff = r.get("efficiency_metrics") or {}
        if feat not in sel_features or st_lbl not in sel_statuses:
            continue
        if only_att2 and int(eff.get("retrieval_attempts") or 1) < 2:
            continue

        ragas = r.get("ragas_metrics") or {}
        adp = r.get("adaptive_metadata") or {}
        fc = adp.get("final_config") or {}
        table_records.append(
            {
                "ID": r.get("id", ""),
                "Category": feat,
                "Status": st_lbl,
                "Strategy": str(fc.get("search_mode", "—")) if adp.get("adaptive") else active_prof.lower(),
                "Att": int(eff.get("retrieval_attempts") or 1),
                "CRAG": "Web" if eff.get("crag_used_web") else ("Check" if eff.get("crag_invocations") else "—"),
                "Faith": round(ragas["faithfulness"], 2) if isinstance(ragas.get("faithfulness"), (int, float)) else None,
                "Prec": round(ragas["context_precision"], 2) if isinstance(ragas.get("context_precision"), (int, float)) else None,
                "Recall": round(ragas["context_recall"], 2) if isinstance(ragas.get("context_recall"), (int, float)) else None,
                "Rel": round(ragas["answer_relevancy"], 2) if isinstance(ragas.get("answer_relevancy"), (int, float)) else None,
                "Latency (s)": round(eff["latency_ms"] / 1000.0, 2) if isinstance(eff.get("latency_ms"), (int, float)) else None,
                "CPU (s)": round(eff["cpu_time_ms"] / 1000.0, 2) if isinstance(eff.get("cpu_time_ms"), (int, float)) else None,
                "Calls": eff.get("llm_calls"),
                "Tokens": eff.get("total_tokens"),
                "Question": (r.get("question") or "")[:72],
            }
        )

    st.caption(f"Showing **{len(table_records)}** of **{len(rows)}** evaluated questions.")
    st.dataframe(pd.DataFrame(table_records), width="stretch", hide_index=True, height=360)

    # ---------------- Per-Question Drill-Down ----------------
    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
    kicker("Question Drill-Down & Trace Inspector")
    all_ids = [r["id"] for r in rows if r.get("id")]
    if not all_ids:
        return

    sel_id = st.selectbox(
        "Inspect question",
        options=all_ids,
        format_func=lambda qid: f"{qid} — {next((r.get('question', '')[:88] for r in rows if r.get('id') == qid), '')}",
        key="eval_drill_id",
        label_visibility="collapsed",
    )
    sel_row = next((r for r in rows if r.get("id") == sel_id), None)
    if not sel_row:
        return

    base_row = base_by_id.get(sel_id)
    sel_ragas = sel_row.get("ragas_metrics") or {}
    sel_eff = sel_row.get("efficiency_metrics") or {}
    sel_adp = sel_row.get("adaptive_metadata") or {}
    st_lbl, st_tone = _row_status(sel_row)

    with st.container(border=True):
        pills_list = [
            pill(str(sel_row.get("demonstrates_feature") or "—").upper(), tone="accent", mono=True),
            pill(st_lbl.upper(), tone=st_tone, dot=True, mono=True),
            pill(f"ATTEMPTS: {sel_eff.get('retrieval_attempts', 1)}", tone="neutral", mono=True),
        ]
        if sel_adp.get("evidence_verdict"):
            ev_s = sel_adp.get("evidence_score")
            ev_lbl = f"EVIDENCE: {sel_adp['evidence_verdict']} ({ev_s:.2f})" if isinstance(ev_s, (int, float)) else str(sel_adp["evidence_verdict"])
            pills_list.append(pill(ev_lbl, tone="neutral", mono=True))
        if sel_eff.get("crag_used_web"):
            pills_list.append(pill("TAVILY WEB", tone="warning", mono=True))

        st.markdown(
            f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:8px;">'
            f'<div style="font-size:0.95rem;font-weight:600;color:#0F172A;">{html.escape(sel_row.get("question", ""))}</div>'
            f'{pill_row(pills_list)}'
            f"</div>",
            unsafe_allow_html=True,
        )

        # Compact metric bar for selected question
        cells = [
            ("Faithfulness", f"{sel_ragas['faithfulness']:.2f}" if isinstance(sel_ragas.get("faithfulness"), (int, float)) else "—"),
            ("Precision", f"{sel_ragas['context_precision']:.2f}" if isinstance(sel_ragas.get("context_precision"), (int, float)) else "—"),
            ("Recall", f"{sel_ragas['context_recall']:.2f}" if isinstance(sel_ragas.get("context_recall"), (int, float)) else "—"),
            ("Relevancy", f"{sel_ragas['answer_relevancy']:.2f}" if isinstance(sel_ragas.get("answer_relevancy"), (int, float)) else "—"),
            ("Latency", f"{sel_eff['latency_ms'] / 1000:.2f} s" if isinstance(sel_eff.get("latency_ms"), (int, float)) else "—"),
            ("CPU", f"{sel_eff['cpu_time_ms'] / 1000:.2f} s" if isinstance(sel_eff.get("cpu_time_ms"), (int, float)) else "—"),
            ("LLM Calls", str(sel_eff.get("llm_calls", "—"))),
            ("Tokens", f"{sel_eff['total_tokens']:,}" if isinstance(sel_eff.get("total_tokens"), (int, float)) else "—"),
        ]
        cells_html = "".join(
            f'<div class="ko-stat-cell"><div class="ko-stat-label">{lbl}</div><div class="ko-stat-val">{val}</div></div>'
            for lbl, val in cells
        )
        st.markdown(f'<div class="ko-stat-strip">{cells_html}</div>', unsafe_allow_html=True)

        t_ans, t_trace, t_ctx, t_src, t_json = st.tabs(
            ["Answer Comparison", "Adaptive Trace", "Retrieved Contexts", "Sources & Overlap", "Raw JSON"]
        )

        with t_ans:
            act_ans, _ = _extract_clean_answer(str(sel_row.get("answer") or ""))
            if base_row:
                base_ans, _ = _extract_clean_answer(str(base_row.get("answer") or ""))
                ca, cb = st.columns(2, gap="medium")
                with ca:
                    kicker(f"Active ({active_prof})")
                    st.markdown(act_ans)
                with cb:
                    kicker(f"Baseline ({base_prof})")
                    st.markdown(base_ans)
            else:
                st.markdown(act_ans)

        with t_trace:
            if not sel_adp or not sel_adp.get("adaptive"):
                st.caption("Static profile run — Adaptive Planner was not active.")
                st.json(sel_adp or {})
            else:
                planner_cfg = sel_adp.get("planner_config") or {}
                final_cfg = sel_adp.get("final_config") or {}
                if planner_cfg.get("reasoning"):
                    st.markdown(f"**Planner Reasoning:** {planner_cfg['reasoning']}")
                if planner_cfg.get("search_query"):
                    st.markdown(f"**Grounded Query:** `{planner_cfg['search_query']}`")
                if sel_adp.get("refined_question"):
                    st.markdown(f"**Self-RAG Refined Query:** `{sel_adp['refined_question']}`")
                tc1, tc2 = st.columns(2)
                with tc1:
                    kicker("Planned Config (Attempt 1)")
                    st.json({k: v for k, v in planner_cfg.items() if k != "reasoning"})
                with tc2:
                    kicker("Final Config Executed")
                    st.json({k: v for k, v in final_cfg.items() if k != "reasoning"})

        with t_ctx:
            contexts = sel_row.get("contexts") or []
            if not contexts:
                st.caption("No contexts recorded.")
            else:
                for idx, ctx in enumerate(contexts, 1):
                    with st.expander(f"Chunk #{idx}", expanded=(idx == 1)):
                        st.markdown(ctx)

        with t_src:
            sc1, sc2 = st.columns(2)
            with sc1:
                kicker("Expected Golden Sources")
                for s in sel_row.get("golden_sources") or []:
                    st.markdown(f"- `{s}`")
            with sc2:
                kicker("Retrieved Sources")
                for s in sel_row.get("actual_sources") or []:
                    lbl, is_web = normalize_source_label(s)
                    st.markdown(f"- `{lbl}` {'*(web)*' if is_web else ''}")
            kicker("Source Overlap & Forbidden Check")
            st.json(
                {
                    "source_overlap": sel_row.get("source_overlap") or {},
                    "forbidden_check": sel_row.get("forbidden_check") or {},
                }
            )

        with t_json:
            st.json(sel_row)
