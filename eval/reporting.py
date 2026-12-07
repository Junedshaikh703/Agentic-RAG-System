from __future__ import annotations

import math
from statistics import mean

METRIC_KEYS = [
    "faithfulness",
    "context_precision",
    "context_recall",
    "answer_relevancy",
]

EFFICIENCY_KEYS = [
    "latency_ms",
    "cpu_time_ms",
    "llm_calls",
    "total_tokens",
    "retrieval_attempts",
    "crag_invocations",
]


def _is_valid_num(v: object) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(float(v))


def aggregate(rows: list[dict]) -> dict:
    out: dict = {"evaluated": len(rows)}
    for k in METRIC_KEYS:
        vals = [
            float(r["ragas_metrics"][k])
            for r in rows
            if r.get("ragas_metrics") and _is_valid_num(r["ragas_metrics"].get(k))
        ]
        out[k] = round(mean(vals), 3) if vals else None

    out["forbidden_violations"] = sum(
        1 for r in rows if not r.get("forbidden_check", {}).get("passed", True)
    )

    for k in EFFICIENCY_KEYS:
        vals = [
            float(r["efficiency_metrics"][k])
            for r in rows
            if r.get("efficiency_metrics") and _is_valid_num(r["efficiency_metrics"].get(k))
        ]
        out[f"avg_{k}"] = round(mean(vals), 2) if vals else None
        if k in ("llm_calls", "total_tokens", "retrieval_attempts", "crag_invocations"):
            out[f"sum_{k}"] = int(sum(vals)) if vals else 0

    return out


def print_table(payload: dict) -> None:
    """Print a markdown table of per-question results + aggregate row.

    Args:
        payload: The full result payload dict (profile, mode, rows, aggregate).
    """
    print(f"\n## Eval — profile={payload['profile']} mode={payload['mode']}")
    print(f"Skipped: {len(payload['skipped'])}")
    print()
    print(
        "| id | feature | faith | ctx_prec | ctx_recall | ans_rel | latency_ms | cpu_ms | llm_calls | tokens | forbidden |"
    )
    print(
        "|----|---------|-------|----------|------------|---------|------------|--------|-----------|--------|-----------|"
    )

    def _fmt_metric(val: object) -> str:
        return f"{float(val):.2f}" if _is_valid_num(val) else "—"

    for r in payload["rows"]:
        m = r.get("ragas_metrics") or {}
        eff = r.get("efficiency_metrics") or {}
        fb = (
            "OK"
            if r["forbidden_check"]["passed"]
            else f"FAIL: {r['forbidden_check']['hits']}"
        )
        print(
            f"| {r['id']} | {r['demonstrates_feature']} | "
            f"{_fmt_metric(m.get('faithfulness'))} | "
            f"{_fmt_metric(m.get('context_precision'))} | "
            f"{_fmt_metric(m.get('context_recall'))} | "
            f"{_fmt_metric(m.get('answer_relevancy'))} | "
            f"{eff.get('latency_ms', 0):.1f} | "
            f"{eff.get('cpu_time_ms', 0):.1f} | "
            f"{eff.get('llm_calls', 0)} | "
            f"{eff.get('total_tokens', 0)} | {fb} |"
        )

    if not payload["rows"]:
        print("(no rows evaluated — all goldens skipped)")
        return

    a = payload["aggregate"]

    print(
        f"| **AGG** | — | **{a.get('faithfulness')}** | "
        f"**{a.get('context_precision')}** | **{a.get('context_recall')}** | "
        f"**{a.get('answer_relevancy')}** | "
        f"**{a.get('avg_latency_ms')}** | "
        f"**{a.get('avg_cpu_time_ms')}** | "
        f"**{a.get('avg_llm_calls')} (total={a.get('sum_llm_calls')})** | "
        f"**{a.get('avg_total_tokens')} (total={a.get('sum_total_tokens')})** | "
        f"violations={a['forbidden_violations']} |"
    )
