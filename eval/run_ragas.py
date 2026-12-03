from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path

# Disable LangSmith tracing during batch evaluation runs
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_API_KEY"] = ""
os.environ["LANGCHAIN_API_KEY"] = ""

from app.services.llm_service import get_llm_metrics, reset_llm_metrics
from eval.invokers import ServiceInvoker, SkippedIntent
from eval.post_checks import forbidden_keywords_check, source_overlap
from eval.profiles import PROFILES
from eval.ragas_adapter import run as run_ragas
from eval.reporting import aggregate, print_table
from eval.schema import load_goldens

def main() -> None:
    ap = argparse.ArgumentParser(description="Run Ragas eval harness")
    ap.add_argument(
        "--profile",
        required=True,
        choices=list(PROFILES.keys()),
        help="Flag profile to evaluate",
    )
    ap.add_argument(
        "--questions",
        default="eval/seed_questions.yaml",
        help="Path to seed questions YAML",
    )
    ap.add_argument(
        "--filter",
        default=None,
        help="Only run goldens with demonstrates_feature == FILTER (plus baseline)",
    )
    ap.add_argument(
        "--mode",
        default="service",
        choices=["service", "api"],
        help="Invocation mode",
    )
    ap.add_argument(
        "--output",
        default=None,
        help="Output JSON path (default: eval/results/<timestamp>_<profile>.json)",
    )
    ap.add_argument(
        "--score-existing",
        default=None,
        help="Path to an existing eval JSON file to score with Ragas without re-running RAG generation",
    )
    args = ap.parse_args()

    if args.score_existing:
        existing_path = Path(args.score_existing)
        payload = json.loads(existing_path.read_text(encoding="utf-8"))
        rows = payload.get("rows", [])
        print(f"Loaded {len(rows)} existing generated RAG answers from: {existing_path}")
        for row in rows:
            row["forbidden_check"] = forbidden_keywords_check(
                row["answer"], row.get("forbidden_keywords", [])
            )
            row["source_overlap"] = source_overlap(
                row.get("actual_sources", []), row.get("golden_sources", [])
            )
        print("Starting Ragas evaluation judge on existing answers...")
        metrics = run_ragas(rows) if rows else []
        for row, m in zip(rows, metrics):
            row["ragas_metrics"] = m
        payload["aggregate"] = aggregate(rows)
        existing_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print_table(payload)
        print(f"\nUpdated final evaluation results: {existing_path}")
        return
        
    flags = PROFILES[args.profile]
    goldens = load_goldens(args.questions)

    if args.filter:
        goldens = [
            g
            for g in goldens
            if g.demonstrates_feature in (args.filter, "baseline")
        ]
    if args.mode == "service":
        invoker = ServiceInvoker()
    else:
        print("API mode not yet implemented (Phase B).", file=sys.stderr)
        sys.exit(1)

    rows: list[dict] = []
    skipped: list[dict] = []

    timestamp = datetime.datetime.now(datetime.timezone.utc)
    out_path = (
        Path(args.output)
        if args.output
        else Path(
            f"eval/results/{timestamp:%Y%m%dT%H%M%SZ}_{args.profile}.json"
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _save_checkpoint() -> dict:
        payload = {
            "profile": args.profile,
            "flags": flags,
            "timestamp_utc": timestamp.isoformat().replace("+00:00", "Z"),
            "filter": args.filter,
            "mode": args.mode,
            "rows": rows,
            "skipped": skipped,
            "aggregate": aggregate(rows),
        }
        out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        return payload

    total_goldens = len(goldens)
    for idx, g in enumerate(goldens, 1):
        reset_llm_metrics()
        t_wall_start = time.perf_counter()
        t_cpu_start = time.process_time()
        try:
            resp, chunks = invoker.invoke(g.question, flags, g.intent)
        except SkippedIntent as e:
            print(f"[{idx}/{total_goldens}] SKIP {g.id} ({g.demonstrates_feature}, intent={g.intent}): {e}")
            skipped.append({"id": g.id, "reason": str(e)})
            continue
        except Exception as e:
            print(f"[{idx}/{total_goldens}] ERROR {g.id} ({g.demonstrates_feature}, intent={g.intent}): {e}")
            skipped.append({"id": g.id, "reason": f"error: {e}"})
            continue

        raw_wall_ms = (time.perf_counter() - t_wall_start) * 1000.0
        llm_stats = get_llm_metrics()
        # Subtract any 429 rate-limit sleep so latency_ms reflects true RAG execution time
        rate_limit_sleep_ms = float(llm_stats.get("rate_limit_sleep_ms", 0.0))
        latency_ms = round(max(raw_wall_ms - rate_limit_sleep_ms, 1.0), 2)
        cpu_time_ms = round((time.process_time() - t_cpu_start) * 1000.0, 2)

        print(
            f"[{idx}/{total_goldens}] OK   {g.id} ({g.demonstrates_feature}, intent={g.intent}) | "
            f"latency={latency_ms:.1f}ms | cpu={cpu_time_ms:.1f}ms | "
            f"llm_calls={llm_stats['llm_calls']} | tokens={llm_stats['total_tokens']} | "
            f"attempts={resp.metadata.retrieval_attempts} | crag={resp.metadata.crag_invocations}"
        )

        row_entry = {
            "id": g.id,
            "profile": args.profile,
            "demonstrates_feature": g.demonstrates_feature,
            "intent": g.intent,
            "question": g.question,
            "answer": resp.answer,
            "contexts": [c.text for c in chunks],
            "ground_truth": ", ".join(g.golden_answer_keywords),
            "actual_sources": resp.sources,
            "golden_sources": g.golden_sources,
            "forbidden_keywords": g.forbidden_keywords,
            "efficiency_metrics": {
                "latency_ms": latency_ms,
                "cpu_time_ms": cpu_time_ms,
                "llm_calls": int(llm_stats["llm_calls"]),
                "prompt_tokens": int(llm_stats["prompt_tokens"]),
                "completion_tokens": int(llm_stats["completion_tokens"]),
                "total_tokens": int(llm_stats["total_tokens"]),
                "retrieval_attempts": int(resp.metadata.retrieval_attempts),
                "crag_invocations": int(resp.metadata.crag_invocations),
                "crag_used_web": bool(resp.metadata.crag_used_web),
            },
            "adaptive_metadata": {
                "adaptive": bool(resp.metadata.adaptive),
                "planner_config": resp.metadata.planner_config,
                "final_config": resp.metadata.final_config,
                "evidence_verdict": resp.metadata.evidence_verdict,
                "evidence_score": resp.metadata.evidence_score,
                "reflection_iterations": resp.metadata.reflection_iterations,
                "refined_question": resp.metadata.refined_question,
            },
            "ragas_metrics": {},
            "forbidden_check": forbidden_keywords_check(
                resp.answer, g.forbidden_keywords
            ),
            "source_overlap": source_overlap(
                resp.sources, g.golden_sources
            ),
        }
        rows.append(row_entry)
        _save_checkpoint()

    print(f"\nSaved {len(rows)} generated RAG answers & efficiency metrics to: {out_path}")
    print("Starting Ragas evaluation judge...")

    metrics = run_ragas(rows) if rows else []
    for row, m in zip(rows, metrics):
        row["ragas_metrics"] = m

    payload = _save_checkpoint()
    print_table(payload)
    print(f"\nWrote final evaluation results: {out_path}")


if __name__ == "__main__":
    main()
