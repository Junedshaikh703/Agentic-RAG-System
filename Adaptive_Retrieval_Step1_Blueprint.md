# Evidence-Based Adaptive Retrieval — Implementation & Validation Guide

---

## 1. Architecture Summary

The system implements **Evidence-Based Adaptive Retrieval with Bounded Recovery** across `app/services/rag_service.py` and `app/services/crag.py`, while preserving all existing Part 3 infrastructure behavior (`Reranker` initialization and `SparseVectorIndex` initialization remain untouched for fair benchmarking).

```mermaid
flowchart TD
    Q["Incoming User Question (adaptive=True)"] --> Plan["1. Adaptive Planner (1 LLM Call)<br/>Selects initial: search_mode, enable_hyde,<br/>enable_rerank, enable_crag, enable_self_reflective"]
    Plan --> Att1["2. Attempt 1: Initial Local Retrieval<br/>(HyDE + Hybrid/Sparse fused via RRF when both enabled)"]
    Att1 --> Eval1["3. Evidence Inspection #1<br/>grade_chunks(question, chunks) -> Answerability & Sufficiency"]

    Eval1 -->|"GOOD (score >= 0.7)"| Gen["6. Generate Final Answer (1 LLM Call)"]
    Eval1 -->|"UNCERTAIN (0.5 - 0.69) or POOR (< 0.5)"| CheckExt{"Did Planner initially set<br/>enable_crag = True?"}

    CheckExt -->|"Yes (External / Web Query)"| CRAG["5. CRAG Escalation (At Most Once)<br/>Reuses existing evaluation (0 duplicate grade_chunks calls!)<br/>-> Tavily Web Search"]
    CheckExt -->|"No (Internal K8s Query)"| Att2["4. Attempt 2: Bounded Local Recovery (Max 1 Retry)<br/>Upgrades to stronger local config not yet attempted<br/>& fuses Attempt 1 + Attempt 2 candidates"]

    Att2 --> Eval2["Evidence Inspection #2<br/>grade_chunks(question, chunks)"]
    Eval2 -->|"GOOD (score >= 0.7)"| Gen
    Eval2 -->|"Still UNCERTAIN or POOR (< 0.7)"| CRAG

    CRAG --> Gen
    Gen --> SelfCheck{"Is enable_self_reflective = True?"}
    SelfCheck -->|"No"| Done(["Return ChatResponse + Adaptive Telemetry"])
    SelfCheck -->|"Yes"| SelfRAG["7. Self-Reflection Loop (Max 2 Retries)<br/>Reuses prefetched chunks only (no new retrieval)<br/>& stops cleanly at max_reflection_retries"]
    SelfRAG --> Done
```

---

## 2. Detailed Changes Made

### A. Answerability & Evidence Sufficiency Grading + Safe CRAG Fallbacks (`app/services/crag.py`)
1. **Upgraded `_GRADING_PROMPT` & `grade_chunks()`**:
   * Evaluates **all requested parts/requirements** of the user's question individually before assigning `relevance_score`.
   * Prevents a `GOOD` ($\ge 0.7$) verdict merely for topical relevance: if a requested specific identifier, configuration field, error code, version, or example is missing from the chunks, the score must be $< 0.7$.
   * Distinguishes **partial support (`UNCERTAIN`: `0.50–0.69`)** from **insufficient/off-topic evidence (`POOR`: `< 0.50`)** so partially helpful local chunks are not forced below `0.5`.
2. **Added `classify_evidence(evaluation)`**:
   * Maps `relevance_score >= 0.7` $\to$ `"GOOD"`, `0.5 <= relevance_score < 0.7` $\to$ `"UNCERTAIN"`, and `< 0.5` $\to$ `"POOR"`.
3. **Eliminated Duplicate Grading Calls (`evaluation` parameter in `crag_pipeline`)**:
   * `crag_pipeline(question, chunks, enable_crag=True, evaluation=None)` accepts an already-computed `CRAGEvaluation` object from Evidence Inspection and skips calling `grade_chunks()` a second time.
4. **Separate Handling for `UNCERTAIN` vs. `POOR` & Error Protection**:
   * **Grading Exception**: If `grade_chunks()` catches an exception (`relevance_label == "error"`), `should_trigger_web_search()` returns `False` and `crag_pipeline()` preserves the existing local chunks.
   * **Tavily Failure / Empty Results**: If `search_web()` fails or returns `[]`, `crag_pipeline()` preserves the existing local chunks instead of returning `[]`.
   * **`UNCERTAIN` (`0.5 <= score < 0.7`)**: Combines top local chunks (`chunks[:2]`) with top web chunks (`web_chunks[:3]`) so partial local evidence is preserved alongside web results.
   * **`POOR` (`score < 0.5`)**: Replaces irrelevant local chunks with `web_chunks`.

### B. Adaptive Planner, HyDE+Hybrid Fusion, Bounded Recovery & Self-Reflection (`app/services/rag_service.py`)
1. **`plan_initial_retrieval(question)`**:
   * Makes 1 JSON LLM call (`generate_with_json`) to select initial `search_mode`, `enable_hyde`, `enable_rerank`, `enable_crag`, and `enable_self_reflective`, with a safe fallback to `hybrid + rerank` on any error.
2. **`_execute_local_retrieval(...)` (Fixing the `if hyde:` Bug)**:
   * When `enable_hyde=True` and `search_mode == "hybrid"`, executes **both** `HyDERetriever().retrieve()` and `hybrid_search()`, fusing their candidates via `fuse_rrf()` before reranking.
   * When `enable_hyde=True` and `search_mode == "sparse"`, fuses `HyDERetriever().retrieve()` with `sparse_search()` via `fuse_rrf()`.
3. **Bounded 2-Attempt Local Recovery (`_retrieve` & `_select_recovery_config`)**:
   * If Attempt 1 evidence is `UNCERTAIN` or `POOR` (and `enable_crag` was not initially enabled by the Planner), executes at most **1 additional local retrieval attempt** using an upgraded configuration (`dense/sparse/un-reranked` $\to$ `hybrid + rerank`; `hybrid + rerank` $\to$ `hybrid + rerank + hyde`).
   * Fuses Attempt 1 and Attempt 2 candidates via `fuse_rrf()` before reranking so useful chunks from Attempt 1 are retained.
4. **Automatic Single-Execution CRAG Escalation**:
   * If local evidence remains `< 0.7` after Attempt 2 (or after Attempt 1 when `enable_crag=True`), automatically invokes `crag_pipeline(..., evaluation=evaluation)` at most once (`crag_executed` latch).
5. **Self-Reflection Loop (`_generate`)**:
   * Keeps Self-Reflection strictly post-generation.
   * Reuses **prefetched `chunks` (`spotlighted`) only** when regenerating for `refined_question` (zero new chunk retrieval when retrieval is complete).
   * Checks `while iterations < settings.max_reflection_retries:` at the top of the loop so no extra `reflect_on_answer()` LLM call is wasted after reaching `max_reflection_retries`.

### C. Metadata Preservation (`app/services/sparse_vector_service.py` & `app/services/reranking.py`)
* Preserved `page_number` and `source` in `fuse_rrf()` (along with normalized whitespace deduplication) and in `Reranker._rerank_local()` / `_rerank_voyage()`.
* Left `Reranker` initialization and `SparseVectorIndex` initialization completely untouched.

### D. Evaluation Pipeline & API Telemetry (`app/models.py`, `app/api/query.py`, `app/core/graph.py`, `eval/profiles.py`, `eval/run_ragas.py`, `eval/reporting.py`)
* Added `"adaptive": {"adaptive": True, "top_k": 5}` to `PROFILES` in `eval/profiles.py`.
* Added `adaptive`, `planner_config`, `final_config`, `retrieval_attempts`, `crag_invocations`, `crag_used_web`, `evidence_verdict`, and `evidence_score` to `ResponseMetadata` and `eval/run_ragas.py` / `eval/reporting.py`.

---

## 3. Running the Adaptive Benchmark

To run the full 31-question evaluation under the new Adaptive Retrieval profile and compare against `eval/results/20261125T044324Z_all.json`:

```powershell
.\.venv\Scripts\python.exe -m eval.run_ragas --profile adaptive
```
