# Technical Project Report: Enterprise Agentic RAG System for Kubernetes & IT Operations

**Repository:** Enterprise Agentic RAG System (Kubernetes & IT Operations)  
**Document Purpose:** Central architectural, implementation, security, caching, and evaluation reference verified directly against repository source code and saved benchmark artifacts.  
**Deployment Status:** Developed and evaluated locally (FastAPI + Streamlit connected to Qdrant Cloud, Upstash Redis, Google Gemini, Tavily, and PostgreSQL). Cloud deployment feasibility (Render Free vs. higher-RAM hosting) has been audited and documented in Sections 14 and 15; the system is not claimed to be running in a certified production environment.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Complete Query Execution Lifecycle](#3-complete-query-execution-lifecycle)
4. [LangGraph Orchestration](#4-langgraph-orchestration)
5. [Adaptive RAG Architecture](#5-adaptive-rag-architecture)
6. [SQL and Hybrid Execution](#6-sql-and-hybrid-execution)
7. [Security Architecture](#7-security-architecture)
8. [Caching Architecture](#8-caching-architecture)
9. [Data Ingestion and Storage Architecture](#9-data-ingestion-and-storage-architecture)
10. [Evaluation Framework and Benchmark Results](#10-evaluation-framework-and-benchmark-results)
11. [Observability and Monitoring](#11-observability-and-monitoring)
12. [Frontend and User Experience](#12-frontend-and-user-experience)
13. [Technology Stack](#13-technology-stack)
14. [Engineering Challenges and Design Decisions](#14-engineering-challenges-and-design-decisions)
15. [Limitations and Future Improvements](#15-limitations-and-future-improvements)
16. [Conclusion](#16-conclusion)
17. [Implementation Reference Index](#17-implementation-reference-index)

---

## 1. Project Overview

### What the Project Is
The **Enterprise Agentic RAG System for Kubernetes & IT Operations** is a full-stack question-answering platform built for Site Reliability Engineers (SREs), platform engineers, and Kubernetes operators. It combines an **Evidence-Based Adaptive Retrieval-Augmented Generation (RAG)** engine over unstructured Kubernetes documentation with a **governed Text-to-SQL** engine over a structured operational PostgreSQL database, coordinated by a **LangGraph** workflow and exposed through a **FastAPI** backend and **Streamlit** frontend.

### Problem Statement
Enterprise Kubernetes and IT operations knowledge is split across two fundamentally different data sources:

1. **Unstructured technical documentation:** Official concepts, API references, troubleshooting guides, and runbooks stored as `.pdf`, `.docx`, `.html`, and `.txt` files.
2. **Structured operational databases:** Live or snapshotted relational records tracking clusters, nodes, deployments, pods, incidents, alerts, and on-call response logs.

Conventional AI assistants fail in this environment for two reasons:

- **Single-source blind spots:** A pure RAG system cannot reliably count failed pods across clusters or compute average Mean Time to Recovery (MTTR) from relational tables. Conversely, a standalone Text-to-SQL system cannot explain why `CrashLoopBackOff` occurs or describe Kubernetes rollback procedures from runbooks.
- **Static pipeline waste:** Many advanced RAG systems turn every expensive technique on for every query (Hybrid search, Hypothetical Document Embeddings [HyDE], Cross-Encoder reranking, Corrective RAG [CRAG] web fallback, and Self-RAG reflection). Applying all of those stages to a simple definition such as *"What is a Pod in Kubernetes?"* wastes latency, CPU cycles, LLM calls, and tokens without improving answer quality.

### Running Example Used Throughout This Report
Consider a realistic operational question from an on-call SRE:

> *"Why are my Kubernetes pods restarting, and which cluster has the highest number of pod failures?"*

Answering this accurately requires **both** sources:
- **Unstructured documentation (RAG):** Explains common restart causes (`CrashLoopBackOff`, `OOMKilled` container limits, failing liveness probes) grounded in Kubernetes troubleshooting docs.
- **Structured operational data (SQL):** Queries the `clusters`, `nodes`, `deployments`, and `pods` tables in PostgreSQL to identify which cluster currently has the most failing or crash-looping pods (`prod-eu-west` in the seeded dataset), after a human operator reviews and approves the generated read-only `SELECT` statement.

### Core Objectives and Capabilities
| Capability | Implementation Status | Summary |
|---|---|---|
| Dynamic Intent Routing (`rag`, `sql`, `hybrid`) | Implemented | Single LLM JSON classification with 24-hour Redis cache (`app/services/router_service.py`). |
| Evidence-Based Adaptive RAG | Implemented | Per-query planner, Dense/Sparse/Hybrid + RRF, 1-hypothesis Adaptive HyDE, Cross-Encoder reranking, evidence sufficiency grading, bounded delta-only Attempt-2 recovery, single-shot CRAG web escalation, and post-generation Self-RAG (`app/services/rag_service.py`, `app/services/crag.py`). |
| Governed Text-to-SQL with Human-in-the-Loop (HITL) | Implemented | Live `information_schema` discovery, `SELECT`-only validation, LangGraph `interrupt()` pause, user ownership check, and explicit approve/reject resumption (`app/services/sql_service.py`, `app/core/graph.py`, `app/api/query.py`). |
| Hybrid RAG + SQL Synthesis | Implemented | Retrieves documentation context first, then runs guarded SQL + HITL approval, and synthesizes both into one cited answer (`app/core/graph.py`). |
| Multi-Layer API Security | Implemented | HS256 JWT + bcrypt auth, Upstash Redis sliding-window rate limits, daily token budgets, regex + `llm-guard` input/output scanning, PII redaction, XML context spotlighting, and hardened system prompt (`app/api/query.py`, `app/security/*`). |
| Distributed + Process-Level Caching | Implemented | 5-tier Upstash Redis cache with in-memory fallback (`app/services/query_cache_service.py`) plus thread-safe `CrossEncoder` and `SparseVectorIndex` singletons. |
| RAGAS + Efficiency Benchmarking | Implemented (RAG & Web Fallback) | CLI benchmark harness measuring Faithfulness, Context Precision, Context Recall, Answer Relevancy, latency, CPU time, LLM calls, tokens, retrieval attempts, and CRAG counts (`eval/`). |
| Observability & Enterprise UI | Implemented | LangSmith `@traceable` instrumentation across 17 modules, Loguru logs, `/admin/health` & `/admin/cache/*`, and a 4-page Streamlit UI (`scripts/ui/*`). |

---

## 2. System Architecture

### Architectural Overview
The application follows a decoupled client-server architecture: a **Streamlit** frontend communicates over HTTP/JSON with a **FastAPI** backend, which enforces security guardrails before invoking a compiled **LangGraph** state machine. All storage, caching, LLM inference, and web search calls are encapsulated inside service modules under `app/services/`.

```mermaid
flowchart TD
    UI["Streamlit Frontend (scripts/streamlit_app.py and scripts/ui/)"]
    API["FastAPI Backend and Security Layers (app/main.py, app/api/, app/middleware/, app/security/)"]
    LG["LangGraph Orchestrator (app/core/graph.py: StateGraph + PostgresSaver)"]
    ROUTER["Intent Classifier (app/services/router_service.py)"]

    RAG["Adaptive / Static RAG Engine (app/services/rag_service.py, crag.py, hyde.py, reranking.py)"]
    SQL["Governed Text-to-SQL + HITL Gate (app/services/sql_service.py, interrupt/resume)"]
    HYB["Hybrid Synthesis (RAG Context + Approved SQL Rows)"]
    OUT["Response Formatting, Output PII Moderation, Token Budget"]

    subgraph INFRA["External and Supporting Infrastructure"]
        QD["Qdrant Cloud (1536-dim Cosine Vectors)"]
        PG["PostgreSQL (Auth, 7 Ops Tables, LangGraph Checkpoints)"]
        RD["Upstash Redis (5-Tier Cache, Rate Limits, Token Budget)"]
        GM["Google Gemini API (LLMs + gemini-embedding-001)"]
        TV["Tavily API (CRAG Web Search)"]
        LS["LangSmith (Async Execution Tracing)"]
    end

    UI -->|"HTTP POST /auth, /query, /query/sql/execute, /admin/*"| API
    API --> LG
    LG --> ROUTER
    ROUTER -->|"rag"| RAG
    ROUTER -->|"sql"| SQL
    ROUTER -->|"hybrid"| HYB
    RAG --> OUT
    SQL --> OUT
    HYB --> OUT
    OUT --> API
    API --> UI

    LG -.-> INFRA
    RAG -.-> INFRA
    SQL -.-> INFRA
    API -.-> INFRA
```

### Component Responsibilities and Technology Rationale

1. **Streamlit Frontend (`scripts/streamlit_app.py`, `scripts/ui/`):**
   - *What & Why:* Provides a browser-based workspace for operators without building a separate JavaScript SPA. Streamlit `1.57.0` supports multi-page navigation (`st.navigation`), confirmation dialogs (`st.dialog`), and interactive Plotly charts for benchmark comparisons.
   - *Interaction:* Never imports `app/` services directly for live querying; every operator action calls FastAPI via `scripts/ui/api_client.py` with a Bearer JWT token. (Only Evaluation Studio reads local `eval/results/*.json` files directly from disk.)

2. **FastAPI Backend (`app/main.py`, `app/api/`):**
   - *What & Why:* Serves REST endpoints (`/auth/*`, `/query`, `/query/sql/execute`, `/admin/*`) with automatic Pydantic v2 request/response validation and OpenAPI documentation (`/docs`).
   - *Interaction:* Acts as the mandatory security boundary—validating inputs, checking authentication, rate limits, and daily token budgets before invoking LangGraph, and moderating output before returning JSON.

3. **LangGraph Orchestrator (`app/core/graph.py`, `app/core/state.py`):**
   - *What & Why:* Models query execution as an explicit directed graph with shared typed state (`GraphState`) and durable checkpointing (`PostgresSaver`). Unlike plain `if/else` scripts, LangGraph natively supports pausing a live workflow via `interrupt()` for SQL approval and resuming it later on a separate HTTP request (`Command(resume=...)`).

4. **Google Gemini LLM & Embedding Services (`app/services/llm_service.py`, `app/services/embedding_service.py`):**
   - *What & Why:* Supplies text generation, strict JSON-mode structured outputs (`response_mime_type="application/json"`), and `1536`-dimensional dense embeddings (`gemini-embedding-001`) via the official `google-genai` SDK. Both services implement thread-safe request pacing (`4.1s` for LLMs, `1.2s` for embeddings) and Tenacity retry loops for transient HTTP 429/5xx errors.

5. **Qdrant Cloud (`app/services/vector_store.py`):**
   - *What & Why:* Stores `1536`-dimensional cosine document vectors (`adv_rag_documents` collection) with source and page metadata, supporting fast dense search and paginated payload scrolling for building the in-memory TF-IDF sparse index.

6. **PostgreSQL (`seed/migrations/`, `app/api/auth.py`, `app/services/sql_service.py`, `app/core/graph.py`):**
   - *What & Why:* Serves three roles in one relational store: (a) user accounts (`users`), (b) 7 Kubernetes operational tables for Text-to-SQL, and (c) LangGraph `PostgresSaver` checkpoint tables for durable HITL pause/resume state.

7. **Upstash Redis (`app/services/query_cache_service.py`, `app/middleware/rate_limiter.py`, `app/security/token_budget.py`):**
   - *What & Why:* Serverless REST-based Redis providing low-latency distributed storage for 5 query/embedding cache tiers, per-user and per-IP sliding-window rate limits, and daily per-user token budgets.

8. **Tavily Search (`app/services/web_search.py`):**
   - *What & Why:* External search fallback invoked only by CRAG when local Kubernetes documentation cannot adequately answer the question (for example, external tools like ArgoCD or recent Kubernetes release dates).

9. **LangSmith (`app/config.py`, `@traceable` across 17 modules):**
   - *What & Why:* Captures nested execution traces (latency, inputs, outputs, LLM model names, token counts, generated HyDE hypotheses, and reranker metadata) without blocking request execution.

---

## 3. Complete Query Execution Lifecycle

This section traces a real request from submission in Streamlit to final JSON delivery, using our running example: *"Why are my Kubernetes pods restarting, and which cluster has the highest number of pod failures?"*

```mermaid
flowchart TD
    S1["1. User submits prompt in Ops Copilot (scripts/ui/pages_copilot.py -> api_client.submit_query)"]
    S2["2. FastAPI parses QueryRequest and runs regex validation (app/models.py: validate_question_content)"]
    S3["3. JWT authentication (app/middleware/auth.py: get_current_user)"]
    S4["4. Pre-graph security: rate limit, token budget check, restructure, LLM-Guard, PII moderation (app/api/query.py)"]
    S5["5. LangGraph starts: graph.invoke(state, thread_id) (app/core/graph.py)"]
    S6["6. route_intent -> classify_intent() (app/services/router_service.py)"]

    S7A["7a. RAG path: check_rag_cache -> hit jumps to finalize; miss -> retrieve_rag -> generate_answer"]
    S7B["7b. SQL path: generate_sql_node -> validate_sql_node -> request_sql_approval (interrupt)"]
    S7C["7c. Hybrid path: retrieve_rag -> generate_sql_node -> validate_sql_node -> request_sql_approval (interrupt)"]

    S8["8. If interrupted: POST /query returns pending_sql + query_id (thread_id) to UI"]
    S9["9. User clicks Approve/Reject -> POST /query/sql/execute verifies ownership -> Command(resume)"]
    S10["10. execute_sql -> generate_answer (_generate_hybrid_answer or SQL formatter) -> finalize -> END"]
    S11["11. Post-graph: output moderate_and_redact() + consume_budget() -> ChatResponse JSON"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
    S6 -->|"intent == 'rag'"| S7A --> S11
    S6 -->|"intent == 'sql'"| S7B --> S8 --> S9 --> S10 --> S11
    S6 -->|"intent == 'hybrid'"| S7C --> S8
```

### Chronological Execution Steps

1. **Frontend Dispatch (`scripts/ui/pages_copilot.py` → `scripts/ui/api_client.py: submit_query`):**
   - In **Adaptive (Auto)** mode, Streamlit sends `POST /query` with `{"question": "...", "adaptive": true, "top_k": 5}` and header `Authorization: Bearer <jwt>`. If the backend responds with `401` (`"Token has expired"`), `api_request()` automatically re-authenticates once via `POST /auth/login` using session credentials and retries.

2. **Schema Validation & Regex Screening (`app/models.py: QueryRequest.validate_question_content`):**
   - FastAPI validates field constraints (`question` 1–2000 chars, `top_k` 1–50, `search_mode` in `{"dense", "sparse", "hybrid"}`) and rejects empty/punctuation-only text or obvious prompt-injection/XSS patterns (`ignore previous`, `system prompt`, `<script`, etc.) with **HTTP 422**.

3. **Authentication (`app/middleware/auth.py: get_current_user`):**
   - Decodes the HS256 JWT using `settings.jwt_secret` and constructs `User(username, is_admin)`. Missing, malformed, or expired tokens return **HTTP 401**.

4. **Pre-Graph Security Guardrails (`app/api/query.py: query`, lines 39–71):**
   - **Rate limit:** `is_allowed_user(user.username, limit=20, window_seconds=60)` checks Upstash Redis (HTTP 429 on breach).
   - **Token budget check:** `_estimate_tokens(question)` (`count_tokens(question) + 1000`) is verified against the daily `100,000`-token allowance via `check_budget()` (HTTP 429 on breach). Budget is not deducted yet.
   - **Input restructuring:** `restructure_input(question)` keeps inputs `<= 2000` tokens unchanged (`max_input_tokens=3000` minus `reserved_context_tokens=1000`), truncates `2001–4000` tokens, and greedily summarizes `> 4000` tokens.
   - **LLM-Guard input scan:** `check_input_safe(restructured)` runs `PromptInjection`, `Toxicity`, `BanTopics`, and `TokenLimit` scanners (HTTP 400 `injection_blocked` on failure; fails open if `llm-guard` is unavailable).
   - **Input moderation & PII redaction:** `moderate_and_redact(restructured)` checks toxicity/topics and masks PII before downstream LLM calls (HTTP 400 `content_blocked` if blocked).

5. **LangGraph Invocation (`app/api/query.py: query`, lines 73–92):**
   - Packs the 7 retrieval flags into `flags`, generates a UUID `thread_id`, and invokes `graph.invoke({"question": moderated_in, "user_id": user.username, "flags": flags}, config={"configurable": {"thread_id": thread_id}})`.

6. **Intent Classification (`app/core/graph.py: route_intent` → `app/services/router_service.py: classify_intent`):**
   - Checks legacy `_DOCUMENT_HINTS` substrings, then Upstash Redis `intent` cache, then calls Gemini JSON mode (`settings.llm_model_grader`, `temperature=0.0`).
   - For our running example, both documentation troubleshooting (*"Why are my Kubernetes pods restarting"*) and database aggregation (*"which cluster has the highest number of pod failures"*) are present, so the classifier returns `"hybrid"`.

7. **Branch Execution:**
   - **If `"rag"`:** Checks `check_rag_cache`. On a cache hit, jumps directly to `finalize` (skipping retrieval and generation). On a miss, executes `retrieve_rag` → `generate_answer` (which stores the response in the RAG answer cache for 1 hour).
   - **If `"sql"`:** Executes `generate_sql_node` → `validate_sql_node` → `request_sql_approval` (`interrupt()`).
   - **If `"hybrid"` (running example):** Executes `retrieve_rag` (fetches pod restart troubleshooting docs and builds `spotlighted_context`), then flows directly into `generate_sql_node` → `validate_sql_node` → `request_sql_approval` (`interrupt()`).

8. **HITL Pause & Resume (SQL and Hybrid only):**
   - When `graph.invoke()` encounters `"__interrupt__"`, `POST /query` returns a `ChatResponse` with `pending_sql=PendingSQLBlock(sql=..., query_id=thread_id, explanation=...)`.
   - The operator reviews the SQL in Streamlit and clicks **Approve & Execute** or **Reject**. Streamlit calls `POST /query/sql/execute`, which verifies the checkpoint exists, checks `owner_user_id == user.username`, verifies `state_snapshot.next` is paused, and calls `graph.invoke(Command(resume={"approved": body.approved}), config=config)`.
   - The graph runs `execute_sql` → `generate_answer` → `finalize` → `END`.

9. **Post-Graph Moderation, Budget Deduction, and Response (`app/api/query.py`, lines 107–131 & 171–190):**
   - Wraps the final answer, sources, confidence, cache status, estimated cost saved (`$0.0025` on cache hit), and `ResponseMetadata` into `ChatResponse`.
   - Runs output `moderate_and_redact(response.answer)` (HTTP 500 `output_blocked` if blocked; otherwise replaces answer with PII-redacted text).
   - On `POST /query` (non-interrupted completions), deducts the estimated tokens via `consume_budget(user.username, estimated)`. *(Note: `POST /query/sql/execute` does not currently call `consume_budget()`, documented in Section 15.)*

---

## 4. LangGraph Orchestration

### What LangGraph Is and Why It Is Used
**LangGraph** is a stateful graph orchestration framework where each processing step is a Python function (**node**) that reads from and returns partial updates to a shared dictionary (**state**), and transitions between steps are defined by explicit **edges** and **conditional edges**.

In this project, LangGraph solves two concrete engineering problems:
1. **Unified multi-path routing:** Cleanly separates RAG, SQL, and Hybrid paths while reusing shared nodes (`retrieve_rag`, `generate_sql_node`, `validate_sql_node`, `request_sql_approval`, `execute_sql`, `generate_answer`, `finalize`).
2. **Stateful human-in-the-loop (HITL) interruption:** Using `langgraph.types.interrupt()` and `PostgresSaver`, the backend can halt mid-workflow during a SQL or Hybrid request, persist the full `GraphState` (including already-retrieved RAG chunks!) to PostgreSQL keyed by `thread_id`, return an HTTP response to the user, and resume from the exact paused node minutes later when the operator approves or rejects the SQL.

### GraphState Design (`app/core/state.py`)
`GraphState` is a `TypedDict(total=False)` with 32 declared keys spanning inputs (`question`, `user_id`, `flags`), routing (`intent`), SQL fields (`generated_sql`, `sql_explanation`, `sql_valid`, `sql_approved`, `sql_rows`, `sql_execution_status`, `sql_error`), RAG fields (`retrieved_chunks`, `spotlighted_context`, `retrieval_status`, `retrieval_error`, `rag_cache_hit`, `cache_hit`), and output fields (`final_answer`, `sources`, `confidence`, `chunk_previews`, `cost_saved_usd`, `metadata`, `reflection_iterations`, `refined_question`).

*Code-level accuracy note:* Several legacy fields declared in `app/core/state.py` (`hypotheses`, `reranked_chunks`, `crag_evaluation`, `web_results`, `raw_answer`, `reflection`, `sql_cache_hit`, `cache_hits`) are **never written by any graph node**. Detailed Adaptive RAG telemetry is passed from `_retrieve()` to `_generate()` inside `app/services/rag_service.py` via a `threading.local()` store (`_telemetry_local`) so LangSmith `@traceable` context isolation cannot drop it, and is then written into `GraphState["metadata"]`.

### Verified StateGraph Topology (`app/core/graph.py: build_graph`, lines 425–482)

```mermaid
flowchart TD
    START((START)) --> RI["route_intent"]

    RI -->|"intent == 'rag'"| CRC["check_rag_cache"]
    RI -->|"intent == 'sql'"| GSQL["generate_sql_node"]
    RI -->|"intent == 'hybrid'"| RRAG["retrieve_rag"]

    CRC -->|"rag_cache_hit == True"| FIN["finalize"]
    CRC -->|"rag_cache_hit == False"| RRAG

    RRAG -->|"intent == 'rag'"| GANS["generate_answer"]
    RRAG -->|"intent == 'hybrid'"| GSQL

    GSQL --> VSQL["validate_sql_node"]
    VSQL -->|"sql_valid == True"| REQ["request_sql_approval (interrupt)"]
    VSQL -->|"sql_valid == False"| GANS

    REQ -->|"Command(resume)"| ESQL["execute_sql"]
    ESQL --> GANS

    GANS --> FIN
    FIN --> END_NODE((END))
```

### Checkpointing, Fallback, and Error Handling
- **PostgreSQL Checkpointing (`_get_checkpointer()`, `app/core/graph.py`, lines 413–422):** On module import (`graph = build_graph()` at line 482), the backend opens a `psycopg` v3 connection with `autocommit=True` and `row_factory=dict_row`, instantiates `PostgresSaver`, and runs `saver.setup()` to ensure checkpoint tables exist.
- **MemorySaver Fallback:** If PostgreSQL is unreachable or `psycopg` cannot initialize at startup, `_get_checkpointer()` logs a warning and falls back to LangGraph's in-memory `MemorySaver()`. In that fallback mode, pending SQL approvals still work within a single live worker process, but are lost if the server restarts.
- **Node-Level Fault Isolation:**
  - `check_rag_cache`: catches cache exceptions and proceeds as a cache miss.
  - `retrieve_rag`: catches retrieval exceptions and sets `retrieval_status="failed"`, `retrieved_chunks=[]`, allowing `generate_answer` (or `_generate_hybrid_answer`) to complete gracefully instead of returning an unhandled HTTP 500.
  - `generate_sql_node` and `execute_sql`: catch generation/database exceptions and record `sql_execution_status` (`"invalid_sql"` or `"failed"`), letting `generate_answer` return a clear structured message (and letting Hybrid still answer from retrieved documents if available).

---

## 5. Adaptive RAG Architecture

### What Adaptive RAG Means and Why Static RAG Is Inefficient
**Retrieval-Augmented Generation (RAG)** grounds an LLM's answer in external document chunks retrieved at query time rather than relying solely on parametric memory. In a **static all-features-on pipeline** (such as `--profile all`), every query runs Hybrid search (Dense + Sparse), 3-hypothesis HyDE, Cross-Encoder reranking, CRAG grading + potential web search, and Self-RAG reflection—regardless of whether the user asked a 5-word definition or an ambiguous troubleshooting question.

**Evidence-Based Adaptive RAG** replaces that rigid pipeline with a **plan → execute → inspect → bounded-recover → escalate** loop (`app/services/rag_service.py`, `app/services/crag.py`). Simple queries take a fast, cheap path (for example, Dense search alone with 0 reranking, 0 HyDE, and 0 CRAG), while difficult or under-supported queries escalate automatically only when retrieved evidence fails an explicit sufficiency check.

### Clear Separation of Responsibilities
A common architectural mistake is conflating routing, planning, grading, and recovery. In this codebase, four distinct components hold strictly separate roles:

| Component | Exact Responsibility | File & Function |
|---|---|---|
| **Intent Router** | Decides **which top-level workflow** handles the query: `rag`, `sql`, or `hybrid`. | `app/services/router_service.py` → `classify_intent()` |
| **Adaptive RAG Planner** | Decides **how Attempt 1 of RAG retrieval should run** (`search_mode`, `enable_hyde`, `enable_rerank`, `enable_crag`, `enable_self_reflective`, optional grounded `search_query`). | `app/services/rag_service.py` → `plan_initial_retrieval()` |
| **Retrieval Inspector (Evidence Grading)** | Evaluates **whether the retrieved chunks actually contain enough factual evidence** to answer all parts of the question (`GOOD`, `UNCERTAIN`, `POOR`). | `app/services/crag.py` → `grade_chunks()`, `classify_evidence()` |
| **Recovery & Escalation Logic** | Decides **what missing local retrieval delta to add** for Attempt 2 (max 1 retry) and **whether to escalate once to Tavily web search**. | `app/services/rag_service.py` → `_select_recovery_config()`, `_execute_recovery_delta()`, `_retrieve()` |

### End-to-End Adaptive Retrieval Flow (`app/services/rag_service.py: _retrieve`)

```mermaid
flowchart TD
    Q["Incoming RAG Query (adaptive=True)"] --> PLAN["1. Adaptive Planner: plan_initial_retrieval() (1 Gemini JSON call)"]
    PLAN --> ATT1["2. Attempt 1: _execute_local_retrieval() (hyde_num_hypotheses=1)"]
    ATT1 --> EVAL1["3. Evidence Inspection #1: grade_chunks() -> classify_evidence()"]

    EVAL1 -->|"verdict == 'GOOD' (>= 0.7)"| GEN["6. Generate Answer: _generate() (XML Spotlight + Gemini)"]
    EVAL1 -->|"verdict != 'GOOD' and planner enable_crag == True"| CRAG["5. Single-Shot CRAG: crag_pipeline(evaluation=evaluation) -> Tavily"]
    EVAL1 -->|"verdict != 'GOOD' and planner enable_crag == False"| SEL{"_select_recovery_config() returns upgrade?"}

    SEL -->|"Upgrade available"| ATT2["4. Attempt 2: _execute_recovery_delta() (runs ONLY missing retrievers + 1 Rerank)"]
    SEL -->|"None (already Hybrid+HyDE+Rerank)"| VAGUE{"Vague local-only query?"}

    ATT2 --> EVAL2["Evidence Inspection #2: grade_chunks() (adopt if score >= Attempt 1)"]
    EVAL2 -->|"verdict == 'GOOD'"| GEN
    EVAL2 -->|"Still != 'GOOD'"| VAGUE

    VAGUE -->|"Yes (self_reflective=True, crag=False)"| GEN
    VAGUE -->|"No"| CRAG
    CRAG --> GEN

    GEN --> SELF{"enable_self_reflective == True?"}
    SELF -->|"No"| DONE["Return ChatResponse + Adaptive Telemetry"]
    SELF -->|"Yes"| LOOP["7. Self-RAG Loop: reflect_on_answer() -> should_regenerate() (max 2 retries, prefetched chunks only)"]
    LOOP --> DONE
```

### Detailed Breakdown of Every Adaptive RAG Technique

#### 1. Adaptive RAG Planner (`app/services/rag_service.py: plan_initial_retrieval`, lines 84–134)
- **What & Why:** Makes one deterministic JSON call (`settings.llm_model_grader`, `temperature=0.0`) using `_PLANNER_SYSTEM_PROMPT` to avoid over-spending on simple queries while still activating precision tools on technical or vocabulary-gap queries.
- **Inputs / Outputs:** Receives the user `question`. Returns `search_mode` (`"dense"`, `"sparse"`, or `"hybrid"`), `enable_hyde`, `enable_rerank`, `enable_crag`, `enable_self_reflective`, `search_query` (`str | None`), and `reasoning`.
- **Code Guardrails & Fallback:** Invalid `search_mode` values are coerced to `"hybrid"`. Crucially, Python lines 117–121 enforce that `search_query` is kept **only** when `enable_self_reflective == True and not enable_crag` (ultra-short/vague internal questions such as *"explain"* or *"what is wrong"*); for all clear or external questions, `search_query` is forced to `None`. Any API or JSON failure falls back safely to `hybrid + rerank`.
- **Interaction:** `_retrieve()` sets `effective_query = planned_cfg.get("search_query") or question` and overwrites `flags["enable_self_reflective"]` in place so `_generate()` follows the planner's reflection decision.

#### 2. Search Mode Selection and Precedence (`app/services/rag_service.py: _execute_local_retrieval`, lines 187–231)
- **Candidate pool sizing:** Sets `retrieve_k = settings.reranker_initial_top_k (20)` when `enable_rerank=True`, otherwise `final_top_k` (`5`).
- **Exact `if / elif / else` precedence:**
  1. `if enable_hyde:` executes `HyDERetriever(...).retrieve(question, top_k=retrieve_k)`. Then:
     - If `search_mode == "hybrid"`: **also** runs `embed_texts()` + `hybrid_search()` and merges both pools via `fuse_rrf([hyde_chunks, hybrid_chunks], rrf_k=60)` **without pre-slicing** so the Reranker sees all deduplicated candidates.
     - Else if `search_mode == "sparse"`: merges `hyde_chunks` and `sparse_search()` via `fuse_rrf()`.
     - Else (`"dense"`): uses `hyde_chunks`.
  2. `elif search_mode == "sparse":` runs `sparse_search(question, top_k=retrieve_k)`.
  3. `elif search_mode == "hybrid":` runs `embed_texts()` + `hybrid_search(query_embedding, question, top_k=retrieve_k)`.
  4. `else:` runs `embed_texts()` + Qdrant dense `search(query_embedding, top_k=retrieve_k)`.

#### 3. Dense, Sparse, Hybrid Retrieval, and Reciprocal Rank Fusion
- **Dense Retrieval (`app/services/vector_store.py: search`, lines 223–245):** Embeds the query into a `1536`-dimensional vector via `embed_texts()` (`gemini-embedding-001`) and queries Qdrant using cosine similarity (`Distance.COSINE`). Best for conceptual Kubernetes questions (*"What is a Pod?"*).
- **Sparse Retrieval (`app/services/vector_store.py: sparse_search`, `app/services/sparse_vector_service.py: SparseVectorIndex`):** Uses scikit-learn `TfidfVectorizer(stop_words="english")` fitted once across the Qdrant collection and cached in `_SPARSE_INDEX_CACHE`. Computes TF-IDF cosine similarity and drops `score <= 0`. Best for exact tokens, flags, and error codes (`CrashLoopBackOff`, `ErrImagePull`, `nodeSelector`).
- **Hybrid Retrieval & RRF (`vector_store.py: hybrid_search`, `sparse_vector_service.py: fuse_rrf`):** Fetches top `20` dense results and top `20` sparse results, then merges them using **Reciprocal Rank Fusion** (`score += 1.0 / (rrf_k + rank + 1)` with `rrf_k=60`), deduplicating chunks by whitespace-normalized text while preserving `source` and `page_number`.

#### 4. HyDE — Hypothetical Document Embeddings (`app/services/hyde.py: HyDERetriever.retrieve`, lines 23–75)
- **What & Why:** Bridges vocabulary gaps when a user describes a symptom in everyday language without naming Kubernetes objects (e.g., *"How do I keep my app running if a server dies?"* → hypothetical doc mentions `Deployment`, `ReplicaSet`, `PodDisruptionBudget`).
- **How It Works:** Generates `num_hypotheses` brief 2–3 sentence hypothetical answers via `llm_service.generate(..., temperature=0.7)` (**`1` hypothesis in Adaptive mode** vs. **`3` hypotheses in Static mode**), appends the original `[question]`, embeds all texts in one batch, searches Qdrant per vector, deduplicates by max score, and returns the top `retrieve_k` chunks. The hypothetical text is used only for vector lookup and is never passed to the final answer generator.

#### 5. Cross-Encoder Reranking (`app/services/reranking.py: Reranker.rerank`, lines 25–146)
- **What & Why:** Bi-encoder embeddings and TF-IDF score query and document independently. A Cross-Encoder scores each `[query, chunk.text]` pair jointly for higher top-5 precision.
- **How It Works:** Default `reranker_backend="local"` loads `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")` once into a thread-safe process cache (`_LOCAL_MODEL_CACHE`), predicts relevance scores for all `20` (or fused ~25–40) candidate chunks, sorts descending, and slices to `final_top_k=5`. Optional `reranker_backend="voyage"` calls `voyageai.Client.rerank(..., model="rerank-2.5")`. Any reranking exception safely falls back to `chunks[:top_k]` in original retrieval order.

#### 6. Evidence Grading (`app/services/crag.py: grade_chunks`, `classify_evidence`, lines 39–86)
- **What & Why:** Checks whether the top-5 chunks actually provide sufficient facts, steps, or specific identifiers to answer **every part** of the question—preventing high scores for merely topical overlap.
- **Verdict Thresholds:**
  - `GOOD`: `relevance_score >= 0.7` (`settings.crag_relevance_threshold`)
  - `UNCERTAIN`: `0.5 <= relevance_score < 0.7` (`settings.crag_ambiguous_threshold`) OR `relevance_label == "error"`
  - `POOR`: `relevance_score < 0.5`
- **Empty / Error Safety:** Empty chunk lists immediately return `0.0` (`"irrelevant"`) with 0 LLM calls. Exceptions return `relevance_label="error"`, which maps to `"UNCERTAIN"` and prevents CRAG from discarding valid local chunks.

#### 7. Bounded Delta-Only Recovery (`app/services/rag_service.py: _select_recovery_config`, `_execute_recovery_delta`, lines 146–184, 234–290, 390–419)
- **Trigger:** Runs in Adaptive mode only when `verdict != "GOOD"` and the Planner did not already mark the question as an external web query (`not planned_cfg["enable_crag"]`). Capped at **at most 1 recovery attempt** (`retrieval_attempts <= 2`).
- **Escalation Ladder (`_select_recovery_config`):**
  - `dense`, `sparse`, or un-reranked `hybrid` → upgrades to `hybrid + rerank`.
  - `hybrid + rerank` → upgrades to `hybrid + rerank + hyde`.
  - `hyde` without `hybrid` or without `rerank` → upgrades to `hybrid + rerank + hyde`.
  - Already `hybrid + hyde + rerank` → returns `None` (no stronger local strategy exists).
- **Delta-Only Execution (`_execute_recovery_delta`):** Inspects what Attempt 1 already ran and executes **only the missing retriever(s)** (for instance, running only 1-hypothesis HyDE when upgrading from `hybrid + rerank`), merges new chunks with Attempt 1 chunks via `fuse_rrf()`, reranks once, and re-grades with `grade_chunks()`. Attempt 2 is adopted only if `eval_attempt2.relevance_score >= evaluation.relevance_score` (or Attempt 1 had 0 chunks).

#### 8. Corrective RAG (CRAG) and Tavily Escalation (`app/services/crag.py: crag_pipeline`, `app/services/web_search.py: search_web`)
- **Trigger in Adaptive Mode (`rag_service.py`, lines 424–457):** Fires at most once (`crag_executed` latch) when `verdict != "GOOD"` AND either the Planner explicitly set `enable_crag=True` OR (the query is NOT a vague local-only query AND local recovery is exhausted).
- **Zero Duplicate Grading:** Adaptive mode passes `evaluation=evaluation` into `crag_pipeline()`, which skips re-calling `grade_chunks()`.
- **Web Search Behavior:** When `should_trigger_web_search(evaluation)` is `True` (`score < 0.7` and `relevance_label != "error"`), calls Tavily `search_web(query, max_results=5)` (`search_depth="basic"`):
  - `UNCERTAIN` (`0.5 <= score < 0.7`): merges `chunks[:2] + web_chunks[:3]` (preserves partial local evidence alongside web results).
  - `POOR` (`score < 0.5`): replaces local chunks with `web_chunks`.
  - Missing `TAVILY_API_KEY` or empty Tavily response: preserves local `chunks` (`used_web=False`).

#### 9. Self-RAG Reflection (`app/services/self_reflective.py: reflect_on_answer`, `should_regenerate`, `rag_service.py`, lines 502–518)
- **What & Why:** Catches hedging, incomplete, or ungrounded answers on vague or complex questions.
- **How It Works:** After `_generate()` produces an initial answer using XML-spotlighted chunks and `HARDENED_SYSTEM_PROMPT`, if `enable_self_reflective=True`, it loops `while iterations < settings.max_reflection_retries (2)`:
  1. `reflect_on_answer(working_q, raw, spotlighted)` scores Relevance, Accuracy, Completeness, and Clarity (1–10 → `0.0–1.0`) and suggests a `refined_question`.
  2. `should_regenerate(reflection, iterations)` returns `True` only when `needs_regeneration and reflection_score < 0.85 and iterations < 2`.
  3. On regeneration, `_raw(refined_question)` re-prompts the LLM using the **prefetched `spotlighted` chunks only** (zero new vector searches). If reflection fails with an exception, it returns `needs_regeneration=False` and accepts the current answer.

---

## 6. SQL and Hybrid Execution

### Why Text-to-SQL and Hybrid Synthesis Are Needed
Operational questions involving counts, rankings, SLA breaches, or cluster-level failure distributions live in PostgreSQL (`clusters`, `nodes`, `deployments`, `pods`, `incidents`, `alerts`, `oncall_logs`). Answering our running example—*"Why are my Kubernetes pods restarting, and which cluster has the highest number of pod failures?"*—requires combining troubleshooting documentation from Qdrant with an aggregation query over PostgreSQL.

### Execution Flow for SQL and Hybrid Queries

```mermaid
flowchart TD
    Q["User Question (Running Example)"] --> RI["route_intent -> 'hybrid' (or 'sql')"]
    RI -->|"hybrid"| RR["retrieve_rag: fetches K8s pod restart docs + XML spotlighted_context"]
    RR --> GSQL["generate_sql_node: live information_schema + Gemini JSON SQL generation"]
    RI -->|"sql"| GSQL

    GSQL --> VSQL["validate_sql_node: is_select_only() check"]
    VSQL -->|"Invalid SQL"| GANS["generate_answer: reports invalid SQL (Hybrid still uses RAG docs)"]
    VSQL -->|"Valid SELECT"| INTR["request_sql_approval: LangGraph interrupt() -> saves GraphState in PostgresSaver"]

    INTR --> API1["POST /query returns pending_sql (sql, explanation, query_id=thread_id)"]
    API1 --> UI["Operator reviews SQL in Streamlit (Ops Copilot or SQL Governance) -> Approve / Reject"]
    UI --> API2["POST /query/sql/execute: checks checkpoint exists + owner_user_id == user.username + paused"]
    API2 --> RES["Command(resume={'approved': bool}) -> execute_sql"]

    RES -->|"Approved"| DB["sql_service.execute_sql(): checks sql_result cache -> runs SELECT on PostgreSQL -> serializes rows"]
    RES -->|"Rejected"| REJ["sql_execution_status='rejected', sql_rows=[]"]
    DB --> GANS2["generate_answer: JSON codeblock (SQL) OR _generate_hybrid_answer() (SQL + RAG synthesis)"]
    REJ --> GANS2
    GANS2 --> FIN["finalize -> output PII moderation -> ChatResponse JSON"]
```

### Step-by-Step Implementation Details
1. **Live Schema Discovery (`app/services/sql_service.py: _build_schema_context`, lines 58–84):** On the first SQL request per process, queries `information_schema.columns WHERE table_schema = 'public'` and caches the formatted table/column schema string in `self._schema_context`.
2. **SQL Generation (`sql_service.py: generate_sql`, lines 88–114):** Checks `query_cache.get_sql_generation(question)` (24h TTL). On miss, sends the live schema and question to `generate_with_json(..., model=settings.vanna_model, temperature=settings.vanna_temperature)` requesting `{"sql": "...", "explanation": "..."}`, then caches the SQL string.
   - *Configuration note:* Although the config field is named `vanna_model` (from an earlier prototype), Vanna is not used; `sql_service.py` calls Gemini directly via `llm_service.generate_with_json()`, so `VANNA_MODEL` must be set to a valid Gemini model in `.env`.
3. **Read-Only SQL Validation (`sql_service.py: is_select_only`, lines 38–49; `graph.py: validate_sql_node`, lines 141–160):** Enforces that the lowercased SQL starts with `select` and does not match word-boundary regexes for `insert`, `update`, `delete`, `drop`, `alter`, `create`, `truncate`, `grant`, or `revoke`. Invalid queries bypass approval and flow to `generate_answer`.
4. **Human-in-the-Loop Pause & Ownership-Checked Resume (`graph.py: request_sql_approval`, lines 163–175; `api/query.py: execute_sql`, lines 134–190):**
   - `interrupt({"type": "sql_approval_required", "sql": ..., "explanation": ..., "user_id": ...})` halts execution and persists state in `PostgresSaver`.
   - When the user responds via `POST /query/sql/execute`, the endpoint loads `graph.get_state(config)` and enforces three checks before resuming: (a) checkpoint exists (HTTP 404), (b) `owner_user_id == user.username` (HTTP 403), and (c) `state_snapshot.next` is non-empty so completed queries cannot be replayed (HTTP 400).
5. **Execution & Serialization (`sql_service.py: execute_sql`, lines 118–136):** Re-verifies `is_select_only(sql)`, checks `query_cache.get_sql_result(sql)` (15m TTL), runs the query via `psycopg2`, converts non-JSON types (`datetime`, `Decimal`, `UUID`, `bytes`) via `_serialize_row()`, caches the list of row dicts, and updates `sql_execution_status` (`"success"`, `"zero_rows"`, or `"failed"`).
6. **Hybrid Answer Synthesis (`graph.py: _generate_hybrid_answer`, lines 334–405):** Combines `=== Database Query Results ===` (or a clear status notice if SQL was rejected/failed/zero-rows) with `=== Retrieved Documents ===` (`spotlighted_context`), and calls `llm_service.generate()` with instructions to cite `[database query]` and `[source_name]`. In our running example, it merges the PostgreSQL row count showing `prod-eu-west` leading pod failures with Kubernetes runbook guidance on `CrashLoopBackOff` and liveness probes.

### Honest SQL Security Limitations
- `is_select_only()` is a **keyword/prefix check**, not a full SQL AST parser: it does not block multi-statement injections if semicolon chaining bypasses keyword rules (though `psycopg2` executes in a single statement context), does not enforce `LIMIT` clauses against full-table scans, does not set PostgreSQL statement timeouts, and does not restrict `SELECT` access to sensitive tables such as `users` (which is also in `public` schema and exposed by `_build_schema_context()`!).
- Because PostgreSQL currently connects using a single application role (`DATABASE_URL`), read-only enforcement relies on Python validation + human review rather than a dedicated read-only PostgreSQL database user with restricted table grants.

---

## 7. Security Architecture

Security in this system is organized into five distinct concerns:
- **Authentication:** Verifying who the caller is (`bcrypt` + HS256 JWT).
- **Authorization:** Verifying what the caller is allowed to do (`require_admin` for `/admin/cache/*`, `owner_user_id == user.username` for `/query/sql/execute`).
- **Input Security:** Preventing abuse, resource exhaustion, prompt injection, and PII leakage before reaching LLMs.
- **Output Security:** Preventing toxic content or PII from leaving the API.
- **SQL Governance:** Preventing destructive or unapproved database queries.

### Comprehensive Security Control Matrix (Verified Against Source Code)

| Security Mechanism | Threat / Problem Addressed | Implementation in This Project | Execution Point | Source Reference | Known Limitations |
|---|---|---|---|---|---|
| **Password Hashing (`bcrypt`)** | Credential compromise from database leaks | Hashes passwords with `bcrypt.gensalt(rounds=12)` on register; verifies with `bcrypt.checkpw()` on login. | `POST /auth/register`, `POST /auth/login` | `app/middleware/auth.py`: `hash_password()`, `verify_password()` | No password complexity policy enforced on `/auth/register`. |
| **JWT Authentication (HS256)** | Unauthorized API access | Issues signed HS256 JWTs (`sub`, `exp`, `iat`, `is_admin`, default 60 min TTL) verified via `HTTPBearer` dependency. | Every protected endpoint (`/query`, `/query/sql/execute`, `/admin/cache/*`) | `app/middleware/auth.py`: `create_access_token()`, `get_current_user()` | No server-side token revocation list; `jwt_secret` defaults to `""` if omitted from `.env`. |
| **Role Authorization (`is_admin`)** | Standard users viewing/clearing global caches | `require_admin()` checks `user.is_admin` from JWT claims; raises HTTP 403 otherwise. | `/admin/cache/stats`, `/admin/cache/clear` | `app/middleware/auth.py`: `require_admin()` | Admin claim persists until JWT expires; `/admin/health` is intentionally unauthenticated. |
| **Per-IP Auth Rate Limiting** | Brute-force login & account-creation spam | Upstash Redis sorted-set sliding window (`5` req/min on login, `3` req/hr on register). | `POST /auth/login`, `POST /auth/register` | `app/middleware/rate_limiter.py`: `is_allowed_ip()` | Uses `request.client.host` (behind reverse proxies may need `X-Forwarded-For` handling); fails with HTTP 500 if Redis is unreachable (no memory fallback). |
| **Per-User Query Rate Limiting** | Denial-of-service & LLM cost abuse | Upstash Redis sorted-set sliding window (`20` req / `60s` per username); returns HTTP 429. | Start of `POST /query` | `app/middleware/rate_limiter.py`: `is_allowed_user()` | No fallback if Upstash Redis is down; not applied to `/query/sql/execute`. |
| **Daily Per-User Token Budget** | Unbounded daily LLM spend | Estimates `count_tokens(q) + 1000`, checks `100,000` tokens/day in Redis (`token_budget:{user}:{YYYY-MM-DD}`), deducts via `incrby` after success. | Before and after `graph.invoke()` in `POST /query` | `app/security/token_budget.py`: `check_budget()`, `consume_budget()` | Uses estimated tokens rather than actual multi-call Gemini usage; not deducted on resumed `/query/sql/execute` calls; requires Redis. |
| **Pydantic + Regex Input Validation** | Empty/oversized payloads, explicit prompt injection & XSS | Enforces `1–2000` chars, `top_k` `1–50`, strips whitespace, blocks regex patterns (`ignore previous`, `system prompt`, `you are now`, `<script`, `javascript:`, `on*=`) and punctuation-only strings (HTTP 422). | FastAPI request parsing before `query()` runs | `app/models.py`: `QueryRequest.validate_question_content()` | Only catches explicit regex patterns; easily bypassed by paraphrasing without `llm-guard`. |
| **Input Restructuring** | Context-window overflow & prompt stuffing | Counts tokens via `tiktoken` (`cl100k_base`, word-count fallback); `effective_limit = 3000 - 1000 = 2000`; truncates `2001–4000`, greedily summarizes `>4000`. | `POST /query` (after budget check) | `app/security/input_restructuring.py`: `restructure_input()`, `count_tokens()` | `QueryRequest` already caps `question` at `2000` characters, so restructuring rarely activates via `/query`. |
| **LLM-Guard Input Scanning** | Paraphrased prompt injection, toxicity, banned topics | Lazy-loads `llm_guard` `PromptInjection (0.75)`, `Toxicity (0.75)`, `BanTopics`, `TokenLimit (4096)`; raises HTTP 400 `injection_blocked`. | `POST /query` (after restructuring) | `app/security/input_guard.py`: `check_input_safe()`, `scan_input()` | **Fails open** (`is_safe=True`) if `llm-guard` is missing or throws an exception; requires >512 MB RAM to load ML models. |
| **Input & Output Content Moderation + PII Redaction** | Toxic content and PII leakage (emails, phones, cards, IPs) | Uses `llm-guard` `Toxicity (0.5)`, `BanTopics (0.9)`, and `Sensitive(redact=True)` when installed; falls back to 4 regex patterns (`_PII_PATTERNS`) for PII redaction. | Twice: pre-graph input (HTTP 400) and post-graph output (HTTP 500) on `/query` and `/query/sql/execute` | `app/security/content_moderation.py`: `moderate_and_redact()`, `redact_pii()`, `moderate_output()` | Imports `llm_guard` eagerly at module load (causes OOM on 512 MB hosts); without `llm-guard`, `moderate_output()` is a no-op and regex PII only catches email/phone/card/IPv4 (no NER names/SSNs). |
| **XML Context Spotlighting** | Indirect prompt injection embedded inside retrieved docs | Wraps chunks in `<retrieved_context>` with `SPOTLIGHT_PREAMBLE` marking document text as untrusted reference data. | `_generate()` (RAG) and `retrieve_rag()` (Hybrid) | `app/security/spotlighting.py`: `build_spotlighted_context()` | Probabilistic defense—mitigates but cannot mathematically guarantee against all indirect injections; chunk text is not XML-escaped. |
| **Hardened System Prompt** | Role hijacking, system-prompt exfiltration, hallucination | Explicit security boundaries, citation rules, PII/credential prohibitions, and grounding instructions. | `_generate()` in RAG pipeline | `app/security/system_prompt.py`: `HARDENED_SYSTEM_PROMPT`, `build_system_prompt()` | Not enforced by a post-generation schema validator (`output_validator.py` is unused); Hybrid uses a shorter inline prompt in `graph.py`. |
| **SQL Validation + HITL + Ownership Gate** | Destructive SQL (`DROP`/`DELETE`), unauthorized resume | `is_select_only()` regex check, LangGraph `interrupt()` human review, and `owner_user_id == user.username` check on `/query/sql/execute`. | `validate_sql_node`, `request_sql_approval`, `execute_sql` endpoint | `app/services/sql_service.py`: `is_select_only()`, `app/api/query.py`: `execute_sql()` | Not a full SQL AST parser; `users` table is visible in `public` schema; relies on application-level check rather than a restricted DB role. |

*Secret management:* Secrets (`GEMINI_API_KEY`, `QDRANT_API_KEY`, `UPSTASH_REDIS_TOKEN`, `TAVILY_API_KEY`, `JWT_SECRET`, `DATABASE_URL`) are loaded from `.env` via `pydantic-settings` (`app/config.py`) and excluded from Git via `.gitignore` (`.env`, `.env.*`, `!.env.example`). This system is a portfolio/engineering prototype and is **not** security-audited or production-certified.

---

## 8. Caching Architecture

The system implements **two distinct caching layers** with very different storage scopes, lifetimes, fallback rules, and invalidation behavior:

1. **Distributed 5-Tier Query & Embedding Cache (`app/services/query_cache_service.py: QueryCacheService`):** Backed by **Upstash Redis** (shared across all users and server instances) with a thread-safe per-process `_memory_store` fallback.
2. **Process-Level ML & Index Caches (`app/services/reranking.py`, `app/services/vector_store.py`):** Stored strictly in local Python process RAM to avoid reloading heavy models or rebuilding the TF-IDF matrix on every request.

```mermaid
flowchart LR
    REQ["Incoming Request"] --> T1["Tier 1: Intent Cache (Redis/Mem, 24h)"]
    REQ --> T2["Tier 2: RAG Answer Cache (Redis/Mem, 1h)"]
    REQ --> T3["Tier 3: Embedding Cache (Redis/Mem, 7d)"]
    REQ --> T4["Tier 4: SQL Gen Cache (Redis/Mem, 24h)"]
    REQ --> T5["Tier 5: SQL Result Cache (Redis/Mem, 15m)"]

    subgraph PROC["Process-Level In-Memory Caches (Not in Redis)"]
        P1["_LOCAL_MODEL_CACHE / _VOYAGE_CLIENT_CACHE (app/services/reranking.py)"]
        P2["_SPARSE_INDEX_CACHE[collection] (app/services/vector_store.py)"]
    end

    REQ --> P1
    REQ --> P2
    UPSERT["upsert_chunks()"] -->|"Calls invalidate_sparse_index_cache()"| P2
```

### A. Distributed 5-Tier Redis Cache (`app/services/query_cache_service.py`)

All five tiers are **shared globally across users** (none include `user_id` in the cache key), use SHA-256 hashing (`{namespace}:{sha256}`), and fall back to a thread-safe in-memory dict (`_memory_store`) with manual expiry checking if Upstash Redis is unconfigured or errors during `get`/`set`.

| Tier | Stores | Checked / Populated | Key Construction | Default TTL | Invalidation & Caveats |
|---|---|---|---|---|---|
| **1. Intent (`intent`)** | `"rag"`, `"sql"`, or `"hybrid"` | `router_service.py`: `classify_intent()` | `intent:<sha256(question.strip().lower())>` | `86,400s` (24h) | Expires by TTL. |
| **2. RAG Answer (`rag_answer`)** | Serialized `ChatResponse` JSON dict | Checked in `graph.py: check_rag_cache()`; stored in `graph.py: generate_answer()` | `rag_answer:<sha256(json({"context": cache_ctx, "question": question.strip()}, sort_keys=True))>` | `3,600s` (1h) | **Adaptive key normalization:** `get_cache_context()` uses `{"adaptive": True, "top_k": k}` for Adaptive mode, and all 6 flags for Static mode. **Not used by Hybrid** (`hybrid` skips `check_rag_cache`). Hit skips all retrieval & generation and reports `$0.0025` cost saved. |
| **3. Embedding (`embedding`)** | `1536`-float list per text | `embedding_service.py: embed_texts()` | `embedding:<sha256(f"{model}:{text}")>` | `604,800s` (7d) | Per-string lookup before batching cache misses (`MAX_BATCH_SIZE=16`) to Gemini. |
| **4. SQL Generation (`sql_gen`)** | Generated SQL string | `sql_service.py: generate_sql()` | `sql_gen:<sha256(question.strip())>` | `86,400s` (24h) | Cached SQL still goes through `validate_sql_node` and HITL approval; explanation becomes `"Loaded from SQL generation cache."`. |
| **5. SQL Result (`sql_result`)** | Serialized list of row dicts | `sql_service.py: execute_sql()` | `sql_result:v2:<sha256(" ".join(sql.split()).strip().lower())>` | `900s` (15m) | Whitespace-normalized & lowercased SQL key; only checked after user approval. |

*Important code-verified caveats:*
- **Redis `clear()` limitation (`query_cache_service.py`, lines 210–236):** Calling `POST /admin/cache/clear` clears `_memory_store` and resets in-process `_stats`, **but does not actually delete keys stored in Upstash Redis** (lines 219–222 contain a `pass` loop with a comment noting Upstash's REST client lacks `FLUSHDB`/`SCAN`, while still returning `"redis"` in the cleared list).
- **Rate limiter & token budget have NO memory fallback:** Unlike `QueryCacheService`, `app/middleware/rate_limiter.py` and `app/security/token_budget.py` call Upstash Redis directly and raise unhandled exceptions if Redis is unavailable.

### B. Process-Level In-Memory Caches

| Cache | Location | Key | Thread Safety | Lifecycle & Invalidation |
|---|---|---|---|---|
| **Reranker Model / Client Cache** | `app/services/reranking.py` (`_LOCAL_MODEL_CACHE`, `_VOYAGE_CLIENT_CACHE`) | `settings.reranker_model` or `settings.voyage_api_key` | Protected by `threading.Lock()` (`_CACHE_LOCK`) | Loads `CrossEncoder` weights from disk once per process instead of per request; cleared only on process restart or via `clear_reranker_cache()` in tests. |
| **Sparse TF-IDF Index Cache** | `app/services/vector_store.py` (`_SPARSE_INDEX_CACHE`) | `settings.qdrant_collection` | Protected by `threading.Lock()` (`_SPARSE_INDEX_LOCK`); `SparseVectorIndex` also uses `threading.RLock()` | Built lazily on first `sparse_search()` or `hybrid_search()` by scrolling up to `10,000` Qdrant points and fitting `TfidfVectorizer`. Automatically invalidated inside `upsert_chunks()` via `invalidate_sparse_index_cache(settings.qdrant_collection)`. |
| **SQL Schema Cache** | `app/services/sql_service.py` (`SQLService._schema_context`) | Singleton instance attribute | Not locked (single string write) | Loaded once from `information_schema.columns`; requires process restart to pick up DDL changes. |

---

## 9. Data Ingestion and Storage Architecture

### Offline Document Ingestion Pipeline (`scripts/seed_db.py`, `app/services/document_processor.py`, `app/services/vector_store.py`)

```mermaid
flowchart LR
    DOCS["seed/docs/true_data/ (47 K8s docs: 12 PDF, 12 DOCX, 12 HTML, 11 TXT)"]
    FP["SHA-256 Fingerprint Check vs seed/ingestion_manifest.json"]
    PARSE["Docling DocumentConverter + HybridChunker (app/services/document_processor.py)"]
    EMB["Gemini embed_texts() (gemini-embedding-001, 1536 dims, batch=16, 1.2s pacer)"]
    QDR["Qdrant upsert_chunks() (Deterministic UUIDv5 IDs + Cosine Distance)"]
    CLEAN["Delete obsolete chunks for updated source + invalidate_sparse_index_cache()"]
    MF["Update seed/ingestion_manifest.json (status='completed', chunk_count)"]

    DOCS --> FP
    FP -->|"Unchanged & completed"| SKIP["Skip document (resumable)"]
    FP -->|"New or changed"| PARSE --> EMB --> QDR --> CLEAN --> MF
```

- **Corpus Selection (`scripts/seed_db.py: _select_corpus`, lines 64–66):** Explicitly ingests only `seed/docs/true_data/` (excluding `seed/docs/noisy_data/`). Supported extensions: `.pdf`, `.docx`, `.html`, `.htm`, `.txt`, `.md`.
- **Verified Corpus Counts (`seed/ingestion_manifest.json`):** **47** documents ingested (`12` `.pdf`, `12` `.docx`, `12` `.html`, `11` `.txt`), all `status="completed"`, `ingestion_version=2`, producing **`1,330` total chunks** stored in Qdrant collection `adv_rag_documents`.
- **Parsing & Chunking (`app/services/document_processor.py: DocumentProcessor`):** Uses Docling `2.94.0` (`DocumentConverter` configured for CPU with 4 threads) and `HybridChunker()` to segment documents while preserving `source` (relative POSIX path like `true_data/concepts__workloads__pods.html`) and `page_number` (when `doc_items[0].prov` is present).
- **Embeddings & Vector Insertion (`app/services/embedding_service.py`, `app/services/vector_store.py: upsert_chunks`):**
  - Generates `1536`-dimensional embeddings (`VECTOR_SIZE = 1536`) in batches of `16` with Redis caching and `1.2s` pacing.
  - Creates collection with `Distance.COSINE` via `ensure_collection()`.
  - Assigns deterministic UUIDv5 point IDs from `f"{source}:{index}:{chunk.text}"`, upserts all new chunks with `wait=True`, then removes any obsolete point IDs belonging to that same `source` (`_delete_obsolete_source_chunks`), and calls `invalidate_sparse_index_cache()` so the in-memory TF-IDF index rebuilds cleanly on the next sparse/hybrid search.
- **Resumability:** Each document's SHA-256 fingerprint is stored in `seed/ingestion_manifest.json` after successful upsert, allowing interrupted ingestion runs to resume without re-embedding completed files.

### Structured Operational Database (`seed/migrations/`)
Run explicitly via `python -m scripts.seed_db --seed-db --no-ingest` (migrations are never executed automatically by default because `002_seed_data.sql` drops and recreates the 7 operational tables).

| Table | Purpose | Key Foreign Keys | Verified Seeded Rows |
|---|---|---|---|
| `users` (`001_create_users.sql`) | Auth accounts (`id`, `username`, `password_hash`, `is_admin`, `created_at`) | None | 2 demo users (`agent@demo.local`, `admin@demo.local`) seeded by `seed_users()` |
| `clusters` (`002_seed_data.sql`) | K8s clusters (`name`, `region`, `environment`, `k8s_version`) | None | 4 (`prod-eu-west`, `prod-us-east-1`, `prod-us-east-2`, `staging-eu-west`) |
| `nodes` | Worker nodes (`node_type`, `cpu_cores`, `memory_gb`, `status`) | `cluster_id → clusters` | 6 |
| `deployments` | Workloads (`name`, `namespace`, `replicas`, `image`, `version`) | `cluster_id → clusters` | 6 |
| `pods` | Running/failing pods (`namespace`, `status`: `Running`, `CrashLoopBackOff`, `Failed`) | `deployment_id → deployments`, `node_id → nodes` | 12 (includes 4 `CrashLoopBackOff` pods in `prod-eu-west` and 3 `Failed` pods) |
| `incidents` | Operational incidents (`severity`, `started_at`, `resolved_at`, `mttr_minutes`, `rca_summary`, `sla_breached`) | `cluster_id → clusters` | 9 |
| `alerts` | Fired Prometheus-style alerts (`alertname`, `severity`, `resolved`) | `source_pod_id → pods` | 6 |
| `oncall_logs` | Pager response records (`engineer`, `paged_at`, `response_time_mins`) | `incident_id → incidents` | 7 |

Nine secondary indexes (`idx_nodes_cluster`, `idx_pods_deployment`, `idx_pods_node`, `idx_pods_status`, `idx_incidents_cluster`, `idx_incidents_severity`, `idx_alerts_fired_at`, `idx_alerts_severity`, `idx_oncall_incident`) support common operational join and filter queries.

---

## 10. Evaluation Framework and Benchmark Results

### Why Evaluation Is Necessary
Inspecting a handful of answers visually cannot prove whether Adaptive RAG actually reduces cost without sacrificing answer quality, nor can it catch silent hallucinations, retrieval regressions, or wasted LLM calls across diverse query types.

### Evaluation Pipeline & Methodology (`eval/`)
- **CLI Entry Point (`eval/run_ragas.py`):** Runs `python -m eval.run_ragas --profile <name>` (supports `--filter`, `--output`, and `--score-existing <json>` to re-run RAGAS judging on saved answers without regenerating them). Saves incremental JSON checkpoints after each question.
- **Golden Dataset (`eval/seed_questions.yaml`):** **40** curated Kubernetes IT-Operations questions:
  - **By intent:** `27` `rag`, `4` `web_fallback`, `5` `sql`, `4` `hybrid`.
  - **By feature category:** `baseline` (4), `hybrid` (5), `rerank` (5), `hyde` (5), `crag` (4), `self_rag` (4), `sql` (5), `hybrid_rag_sql` (4), `wild` (4).
- **Evaluation Mode (`eval/invokers.py`):** Only `ServiceInvoker` (`--mode service`) is implemented; passing `--mode api` prints `"API mode not yet implemented (Phase B)."` and exits with code 1. `ServiceInvoker` invokes `rag_service.run_rag_with_trace_no_cache()` directly (bypassing FastAPI HTTP/auth/cache) on the **`31`** questions with `intent in {"rag", "web_fallback"}` and skips the **`9`** `sql` (5) and `hybrid` (4) questions.
- **Profiles Defined (`eval/profiles.py`):** `naive`, `sparse_only`, `hybrid`, `hybrid+rerank`, `hybrid+rerank+hyde`, `hybrid+rerank+crag`, `all`, and `adaptive`. *(Saved JSON benchmark results currently exist only for `all` and `adaptive`.)*
- **RAGAS Judge Setup (`eval/ragas_adapter.py`):** Uses RAGAS `0.3.1` with a custom `GroqRagasChatModel` (`openai/gpt-oss-120b` primary, failing over to `openai/gpt-oss-20b` and `qwen/qwen3.8-27b`, `max_workers=1`, `3.2s` pacing, `<think>...</think>` stripping) and Gemini `gemini-embedding-001` embeddings.
- **Efficiency & Post-Checks:**
  - `latency_ms` subtracts recorded Gemini free-tier pacing and retry-backoff sleeps (`rate_limit_sleep_ms` in `app/services/llm_service.py`) so latency reflects active execution rather than rate-limit throttling.
  - `cpu_time_ms` uses `time.process_time()`, capturing local CPU work (TF-IDF, Cross-Encoder inference).
  - `forbidden_keywords_check()` (`eval/post_checks.py`) verifies zero forbidden terms appear in answers.

### Metric Definitions
- **Faithfulness (0–1):** Measures whether every factual claim in the generated answer is supported by the retrieved context (detects hallucinations).
- **Context Precision (0–1):** Measures whether relevant chunks are ranked above irrelevant chunks in the retrieved list.
- **Context Recall (0–1):** Measures whether the retrieved context covers the reference facts (`ground_truth`, built in `eval/run_ragas.py` line 163 by joining `golden_answer_keywords`).
- **Answer Relevancy (0–1):** Measures how directly and completely the generated answer addresses the user's question.

### Primary Apples-to-Apples Benchmark Results (31 / 31 Matched Questions)
Both runs executed on the **identical refactored codebase** (HyDE+Hybrid fusion fix + shared `Reranker` and `SparseVectorIndex` caching):
- **Static Baseline (`all`):** `eval/results/20261203T110126Z_all.json` *(Hybrid + 3-hypothesis HyDE + Rerank + CRAG + Self-RAG always enabled)*
- **Adaptive (`adaptive`):** `eval/results/20261205T073308Z_adaptive.json` *(Adaptive Planner + 1-hypothesis HyDE + Evidence Grading + Bounded Delta Recovery + Single-Shot CRAG)*

| Metric | Static `all` (`n=31`) | Adaptive (`n=31`) | Difference (`adaptive` vs `all`) |
|---|---:|---:|---:|
| **Faithfulness** | `0.872` *(28/31 scored)* | **`0.931`** *(29/31 scored)* | **`+0.059`** |
| **Context Precision** | **`0.688`** *(31/31 scored)* | `0.670` *(31/31 scored)* | `-0.018` |
| **Context Recall** | `0.716` *(27/31 scored)* | **`0.728`** *(27/31 scored)* | **`+0.012`** |
| **Answer Relevancy** | **`0.827`** *(31/31 scored)* | `0.817` *(31/31 scored)* | `-0.010` |
| **Forbidden Keyword Violations** | `0` | `0` | `0` |
| **Avg Latency** | `33,236.57 ms` | **`13,404.24 ms`** | **`-59.7%`** |
| **Avg CPU Time** | `14,291.84 ms` | **`9,260.08 ms`** | **`-35.2%`** |
| **Avg LLM Calls (Sum)** | `6.39` (`198`) | **`4.03`** (`125`) | **`-36.9%` (`-73` calls)** |
| **Avg Total Tokens (Sum)** | `7,042.61` (`218,321`) | **`5,409.71`** (`167,701`) | **`-23.2%` (`-50,620` tokens)** |
| **Avg Retrieval Attempts (Sum)** | `1.00` (`31`) | `1.29` (`40`; `9/31` used Attempt 2) | `71.0%` solved in Attempt 1 |
| **CRAG Invocations** | `31 / 31` (`100%`) | **`12 / 31`** (`39%`) | **`-61.3%`** |
| **Tavily Web Searches Used** | `16 / 31` | **`12 / 31`** | **`-25.0%`** |
| **Questions Skipped** | `9` (`5` SQL, `4` Hybrid) | `9` (`5` SQL, `4` Hybrid) | Equal |
| **Unscored (`NaN`) Judge Cells** | `7 / 124` | `6 / 124` | Comparable |

**Adaptive Planner Decisions in `20261205T073308Z_adaptive.json`:** `dense` (`12/31`), `hybrid` (`19/31`), `sparse` (`0/31`); initial `enable_rerank` (`20/31`), `enable_hyde` (`7/31`), `enable_crag` (`4/31`), `enable_self_reflective` (`4/31`).

### Per-Category Efficiency & Quality Comparison (Verified in `Adaptive_Retrieval_Step1_Blueprint.md` & JSONs)

| Category (n) | Latency (`all` → `adaptive`) | CPU (`all` → `adaptive`) | LLM Calls (`all` → `adaptive`) | Tokens (`all` → `adaptive`) | Quality Summary (`all` → `adaptive`) |
|---|---:|---:|---:|---:|---|
| `baseline` (4) | `26.0s → 15.2s` (`-41.7%`) | `15.9s → 6.0s` (`-62.1%`) | `6.00 → 3.25` (`-45.8%`) | `5,880 → 4,230` (`-28.1%`) | Faith `0.95 → 1.00`, Recall `0.83 → 1.00` |
| `hybrid` (5) | `32.5s → 13.4s` (`-58.7%`) | `14.2s → 12.7s` (`-10.8%`) | `6.00 → 4.20` (`-30.0%`) | `6,396 → 5,417` (`-15.3%`) | Faith `0.82 → 0.95`, Prec `0.96`, Recall `1.00` |
| `rerank` (5) | `33.2s → 11.2s` (`-66.2%`) | `13.4s → 8.1s` (`-39.7%`) | `6.00 → 3.40` (`-43.3%`) | `6,191 → 4,705` (`-24.0%`) | Faith `0.84 → 0.88`, Prec `0.46 → 0.59` |
| `hyde` (5) | `35.7s → 13.9s` (`-61.0%`) | `14.5s → 11.5s` (`-20.3%`) | `6.40 → 4.00` (`-37.5%`) | `6,915 → 4,457` (`-35.5%`) | Prec `0.87 → 0.93`, Recall `0.22 → 0.89` |
| `crag` (4) | `33.1s → 9.7s` (`-70.7%`) | `14.6s → 4.7s` (`-67.5%`) | `7.25 → 3.00` (`-58.6%`) | `9,622 → 4,544` (`-52.8%`) | Faith `0.83 → 0.85` |
| `self_rag` (4) | `43.1s → 18.0s` (`-58.1%`) | `13.9s → 10.3s` (`-26.1%`) | `7.25 → 6.50` (`-10.3%`) | `8,741 → 9,754` (`+11.6%`) | Faith `0.80 → 1.00`, Ans Rel `0.49 → 0.55` |
| `wild` (4) | `28.7s → 12.8s` (`-55.6%`) | `13.9s → 10.4s` (`-25.0%`) | `6.00 → 4.00` (`-33.3%`) | `5,960 → 5,172` (`-13.2%`) | Higher on all 4 metrics (`F:0.96, P:0.89, R:0.75, Rel:0.92`) |

### Earlier Historical Runs on Disk (Disclosed for Completeness)
Three earlier evaluation artifacts also exist in `eval/results/` from prior code iterations (not apples-to-apples with the final pair):
- `20261125T044324Z_all.json` (`all`, 31/31, pre-fusion-fix): Faith `0.952`, Prec `0.622`, Rec `0.859`, Ans Rel `0.842`, Avg Latency `19,096.88 ms`, Avg LLM Calls `6.32`.
- `20261130T114746Z_adaptive.json` (`adaptive`, 31/31, v1 before caching/1-hyp HyDE): Faith `0.942`, Prec `0.638`, Rec `0.747`, Ans Rel `0.832`, Avg Latency `23,616.88 ms`, Avg LLM Calls `4.74`.
- `20261203T070806Z_adaptive.json` (`adaptive`, 28/31 due to `3` DNS `getaddrinfo failed` errors): Faith `0.940`, Prec `0.633`, Rec `0.833`, Ans Rel `0.818`, Avg Latency `18,259.58 ms`, Avg LLM Calls `5.18`.

### What the Results Demonstrate—and What They Do Not
- **Demonstrated:** On the 31 RAG and web-fallback questions under identical infrastructure, Adaptive RAG cut average latency by `59.7%`, CPU time by `35.2%`, LLM calls by `36.9%`, tokens by `23.2%`, and CRAG runs by `61.3%`, while improving Faithfulness (`+0.059`) and Context Recall (`+0.012`), with slight decreases in Context Precision (`-0.018`) and Answer Relevancy (`-0.010`).
- **Not Demonstrated (Important Limitations):**
  1. **No automated SQL or Hybrid benchmark metrics:** All 9 SQL/Hybrid questions were skipped in `service` mode.
  2. **No saved ablation runs for intermediate profiles** (`naive`, `sparse_only`, `hybrid`, `hybrid+rerank`, etc.) exist in `eval/results/`.
  3. **Partial judge dropouts:** `7/124` cells (`all`) and `6/124` cells (`adaptive`) were `NaN` and excluded from means.
  4. **Keyword-based `ground_truth`:** `context_recall` is evaluated against comma-joined `golden_answer_keywords`, not full human-written reference answers.
  5. **Unreliable `source_overlap`:** Ingested filenames carry flattened directory prefixes (`concepts__workloads__pods.html`) that do not equal bare golden names (`pods.html`), producing `0.0%` overlap even when the exact target document is retrieved.

---

## 11. Observability and Monitoring

- **LangSmith Distributed Tracing (`app/config.py`, lines 81–98; `@traceable` in 17 `app/` files):** When `LANGSMITH_API_KEY` is set and `LANGSMITH_TRACING=true`, `app/config.py` exports `LANGSMITH_*` and `LANGCHAIN_*` environment variables on startup so both LangGraph nodes and decorated service functions emit nested traces (`POST /query`, `Intent_Classifier`, `RAG_Retrieve_Pipeline`, `Adaptive_Retrieval_Planner`, `HyDE_Retriever`, `Qdrant_Dense_Search`, `TFIDF_Sparse_Search`, `Hybrid_RRF_Search`, `CrossEncoder_Rerank`, `CRAG_Grade_Chunks`, `CRAG_Pipeline`, `Tavily_Web_Search`, `RAG_Generate_Pipeline`, `Self_RAG_Reflect`, `Gemini_LLM_Generate`, `Embed_Texts_With_Cache`, `Generate_SQL`, `Postgres_Execute_SQL`, `Redis_Cache_Get_*`, and security scans).
- **Logging:** Structured logging via `loguru` (`app/services/rag_service.py`, `app/api/admin.py`, `scripts/seed_db.py`) and Python standard `logging` across other modules.
- **Health Endpoint (`GET /admin/health` in `app/api/admin.py`, lines 16–160):** Concurrently pings PostgreSQL (`SELECT 1`), Qdrant (`get_collections()`), Upstash Redis (`ping()`), Google Gemini (`models.get(settings.llm_model_answer)`), and Tavily (`search_web("health check")`) via `asyncio.gather()`, returning `"status": "ok"` or `"degraded"` plus per-dependency booleans. *(Note: `_ping_tavily()` consumes 1 live Tavily search query whenever `TAVILY_API_KEY` is set.)*
- **Cache Telemetry Endpoints (`app/api/admin.py`, lines 162–200):** Admin-only `GET /admin/cache/stats` returns hits, misses, sets, and hit rates for all 5 cache tiers; `POST /admin/cache/clear` clears in-memory caches and resets stats.
- **Investigating a Failed Request:** A developer can (1) inspect `/admin/health` to isolate broken dependencies, (2) open the `POST /query` trace in LangSmith to see the exact failing node, LLM prompt/output, evidence verdict, and retry counts, and (3) check `ResponseMetadata` (`retrieval_status`, `sql_execution_status`, `evidence_verdict`, `planner_config`, `final_config`) returned in the API payload or rendered in Streamlit's Execution Stepper.

---

## 12. Frontend and User Experience

The Streamlit frontend (`scripts/streamlit_app.py`, `.streamlit/config.toml`, `scripts/ui/`) uses a modular "Crisp Light" design system (`scripts/ui/theme.py`) and an authenticated `st.navigation` workspace with four pages:

1. **Authentication Gate (`scripts/streamlit_app.py`):** Renders Sign In / Create Account tabs against `POST /auth/login` and `POST /auth/register`, configurable FastAPI base URL (`API Connection Settings`), and an offline shortcut directly into Evaluation Studio without needing a live backend.
2. **Ops Copilot (`scripts/ui/pages_copilot.py`, `scripts/ui/components.py`):**
   - Segmented mode switch between **Adaptive (Auto)** (sends only `question`, `adaptive=True`, `top_k=5`) and **Manual Strategy** (exposes search mode, `top_k`, Rerank, HyDE, CRAG, and Self-RAG toggles).
   - **Execution Stepper (`render_execution_stepper`):** Displays a vertical trace timeline from `ResponseMetadata` (cache hit, intent route, Adaptive Planner strategy + reasoning, Attempt-2 recovery, Evidence Inspection verdict/score, CRAG web status, Self-RAG iterations).
   - **Answer & Evidence Inspector:** Cleanly unwraps JSON-formatted LLM responses (`_extract_clean_answer()`), displays normalized source citations, retrieved chunk previews with scores, and SQL result tables.
   - **Inline SQL Approval Gate (`render_inline_sql_gate`):** When `pending_sql` is returned, pauses inline with the generated SQL, explanation, and **Approve & Execute** / **Reject** buttons wired to `POST /query/sql/execute`.
3. **Evaluation Studio (`scripts/ui/pages_eval.py`):** Loads saved `eval/results/*.json` runs from disk, displays side-by-side RAGAS quality cards and efficiency delta cards, Plotly comparison charts, Adaptive Planner distribution breakdowns, and a filterable per-question drill-down table.
4. **SQL Governance (`scripts/ui/pages_governance.py`):** Dedicated queue for any active `pending_sql` review plus a session audit trail table recording timestamp, approve/reject decision, row count, question, and `query_id`.
5. **System Health & Cache (`scripts/ui/pages_system.py`):** Triggers live `GET /admin/health` dependency cards, displays admin-only 5-tier cache metrics (`GET /admin/cache/stats`), provides a confirmation dialog (`@st.dialog`) for `POST /admin/cache/clear`, and allows updating the target FastAPI base URL.

---

## 13. Technology Stack

All versions below are verified against `requirements.txt` and installed `.venv` metadata (`Python 3.12.10`).

| Category | Technology | Verified Version | Specific Role in This Project |
|---|---|---|---|
| **Backend** | FastAPI | `0.136.1` | REST API routing (`/auth/*`, `/query`, `/query/sql/execute`, `/admin/*`) and Pydantic request/response validation. |
| **Backend** | Uvicorn | `0.47.0` | ASGI HTTP server running `app.main:app`. |
| **Backend** | Pydantic / pydantic-settings | `2.13.4` / `2.14.1` | Typed models (`QueryRequest`, `ChatResponse`, `ResponseMetadata`, `CRAGEvaluation`, `ReflectionResult`) and `.env` configuration loading. |
| **Orchestration** | LangGraph | `1.2.0` | `StateGraph` DAG coordinating RAG, SQL, and Hybrid branches with `interrupt()` / `Command(resume=...)`. |
| **Orchestration** | langgraph-checkpoint-postgres | `3.1.0` | Persists paused `GraphState` snapshots in PostgreSQL for HITL SQL approval. |
| **LLMs & Embeddings** | google-genai | `2.34.0` | Google Gemini text/JSON generation (intent, planner, grader, answer, reflection, SQL) and `gemini-embedding-001` (`1536`-dim) embeddings. |
| **LLMs & Embeddings** | Tenacity | `9.1.4` | Exponential backoff + Gemini `retryDelay` retries (8 attempts LLM, 4 attempts embedding). |
| **Retrieval** | Qdrant Client | `1.20.0` | Dense cosine vector search, chunk upserts, and corpus scrolling against Qdrant Cloud. |
| **Retrieval** | scikit-learn | `1.8.0` | `TfidfVectorizer` and cosine similarity for Sparse and Hybrid RRF search. |
| **Retrieval** | sentence-transformers | `5.5.0` | Local Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`). |
| **Retrieval** | voyageai | `0.3.7` | Optional API reranking backend (`rerank-2.5`) when `RERANKER_BACKEND=voyage`. |
| **Retrieval** | tavily-python | `0.7.24` | Live web search fallback inside CRAG (`search_depth="basic"`). |
| **Retrieval (Offline)** | Docling | `2.94.0` | Multi-format document parsing (`.pdf`, `.docx`, `.html`, `.txt`) and `HybridChunker` during offline `scripts/seed_db.py`. |
| **Databases & Storage** | PostgreSQL (`psycopg` + `psycopg2-binary`) | `3.3.4` (`psycopg-binary` `3.3.4`) / `2.9.12` | User auth table, 7 Kubernetes operational tables, and LangGraph checkpoint storage. |
| **Security** | PyJWT & bcrypt | `2.12.1` / `5.0.0` | HS256 JWT authentication and salted password hashing (`rounds=12`). |
| **Security** | llm-guard | `0.3.16` | ML-based prompt injection, toxicity, banned-topic, and Sensitive PII scanners (with regex fallback). |
| **Security** | tiktoken | `0.13.0` | `cl100k_base` token counting for daily token budgets and input restructuring. |
| **Caching** | upstash-redis | `1.7.0` | Serverless Redis for 5 query/embedding cache tiers, rate limiting, and daily token budgets. |
| **Evaluation** | RAGAS & langchain-openai | `0.3.1` / `1.2.1` | Offline RAG quality evaluation (`faithfulness`, `context_precision`, `context_recall`, `answer_relevancy`) using Groq OpenAI-compatible judge API. |
| **Observability** | LangSmith & Loguru | `0.8.5` / `0.7.3` | Distributed trace capture (`@traceable`) and structured backend/ingestion logging. |
| **Frontend** | Streamlit, Plotly, Pandas | `1.57.0` / `6.7.0` / `3.0.3` | 4-page Crisp Light operator console, benchmark charts, and data tables. |

---

## 14. Engineering Challenges and Design Decisions

Each challenge below was encountered during development and verified in Git history (`a06d768` → `b90c4db`), source code, or benchmark logs:

1. **HyDE Silently Blocking Hybrid and Sparse Retrieval (`app/services/rag_service.py`):**
   - *Problem & Cause:* An earlier `if enable_hyde: ... elif search_mode == "hybrid":` branch skipped `hybrid_search()` whenever HyDE was enabled, reducing recall on technical queries.
   - *Fix:* Nested `if search_mode == "hybrid"` / `elif search_mode == "sparse"` inside `if enable_hyde:` and fused all deduplicated candidates via `fuse_rrf()` without pre-slicing before `Reranker().rerank()`.
   - *Measured Effect:* Eliminated candidate truncation on fused HyDE+Hybrid runs (part of the `45b2ccf` refactor; not isolated in a standalone ablation JSON).

2. **Per-Request Model Reloading and TF-IDF Rebuilding (`reranking.py`, `vector_store.py`):**
   - *Problem & Cause:* Early runs (`20261130T114746Z_adaptive.json`) instantiated `CrossEncoder` and scrolled Qdrant to fit `TfidfVectorizer` repeatedly, inflating CPU time (`12.3s/query`) and latency (`23.6s/query`).
   - *Fix:* Added thread-safe process-level caches (`_LOCAL_MODEL_CACHE`, `_VOYAGE_CLIENT_CACHE`, `_SPARSE_INDEX_CACHE`) with automatic sparse-cache invalidation inside `upsert_chunks()`.
   - *Measured Effect:* Contributed to cutting Adaptive average CPU time from `12,310.99 ms` (`20261130`) to `9,260.08 ms` (`20261205`) and average latency from `23,616.88 ms` to `13,404.24 ms`.

3. **Duplicate Work in Recovery and CRAG Grading (`rag_service.py`, `crag.py`):**
   - *Problem & Cause:* Running a full retrieval pass in Attempt 2 repeated Hybrid/Sparse work already done in Attempt 1, and calling `crag_pipeline()` without passing the prior grade duplicated `grade_chunks()` LLM calls.
   - *Fix:* Implemented `_execute_recovery_delta()` to run only missing retrievers and fuse with Attempt 1 chunks, and added `evaluation: CRAGEvaluation | None = None` to `crag_pipeline()` so Adaptive escalation incurs 0 extra grading calls.
   - *Measured Effect:* Helped lower Adaptive average LLM calls from `4.74` (`20261130`) to `4.03` (`20261205`) vs. `6.39` for static `all`.

4. **Expensive 3-Hypothesis HyDE in Adaptive Mode (`rag_service.py`, `hyde.py`):**
   - *Problem & Cause:* Static HyDE used `settings.hyde_num_hypotheses = 3`, adding 3 LLM calls and 4 Qdrant searches whenever triggered.
   - *Fix:* Parameterized `HyDERetriever(num_hypotheses=...)` so Adaptive mode passes `hyde_num_hypotheses=1` while static `--profile all` retains `3`.
   - *Measured Effect:* On the `hyde` category (`n=5`), Adaptive reduced average LLM calls from `6.40` to `4.00` (`-37.5%`) and latency from `35.7s` to `13.9s` (`-61.0%`) while improving Context Recall (`0.22 → 0.89`).

5. **Vague Queries Triggering Irrelevant Web Searches (`rag_service.py`):**
   - *Problem & Cause:* Ultra-short queries (e.g., *"explain"*, *"what is wrong"*) produced low local relevance scores and triggered Tavily web searches for generic dictionary definitions.
   - *Fix:* Allowed the Planner to emit a Kubernetes-grounded `search_query` strictly when `enable_self_reflective=True and not enable_crag`, and suppressed automatic CRAG escalation on `is_vague_local_only` queries so Self-RAG refines answers within internal docs.
   - *Measured Effect:* On the `self_rag` category (`n=4`), Faithfulness rose from `0.80` (`all`) to `1.00` (`adaptive`) and Answer Relevancy rose from `0.49` to `0.55`.

6. **Telemetry Loss Under LangSmith `@traceable` (`rag_service.py`):**
   - *Problem & Cause:* LangSmith's `@traceable` copies/isolates Python `contextvars` across spans, which caused metadata set inside `_retrieve()` to vanish before `_generate()` ran.
   - *Fix:* Stored per-request telemetry in `threading.local()` (`_telemetry_local`), preserving all Adaptive fields across LangGraph nodes on the same worker thread.

7. **Cloud Free-Tier Deployment Memory Constraints (Render 512 MB OOM Audit):**
   - *Problem & Cause:* Deploying on Render Free (512 MB RAM) failed with `Out of memory (used over 512Mi)` and `Port scan timeout` because `content_moderation.py` eagerly imports `llm_guard` at module load, pulling in PyTorch/Transformers/SpaCy before Uvicorn binds to `$PORT`.
   - *Audit Findings:* Blocking `llm-guard`, `torch`, `sentence-transformers`, `docling`, `ragas`, and `streamlit` reduced measured startup RSS to `259.9 MB` (`315.2 MB` with `voyageai`), proving a lean deployment is feasible under 512 MB only by accepting regex-only security and Voyage/un-reranked fallback, whereas full local ML models require >=2 GB RAM (e.g., Hugging Face Spaces 16 GB free tier or paid 2 GB instances). Also discovered that `requirements.txt` lacked `psycopg-binary` for Linux `PostgresSaver` and that `VANNA_MODEL` must be explicitly overridden from its `"gpt-4o"` default to a Gemini model for SQL queries to work.

---

## 15. Limitations and Future Improvements

### Current Implementation Limitations
- **Single-pass branch orchestration:** The LangGraph workflow routes once (`rag`, `sql`, or `hybrid`) and does not support multi-step query decomposition, multiple dependent SQL queries, or iterative re-retrieval inside Self-RAG (Self-RAG reuses prefetched chunks only).
- **SQL security depth:** `is_select_only()` is regex/keyword-based rather than AST-parsed; `public.users` is visible in `_build_schema_context()`; no PostgreSQL statement timeout, `LIMIT` enforcement, or dedicated read-only DB role is configured.
- **Response format quirk:** `HARDENED_SYSTEM_PROMPT` instructs the LLM to return JSON, while `_generate()` calls plain `generate()` (not `generate_with_json()`) and places raw text in `ChatResponse.answer` without server-side parsing (relying on Streamlit's `_extract_clean_answer()` to unwrap JSON for display).
- **Token budget gaps:** `consume_budget()` charges estimated tokens rather than actual Gemini usage and is not called on resumed `/query/sql/execute` completions.
- **Redis cache clear incomplete:** `POST /admin/cache/clear` clears in-memory entries and stats but does not delete Upstash Redis keys.
- **Redis hard dependency for middleware:** Rate limiting and token budgeting raise errors if Upstash Redis is unavailable (no memory fallback).
- **Health endpoint side effect:** `GET /admin/health` runs a live `search_web("health check")` against Tavily.

### Evaluation Limitations
- **SQL and Hybrid paths are unevaluated:** `eval/run_ragas.py --mode api` is unimplemented (`sys.exit(1)`), so all 9 SQL/Hybrid golden questions were skipped.
- **No intermediate profile ablations saved:** Only `all` and `adaptive` JSON runs exist in `eval/results/`.
- **Judge NaN cells & keyword ground truth:** `6–7` of `124` RAGAS cells were unscored (`NaN`); `context_recall` uses comma-joined keywords rather than full reference answers; `source_overlap` suffers from flattened filename prefix mismatches.
- **No automated test suite:** No `tests/` directory (unit or integration tests) exists in the repository.

### Deployment Limitations
- Full security (`llm-guard`) + local reranking (`CrossEncoder`) requires >=2 GB RAM and exceeds 512 MB free cloud tiers.
- Synchronous `PostgresSaver` connection at module import time (`app/core/graph.py` line 482) can delay cold starts or silently degrade to `MemorySaver` if `DATABASE_URL` is slow or `psycopg-binary` is missing.
- `scripts/serve.py` hardcodes port `8000` (cloud hosts like Render require `uvicorn app.main:app --host 0.0.0.0 --port $PORT`).

### Implemented but Unused Code in Repository
- `app/security/output_validator.py` (`validate_with_retry`): never imported or called anywhere.
- `app/services/doc_cache_service.py` and `app/storage/*` (`StorageBackend`, `LocalStorage`): unused legacy modules outside the request and ingestion paths.
- Unused `GraphState` keys (`hypotheses`, `reranked_chunks`, `crag_evaluation`, `web_results`, `raw_answer`, `reflection`, `sql_cache_hit`, `cache_hits`) and unused `app/config.py` legacy defaults (`openai_api_key`, `llm_provider`).

### Potential Future Improvements (Planned / Not Yet Implemented)
1. Implement `ApiInvoker` (`--mode api`) in `eval/invokers.py` with automated SQL/Hybrid approval testing and run full profile ablations (`naive` through `adaptive`).
2. Replace `is_select_only()` with an AST SQL parser (`sqlglot`), exclude `users` from `_build_schema_context()`, enforce `LIMIT` + statement timeouts, and connect SQL execution via a read-only PostgreSQL role.
3. Add a `pytest` unit/integration suite covering auth, rate limits, Adaptive Planner fallbacks, SQL validation, and HITL interrupt/resume.
4. Make `content_moderation.py` lazy-load `llm_guard`, decouple `build_graph()` initialization into FastAPI lifespan startup, and add a lean `requirements-render.txt` or Docker setup for >=2 GB RAM hosting.
5. Support multi-step query planning/decomposition for complex questions requiring multiple independent retrievals or dependent SQL queries.

---

## 16. Conclusion

This project demonstrates how to combine unstructured Kubernetes documentation retrieval and governed operational SQL querying inside a single stateful LangGraph system—and, more importantly, proves through controlled benchmarking that **Evidence-Based Adaptive Retrieval** meaningfully outperforms a static all-features-on pipeline in efficiency without sacrificing grounded answer quality.

Across 31 matched RAG and web-fallback benchmark questions on identical infrastructure, Adaptive RAG reduced average latency by **59.7%** (`33.2s → 13.4s`), CPU time by **35.2%** (`14.3s → 9.3s`), LLM calls by **36.9%** (`6.39 → 4.03`), token consumption by **23.2%** (`7,043 → 5,410`), and CRAG invocations by **61.3%** (`31 → 12`), while increasing Faithfulness (`0.872 → 0.931`) and Context Recall (`0.716 → 0.728`) with zero forbidden-keyword violations. At the same time, the engineering audit surfaced concrete areas for hardening—including end-to-end SQL/Hybrid automated evaluation, SQL AST/role isolation, lazy ML model imports for constrained cloud tiers, and an automated test suite—providing a clear roadmap from working prototype to production readiness.

---

## 17. Implementation Reference Index

| System Area / Feature | Primary Source File(s) | Key Classes, Functions & Symbols |
|---|---|---|
| FastAPI Application Entry | `app/main.py`, `scripts/serve.py` | `app`, `include_router` (`admin`, `auth`, `query`) |
| Configuration & LangSmith Export | `app/config.py` | `Settings`, `settings` |
| Data Models & Regex Input Guard | `app/models.py` | `QueryRequest.validate_question_content()`, `ChatResponse`, `ResponseMetadata`, `PendingSQLBlock`, `RetrievedChunk`, `CRAGEvaluation`, `ReflectionResult` |
| Auth Endpoints & JWT / bcrypt | `app/api/auth.py`, `app/middleware/auth.py` | `register()`, `login()`, `hash_password()`, `verify_password()`, `create_access_token()`, `get_current_user()`, `require_admin()` |
| Query & SQL Resume Endpoints | `app/api/query.py` | `query()`, `execute_sql()`, `_estimate_tokens()`, `SqlExecuteRequest` |
| Health & Cache Admin Endpoints | `app/api/admin.py` | `health_check()`, `_ping_postgres()`, `_ping_qdrant()`, `_ping_redis()`, `_ping_gemini()`, `_ping_tavily()`, `cache_stats()`, `cache_clear()` |
| LangGraph Workflow & State | `app/core/graph.py`, `app/core/state.py` | `GraphState`, `build_graph()`, `_get_checkpointer()`, `route_intent()`, `check_rag_cache()`, `retrieve_rag()`, `generate_sql_node()`, `validate_sql_node()`, `request_sql_approval()`, `execute_sql()`, `generate_answer()`, `_generate_hybrid_answer()`, `finalize()` |
| Intent Classification | `app/services/router_service.py` | `classify_intent()`, `_looks_like_document_question()`, `_INTENT_SYSTEM_PROMPT` |
| Adaptive RAG Planner & Retrieval | `app/services/rag_service.py` | `plan_initial_retrieval()`, `_select_recovery_config()`, `_execute_local_retrieval()`, `_execute_recovery_delta()`, `_retrieve()`, `_generate()`, `retrieve_documents()`, `generate_rag_response()`, `get_cache_context()`, `_set_telemetry()`, `_get_telemetry()`, `run_rag_with_trace()` |
| Dense, Sparse & Hybrid Vector Store | `app/services/vector_store.py`, `app/services/sparse_vector_service.py` | `ensure_collection()`, `upsert_chunks()`, `search()`, `_get_sparse_index()`, `invalidate_sparse_index_cache()`, `sparse_search()`, `hybrid_search()`, `SparseVectorIndex`, `fuse_rrf()` |
| HyDE Retrieval | `app/services/hyde.py` | `HyDERetriever.retrieve()` |
| Cross-Encoder & Voyage Reranking | `app/services/reranking.py` | `Reranker.rerank()`, `_load_local_model()`, `_load_voyage_client()`, `_rerank_local()`, `_rerank_voyage()`, `clear_reranker_cache()` |
| Evidence Grading & CRAG Web Fallback | `app/services/crag.py`, `app/services/web_search.py` | `grade_chunks()`, `classify_evidence()`, `should_trigger_web_search()`, `crag_pipeline()`, `search_web()` |
| Self-RAG Reflection | `app/services/self_reflective.py` | `reflect_on_answer()`, `should_regenerate()` |
| Governed Text-to-SQL | `app/services/sql_service.py` | `SQLService._build_schema_context()`, `generate_sql()`, `execute_sql()`, `is_select_only()`, `_serialize_row()` |
| Gemini LLM & Embedding Clients | `app/services/llm_service.py`, `app/services/embedding_service.py` | `generate()`, `generate_with_json()`, `_generate()`, `_pace_llm_request()`, `reset_llm_metrics()`, `get_llm_metrics()`, `embed_texts()`, `_embed_batch()` |
| 5-Tier Redis + Memory Cache | `app/services/query_cache_service.py` | `QueryCacheService` (`get/set_intent`, `get/set_rag_answer`, `get/set_sql_generation`, `get/set_sql_result`, `get/set_embedding`, `stats()`, `clear()`) |
| Security Guardrails | `app/middleware/rate_limiter.py`, `app/security/*` | `is_allowed_user()`, `is_allowed_ip()`, `check_budget()`, `consume_budget()`, `restructure_input()`, `check_input_safe()`, `moderate_and_redact()`, `redact_pii()`, `build_spotlighted_context()`, `build_system_prompt()` |
| Offline Ingestion & DB Seeding | `scripts/seed_db.py`, `app/services/document_processor.py`, `seed/migrations/*.sql` | `main()`, `seed_docs()`, `run_migrations()`, `seed_users()`, `DocumentProcessor.process_document()` |
| Evaluation Harness | `eval/run_ragas.py`, `eval/profiles.py`, `eval/invokers.py`, `eval/ragas_adapter.py`, `eval/post_checks.py`, `eval/reporting.py` | `PROFILES`, `ServiceInvoker`, `GroqRagasChatModel`, `run()`, `forbidden_keywords_check()`, `source_overlap()`, `aggregate()`, `print_table()` |
| Streamlit Frontend | `scripts/streamlit_app.py`, `scripts/ui/*.py` | `submit_query()`, `execute_sql()`, `render_copilot_page()`, `render_execution_stepper()`, `render_inline_sql_gate()`, `_extract_clean_answer()`, `render_eval_page()`, `render_governance_page()`, `render_system_page()` |
