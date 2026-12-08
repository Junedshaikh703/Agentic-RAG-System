"""Design system, tokens, typography, and low-level HTML primitives (Crisp Light theme)."""

from __future__ import annotations

import html
import streamlit as st

# Single configurable product identity — update here anytime to rebrand the entire UI.
APP_TITLE = "KubeOps Intelligence"
APP_TAGLINE = "Enterprise Kubernetes Operations & Adaptive Agentic RAG"
APP_SHORT_MARK = "KO"

# Color tokens (Crisp Light — Linear / Vercel / Stripe Docs aesthetic)
COLORS = {
    "bg_canvas": "#F8FAFC",
    "bg_surface": "#FFFFFF",
    "bg_subtle": "#F1F5F9",
    "border": "#E2E8F0",
    "border_strong": "#CBD5E1",
    "ink_primary": "#0F172A",
    "ink_secondary": "#475569",
    "ink_muted": "#64748B",
    "accent": "#2563EB",
    "accent_hover": "#1D4ED8",
    "accent_soft": "#EFF6FF",
    "accent_border": "#BFDBFE",
    "emerald_fg": "#047857",
    "emerald_bg": "#ECFDF5",
    "emerald_border": "#A7F3D0",
    "amber_fg": "#B45309",
    "amber_bg": "#FFFBEB",
    "amber_border": "#FDE68A",
    "rose_fg": "#BE123C",
    "rose_bg": "#FFF1F2",
    "rose_border": "#FECDD3",
    "slate_fg": "#334155",
    "slate_bg": "#F1F5F9",
    "slate_border": "#CBD5E1",
}

_TONE_MAP: dict[str, tuple[str, str, str]] = {
    "accent": (COLORS["accent_bg"] if "accent_bg" in COLORS else COLORS["accent_soft"], COLORS["accent"], COLORS["accent_border"]),
    "success": (COLORS["emerald_bg"], COLORS["emerald_fg"], COLORS["emerald_border"]),
    "warning": (COLORS["amber_bg"], COLORS["amber_fg"], COLORS["amber_border"]),
    "danger": (COLORS["rose_bg"], COLORS["rose_fg"], COLORS["rose_border"]),
    "neutral": (COLORS["slate_bg"], COLORS["slate_fg"], COLORS["slate_border"]),
}


def inject_theme() -> None:
    """Inject Crisp Light typography, spacing, hairline surfaces, and component CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

        :root {
            --bg-canvas: #F8FAFC;
            --bg-surface: #FFFFFF;
            --bg-subtle: #F1F5F9;
            --border-hairline: #E2E8F0;
            --border-strong: #CBD5E1;
            --ink-primary: #0F172A;
            --ink-secondary: #475569;
            --ink-muted: #64748B;
            --accent: #2563EB;
            --accent-soft: #EFF6FF;
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            color: var(--ink-primary);
            background-color: var(--bg-canvas);
            -webkit-font-smoothing: antialiased;
        }

        code, pre, .mono, [data-testid="stMetricValue"] {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
            font-variant-numeric: tabular-nums;
        }

        /* Hide default Streamlit rainbow bar & footer clutter */
        [data-testid="stDecoration"] { display: none !important; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }

        /* Tighter, intentional page padding */
        .block-container {
            padding-top: 1.75rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
            max-width: 1440px;
        }

        /* Sidebar rail polish */
        [data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid var(--border-hairline) !important;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.25rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }

        /* Headings */
        h1, h2, h3 {
            color: var(--ink-primary) !important;
            letter-spacing: -0.025em !important;
            font-weight: 600 !important;
        }

        /* Elevated flat white cards with 1px hairline border */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline) !important;
            border-radius: 10px !important;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        }

        /* Metric cards: crisp tabular monospace values */
        [data-testid="stMetric"] {
            background-color: var(--bg-surface);
            border: 1px solid var(--border-hairline);
            border-radius: 10px;
            padding: 0.85rem 1rem;
            box-shadow: 0 1px 2px rgba(15, 23, 42, 0.02);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.72rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--ink-muted) !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.35rem !important;
            font-weight: 600 !important;
            color: var(--ink-primary) !important;
        }
        [data-testid="stMetricDelta"] {
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.75rem !important;
        }

        /* Inputs & textareas */
        .stTextArea textarea, .stTextInput input {
            background-color: #FFFFFF !important;
            border: 1px solid var(--border-strong) !important;
            border-radius: 8px !important;
            color: var(--ink-primary) !important;
            font-size: 0.92rem !important;
        }
        .stTextArea textarea:focus, .stTextInput input:focus {
            border-color: var(--accent) !important;
            box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
        }

        /* Buttons */
        .stButton > button {
            border-radius: 8px !important;
            font-weight: 500 !important;
            font-size: 0.85rem !important;
            border: 1px solid var(--border-strong) !important;
            transition: all 0.15s ease;
        }
        .stButton > button[kind="primary"] {
            background-color: var(--accent) !important;
            border-color: var(--accent) !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
        }
        .stButton > button[kind="secondary"] {
            background-color: #FFFFFF !important;
            color: var(--ink-primary) !important;
        }
        .stButton > button[kind="secondary"]:hover {
            background-color: var(--bg-subtle) !important;
            border-color: #94A3B8 !important;
        }

        /* Expanders */
        [data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid var(--border-hairline) !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary {
            font-weight: 500 !important;
            font-size: 0.86rem !important;
            color: var(--ink-primary) !important;
        }

        /* Tabs inside drill-downs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.25rem;
            border-bottom: 1px solid var(--border-hairline);
        }
        .stTabs [data-baseweb="tab"] {
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            color: var(--ink-secondary) !important;
            padding: 0.5rem 0.9rem !important;
        }
        .stTabs [aria-selected="true"] {
            color: var(--accent) !important;
            font-weight: 600 !important;
        }

        /* Custom Brand Header in Sidebar */
        .ko-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 4px 2px 12px 2px;
            border-bottom: 1px solid var(--border-hairline);
            margin-bottom: 10px;
        }
        .ko-brand-mark {
            width: 30px;
            height: 30px;
            border-radius: 7px;
            background: #0F172A;
            color: #FFFFFF;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.78rem;
            font-weight: 600;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            letter-spacing: -0.03em;
            flex-shrink: 0;
        }
        .ko-brand-name {
            font-size: 0.92rem;
            font-weight: 600;
            color: #0F172A;
            line-height: 1.2;
        }
        .ko-brand-sub {
            font-size: 0.7rem;
            color: #64748B;
            line-height: 1.2;
        }

        /* Page Header Strip */
        .ko-page-header {
            display: flex;
            align-items: flex-end;
            justify-content: space-between;
            gap: 16px;
            padding-bottom: 14px;
            margin-bottom: 18px;
            border-bottom: 1px solid var(--border-hairline);
        }
        .ko-page-title {
            font-size: 1.45rem;
            font-weight: 600;
            letter-spacing: -0.025em;
            color: #0F172A;
            margin: 0;
            line-height: 1.2;
        }
        .ko-page-desc {
            font-size: 0.86rem;
            color: #64748B;
            margin: 4px 0 0 0;
        }

        /* Inline badge flex strip */
        .ko-pill-row {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 6px;
        }
        .ko-pill {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            padding: 2px 9px;
            border-radius: 6px;
            font-size: 0.73rem;
            font-weight: 500;
            line-height: 1.5;
            white-space: nowrap;
            border: 1px solid transparent;
        }
        .ko-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }

        /* Section kicker label */
        .ko-kicker {
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #64748B;
            margin: 0 0 8px 0;
        }

        /* Answer prose readability */
        .ko-answer-prose {
            font-size: 0.94rem;
            line-height: 1.65;
            color: #0F172A;
            max-width: 78ch;
        }

        /* Execution Stepper Timeline */
        .ko-stepper {
            display: flex;
            flex-direction: column;
            gap: 0;
            margin-top: 4px;
        }
        .ko-step {
            display: flex;
            gap: 12px;
            position: relative;
            padding-bottom: 14px;
        }
        .ko-step:last-child {
            padding-bottom: 0;
        }
        .ko-step-rail {
            display: flex;
            flex-direction: column;
            align-items: center;
            width: 16px;
            flex-shrink: 0;
        }
        .ko-step-node {
            width: 10px;
            height: 10px;
            border-radius: 50%;
            margin-top: 4px;
            border: 2px solid #FFFFFF;
            box-shadow: 0 0 0 1px #CBD5E1;
            z-index: 1;
        }
        .ko-step-line {
            width: 1px;
            flex: 1;
            background: #E2E8F0;
            margin-top: 3px;
        }
        .ko-step:last-child .ko-step-line {
            display: none;
        }
        .ko-step-body {
            flex: 1;
            min-width: 0;
        }
        .ko-step-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .ko-step-title {
            font-size: 0.82rem;
            font-weight: 600;
            color: #0F172A;
        }
        .ko-step-detail {
            font-size: 0.77rem;
            color: #475569;
            margin-top: 2px;
            line-height: 1.45;
        }

        /* Evidence Chunk Row */
        .ko-source-card {
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 10px 12px;
            margin-bottom: 8px;
            background: #FFFFFF;
        }
        .ko-source-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 4px;
        }
        .ko-source-path {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.74rem;
            font-weight: 500;
            color: #0F172A;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .ko-source-score {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            color: #475569;
            flex-shrink: 0;
        }
        .ko-source-excerpt {
            font-size: 0.78rem;
            color: #475569;
            line-height: 1.5;
            margin-top: 4px;
        }

        /* Compact inline KPI strip */
        .ko-stat-strip {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
            gap: 8px;
            margin: 10px 0 14px 0;
        }
        .ko-stat-cell {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 8px 10px;
        }
        .ko-stat-label {
            font-size: 0.67rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
        }
        .ko-stat-val {
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.88rem;
            font-weight: 600;
            color: #0F172A;
            margin-top: 2px;
        }

        /* Service health tile */
        .ko-service-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 14px 16px;
            display: flex;
            align-items: center;
            justify-content: space-between;
        }
        .ko-service-name {
            font-size: 0.88rem;
            font-weight: 600;
            color: #0F172A;
        }
        .ko-service-role {
            font-size: 0.74rem;
            color: #64748B;
            margin-top: 2px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def pill(label: str, tone: str = "neutral", dot: bool = False, mono: bool = False) -> str:
    """Render an inline semantic pill tag (safe HTML-escaped)."""
    bg, fg, border = _TONE_MAP.get(tone, _TONE_MAP["neutral"])
    dot_html = f'<span class="ko-dot" style="background:{fg};"></span>' if dot else ""
    font_cls = " mono" if mono else ""
    return (
        f'<span class="ko-pill{font_cls}" '
        f'style="background:{bg};color:{fg};border-color:{border};">'
        f"{dot_html}{html.escape(label)}</span>"
    )


def pill_row(pills: list[str]) -> str:
    """Wrap multiple pills in a horizontal flex container."""
    return f'<div class="ko-pill-row">{"".join(pills)}</div>'


def page_header(title: str, description: str, right_html: str = "") -> None:
    """Render a consistent enterprise page header with optional right-aligned status pills."""
    st.markdown(
        f"""
        <div class="ko-page-header">
            <div>
                <h1 class="ko-page-title">{html.escape(title)}</h1>
                <p class="ko-page-desc">{html.escape(description)}</p>
            </div>
            <div>{right_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kicker(text: str) -> None:
    """Render a small uppercase section label."""
    st.markdown(f'<p class="ko-kicker">{html.escape(text)}</p>', unsafe_allow_html=True)


def normalize_source_label(raw_source: str) -> tuple[str, bool]:
    """Normalize corpus paths (true_data/concepts__workloads__pods.html -> concepts / workloads / pods.html).

    Returns (display_label, is_web).
    """
    src = (raw_source or "").strip()
    if src.startswith("http://") or src.startswith("https://"):
        cleaned = src.replace("https://", "").replace("http://", "").rstrip("/")
        return (cleaned[:64] + ("…" if len(cleaned) > 64 else "")), True
    cleaned = src.replace("\\", "/")
    if cleaned.startswith("true_data/"):
        cleaned = cleaned[len("true_data/") :]
    cleaned = cleaned.replace("__", " / ")
    return cleaned or "unknown", False
