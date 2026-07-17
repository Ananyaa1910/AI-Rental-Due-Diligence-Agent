# app.py — Streamlit UI for PakkaGhar (§7.10, §7.11, §7.12)
#
# No FastAPI, no separate backend (guardrail #10). Streamlit calls the
# compiled LangGraph app directly, in-process.

from __future__ import annotations

import sqlite3
import uuid
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import config
from graph import build_graph

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PakkaGhar — Rental Due-Diligence Agent",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS for premium look
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    }

    .main-header h1 {
        color: #e2e8f0;
        font-weight: 700;
        font-size: 2rem;
        margin-bottom: 0.3rem;
    }

    .main-header p {
        color: #94a3b8;
        font-size: 1rem;
        margin: 0;
    }

    .verdict-card {
        background: linear-gradient(145deg, #f8fafc, #f1f5f9);
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }

    .flag-high {
        border-left: 4px solid #ef4444;
        background: linear-gradient(90deg, #fef2f2, #fff);
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }

    .flag-medium {
        border-left: 4px solid #f59e0b;
        background: linear-gradient(90deg, #fffbeb, #fff);
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }

    .flag-low {
        border-left: 4px solid #3b82f6;
        background: linear-gradient(90deg, #eff6ff, #fff);
        padding: 0.8rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }

    .trace-step {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }

    .stats-box {
        background: linear-gradient(135deg, #1e293b, #334155);
        color: #e2e8f0;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        text-align: center;
    }

    .stats-box .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #60a5fa;
    }

    .stats-box .stat-label {
        font-size: 0.8rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    .hitl-card {
        background: linear-gradient(135deg, #fef3c7, #fde68a);
        border: 2px solid #f59e0b;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }

    .sample-query {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 8px;
        padding: 0.6rem 1rem;
        margin: 0.3rem 0;
        cursor: pointer;
        transition: all 0.2s;
        font-size: 0.85rem;
    }

    .sample-query:hover {
        background: #e2e8f0;
        border-color: #94a3b8;
    }

    div[data-testid="stExpander"] {
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
def _init_session():
    if "thread_id" not in st.session_state:
        st.session_state.thread_id = str(uuid.uuid4())
    if "graph_result" not in st.session_state:
        st.session_state.graph_result = None
    if "pending_interrupt" not in st.session_state:
        st.session_state.pending_interrupt = None
    if "query_submitted" not in st.session_state:
        st.session_state.query_submitted = False
    if "current_query" not in st.session_state:
        st.session_state.current_query = ""


_init_session()


# ---------------------------------------------------------------------------
# Graph singleton (cached for the session)
# ---------------------------------------------------------------------------
@st.cache_resource
def _get_graph():
    """Compile the LangGraph app with a SqliteSaver checkpointer."""
    graph = build_graph()
    conn = sqlite3.connect(config.CHECKPOINT_DB_PATH, check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🏠 PakkaGhar</h1>
    <p>AI-powered rental due-diligence for Indian real estate — paste a listing or agreement, ask a question</p>
</div>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar — sample queries + info
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📋 Try a Sample Query")
    st.caption("Click any example to load it into the input")

    samples = [
        ("💬 General knowledge", "Is a 3-year lock-in normal for a rental in India?"),
        ("🔍 Verify a listing", (
            "2BHK in Whitefield, Bangalore. Rent: ₹25,000/month. "
            "Deposit: ₹1,00,000. Lock-in: 11 months. "
            "Through broker: Rajesh Properties."
        )),
        ("🚩 Stacking flags", (
            "3BHK in Andheri East, Mumbai. Rent ₹45,000/month. "
            "Deposit: ₹4,50,000 (10 months deposit). Lock-in period: 2 years. "
            "Builder: Sunshine Heights, Maharashtra. Broker: QuickDeal Realty. "
            "Agreement says tenant responsible for all maintenance and repairs "
            "including structural repairs. No mention of notice period."
        )),
        ("📄 Explain a clause", (
            'My agreement says: "The tenant shall not terminate this agreement '
            'before the expiry of the lock-in period of 24 months. In case of '
            'early termination, the entire security deposit shall be forfeited '
            'and the tenant shall pay a penalty equal to 2 months rent." '
            "What does this mean and is this normal?"
        )),
    ]

    for label, query_text in samples:
        if st.button(label, key=f"sample_{label}", use_container_width=True):
            st.session_state.current_query = query_text

    st.divider()
    st.markdown("### ℹ️ About")
    st.caption(
        "PakkaGhar is a **pre-signing due-diligence copilot** — it evaluates "
        "a specific listing you already have, not a property search tool.\n\n"
        "A sufficiently motivated user could paste a listing into a general chat "
        "assistant and ask similar questions. This system's value is doing it "
        "*consistently*, with cost control, and as a deployed product."
    )
    st.caption("⚖️ Not legal advice. Flags patterns worth a human/lawyer's attention.")

    st.divider()
    st.markdown("### ⚙️ Config")
    st.caption(f"Model: `{config.GEMINI_MODEL}`")
    st.caption(f"Max iterations: `{config.MAX_ITERATIONS}`")
    st.caption(f"Deposit flag threshold: `{config.DEPOSIT_RATIO_FLAG_THRESHOLD}x`")
    st.caption(f"Lock-in flag threshold: `{config.LOCKIN_MONTHS_FLAG_THRESHOLD} months`")


# ---------------------------------------------------------------------------
# Main input
# ---------------------------------------------------------------------------
query = st.text_area(
    "Paste a listing, agreement clause, or ask a question:",
    value=st.session_state.current_query,
    height=150,
    placeholder="e.g. '2BHK in Koramangala, Bangalore. Rent ₹30,000/month. Deposit ₹1,80,000...'",
    key="query_input",
)

col_submit, col_new = st.columns([1, 4])
with col_submit:
    submitted = st.button("🔍 Investigate", type="primary", use_container_width=True)
with col_new:
    if st.button("🔄 New Query", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.graph_result = None
        st.session_state.pending_interrupt = None
        st.session_state.query_submitted = False
        st.session_state.current_query = ""
        st.rerun()


# ---------------------------------------------------------------------------
# Run the graph
# ---------------------------------------------------------------------------
def _run_investigation(query_text: str):
    """Run the LangGraph investigation and handle interrupts."""
    app = _get_graph()
    thread_config = {"configurable": {"thread_id": st.session_state.thread_id}}

    input_state = {"query": query_text}

    with st.spinner("🔍 Investigating... (this may take a moment)"):
        try:
            # Stream events to show progress
            final_state = None
            for event in app.stream(input_state, thread_config, stream_mode="values"):
                final_state = event

            # Check for interrupt (HITL)
            graph_state = app.get_state(thread_config)
            if graph_state.next:
                # Graph is paused — likely an interrupt from post_verification_query
                # Check for pending interrupts in the tasks
                pending = graph_state.tasks
                for task in pending:
                    if hasattr(task, "interrupts") and task.interrupts:
                        for intr in task.interrupts:
                            st.session_state.pending_interrupt = intr.value
                            st.session_state.graph_result = final_state
                            return

            st.session_state.graph_result = final_state
            st.session_state.pending_interrupt = None

        except Exception as e:
            st.error(f"Investigation failed: {e}")
            st.exception(e)


def _resume_after_hitl(decision: str):
    """Resume the graph after HITL approval/rejection."""
    app = _get_graph()
    thread_config = {"configurable": {"thread_id": st.session_state.thread_id}}

    with st.spinner("Resuming investigation..."):
        try:
            final_state = None
            for event in app.stream(
                Command(resume=decision), thread_config, stream_mode="values"
            ):
                final_state = event

            # Check for additional interrupts
            graph_state = app.get_state(thread_config)
            if graph_state.next:
                pending = graph_state.tasks
                for task in pending:
                    if hasattr(task, "interrupts") and task.interrupts:
                        for intr in task.interrupts:
                            st.session_state.pending_interrupt = intr.value
                            st.session_state.graph_result = final_state
                            return

            st.session_state.graph_result = final_state
            st.session_state.pending_interrupt = None

        except Exception as e:
            st.error(f"Resume failed: {e}")
            st.exception(e)


# Handle submission
if submitted and query.strip():
    st.session_state.thread_id = str(uuid.uuid4())  # new thread per query
    st.session_state.query_submitted = True
    _run_investigation(query.strip())


# ---------------------------------------------------------------------------
# HITL Approval Block (§5)
# ---------------------------------------------------------------------------
if st.session_state.pending_interrupt:
    interrupt_data = st.session_state.pending_interrupt

    st.markdown('<div class="hitl-card">', unsafe_allow_html=True)
    st.markdown("### ⏸️ Pending Approval — Community Verification Query")
    st.markdown(f"**Platform:** {interrupt_data.get('platform', 'Unknown')}")
    st.markdown(f"**Reason:** {interrupt_data.get('reason', 'N/A')}")
    st.markdown("**Proposed question:**")
    st.info(interrupt_data.get("content", "No content"))

    col_approve, col_reject, _ = st.columns([1, 1, 3])
    with col_approve:
        if st.button("✅ Approve", type="primary", use_container_width=True):
            st.session_state.pending_interrupt = None
            _resume_after_hitl("approved")
            st.rerun()
    with col_reject:
        if st.button("❌ Reject", use_container_width=True):
            st.session_state.pending_interrupt = None
            _resume_after_hitl("rejected")
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Display Results
# ---------------------------------------------------------------------------
if st.session_state.graph_result and not st.session_state.pending_interrupt:
    result = st.session_state.graph_result

    # --- Verdict (§6) ---
    verdict = result.get("final_verdict", "")
    if verdict:
        st.markdown('<div class="verdict-card">', unsafe_allow_html=True)
        st.markdown("## 📋 Investigation Verdict")
        st.markdown(verdict)
        st.markdown("</div>", unsafe_allow_html=True)

    # --- Stats row (guardrail #12) ---
    tool_history = result.get("tool_call_history", [])
    iteration_count = result.get("iteration_count", 0)
    # Count actual tool calls (not tool_result entries)
    tool_calls_made = sum(
        1 for t in tool_history
        if t.get("tool_called") and t.get("type") != "tool_result"
    )
    total_tokens = sum(t.get("tokens_used", 0) for t in tool_history if t.get("tokens_used"))

    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="stats-box">'
            f'<div class="stat-value">{iteration_count}</div>'
            f'<div class="stat-label">Iterations</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="stats-box">'
            f'<div class="stat-value">{tool_calls_made}</div>'
            f'<div class="stat-label">Tool Calls</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="stats-box">'
            f'<div class="stat-value">{config.MAX_ITERATIONS}</div>'
            f'<div class="stat-label">Max Allowed</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="stats-box">'
            f'<div class="stat-value">~{total_tokens:,}</div>'
            f'<div class="stat-label">Tokens Used</div></div>',
            unsafe_allow_html=True,
        )

    # --- Pre-layer flags ---
    flags = result.get("flags", [])
    if flags:
        with st.expander(f"🚩 Pre-Layer Flags ({len(flags)})", expanded=False):
            for flag in flags:
                severity = flag.get("severity", "medium")
                css_class = f"flag-{severity}"
                st.markdown(
                    f'<div class="{css_class}">'
                    f'<strong>[{severity.upper()}]</strong> '
                    f'{flag.get("pattern_name", "unknown").replace("_", " ").title()}'
                    f'<br/><span style="color:#475569">{flag.get("explanation", "")}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # --- Trace Panel (guardrail #11) ---
    if tool_history:
        with st.expander(f"🔬 Investigation Trace ({len(tool_history)} steps)", expanded=False):
            for entry in tool_history:
                entry_type = entry.get("type", "agent_step")
                step = entry.get("step", "?")

                if entry_type == "tool_result":
                    # Tool result entry
                    st.markdown(
                        f'<div class="trace-step">'
                        f'<strong>↳ Step {step} Result</strong> '
                        f'({entry.get("tool_called", "unknown")})<br/>'
                        f'<code style="font-size:0.8rem">'
                        f'{entry.get("result_summary", "No result")[:400]}</code>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    # Agent reasoning step
                    tool_name = entry.get("tool_called", "none")
                    args = entry.get("args", {})
                    reasoning = entry.get("reasoning_snippet", "")
                    tokens = entry.get("tokens_used", 0)

                    st.markdown(
                        f'<div class="trace-step">'
                        f'<strong>Step {step}</strong> · '
                        f'Tool: <code>{tool_name}</code> · '
                        f'Tokens: ~{tokens}<br/>'
                        + (f'Args: <code>{args}</code><br/>' if args else "")
                        + (f'<em style="color:#64748b">{reasoning[:250]}</em>' if reasoning else "")
                        + '</div>',
                        unsafe_allow_html=True,
                    )

    # --- Extracted Fields ---
    extracted = result.get("extracted_fields", {})
    present = {k: v for k, v in extracted.items() if v is not None}
    if present:
        with st.expander("📊 Extracted Fields", expanded=False):
            for k, v in present.items():
                label = k.replace("_", " ").title()
                if isinstance(v, int) and k in ("rent", "deposit"):
                    st.markdown(f"**{label}:** ₹{v:,}")
                else:
                    st.markdown(f"**{label}:** {v}")
