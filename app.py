"""DocAgent — Streamlit Multi-Agent Document Assistant."""

import os
import streamlit as st

from src.agents.chat_agent import run_chat_turn
from src.config import AVAILABLE_GROQ_MODELS, DEFAULT_GROQ_MODEL, resolve_api_key
from src.exporters import (
    apply_approved_edits,
    export_to_docx,
    export_to_markdown,
    export_to_pdf,
    export_to_txt,
)
from src.extractors import extract_text_from_upload
from src.graph import build_doc_graph

st.set_page_config(
    page_title="DocAgent — Multi-Agent Document Assistant",
    page_icon="📄",
    layout="wide",
)


def _init_session_state() -> None:
    defaults = {
        "doc_text": "",
        "reference_context": "",
        "analysis_result": None,
        "edit_decisions": {},  # {edit_id: "approved" | "rejected" | "pending"}
        "chat_history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session_state()

# ---------------------------------------------------------------------------
# Sidebar: API Keys, Model, Routing & Session Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Configuration")
    st.caption("Keys entered here stay in your browser session and are never saved to disk.")

    env_groq = os.getenv("GROQ_API_KEY", "").strip()
    env_tavily = os.getenv("TAVILY_API_KEY", "").strip()

    ui_groq_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="Loaded from .env" if env_groq else "gsk_...",
        help="Required for LLM agents. Overrides .env if provided.",
    )
    ui_tavily_key = st.text_input(
        "Tavily API Key",
        type="password",
        placeholder="Loaded from .env" if env_tavily else "tvly-...",
        help="Required only when Web Search is triggered (e.g., research papers / reports).",
    )

    groq_api_key = resolve_api_key(ui_groq_key, "GROQ_API_KEY")
    tavily_api_key = resolve_api_key(ui_tavily_key, "TAVILY_API_KEY")

    col_k1, col_k2 = st.columns(2)
    col_k1.markdown(f"**Groq:** {'✅' if groq_api_key else '❌'}")
    col_k2.markdown(f"**Tavily:** {'✅' if tavily_api_key else '⚠️'}")

    st.divider()
    model_name = st.selectbox(
        "Groq Model",
        options=AVAILABLE_GROQ_MODELS,
        index=AVAILABLE_GROQ_MODELS.index(DEFAULT_GROQ_MODEL),
    )

    web_mode = st.radio(
        "Web Search Routing",
        options=["Auto (Subject Agent decides)", "Always On", "Always Off"],
        index=0,
    )
    force_web_search = (
        None
        if web_mode.startswith("Auto")
        else (True if web_mode == "Always On" else False)
    )

    st.divider()
    if st.button("🔄 Reset Session", use_container_width=True):
        for k in ["doc_text", "reference_context", "analysis_result", "edit_decisions", "chat_history"]:
            st.session_state[k] = {} if k == "edit_decisions" else ([] if k == "chat_history" else (None if k == "analysis_result" else ""))
        st.rerun()

# ---------------------------------------------------------------------------
# Main Header & Input Section
# ---------------------------------------------------------------------------
st.title("📄 DocAgent — Intelligent Multi-Agent Document Assistant")
st.markdown(
    "Analyze, fact-check, correct, and structure documents with **Subject**, **Web Search**, "
    "**Correction**, and **Human-in-the-Loop Modification** agents."
)

input_col, ref_col = st.columns([3, 2])

with input_col:
    uploaded_file = st.file_uploader(
        "Upload a document (PDF, DOCX, TXT, MD, or Image)",
        type=["pdf", "docx", "txt", "md", "png", "jpg", "jpeg", "webp"],
    )
    if uploaded_file is not None:
        try:
            extracted = extract_text_from_upload(
                uploaded_file.name,
                uploaded_file.getvalue(),
                groq_api_key=groq_api_key,
            )
            st.session_state["doc_text"] = extracted
        except Exception as exc:
            st.error(f"Could not extract text from `{uploaded_file.name}`: {exc}")

    doc_text_input = st.text_area(
        "Or paste / edit document text directly:",
        value=st.session_state["doc_text"],
        height=240,
        placeholder="Paste your report, CV, motivation letter, or official document here...",
    )
    st.session_state["doc_text"] = doc_text_input

with ref_col:
    ref_input = st.text_area(
        "Optional Reference Context (e.g., Job Description, Guidelines)",
        value=st.session_state["reference_context"],
        height=315,
        placeholder="For a CV or motivation letter, paste the target job description here so the agents can tailor feedback without web search.",
    )
    st.session_state["reference_context"] = ref_input

analyze_disabled = not groq_api_key or not st.session_state["doc_text"].strip()
if st.button("🚀 Analyze Document", type="primary", disabled=analyze_disabled):
    with st.spinner("Running LangGraph multi-agent pipeline..."):
        try:
            graph = build_doc_graph()
            result = graph.invoke(
                {
                    "raw_text": st.session_state["doc_text"],
                    "reference_context": st.session_state["reference_context"],
                    "force_web_search": force_web_search,
                    "groq_api_key": groq_api_key,
                    "tavily_api_key": tavily_api_key,
                    "model_name": model_name,
                    "errors": [],
                }
            )
            st.session_state["analysis_result"] = result
            st.session_state["edit_decisions"] = {
                edit["id"]: "pending" for edit in result.get("edits", [])
            }
        except Exception as exc:
            st.error(f"Pipeline error: {exc}")

if not groq_api_key:
    st.info("Enter your **Groq API Key** in the sidebar (or `.env`) to enable document analysis.")

# ---------------------------------------------------------------------------
# Results Tabs
# ---------------------------------------------------------------------------
result = st.session_state.get("analysis_result")
if result:
    for err in result.get("errors", []):
        st.warning(err)

    if result.get("missing_context_prompt"):
        st.info(result["missing_context_prompt"])

    classification = result.get("classification", {})
    edits = result.get("edits", [])
    decisions = st.session_state["edit_decisions"]

    tab_edits, tab_diag, tab_chat, tab_export = st.tabs(
        [
            f"✏️ Proposed Edits ({len(edits)})",
            "📊 Synthesis & Diagnostics",
            "💬 Assistant Chat",
            "📦 Export",
        ]
    )

    # ---- Tab 1: Proposed Edits (Human-in-the-Loop) ----
    with tab_edits:
        if not edits:
            st.success("No edits proposed — your document looks clean!")
        else:
            b1, b2, b3 = st.columns([1, 1, 4])
            if b1.button("✅ Accept All"):
                for e in edits:
                    decisions[e["id"]] = "approved"
                st.rerun()
            if b2.button("❌ Reject All"):
                for e in edits:
                    decisions[e["id"]] = "rejected"
                st.rerun()

            for edit in edits:
                eid = edit["id"]
                status = decisions.get(eid, "pending")
                badge = {"approved": "🟢 Approved", "rejected": "🔴 Rejected", "pending": "🟡 Pending"}[status]
                with st.container(border=True):
                    top_l, top_r = st.columns([4, 2])
                    top_l.markdown(f"**`{edit['category']}`** · {edit['reason']}")
                    top_r.markdown(f"**Status:** {badge}")

                    diff_l, diff_r = st.columns(2)
                    diff_l.markdown("**Original:**")
                    diff_l.code(edit["original_text"], language=None)
                    diff_r.markdown("**Suggested:**")
                    diff_r.code(edit["suggested_text"], language=None)

                    act_l, act_r, _ = st.columns([1, 1, 6])
                    if act_l.button("Accept", key=f"acc_{eid}"):
                        decisions[eid] = "approved"
                        st.rerun()
                    if act_r.button("Reject", key=f"rej_{eid}"):
                        decisions[eid] = "rejected"
                        st.rerun()

        approved_edits = [e for e in edits if decisions.get(e["id"]) == "approved"]
        final_text, unmatched = apply_approved_edits(st.session_state["doc_text"], approved_edits)
        if unmatched:
            st.warning(f"Could not auto-match edits: {', '.join(unmatched)} (original text may have changed).")

        with st.expander("Preview Final Document", expanded=False):
            st.text_area("Updated text", value=final_text, height=260, disabled=True)

    # ---- Tab 2: Synthesis & Diagnostics ----
    with tab_diag:
        m1, m2, m3 = st.columns(3)
        m1.metric("Document Type", classification.get("document_type", "unknown").replace("_", " ").title())
        m2.metric("Language", classification.get("language", "Unknown"))
        m3.metric("Web Search Used", "Yes" if result.get("needs_web_search") else "No")

        st.markdown(f"**Subject:** {classification.get('subject', '')}")
        st.caption(f"Routing rationale: {classification.get('routing_reason', '')}")

        st.subheader("Structured Synthesis")
        st.markdown(result.get("synthesis", "_No synthesis generated._"))

        c_col, m_col = st.columns(2)
        with c_col:
            st.subheader("Contradictions / Inconsistencies")
            contradictions = result.get("contradictions", [])
            if contradictions:
                for item in contradictions:
                    st.markdown(f"- {item}")
            else:
                st.write("None detected.")

        with m_col:
            st.subheader("Missing Information")
            missing = result.get("missing_information", [])
            if missing:
                for item in missing:
                    st.markdown(f"- {item}")
            else:
                st.write("None detected.")

        web_findings = result.get("web_findings", [])
        if web_findings:
            st.subheader("Web Research Sources (Tavily)")
            for item in web_findings:
                st.markdown(f"- **[{item['title']}]({item['url']})** — {item['content'][:220]}...")

    # ---- Tab 3: Assistant Chat ----
    with tab_chat:
        approved_edits = [e for e in edits if decisions.get(e["id"]) == "approved"]
        current_doc, _ = apply_approved_edits(st.session_state["doc_text"], approved_edits)

        for msg in st.session_state["chat_history"]:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        if prompt := st.chat_input("Ask for a reformulation, clarification, or check..."):
            st.session_state["chat_history"].append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    reply = run_chat_turn(
                        user_message=prompt,
                        history=st.session_state["chat_history"][:-1],
                        document_text=current_doc,
                        synthesis=result.get("synthesis", ""),
                        reference_context=st.session_state["reference_context"],
                        groq_api_key=groq_api_key,
                        model_name=model_name,
                    )
                    st.markdown(reply)
            st.session_state["chat_history"].append({"role": "assistant", "content": reply})

    # ---- Tab 4: Export ----
    with tab_export:
        approved_edits = [e for e in edits if decisions.get(e["id"]) == "approved"]
        final_text, _ = apply_approved_edits(st.session_state["doc_text"], approved_edits)
        include_synthesis = st.checkbox("Include structured synthesis in exported file", value=True)
        synth_to_export = result.get("synthesis", "") if include_synthesis else ""

        ex1, ex2, ex3, ex4 = st.columns(4)
        ex1.download_button(
            "⬇️ Download .docx",
            data=export_to_docx(final_text, synth_to_export),
            file_name="docagent_final.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            use_container_width=True,
        )
        ex2.download_button(
            "⬇️ Download .pdf",
            data=export_to_pdf(final_text, synth_to_export),
            file_name="docagent_final.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
        ex3.download_button(
            "⬇️ Download .md",
            data=export_to_markdown(final_text, synth_to_export),
            file_name="docagent_final.md",
            mime="text/markdown",
            use_container_width=True,
        )
        ex4.download_button(
            "⬇️ Download .txt",
            data=export_to_txt(final_text),
            file_name="docagent_final.txt",
            mime="text/plain",
            use_container_width=True,
        )
