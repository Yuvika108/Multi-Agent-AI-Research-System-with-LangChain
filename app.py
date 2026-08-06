import streamlit as st
import time
import importlib
import agents
importlib.reload(agents)
from agents import (
    build_reader_agent,
    build_search_agent,
    extract_text,
    get_writer_chain,
    get_critic_chain,
    generate_qa_answer,
    create_pdf_bytes,
    create_docx_bytes,
    stream_qa_answer,
    stream_writer_chain,
    stream_critic_chain,
)
from tools import process_pdfs_into_vectorstore

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ResearchMind & Student AI Assistant",
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Minimal CSS: modern styling & responsive components ──────────────────────
st.html("""
<style>
  /* Hide Streamlit chrome */
  #MainMenu, footer, header { visibility: hidden; }

  /* Subtle background accent */
  .stApp {
    background-image:
      radial-gradient(ellipse 70% 40% at 15% -5%,  rgba(97,175,239,0.07) 0%, transparent 60%),
      radial-gradient(ellipse 50% 30% at 85% 105%, rgba(152,195,121,0.05) 0%, transparent 55%);
  }

  /* Make expander label text fully visible */
  details > summary p { color: #abb2bf !important; font-weight: 500; }

  /* Custom badge styling */
  .status-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 12px;
    font-size: 0.8rem;
    font-weight: 600;
  }
  .status-done { background: rgba(152, 195, 121, 0.15); color: #98c379; border: 1px solid rgba(152, 195, 121, 0.3); }
  .status-running { background: rgba(229, 192, 123, 0.15); color: #e5c07b; border: 1px solid rgba(229, 192, 123, 0.3); }
  .status-waiting { background: rgba(171, 178, 191, 0.15); color: #abb2bf; border: 1px solid rgba(171, 178, 191, 0.3); }

  /* Marks tag badge */
  .marks-badge {
    display: inline-block;
    background: linear-gradient(135deg, #61afef 0%, #3b82f6 100%);
    color: #ffffff;
    font-weight: 700;
    padding: 4px 12px;
    border-radius: 16px;
    font-size: 0.85rem;
    box-shadow: 0 2px 6px rgba(59, 130, 246, 0.25);
  }

  .subject-badge {
    display: inline-block;
    background: rgba(152, 195, 121, 0.15);
    color: #98c379;
    font-weight: 600;
    padding: 4px 12px;
    border-radius: 16px;
    font-size: 0.85rem;
    border: 1px solid rgba(152, 195, 121, 0.3);
  }

  /* Custom scrollable card container for exam answers */
  .answer-card {
    max-height: 550px;
    overflow-y: auto;
    padding: 1.2rem;
    background: rgba(33, 37, 43, 0.6);
    border: 1px solid rgba(171, 178, 191, 0.15);
    border-radius: 10px;
    margin-top: 1rem;
    margin-bottom: 1rem;
    scrollbar-width: thin;
    scrollbar-color: #61afef transparent;
  }
</style>
""")


# ── Session state init ────────────────────────────────────────────────────────
state_defaults = [
    ("results", {}),
    ("running", False),
    ("done", False),
    ("topic_val", ""),
    ("citation_style_val", "APA"),
    ("qa_answer", ""),
    ("qa_question_val", ""),
    ("qa_marks_val", 5),
    ("qa_subject_val", "General / Not Specified"),
    ("qa_running", False),
    ("pdf_chunks_count", 0),
    ("pdf_file_summary", []),
]

for key, default in state_defaults:
    if key not in st.session_state:
        st.session_state[key] = default


# ═══════════════════════════════════════════════════════════════════════════════
# HERO
# ═══════════════════════════════════════════════════════════════════════════════
with st.container():
    st.title(":material/school: Student AI System & Research Mind")
    st.markdown(
        ":blue[AI Exam Q&A Generator] · :green[Multi-Agent PDF RAG Research Pipeline] · "
        "Tailored exam solutions scaled by marks and document-grounded research."
    )

st.write("")

# ═══════════════════════════════════════════════════════════════════════════════
# NAVIGATION TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab_qa, tab_research = st.tabs([
    ":material/auto_awesome: Student AI Q&A System",
    ":material/biotech: Multi-Agent PDF Research Pipeline",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: STUDENT AI QUESTION & ANSWER SYSTEM
# ═══════════════════════════════════════════════════════════════════════════════
with tab_qa:
    st.subheader(":material/quiz: Exam Answer Generator")
    st.caption("Generate exam-ready answers tailored to your target marks (2, 5, 10, 15, or 20 marks).")

    with st.container(border=True):
        col_m, col_s = st.columns([1, 2], gap="medium")

        with col_m:
            target_marks = st.selectbox(
                "Target Marks",
                options=[2, 5, 10, 15, 20],
                index=1,
                help="Answer depth, word count, and structure automatically scale with marks.",
                key="qa_marks_input",
            )
            
            depth_labels = {
                2: "Short & Concise (2-4 sentences)",
                5: "Structured Points (~150-250 words)",
                10: "Comprehensive Answer (~400-600 words)",
                15: "Detailed Academic Essay (~700-1000 words)",
                20: "Master-level In-depth (~1200-1600 words)",
            }
            st.caption(f":material/info: **Expected Depth:** {depth_labels.get(target_marks)}")

        with col_s:
            subjects = [
                "General / Not Specified",
                "Computer Science & AI",
                "Mathematics & Statistics",
                "Physics",
                "Chemistry",
                "Biology",
                "Data Science & Analytics",
                "Economics & Business",
                "Literature & Social Sciences",
            ]
            subject_val = st.selectbox(
                "Subject (Optional)",
                options=subjects,
                index=0,
                key="qa_subject_input",
            )

        st.write("")

        question_text = st.text_area(
            "Enter your Exam Question",
            placeholder="e.g. Explain the concept of Neural Networks and describe backpropagation with a neat step-by-step breakdown.",
            height=130,
            key="qa_question_input",
        )

        st.write("")

        btn_col1, btn_col2 = st.columns([2, 5], vertical_alignment="center")
        with btn_col1:
            generate_qa_btn = st.button(
                ":material/auto_awesome: Generate Answer",
                type="primary",
            )

        with btn_col2:
            st.caption("Sample questions:")
            sample_questions = [
                "What is Gradient Descent?",
                "Compare Supervised vs Unsupervised Learning",
                "Explain Newton's Laws of Motion",
            ]
            s_cols = st.columns(len(sample_questions), gap="small")
            for sc, sq in zip(s_cols, sample_questions):
                with sc:
                    if st.button(sq, type="tertiary", key=f"chip_{sq}"):
                        st.session_state.qa_question_input = sq
                        st.rerun()

    # Trigger Generation
    if generate_qa_btn:
        if not question_text.strip():
            st.warning("Please enter a question first.", icon=":material/warning:")
        else:
            st.session_state.qa_running = True
            st.session_state.qa_question_val = question_text.strip()
            st.session_state.qa_marks_val = target_marks
            st.session_state.qa_subject_val = subject_val
            st.session_state.qa_answer = ""
            st.rerun()

    # Streaming Generation Section
    if st.session_state.qa_running:
        st.write("")
        st.subheader(":material/menu_book: Generating Exam Model Answer…")

        q_val = st.session_state.qa_question_val
        m_val = st.session_state.qa_marks_val
        s_val = st.session_state.qa_subject_val

        badge_col, _ = st.columns([3, 2], vertical_alignment="center")
        with badge_col:
            st.markdown(
                f"<span class='marks-badge'>:material/grade: {m_val} Marks</span> &nbsp; "
                f"<span class='subject-badge'>:material/bookmark: {s_val}</span> &nbsp; "
                f"<span class='status-badge status-running'>Streaming…</span>",
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown(f"**Question:** *{q_val}*")
            st.divider()
            
            ans_placeholder = st.empty()
            with ans_placeholder.container():
                answer_stream = stream_qa_answer(
                    question=q_val,
                    marks=m_val,
                    subject=s_val,
                )
                generated_answer = st.write_stream(answer_stream)
        
        st.session_state.qa_answer = generated_answer
        st.session_state.qa_running = False
        st.toast("Exam answer generated successfully!", icon=":material/check_circle:")
        st.rerun()

    # Display Answer Section (Displayed directly via st.markdown)
    if st.session_state.qa_answer:
        st.write("")
        st.subheader(":material/menu_book: Exam Model Answer")

        q_val = st.session_state.qa_question_val
        m_val = st.session_state.qa_marks_val
        s_val = st.session_state.qa_subject_val
        ans_text = st.session_state.qa_answer
        word_count = len(ans_text.split())

        # Header Badges & Actions Row (No PDF Download button)
        badge_col, act_col = st.columns([3, 2], vertical_alignment="center")
        with badge_col:
            st.markdown(
                f"<span class='marks-badge'>:material/grade: {m_val} Marks</span> &nbsp; "
                f"<span class='subject-badge'>:material/bookmark: {s_val}</span> &nbsp; "
                f"<span style='color:#abb2bf;font-size:0.85rem;'>~{word_count} words</span>",
                unsafe_allow_html=True,
            )

        with act_col:
            reg_col, pdf_col, docx_col, md_col = st.columns([1, 1, 1, 1], gap="small")
            with reg_col:
                if st.button(":material/refresh:", help="Regenerate Answer", key="regen_btn"):
                    st.session_state.qa_running = True
                    st.session_state.qa_question_val = q_val
                    st.session_state.qa_marks_val = m_val
                    st.session_state.qa_subject_val = s_val
                    st.session_state.qa_answer = ""
                    st.rerun()

            with pdf_col:
                pdf_bytes = create_pdf_bytes(q_val, m_val, s_val, ans_text)
                st.download_button(
                    label="PDF",
                    data=pdf_bytes,
                    file_name=f"Exam_Answer_{m_val}Marks.pdf",
                    mime="application/pdf",
                    help="Download PDF Document",
                    type="secondary",
                    key="dl_pdf",
                )

            with docx_col:
                docx_bytes = create_docx_bytes(q_val, m_val, s_val, ans_text)
                st.download_button(
                    label="DOCX",
                    data=docx_bytes,
                    file_name=f"Exam_Answer_{m_val}Marks.docx",
                    mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    help="Download Word Document",
                    type="secondary",
                    key="dl_docx",
                )

            with md_col:
                st.download_button(
                    label="MD",
                    data=ans_text,
                    file_name=f"Exam_Answer_{m_val}Marks.md",
                    mime="text/markdown",
                    help="Download Markdown File",
                    type="secondary",
                    key="dl_md",
                )

        # Answer Display Container (Renders answer directly in Streamlit markdown)
        with st.container(border=True):
            st.markdown(f"**Question:** *{q_val}*")
            st.divider()
            st.markdown(ans_text)

        with st.expander(":material/content_copy: Plain Text / Copy Code", expanded=False):
            st.code(ans_text, language="markdown")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: MULTI-AGENT AI PDF RAG RESEARCH PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════
with tab_research:
    st.subheader(":material/biotech: PDF RAG Research Pipeline")
    st.caption("Upload PDF documents for RAG retrieval. Agents (Search/Retriever, Reader, Writer, Critic) process document chunks to generate insights.")

    # PDF Uploader Section (Input documents for RAG research)
    with st.container(border=True):
        st.subheader(":material/upload_file: Upload Research PDF Document(s)")
        uploaded_pdfs = st.file_uploader(
            "Upload one or more PDF files for research & document retrieval",
            type=["pdf"],
            accept_multiple_files=True,
            help="PDFs will be extracted, chunked, embedded, and indexed into a vector store for RAG search.",
            key="pdf_uploader_input",
        )

        if uploaded_pdfs:
            if st.button(":material/inventory_2: Process & Index PDFs into Vector Database", type="secondary"):
                with st.spinner("Extracting text, chunking, and embedding PDFs into Vector Database..."):
                    vectorstore, total_chunks, summary = process_pdfs_into_vectorstore(uploaded_pdfs)
                    st.session_state.pdf_chunks_count = total_chunks
                    st.session_state.pdf_file_summary = summary
                st.success(f"Indexed {total_chunks} text chunks across {len(summary)} PDF document(s) into FAISS Vector Database!", icon=":material/check_circle:")

        if st.session_state.pdf_chunks_count > 0:
            st.markdown(
                f"<span class='status-badge status-done'>✓ Vector DB Active</span> &nbsp; "
                f"**{st.session_state.pdf_chunks_count} Chunks Indexed** across uploaded PDF documents.",
                unsafe_allow_html=True,
            )

    st.write("")

    col_input, col_pipe = st.columns([3, 2], gap="large")

    with col_input:
        with st.container(border=True):
            st.subheader(":material/search: Research Question / Topic")
            topic = st.text_input(
                "Enter your research query or topic",
                placeholder="e.g. Key findings and methodology described in the uploaded PDFs",
                key="topic_input",
                label_visibility="collapsed",
            )

            st.write("")

            citation_style = st.selectbox(
                "Citation Style",
                options=["APA", "MLA", "Chicago", "Harvard", "IEEE"],
                index=0,
                key="citation_style_input",
                help="Select the citation style for the generated research paper."
            )

            st.write("")

            run_btn = st.button(
                ":material/play_arrow: Run RAG research pipeline",
                type="primary",
            )

        st.caption("Try one of these research prompts:")
        examples = ["Summary of uploaded documents", "Key findings and results", "Methodology overview", "Main conclusions"]
        chip_cols = st.columns(len(examples), gap="small")
        for col, ex in zip(chip_cols, examples):
            with col:
                st.markdown(
                    f"<div style='background:rgba(97,175,239,0.08);border:1px solid rgba(97,175,239,0.2);"
                    f"border-radius:6px;padding:4px 8px;text-align:center;"
                    f"font-size:0.78rem;color:#61afef;cursor:default;white-space:nowrap'>{ex}</div>",
                    unsafe_allow_html=True,
                )

    with col_pipe:
        with st.container(border=True):
            st.subheader(":material/account_tree: Pipeline Status")

            r = st.session_state.results
            running = st.session_state.running

            def step_state(step: str) -> str:
                steps = ["search", "reader", "writer", "critic"]
                if step in r:
                    return "done"
                if running:
                    for k in steps:
                        if k not in r:
                            return "running" if k == step else "waiting"
                return "waiting"

            step_meta = [
                ("search", ":material/travel_explore:", "PDF RAG Search agent", "Queries vector database for relevant PDF excerpts"),
                ("reader", ":material/article:",         "Reader agent",          "Extracts & synthesizes deep context"),
                ("writer", ":material/edit_note:",       "Writer chain",          "Drafts the document-grounded report"),
                ("critic", ":material/rate_review:",     "Critic chain",          "Reviews & evaluates the report"),
            ]

            for key, icon, title, desc in step_meta:
                state = step_state(key)
                with st.container(border=False):
                    label_col, badge_col = st.columns([5, 2], vertical_alignment="center")
                    with label_col:
                        st.markdown(f"{icon} **{title}**")
                        st.caption(desc)
                    with badge_col:
                        if state == "done":
                            st.markdown("<span class='status-badge status-done'>Done ✓</span>", unsafe_allow_html=True)
                        elif state == "running":
                            st.markdown("<span class='status-badge status-running'>Running…</span>", unsafe_allow_html=True)
                        else:
                            st.markdown("<span class='status-badge status-waiting'>Waiting</span>", unsafe_allow_html=True)


    # ── TRIGGER: run research pipeline ──────────────────────────────────────────
    if run_btn:
        if not topic.strip():
            st.warning("Please enter a research topic first.", icon=":material/warning:")
        else:
            # Auto-process PDFs if uploaded but not yet indexed
            if uploaded_pdfs and st.session_state.pdf_chunks_count == 0:
                with st.spinner("Auto-indexing uploaded PDFs into vector database..."):
                    vectorstore, total_chunks, summary = process_pdfs_into_vectorstore(uploaded_pdfs)
                    st.session_state.pdf_chunks_count = total_chunks
                    st.session_state.pdf_file_summary = summary

            st.session_state.topic_val = topic.strip()
            st.session_state.citation_style_val = citation_style
            st.session_state.results = {}
            st.session_state.running = True
            st.session_state.done    = False
            st.rerun()

    # ── PIPELINE EXECUTION ──────────────────────────────────────────────────────
    if st.session_state.running and not st.session_state.done:
        results   = {}
        topic_val = st.session_state.get("topic_val", st.session_state.get("topic_input", ""))
        citation_style_val = st.session_state.get("citation_style_val", "APA")

        st.write("")

        try:
            with st.status(":material/travel_explore: Running PDF RAG research pipeline…", expanded=True) as status:

                # ── Step 1: PDF RAG Search ──────────────────────────────────────
                st.write(":material/travel_explore: **PDF RAG Search agent** — querying vector database excerpts…")
                search_agent = build_search_agent()
                search_stream = search_agent.stream({
                    "messages": [("user", f"Find relevant context and information from uploaded documents for topic: {topic_val}")]
                })
                for event in search_stream:
                    if "agent" in event:
                        messages = event["agent"]["messages"]
                        for msg in messages:
                            if hasattr(msg, "tool_calls") and msg.tool_calls:
                                for tc in msg.tool_calls:
                                    st.write(f":material/search: Agent calling `{tc['name']}` tool with query: *\"{tc['args'].get('query')}\"*")
                            elif msg.content:
                                results["search"] = msg.content
                    elif "tools" in event:
                        messages = event["tools"]["messages"]
                        for msg in messages:
                            st.write(f":material/done: Retrieved PDF RAG context ({len(msg.content)} characters).")
                            results["search"] = msg.content
                if "search" not in results:
                    results["search"] = "PDF RAG Search complete."
                st.session_state.results = dict(results)
                st.write(":material/check: Search complete.")

                # ── Step 2: Reader ──────────────────────────────────────────────
                st.write(":material/article: **Reader agent** — synthesizing document excerpts…")
                reader_agent = build_reader_agent()
                reader_stream = reader_agent.stream({
                    "messages": [("user",
                        f"Based on the following retrieved PDF context for '{topic_val}', "
                        f"synthesize key insights for drafting a report.\n\n"
                        f"Context:\n{results['search'][:1500]}"
                    )]
                })
                for event in reader_stream:
                    if "agent" in event:
                        messages = event["agent"]["messages"]
                        for msg in messages:
                            if hasattr(msg, "tool_calls") and msg.tool_calls:
                                for tc in msg.tool_calls:
                                    st.write(f":material/download: Reader agent calling `{tc['name']}`: `{tc['args'].get('url')}`")
                            elif msg.content:
                                results["reader"] = msg.content
                    elif "tools" in event:
                        messages = event["tools"]["messages"]
                        for msg in messages:
                            st.write(f":material/done: Synthesized content ({len(msg.content)} characters).")
                            results["reader"] = msg.content
                if "reader" not in results:
                    results["reader"] = "Synthesis complete."
                st.session_state.results = dict(results)
                st.write(":material/check: Context synthesis complete.")

                # ── Step 3: Writer ──────────────────────────────────────────────
                st.write(":material/edit_note: **Writer chain** — drafting report…")
                research_combined = (
                    f"RETRIEVED PDF RAG CONTEXT:\n{results['search']}\n\n"
                    f"SYNTHESIZED INSIGHTS:\n{results['reader']}"
                )
                writer_placeholder = st.empty()
                with writer_placeholder.container():
                    writer_stream = stream_writer_chain(
                        topic=topic_val,
                        research=research_combined,
                        citation_style=citation_style_val,
                    )
                    generated_report = st.write_stream(writer_stream)
                results["writer"] = generated_report
                st.session_state.results = dict(results)
                st.write(":material/check: Report drafted.")

                # ── Step 4: Critic ──────────────────────────────────────────────
                st.write(":material/rate_review: **Critic chain** — reviewing report…")
                critic_placeholder = st.empty()
                with critic_placeholder.container():
                    critic_stream = stream_critic_chain(
                        report=results["writer"],
                    )
                    generated_critique = st.write_stream(critic_stream)
                results["critic"] = generated_critique
                st.session_state.results = dict(results)
                st.write(":material/check: Critique complete.")

                status.update(
                    label=":material/check_circle: Pipeline complete!",
                    state="complete",
                    expanded=False,
                )

            st.session_state.running = False
            st.session_state.done    = True
            st.toast("Research pipeline finished!", icon=":material/check_circle:")
            st.rerun()

        except Exception as err:
            st.session_state.running = False
            st.error(f"Pipeline Execution Error: {err}", icon=":material/error:")


    # ── RESULTS DISPLAY (Displayed directly via st.markdown in Streamlit UI) ────
    r = st.session_state.results

    if r:
        st.write("")
        st.subheader(":material/description: Research Results")

        tab_report, tab_feedback, tab_raw = st.tabs([
            ":material/edit_note: Report",
            ":material/rate_review: Critic feedback",
            ":material/data_object: Raw agent output",
        ])

        # ── Tab 1: Final report displayed directly in Streamlit markdown ─────
        with tab_report:
            if "writer" in r:
                with st.container(border=True):
                    st.markdown(":blue[:material/article: **Final research report**]")
                    st.write("")
                    st.markdown(r["writer"])

                st.write("")
                st.download_button(
                    label=":material/download: Download report (.md)",
                    data=r["writer"],
                    file_name=f"research_report_{int(time.time())}.md",
                    mime="text/markdown",
                    type="secondary",
                )
            else:
                st.info("Run the pipeline to generate a report.", icon=":material/info:")

        # ── Tab 2: Critic feedback ──────────────────────────────────────────
        with tab_feedback:
            if "critic" in r:
                with st.container(border=True):
                    st.markdown(":green[:material/rate_review: **Critic feedback**]")
                    st.write("")
                    st.markdown(r["critic"])
            else:
                st.info("Run the pipeline to see critic feedback.", icon=":material/info:")

        # ── Tab 3: Raw agent output ─────────────────────────────────────────
        with tab_raw:
            if "search" in r:
                with st.expander(":material/travel_explore: PDF RAG agent output", expanded=False):
                    st.code(r["search"], language=None, wrap_lines=True)

            if "reader" in r:
                with st.expander(":material/article: Reader agent output", expanded=False):
                    st.code(r["reader"], language=None, wrap_lines=True)

            if not r:
                st.info("Run the pipeline to see raw agent output.", icon=":material/info:")


# ═══════════════════════════════════════════════════════════════════════════════
# FOOTER
# ═══════════════════════════════════════════════════════════════════════════════
st.write("")
st.caption("Student AI & Research Mind · Multi-Agent PDF RAG Prep System · Built with Streamlit")
