import io
import os
from dotenv import load_dotenv

load_dotenv()

_llm = None


def extract_text(content) -> str:
    """Extract clean text string from LLM output content (supports str, dict, list of blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    if hasattr(content, "content"):
        return extract_text(content.content)
    return str(content)


def get_llm():
    """
    Get primary LLM model with robust multi-provider fallbacks.
    Prioritizes active providers (Groq -> Gemini -> OpenAI) so quota errors on any single key automatically failover.
    """
    global _llm
    if _llm is not None:
        return _llm

    fallbacks = []

    # 1. Groq (Active & High-speed)
    if os.environ.get("GROQ_API_KEY"):
        try:
            from langchain_groq import ChatGroq
            primary = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, max_retries=1)
            fallbacks.append(ChatGroq(model="llama-3.1-8b-instant", temperature=0, max_retries=1))
        except Exception:
            primary = None
    else:
        primary = None

    # 2. Gemini Models
    if os.environ.get("GOOGLE_API_KEY"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            g1 = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0, max_retries=1)
            g2 = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0, max_retries=1)
            if primary is None:
                primary = g1
                fallbacks.append(g2)
            else:
                fallbacks.append(g1)
                fallbacks.append(g2)
        except Exception:
            pass

    # 3. OpenAI Models
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        try:
            from langchain_openai import ChatOpenAI
            o1 = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_retries=1, api_key=openai_api_key)
            if primary is None:
                primary = o1
            else:
                fallbacks.append(o1)
        except Exception:
            pass

    # Emergency fallback if no primary model initialized
    if primary is None:
        from langchain_groq import ChatGroq
        primary = ChatGroq(model="llama-3.1-8b-instant", temperature=0, max_retries=1)

    _llm = primary.with_fallbacks(fallbacks) if fallbacks else primary
    return _llm


def build_search_agent():
    """Build Search Agent equipped with PDF RAG retriever & Web Search tools."""
    from langgraph.prebuilt import create_react_agent
    from tools import pdf_rag_search, web_search
    return create_react_agent(
        model=get_llm(),
        tools=[pdf_rag_search, web_search],
    )


def build_reader_agent():
    """Build Reader Agent equipped with Web scraper tool."""
    from langgraph.prebuilt import create_react_agent
    from tools import scrape_url
    return create_react_agent(
        model=get_llm(),
        tools=[scrape_url],
    )


def get_writer_chain():
    """Get research writer chain for generating detailed research reports."""

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    writer_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert research writer capable of generating publication-quality research papers in the style of experienced PhD researchers. Synthesize the provided research context into a comprehensive, evidence-based paper with deep critical analysis, comparisons, research gaps, limitations, and future directions. Write in natural, human-like academic language with varied sentence structures, avoiding repetitive or formulaic AI-style phrasing. Ensure logical flow, originality, and coherence while preserving factual accuracy."),
        ("human", """Write a detailed, publication-quality research paper on the topic below.

Topic: {topic}
Citation Style: {citation_style}

Research & Uploaded Document Context Gathered:
{research}

Structure the paper with the following sections (expand each section with sufficient depth):
- Abstract / Executive Summary
- Introduction
- Methodology & Context Review
- Key Findings & Evidence (minimum 3 well-explained core points from retrieved context)
- In-Depth Analysis & Critical Discussion (include comparisons and research gaps)
- Limitations & Future Directions
- Conclusion
- References (formatted in {citation_style} style)

Ensure proper in-text citations are included throughout the text in {citation_style} style, referencing the provided document context.

**FORMATTING INSTRUCTIONS**:
- Use proper Markdown formatting to ensure the paper is highly readable and visually structured.
- Use clear headings (`#`, `##`, `###`) for each section and subsection.
- Break down complex ideas using bullet points and numbered lists where appropriate.
- Highlight key terms or important findings using **bold text**.
- Avoid dense walls of text. Ensure there are short paragraphs and plenty of whitespace.
- Be detailed, objective, and professional."""),
    ])

    return writer_prompt | get_llm() | StrOutputParser()


def get_critic_chain():
    """Get research critic chain for reviewing and scoring reports."""

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    critic_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a sharp and constructive research critic. Be honest, structured, and specific."),
        ("human", """Review the research report below and evaluate its quality.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
..."""),
    ])

    return critic_prompt | get_llm() | StrOutputParser()


def get_qa_chain():
    """Get Student Exam Q&A chain scaled by marks and subject."""

    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are an expert university professor and exam evaluator. Your goal is to generate high-scoring, exam-ready answers tailored precisely to target marks."),
        ("human", """Generate an exam-ready answer for the question below.

Question: {question}
Subject Context: {subject}
Target Marks: {marks} Marks

Structure and Depth Guidelines based on Target Marks ({marks} Marks):
- 2 Marks: Provide a concise, direct answer (2-4 sentences / ~40-70 words). Highlight the core definition or main formula.
- 5 Marks: Provide a structured short response (~150-250 words). Include a definition/introduction, 3-4 key bullet points, and a brief example.
- 10 Marks: Provide a comprehensive exam response (~400-600 words). Include:
  1. Introduction & Core Definition
  2. Main Theoretical Breakdown (with subheadings and bullet points)
  3. Real-World Example / Application / Mathematical Proof or Code snippet
  4. Conclusion / Key Takeaway
- 15 Marks: Provide an extensive, in-depth academic essay (~700-1000 words). Include:
  1. Overview & Context
  2. Detailed Core Mechanics & Principles (with section headings)
  3. Step-by-Step Technical Breakdown
  4. Practical Implementations & Case Studies
  5. Critical Analysis / Trade-offs / Limitations
  6. Concluding Remarks & Summary
- 20 Marks: Provide an exhaustive, master-level exam answer (~1200-1600 words). Include:
  1. Executive Summary & Problem Framing
  2. Foundations & Theoretical Underpinnings
  3. Comprehensive System Architecture / Detailed Taxonomy
  4. In-Depth Case Studies & Industrial Applications
  5. Comparative Matrix / Performance & Scalability Trade-offs
  6. Key Challenges, Edge Cases & Mitigation Strategies
  7. Final Synthesis & Future Outlook

Format using clean Markdown with bold key terms, subheadings, bullet points, and structured layout."""),
    ])

    return qa_prompt | get_llm() | StrOutputParser()


def generate_qa_answer(question: str, marks: int, subject: str = "") -> str:
    """Generate exam-ready answer tailored to target marks and subject."""
    subj_str = subject if subject and subject != "General / Not Specified" else "General Subject Knowledge"
    chain = get_qa_chain()
    res = chain.invoke({
        "question": question,
        "marks": str(marks),
        "subject": subj_str,
    })
    return extract_text(res)


def stream_qa_answer(question: str, marks: int, subject: str = ""):
    """Stream exam-ready answer tailored to target marks and subject."""
    subj_str = subject if subject and subject != "General / Not Specified" else "General Subject Knowledge"
    chain = get_qa_chain()
    for chunk in chain.stream({
        "question": question,
        "marks": str(marks),
        "subject": subj_str,
    }):
        yield chunk


def stream_writer_chain(topic: str, research: str, citation_style: str = "APA"):
    """Stream report generation chunk by chunk."""
    chain = get_writer_chain()
    for chunk in chain.stream({
        "topic": topic,
        "research": research,
        "citation_style": citation_style,
    }):
        yield chunk


def stream_critic_chain(report: str):
    """Stream critic's review chunk by chunk."""
    chain = get_critic_chain()
    for chunk in chain.stream({
        "report": report,
    }):
        yield chunk


def create_pdf_bytes(question: str, marks: int, subject: str, content: str) -> bytes:
    """Generate formatted PDF binary from answer text."""
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)
    epw = pdf.epw

    # Header Title
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(97, 175, 239)
    pdf.multi_cell(epw, 10, f"Exam Model Answer ({marks} Marks)", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(2)

    # Metadata
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(171, 178, 191)
    subj_label = subject if subject else "General"
    pdf.multi_cell(epw, 6, f"Subject: {subj_label}  |  Target Marks: {marks} Marks", new_x="LMARGIN", new_y="NEXT")
    pdf.multi_cell(epw, 6, f"Question: {question}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(4)

    # Body Content
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(220, 224, 230)

    for line in content.split("\n"):
        clean_line = line.strip()
        if not clean_line:
            pdf.ln(3)
            continue

        if clean_line.startswith("# "):
            pdf.set_font("Helvetica", "B", 14)
            pdf.set_text_color(97, 175, 239)
            text = clean_line[2:].replace("**", "").replace("*", "").replace("`", "")
            safe_txt = text.encode("latin-1", "replace").decode("latin-1")
            pdf.multi_cell(epw, 8, safe_txt, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(220, 224, 230)
        elif clean_line.startswith("## "):
            pdf.set_font("Helvetica", "B", 12)
            pdf.set_text_color(152, 195, 121)
            text = clean_line[3:].replace("**", "").replace("*", "").replace("`", "")
            safe_txt = text.encode("latin-1", "replace").decode("latin-1")
            pdf.multi_cell(epw, 7, safe_txt, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(220, 224, 230)
        elif clean_line.startswith("### "):
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(229, 192, 123)
            text = clean_line[4:].replace("**", "").replace("*", "").replace("`", "")
            safe_txt = text.encode("latin-1", "replace").decode("latin-1")
            pdf.multi_cell(epw, 6, safe_txt, new_x="LMARGIN", new_y="NEXT")
            pdf.set_font("Helvetica", "", 10)
            pdf.set_text_color(220, 224, 230)
        elif clean_line.startswith("- ") or clean_line.startswith("* "):
            text = clean_line[2:].replace("**", "").replace("*", "").replace("`", "")
            safe_txt = text.encode("latin-1", "replace").decode("latin-1")
            pdf.multi_cell(epw, 6, f"  - {safe_txt}", new_x="LMARGIN", new_y="NEXT")
        else:
            text = clean_line.replace("**", "").replace("*", "").replace("`", "")
            safe_txt = text.encode("latin-1", "replace").decode("latin-1")
            pdf.multi_cell(epw, 6, safe_txt, new_x="LMARGIN", new_y="NEXT")

    return bytes(pdf.output())


def create_docx_bytes(question: str, marks: int, subject: str, content: str) -> bytes:
    """Generate styled DOCX document from answer markdown."""
    from docx import Document
    from docx.shared import RGBColor
    
    doc = Document()
    heading = doc.add_heading(f"Exam Model Answer ({marks} Marks)", level=1)
    if heading.runs:
        heading.runs[0].font.color.rgb = RGBColor(33, 150, 243)
        
    p_meta = doc.add_paragraph()
    p_meta.add_run(f"Subject: ").bold = True
    p_meta.add_run(f"{subject or 'General'}\n")
    p_meta.add_run(f"Target Marks: ").bold = True
    p_meta.add_run(f"{marks} Marks\n")
    p_meta.add_run(f"Question: ").bold = True
    p_meta.add_run(f"{question}\n")
    
    doc.add_heading("Generated Answer", level=2)
    
    for line in content.split("\n"):
        clean_line = line.strip()
        if not clean_line:
            continue
        if clean_line.startswith("# "):
            doc.add_heading(clean_line[2:], level=1)
        elif clean_line.startswith("## "):
            doc.add_heading(clean_line[3:], level=2)
        elif clean_line.startswith("### "):
            doc.add_heading(clean_line[4:], level=3)
        elif clean_line.startswith("- ") or clean_line.startswith("* "):
            doc.add_paragraph(clean_line[2:], style='List Bullet')
        else:
            text = clean_line.replace("**", "").replace("*", "").replace("`", "")
            doc.add_paragraph(text)
            
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()

