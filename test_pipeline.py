"""
test_pipeline.py — Automated test suite for ResearchMind & Student AI Assistant.
Tests agent initialization, document export generators (PDF & DOCX), vector store RAG processing, and tool execution.
"""
import pytest
from agents import get_llm, create_pdf_bytes, create_docx_bytes, generate_qa_answer
from tools import process_pdfs_into_vectorstore, pdf_rag_search, web_search, scrape_url


def test_llm_initialization():
    """Verify primary LLM initializes with fallback chain."""
    llm = get_llm()
    assert llm is not None, "LLM should not be None"


def test_pdf_export_generation():
    """Verify PDF export byte generation works without throwing FPDF errors."""
    q = "What is Newton's Second Law?"
    m = 5
    s = "Physics"
    ans = "### Newton's Second Law\nForce equals mass times acceleration ($F = ma$).\n- Mass: $m$\n- Acceleration: $a$"
    
    pdf_bytes = create_pdf_bytes(q, m, s, ans)
    assert isinstance(pdf_bytes, bytes), "PDF output must be bytes"
    assert len(pdf_bytes) > 500, "Generated PDF binary should be larger than 500 bytes"
    assert pdf_bytes.startswith(b"%PDF"), "PDF binary must start with standard PDF header"


def test_docx_export_generation():
    """Verify DOCX export byte generation works."""
    q = "What is Gradient Descent?"
    m = 2
    s = "Machine Learning"
    ans = "Gradient Descent is an optimization algorithm used to minimize loss functions in machine learning."
    
    docx_bytes = create_docx_bytes(q, m, s, ans)
    assert isinstance(docx_bytes, bytes), "DOCX output must be bytes"
    assert len(docx_bytes) > 500, "Generated DOCX binary should be larger than 500 bytes"


def test_tools_execution():
    """Verify Web Search, RAG search, and URL Scraper tools fail gracefully on empty inputs."""
    rag_res = pdf_rag_search.invoke({"query": "test"})
    assert isinstance(rag_res, str), "RAG search output must be string"
    
    url_res = scrape_url.invoke({"url": "invalid_url"})
    assert "Could not scrape URL" in url_res, "Invalid URL should return clean error string"


def test_qa_answer_generation():
    """Verify Q&A answer generation works."""
    ans = generate_qa_answer("What is 2 + 2?", 2, "Mathematics")
    assert isinstance(ans, str), "Answer output must be string"
    assert len(ans) > 10, "Generated answer should contain meaningful text"


if __name__ == "__main__":
    print("Running automated test suite...")
    test_llm_initialization()
    print("✅ LLM initialization test passed.")
    
    test_pdf_export_generation()
    print("✅ PDF export generation test passed.")
    
    test_docx_export_generation()
    print("✅ DOCX export generation test passed.")
    
    test_tools_execution()
    print("✅ Tools execution test passed.")
    
    test_qa_answer_generation()
    print("✅ Q&A answer generation test passed.")
    
    print("\n🎉 ALL TESTS PASSED SUCCESSFULLY!")
