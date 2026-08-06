import os
import io
from pathlib import Path
from dotenv import load_dotenv

import requests
from bs4 import BeautifulSoup
from tavily import TavilyClient
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import pypdf

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env")

# Global in-memory vectorstore reference for PDF RAG retrieval
_pdf_vectorstore = None
_embeddings = None


def get_embeddings():
    """Get robust embeddings model (local HuggingFace with Google/OpenAI fallback)."""
    global _embeddings
    if _embeddings is not None:
        return _embeddings
    
    if os.environ.get("GOOGLE_API_KEY"):
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            _embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            return _embeddings
        except Exception:
            pass
            
    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        try:
            from langchain_openai import OpenAIEmbeddings
            _embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=openai_api_key)
            return _embeddings
        except Exception:
            pass

    # Default robust local offline embeddings
    _embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    return _embeddings


def process_pdfs_into_vectorstore(uploaded_files):
    """
    Extract text, chunk, embed, and index uploaded PDF documents into a FAISS vector store.
    Returns (vectorstore, total_chunks, file_summary).
    """
    global _pdf_vectorstore
    
    if not uploaded_files:
        _pdf_vectorstore = None
        return None, 0, []

    documents = []
    file_summary = []

    for file in uploaded_files:
        try:
            if hasattr(file, "read"):
                file_bytes = file.read()
                file.seek(0)
                filename = getattr(file, "name", "uploaded_doc.pdf")
            elif isinstance(file, bytes):
                file_bytes = file
                filename = "document.pdf"
            else:
                continue

            reader = pypdf.PdfReader(io.BytesIO(file_bytes))
            file_text_count = 0
            page_count = len(reader.pages)

            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append({
                        "text": text.strip(),
                        "source": filename,
                        "page": page_num,
                    })
                    file_text_count += len(text.strip())

            file_summary.append({
                "filename": filename,
                "pages": page_count,
                "char_count": file_text_count,
            })
        except Exception as err:
            file_summary.append({
                "filename": getattr(file, "name", "unknown.pdf"),
                "error": str(err),
            })

    if not documents:
        _pdf_vectorstore = None
        return None, 0, file_summary

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    texts = []
    metadatas = []
    for doc in documents:
        chunks = text_splitter.split_text(doc["text"])
        for chunk in chunks:
            texts.append(chunk)
            metadatas.append({
                "source": doc["source"],
                "page": doc["page"],
            })

    embeddings = get_embeddings()
    _pdf_vectorstore = FAISS.from_texts(
        texts=texts,
        embedding=embeddings,
        metadatas=metadatas,
    )

    return _pdf_vectorstore, len(texts), file_summary


@tool
def pdf_rag_search(query: str) -> str:
    """Search uploaded PDF documents for relevant passages matching the research query."""
    global _pdf_vectorstore
    if _pdf_vectorstore is None:
        return "No uploaded PDF documents available in vector store for RAG search."
    try:
        results = _pdf_vectorstore.similarity_search(query, k=5)
        if not results:
            return "No relevant context found in uploaded PDFs for query."

        output = []
        for idx, doc in enumerate(results, start=1):
            src = doc.metadata.get("source", "PDF")
            pg = doc.metadata.get("page", 1)
            output.append(
                f"[Excerpt {idx} | Source: {src} (Page {pg})]\n{doc.page_content.strip()}\n"
            )
        return "\n----\n".join(output)
    except Exception as e:
        return f"PDF RAG Search error: {str(e)}"


@tool
def web_search(query: str) -> str:
    """Search the web for recent and reliable information on a topic. Returns titles, URLs and snippets."""
    try:
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            return "Web search error: TAVILY_API_KEY is not set. Add it to the .env file."
        tavily = TavilyClient(api_key=api_key)
        results = tavily.search(query=query, max_results=5)
        out = []
        for r in results.get("results", []):
            out.append(
                f"Title: {r.get('title', 'N/A')}\nURL: {r.get('url', 'N/A')}\nSnippet: {r.get('content', '')[:300]}\n"
            )
        if not out:
            return "No relevant search results found."
        return "\n----\n".join(out)
    except Exception as e:
        return f"Web search error: {str(e)}"


@tool
def scrape_url(url: str) -> str:
    """Scrape and return clean text content from a given URL for deeper reading."""
    try:
        if not url or not isinstance(url, str) or not url.startswith(("http://", "https://")):
            return "Could not scrape URL: Invalid or missing URL scheme."
        
        try:
            resp = requests.get(url, timeout=4, headers={"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"})
        except requests.exceptions.SSLError:
            resp = requests.get(url, timeout=4, headers={"User-Agent": "Mozilla/5.0"}, verify=False)

        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        text = soup.get_text(separator=" ", strip=True)
        return text[:3000] if text else "No text content extracted from page."
    except Exception as e:
        return f"Could not scrape URL: {str(e)}"
