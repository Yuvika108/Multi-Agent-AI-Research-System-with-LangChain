# Multi-Agent AI Research System with LangChain

A Streamlit-based multi-agent research assistant that can:
- generate exam-style answers from a prompt,
- search uploaded PDF documents for grounded context,
- search the web for recent information,
- and produce research-backed outputs with a multi-step agent workflow.

## Features

- Student AI Q&A generator for exam answers
- PDF RAG pipeline using FAISS and embeddings
- Web search via Tavily
- Multi-provider LLM support (Groq, Gemini, OpenAI)
- Streamlit-based interactive UI

## Project Structure

- app.py: main Streamlit application
- agents.py: agent orchestration and LLM setup
- tools.py: PDF processing, web search, and scraping tools
- pipeline.py: pipeline workflow logic
- test_apis.py, test_openai.py, test_pipeline.py: validation scripts
- requirements.txt: Python dependencies

## Requirements

- Python 3.10+
- A virtual environment is recommended

## Installation

1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a .env file in the project root with the following variables:

```env
OPENAI_API_KEY=your_openai_key
GOOGLE_API_KEY=your_google_key
GROQ_API_KEY=your_groq_key
TAVILY_API_KEY=your_tavily_key
```

## Run the App

You can start the app with:

```bash
streamlit run app.py
```

Or use the provided shell script:

```bash
./start_app.sh
```

## Notes

- The app uses environment variables for API credentials.
- If you do not provide a provider key, some features may fall back to available providers or disable that capability.
- For local development, ensure your Python environment is activated before running the app.
