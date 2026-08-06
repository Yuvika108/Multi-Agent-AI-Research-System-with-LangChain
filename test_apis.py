import os
from dotenv import load_dotenv

load_dotenv()

print("Testing Gemini...")
from langchain_google_genai import ChatGoogleGenerativeAI
try:
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0, max_retries=1)
    res = llm.invoke("Hello")
    print("Gemini works:", res.content)
except Exception as e:
    print("Gemini Error:", e)

print("\nTesting OpenAI...")
from langchain_openai import ChatOpenAI
try:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, max_retries=0, timeout=5)
    res = llm.invoke("Hello")
    print("OpenAI works:", res.content[:20])
except Exception as e:
    print("OpenAI Error:", e)

print("\nTesting Tavily...")
from tavily import TavilyClient
try:
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        print("Tavily Error: TAVILY_API_KEY is not set.")
    else:
        tavily = TavilyClient(api_key=api_key)
        results = tavily.search(query="test", max_results=1)
        title = results.get("results", [{}])[0].get("title", "N/A")
        print("Tavily works:", title)
except Exception as e:
    print("Tavily Error:", e)

