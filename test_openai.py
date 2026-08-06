import os
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()
apikey = os.getenv("OPENAI_API_KEY")
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=apikey)
print("Invoking LLM...")
res = llm.invoke("Hello!")
print(res)
