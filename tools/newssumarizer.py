from dotenv import load_dotenv
load_dotenv()

from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from rich import print
search_tool = TavilySearch(max_results=5)

# llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# prompt = ChatPromptTemplate.from_template(
#     """
#     You are a helpful assistant

#     summarize the following news into clear bullet points

#     {news}
#     """
# )

# chain = prompt | llm | StrOutputParser()

# response = search_tool.invoke({"query": "Latest AI news of 2026"})
# news_results = response["results"]

# result = chain.invoke({"news": news_results})

# print(result)

print(search_tool.name)
print(search_tool.description)
print(search_tool.args)
