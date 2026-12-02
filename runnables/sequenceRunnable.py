from dotenv import load_dotenv
load_dotenv()

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Prompt template
prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in simple words"
)

# 2. model
model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

# 3. Output parser
parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke("Machine Learning")
print(result)

# # step-by-step manual flow

# # Format the prompt
# formatted_prompt = prompt.format_messages(topic="Machine Learning")

# # call the model manually
# response = model.invoke(formatted_prompt)

# # parse the output manually
# final_output = parser.parse(response.text)

# print(final_output)
