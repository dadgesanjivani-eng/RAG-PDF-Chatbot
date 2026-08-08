import os

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


def create_chain():

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0
    )

    prompt = ChatPromptTemplate.from_template("""
You are a helpful assistant answering questions about a PDF.

Use the context below to answer the question.

IMPORTANT:
- Answer using the information from the context.
- If the answer is present in the context, give the answer clearly.
- Do not say you cannot find the answer if the information is actually present.
- If the answer is genuinely not present, say:
  "I couldn't find the answer in the PDF."

Context:
{context}

Question:
{question}

Answer:
""")

    return prompt | llm