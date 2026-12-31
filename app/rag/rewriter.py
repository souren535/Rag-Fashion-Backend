from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda
from app.rag.llm import llm

prompt = ChatPromptTemplate.from_messages([
  ("system", "Rewrite the last question so it makes sense without the chat history. "
              "keep details that still apply, such as item, size and budget."
              "do not answer it. Return only the question."),
  ("human", "HISTORY:\n{history}\n\nLAST QUESTION: {question}"),
])
rewriter = RunnableBranch(
  (lambda x:bool(x["history"]), prompt | llm | StrOutputParser()),
  RunnableLambda(lambda x: x["question"]),
)
