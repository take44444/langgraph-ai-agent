from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

class TaskExecutor:
  def __init__(self, llm: ChatOpenAI):
    self.llm = llm

  def run(self, query: str) -> str:
    prompt = ChatPromptTemplate.from_template(
      "次のタスクを実行し、詳細な回答を提供してください。\n\n"
      "タスク: {query}\n\n"
      "要件:\n"
      # "1. 必要に応じて提供されたツールを使用してください。\n"
      "1. 実行は徹底的かつ包括的に行ってください。\n"
      "2. 可能な限り具体的な事実やデータを提供してください。\n"
      "3. 発見した内容を明確に要約してください。\n"
    )
    chain = prompt | self.llm | StrOutputParser()
    return chain.invoke({"query": query})
