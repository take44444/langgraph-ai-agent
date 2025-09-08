import operator
from typing import Annotated, Any, Optional
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph
from langchain_openai import ChatOpenAI

from agent.passive_goal_creator import PassiveGoalCreator
from agent.prompt_optimizer import PromptOptimizer
from agent.response_optimizer import ResponseOptimizer
from agent.query_decomposer import QueryDecomposer
from agent.task_executor import TaskExecutor
from agent.result_aggregator import ResultAggregator

class SinglePathPlanGenerationState(BaseModel):
  query: str = Field(..., description="ユーザーが入力したクエリ")
  goal: str = Field(default="", description="目標")
  optimized_goal: str = Field(default="", description="最適化された目標")
  optimized_response: str = Field(default="", description="最適化されたレスポンス定義")
  tasks: list[str] = Field(default_factory=list, description="実行するタスクのリスト")
  current_task_index: int = Field(default=0, description="現在実行中のタスクの番号")
  results: Annotated[list[str], operator.add] = Field(
    default_factory=list, description="実行済みタスクの結果リスト"
  )
  final_output: str = Field(default="", description="最終的な出力結果")

class SinglePathPlanGenerator:
  def __init__(self, llm: Optional[ChatOpenAI] = None):
    if llm is None:
      llm = ChatOpenAI(model='gpt-5-nano', temperature=0.0)
    self.passive_goal_creator = PassiveGoalCreator(llm)
    self.prompt_optimizer = PromptOptimizer(llm)
    self.response_optimizer = ResponseOptimizer(llm)
    self.query_decomposer = QueryDecomposer(llm)
    self.task_executor = TaskExecutor(llm)
    self.result_aggregator = ResultAggregator(llm)

    self.graph = (
      StateGraph(SinglePathPlanGenerationState)
      .add_node("passive_goal_creator", self._passive_goal_creator)
      .add_node("prompt_optimizer", self._prompt_optimizer)
      .add_node("response_optimizer", self._response_optimizer)
      .add_node("query_decomposer", self._query_decomposer)
      .add_node("task_executor", self._task_executor)
      .add_node("result_aggregator", self._result_aggregator)
      .set_entry_point("passive_goal_creator")
      .add_edge("passive_goal_creator", "prompt_optimizer")
      .add_edge("prompt_optimizer", "response_optimizer")
      .add_edge("response_optimizer", "query_decomposer")
      .add_conditional_edges(
        "query_decomposer",
        lambda s: len(s.tasks) > 0,
        { True: "task_executor", False: "result_aggregator" },
      )
      .add_conditional_edges(
        "task_executor",
        lambda s: s.current_task_index < len(s.tasks),
        { True: "task_executor", False: "result_aggregator" },
      )
      .set_finish_point("result_aggregator")
      .compile(name="SinglePathPlanGenerator")
    )

  def _passive_goal_creator(self, state: SinglePathPlanGenerationState) -> dict[str, Any]:
    return {
      "goal": self.passive_goal_creator.run(state.query).text,
    }

  def _prompt_optimizer(self, state: SinglePathPlanGenerationState) -> dict[str, Any]:
    return {
      "optimized_goal": self.prompt_optimizer.run(state.goal).text,
    }

  def _response_optimizer(self, state: SinglePathPlanGenerationState) -> dict[str, Any]:
    return {
      "optimized_response": self.response_optimizer.run(state.optimized_goal),
    }

  def _query_decomposer(self, state: SinglePathPlanGenerationState) -> dict[str, Any]:
    return {
      "tasks": self.query_decomposer.run(state.optimized_goal).values,
      "current_task_index": 0,
    }

  def _task_executor(self, state: SinglePathPlanGenerationState) -> dict[str, Any]:
    return {
      "results": [self.task_executor.run(state.tasks[state.current_task_index])],
      "current_task_index": state.current_task_index + 1,
    }

  def _result_aggregator(self, state: SinglePathPlanGenerationState) -> dict[str, Any]:
    return {
      "final_output": self.result_aggregator.run(
        state.optimized_goal,
        state.results,
        state.optimized_response,
      ),
    }

graph = SinglePathPlanGenerator().graph
