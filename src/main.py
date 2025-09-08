from langfuse.langchain import CallbackHandler

from agent.settings import Settings
from agent.graph import SinglePathPlanGenerator, SinglePathPlanGenerationState

settings = Settings()
langfuse_handler = CallbackHandler()

graph = (
  SinglePathPlanGenerator(ChatOpenAI(model='gpt-5-nano', temperature=0.0))
  .graph.with_config({"callbacks": [langfuse_handler]})
)

initial_state = SinglePathPlanGenerationState(
  query=""
)
final_state = graph.invoke(initial_state)
print("Final Output:\n", final_state.get("final_output", "Failed to generate final response."))
