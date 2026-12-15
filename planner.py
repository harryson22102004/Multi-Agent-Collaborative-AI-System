from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from state import AgentState

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Create a concise, ordered implementation plan. Return one actionable step per line, numbered."),
    ("human", "Task: {task}")
])

class PlannerAgent:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.chain = PROMPT | ChatOpenAI(model=model, temperature=0)

    def __call__(self, state: AgentState) -> AgentState:
        result = self.chain.invoke({"task": state["task"]})
        steps = [line.strip(" -\t") for line in result.content.splitlines() if line.strip()]
        return {**state, "plan": steps, "status": "researching"}
