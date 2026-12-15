from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from state import AgentState

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Act as a technical researcher. Summarize relevant design choices, risks, and implementation guidance. Do not invent sources."),
    ("human", "Task: {task}\nPlan:\n{plan}")
])

class ResearcherAgent:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.chain = PROMPT | ChatOpenAI(model=model, temperature=0)

    def __call__(self, state: AgentState) -> AgentState:
        result = self.chain.invoke({"task": state["task"], "plan": "\n".join(state.get("plan", []))})
        return {**state, "research": result.content, "status": "coding"}
