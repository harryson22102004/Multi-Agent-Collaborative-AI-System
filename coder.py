from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from state import AgentState

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "You are a careful software engineer. Produce a proposed implementation or pseudocode with assumptions, edge cases, and tests. Incorporate review feedback when provided."),
    ("human", "Task: {task}\nPlan:\n{plan}\nResearch:\n{research}\nReview feedback:\n{feedback}")
])

class CoderAgent:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.chain = PROMPT | ChatOpenAI(model=model, temperature=0)

    def __call__(self, state: AgentState) -> AgentState:
        result = self.chain.invoke({
            "task": state["task"],
            "plan": "\n".join(state.get("plan", [])),
            "research": state.get("research", ""),
            "feedback": state.get("review_feedback", "")
        })
        return {**state, "code": result.content, "status": "reviewing"}
