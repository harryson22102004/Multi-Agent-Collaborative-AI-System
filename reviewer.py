from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from state import AgentState

PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Review the proposed solution for correctness, security, edge cases, and testability. Start your response with APPROVED only if there are no blocking issues. Otherwise list concrete fixes."),
    ("human", "Task: {task}\nProposed solution:\n{code}")
])

class ReviewerAgent:
    def __init__(self, model: str = "gpt-4o-mini"):
        self.chain = PROMPT | ChatOpenAI(model=model, temperature=0)

    def __call__(self, state: AgentState) -> AgentState:
        result = self.chain.invoke({"task": state["task"], "code": state.get("code", "")})
        approved = result.content.strip().upper().startswith("APPROVED")
        return {
            **state,
            "review_feedback": result.content,
            "iteration": state.get("iteration", 0) + 1,
            "status": "done" if approved else "coding"
        }
