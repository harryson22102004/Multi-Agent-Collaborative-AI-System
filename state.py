from typing import TypedDict

class AgentState(TypedDict, total=False):
    task: str
    plan: list[str]
    research: str
    code: str
    review_feedback: str
    iteration: int
    status: str
