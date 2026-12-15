from langgraph.graph import END, StateGraph
from state import AgentState
from planner import PlannerAgent
from researcher import ResearcherAgent
from coder import CoderAgent
from reviewer import ReviewerAgent

def route_after_review(state: AgentState) -> str:
    if state.get("status") == "done" or state.get("iteration", 0) >= 3:
        return "done"
    return "coding"

def build_workflow():
    graph = StateGraph(AgentState)
    graph.add_node("planner", PlannerAgent())
    graph.add_node("researcher", ResearcherAgent())
    graph.add_node("coder", CoderAgent())
    graph.add_node("reviewer", ReviewerAgent())
    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "coder")
    graph.add_edge("coder", "reviewer")
    graph.add_conditional_edges("reviewer", route_after_review, {"coding": "coder", "done": END})
    return graph.compile()

def run_task(task: str):
    if not task.strip():
        raise ValueError("task must not be empty")
    app = build_workflow()
    return app.invoke({"task": task, "plan": [], "research": "", "code": "",
                       "review_feedback": "", "iteration": 0, "status": "planning"})
