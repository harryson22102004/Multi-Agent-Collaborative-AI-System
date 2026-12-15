import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from workflow import run_task

app = FastAPI(title="Multi-Agent Collaborative AI API", version="1.0.0")

class TaskRequest(BaseModel):
    task: str = Field(min_length=3, max_length=4000)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/run")
def run(request: TaskRequest):
    if not os.getenv("OPENAI_API_KEY"):
        raise HTTPException(status_code=503, detail="Set OPENAI_API_KEY to run the agent workflow.")
    try:
        result = run_task(request.task)
        return {key: result.get(key) for key in ("plan", "research", "code", "review_feedback", "iteration", "status")}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
