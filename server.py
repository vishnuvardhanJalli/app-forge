import asyncio
import json
import pathlib
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from agent.tools import PROJECT_ROOT


@asynccontextmanager
async def lifespan(app: FastAPI):
    PROJECT_ROOT.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(lifespan=lifespan)

STATIC_DIR = pathlib.Path(__file__).parent / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def run_agent_streaming(user_prompt: str):
    """Run the LangGraph agent with .stream() and yield SSE events."""
    from agent.graph import agent

    yield _sse("status", {"node": "start", "message": f"Starting generation for: {user_prompt}"})

    try:
        for event in agent.stream(
            {"user_prompt": user_prompt},
            {"recursion_limit": 100},
            stream_mode="updates",
        ):
            for node_name, node_output in event.items():
                if node_name == "planner":
                    plan = node_output.get("plan")
                    if plan:
                        yield _sse("node_complete", {
                            "node": "planner",
                            "message": "Plan created",
                            "details": {
                                "name": plan.name,
                                "description": plan.description,
                                "techstack": plan.techstack,
                                "features": plan.features,
                                "files": [{"path": f.path, "purpose": f.purpose} for f in plan.files],
                            },
                        })

                elif node_name == "architect":
                    task_plan = node_output.get("task_plan")
                    if task_plan:
                        steps = [
                            {"filepath": s.filepath, "task": s.task_description[:120]}
                            for s in task_plan.implementation_steps
                        ]
                        yield _sse("node_complete", {
                            "node": "architect",
                            "message": f"Task plan ready — {len(steps)} implementation steps",
                            "details": {"steps": steps},
                        })

                elif node_name == "coder":
                    coder_state = node_output.get("coder_state")
                    status = node_output.get("status")
                    if status == "DONE":
                        files = []
                        for f in PROJECT_ROOT.rglob("*"):
                            if f.is_file():
                                files.append(str(f.relative_to(PROJECT_ROOT)))
                        yield _sse("done", {
                            "node": "coder",
                            "message": "All tasks completed!",
                            "project_path": str(PROJECT_ROOT),
                            "files": files,
                        })
                    elif coder_state:
                        idx = coder_state.current_step_idx
                        total = len(coder_state.task_plan.implementation_steps)
                        current = coder_state.task_plan.implementation_steps[idx - 1] if idx > 0 else None
                        yield _sse("coder_step", {
                            "node": "coder",
                            "message": f"Step {idx}/{total} complete",
                            "step_index": idx,
                            "total_steps": total,
                            "filepath": current.filepath if current else "",
                        })

    except Exception as exc:
        yield _sse("error", {"message": str(exc)})


@app.get("/", response_class=HTMLResponse)
async def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/generate")
async def generate(prompt: str):
    async def event_stream():
        loop = asyncio.get_event_loop()
        gen = run_agent_streaming(prompt)
        for chunk in gen:
            yield chunk
            await asyncio.sleep(0)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
