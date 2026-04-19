import os

from dotenv import load_dotenv
from langchain_core.globals import set_verbose, set_debug
from langchain_groq.chat_models import ChatGroq
from langchain_ollama import ChatOllama
from langgraph.constants import END
from langgraph.graph import StateGraph
from langgraph.prebuilt import create_react_agent

from agent.prompts import *
from agent.states import *
from agent.tools import write_file, read_file, get_current_directory, list_files, list_file

_ = load_dotenv()

set_debug(False)
set_verbose(False)

def _build_llm():
    """
    Build an LLM client with local-first strategy.

    LLM_PROVIDER options:
    - ollama: use local Ollama only
    - groq: use Groq only
    - auto (default): try Ollama first, fallback to Groq
    """
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")
    groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

    def build_ollama():
        return ChatOllama(model=ollama_model, temperature=0)

    def build_groq():
        return ChatGroq(model=groq_model)

    if provider == "ollama":
        return build_ollama()
    if provider == "groq":
        return build_groq()

    # auto: prefer local Ollama and fallback to Groq if unavailable.
    try:
        llm_client = build_ollama()
        llm_client.invoke("ping")
        return llm_client
    except Exception:
        return build_groq()


llm = _build_llm()


class CoderFileOutput(BaseModel):
    content: str = Field(description="Complete file content to write to the target filepath.")


def planner_agent(state: dict) -> dict:
    """Converts user prompt into a structured Plan."""
    user_prompt = state["user_prompt"]
    resp = llm.with_structured_output(Plan).invoke(
        planner_prompt(user_prompt)
    )
    if resp is None:
        raise ValueError("Planner did not return a valid response.")
    return {"plan": resp}


def architect_agent(state: dict) -> dict:
    """Creates TaskPlan from Plan."""
    plan: Plan = state["plan"]
    resp = llm.with_structured_output(TaskPlan).invoke(
        architect_prompt(plan=plan.model_dump_json())
    )
    if resp is None:
        raise ValueError("Planner did not return a valid response.")

    resp.plan = plan
    print(resp.model_dump_json())
    return {"task_plan": resp}


def coder_agent(state: dict) -> dict:
    """LangGraph tool-using coder agent."""
    coder_state: CoderState = state.get("coder_state")
    if coder_state is None:
        coder_state = CoderState(task_plan=state["task_plan"], current_step_idx=0)

    steps = coder_state.task_plan.implementation_steps
    if coder_state.current_step_idx >= len(steps):
        return {"coder_state": coder_state, "status": "DONE"}

    current_task = steps[coder_state.current_step_idx]
    existing_content = read_file.run(current_task.filepath)
    file_existed_before = bool(existing_content)

    system_prompt = coder_system_prompt()
    user_prompt = (
        f"Task: {current_task.task_description}\n"
        f"File: {current_task.filepath}\n"
        f"Existing content:\n{existing_content}\n"
        "Use write_file(path, content) to save your changes."
    )

    coder_tools = [read_file, write_file, list_files, list_file, get_current_directory]
    react_agent = create_react_agent(llm, coder_tools)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    try:
        react_agent.invoke({"messages": messages})
    except Exception as exc:
        # Recover from occasional tool-hallucination where model calls non-registered tools.
        if "was not in request.tools" not in str(exc):
            raise
        retry_messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    user_prompt
                    + "\n\nStrict requirement: use only read_file, write_file, list_files, "
                    "get_current_directory. Do not call any repo_browser.* tool."
                ),
            },
        ]
        react_agent.invoke({"messages": retry_messages})

    updated_content = read_file.run(current_task.filepath)
    file_changed = updated_content != existing_content
    file_created = (not file_existed_before) and bool(updated_content)
    if not (file_changed or file_created):
        # Retry once with a strict instruction if the first attempt was a no-op.
        forced_retry_messages = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    user_prompt
                    + "\n\nThis is a retry because you did not write the target file in the previous attempt."
                    + f"\nYou MUST call write_file(path='{current_task.filepath}', content='...') in this response."
                    + "\nDo not finish without calling write_file exactly once for this target file."
                ),
            },
        ]
        react_agent.invoke({"messages": forced_retry_messages})

        updated_content = read_file.run(current_task.filepath)
        file_changed = updated_content != existing_content
        file_created = (not file_existed_before) and bool(updated_content)
        if not (file_changed or file_created):
            # Final fallback: generate content directly and write from Python side.
            fallback_prompt = (
                f"You failed to write file via tools twice.\n"
                f"Return ONLY the full content for this file: {current_task.filepath}\n\n"
                f"Task:\n{current_task.task_description}\n\n"
                f"Existing content:\n{existing_content}\n"
            )
            fallback_resp = llm.with_structured_output(CoderFileOutput).invoke(fallback_prompt)
            if fallback_resp is None:
                raise ValueError(
                    f"Coder step did not write/update '{current_task.filepath}'. "
                    "Fallback content generation also failed."
                )
            from agent.tools import safe_path_for_project, PROJECT_ROOT
            fp = safe_path_for_project(current_task.filepath)
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(fallback_resp.content, encoding="utf-8")

    coder_state.current_step_idx += 1
    return {"coder_state": coder_state}


graph = StateGraph(dict)

graph.add_node("planner", planner_agent)
graph.add_node("architect", architect_agent)
graph.add_node("coder", coder_agent)

graph.add_edge("planner", "architect")
graph.add_edge("architect", "coder")
graph.add_conditional_edges(
    "coder",
    lambda s: "END" if s.get("status") == "DONE" else "coder",
    {"END": END, "coder": "coder"}
)

graph.set_entry_point("planner")
agent = graph.compile()
if __name__ == "__main__":
    result = agent.invoke({"user_prompt": "Build a colourful modern todo app in html css and js"},
                          {"recursion_limit": 100})
    print("Final State:", result)
