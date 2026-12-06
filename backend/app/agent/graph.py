"""Agent graph: LLM + tool loop with Human-in-the-Loop approval."""

from __future__ import annotations

import inspect
import json
import os
import sqlite3
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import interrupt

from backend.app.agent.prompts import SYSTEM_PROMPT
from backend.app.agent.throttle import invoke_limited
from backend.app.config.llm import get_llm
from backend.app.config.settings import get_settings
from backend.app.memory.store import ConversationIndex, PreferenceStore
from backend.app.tools import tools as tool_module
from backend.app.tools.tools import ToolError


class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    tool_rounds: int


def _request_approval(question: str, options: list[str]) -> str:
    """Ask the user to approve a real decision. Never use it to collect missing details."""
    return "approval requested"


TOOL_FUNCTIONS: dict[str, Any] = {
    "resolve_location": tool_module.resolve_location,
    "search_flights": tool_module.search_flights,
    "search_hotels": tool_module.search_hotels,
    "get_weather_forecast": tool_module.get_weather_forecast,
    "list_calendar_events": tool_module.list_calendar_events,
    "add_calendar_event": tool_module.add_calendar_event,
    "search_guide": tool_module.search_guide,
    "list_preferences": tool_module.list_preferences,
    "save_preferences": tool_module.save_preferences,
    "delete_preferences": tool_module.delete_preferences,
}

_BIND_TOOLS = list(TOOL_FUNCTIONS.values()) + [_request_approval]

MAX_TOOL_ROUNDS = 8


def _is_approval_call(name: str) -> bool:
    return (name or "").lstrip("_") == "request_approval"


def _answer_approved(answer: str) -> bool:
    text = (answer or "").strip().lower()
    return not (text.startswith("nu") or text.startswith("no"))


def _agent_node(state: AgentState, llm: Runnable) -> dict:
    model = llm.bind_tools(_BIND_TOOLS)
    response = invoke_limited(
        model,
        [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]],
        throttle=isinstance(llm, ChatGoogleGenerativeAI),
    )
    return {"messages": [response]}


def _tools_node(state: AgentState) -> dict:
    message = state["messages"][-1]
    tool_calls = list(message.tool_calls or [])

    approval_calls = [tc for tc in tool_calls if _is_approval_call(tc["name"])]
    if approval_calls:
        tc = approval_calls[0]
        args = tc.get("args") or {}
        payload = {
            "question": str(args.get("question", "")),
            "options": [str(o) for o in args.get("options", [])],
        }
        # Suspends on the first pass; returns the user's answer on resume.
        result = interrupt(payload)
        answer = (
            str(result.get("answer", ""))
            if isinstance(result, dict)
            else str(result or "")
        )
        approved = _answer_approved(answer)
        outputs = []
        for call in tool_calls:
            name = call["name"]
            call_args = call.get("args") or {}
            if _is_approval_call(name):
                outputs.append(
                    ToolMessage(
                        content=json.dumps(result, ensure_ascii=False),
                        tool_call_id=call["id"],
                        name=name,
                    )
                )
                continue
            if not approved:
                outputs.append(
                    ToolMessage(
                        content=json.dumps(
                            {"skipped": "user did not approve"}, ensure_ascii=False
                        ),
                        tool_call_id=call["id"],
                        name=name,
                    )
                )
                continue
            func = TOOL_FUNCTIONS.get(name)
            if func is None:
                outputs.append(
                    ToolMessage(content=f"error: unknown tool {name}", tool_call_id=call["id"], name=name)
                )
                continue
            try:
                signature = inspect.signature(func)
                clean_args = {
                    k: v for k, v in call_args.items() if k in signature.parameters
                }
                content = json.dumps(func(**clean_args), ensure_ascii=False, default=str)
            except Exception as exc:  # noqa: BLE001 - surface any failure
                content = f"error: {exc}"
            outputs.append(ToolMessage(content=content, tool_call_id=call["id"], name=name))
        return {"messages": outputs, "tool_rounds": (state.get("tool_rounds") or 0) + 1}

    outputs = []
    for tc in tool_calls:
        name = tc["name"]
        args = tc.get("args") or {}
        func = TOOL_FUNCTIONS.get(name)
        if func is None:
            outputs.append(
                ToolMessage(content=f"error: unknown tool {name}", tool_call_id=tc["id"], name=name)
            )
            continue
        try:
            signature = inspect.signature(func)
            clean_args = {k: v for k, v in args.items() if k in signature.parameters}
            result = func(**clean_args)
            content = json.dumps(result, ensure_ascii=False, default=str)
        except ToolError as exc:
            content = f"error: {exc}"
        except Exception as exc:  # noqa: BLE001 - surface any failure to the model
            content = f"error: {exc}"
        outputs.append(ToolMessage(content=content, tool_call_id=tc["id"], name=name))
    return {"messages": outputs, "tool_rounds": (state.get("tool_rounds") or 0) + 1}


def _route(state: AgentState) -> str:
    message = state["messages"][-1]
    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
        if (state.get("tool_rounds") or 0) >= MAX_TOOL_ROUNDS:
            return "finalize"
        return "tools"
    return END


def _finalize_node(state: AgentState, llm: Runnable) -> dict:
    history = list(state["messages"])
    if history and isinstance(history[-1], AIMessage):
        history = history[:-1]
    note = HumanMessage(
        content=(
            "Stop calling tools. Using only the information already gathered, "
            "give your best final answer to the user now. Do not call any tools."
        )
    )
    response = invoke_limited(
        llm,
        [SystemMessage(content=SYSTEM_PROMPT), *history, note],
        throttle=isinstance(llm, ChatGoogleGenerativeAI),
    )
    return {"messages": [response]}


def build_graph(checkpointer, llm: Runnable | None = None):
    llm = llm or get_llm()

    def agent_node(state: AgentState) -> dict:
        return _agent_node(state, llm)

    def finalize_node(state: AgentState) -> dict:
        return _finalize_node(state, llm)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", _tools_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent", _route, {"tools": "tools", "finalize": "finalize", END: END}
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("finalize", END)
    return graph.compile(checkpointer=checkpointer)


_graph = None
_preference_store: PreferenceStore | None = None
_conversation_index: ConversationIndex | None = None


def get_preference_store() -> PreferenceStore:
    global _preference_store
    if _preference_store is None:
        settings = get_settings()
        os.makedirs(settings.data_dir, exist_ok=True)
        _preference_store = PreferenceStore(
            os.path.join(settings.data_dir, "preferences.sqlite")
        )
    return _preference_store


def get_conversation_index() -> ConversationIndex:
    global _conversation_index
    if _conversation_index is None:
        settings = get_settings()
        os.makedirs(settings.data_dir, exist_ok=True)
        _conversation_index = ConversationIndex(
            os.path.join(settings.data_dir, "conversations.sqlite")
        )
    return _conversation_index


def get_graph():
    global _graph
    if _graph is None:
        settings = get_settings()
        os.makedirs(settings.data_dir, exist_ok=True)
        conn = sqlite3.connect(
            os.path.join(settings.data_dir, "checkpoints.sqlite"),
            check_same_thread=False,
        )
        saver = SqliteSaver(conn)
        _graph = build_graph(saver)
    return _graph
