"""FastAPI application exposing the conversational agent API."""

from __future__ import annotations

import os
from uuid import uuid4

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from backend.app.agent import graph as agent_graph
from backend.app.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationResponse,
    HistoryMessage,
    PendingApproval,
    PreferencesResponse,
    ToolCallEntry,
)
from backend.app.tools import tools as tool_module
from langgraph.types import Command

app = FastAPI(title="Holiday Planning Service", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


def _pending_interrupt(graph, config: dict) -> dict | None:
    snapshot = graph.get_state(config)
    if not snapshot:
        return None
    for task in snapshot.tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        for intr in interrupts:
            value = getattr(intr, "value", None)
            if value:
                return value
    return None


def _content_text(message: BaseMessage) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


def _role_name(message: BaseMessage) -> str:
    if isinstance(message, HumanMessage):
        return "user"
    if isinstance(message, AIMessage):
        return "assistant"
    if message.__class__.__name__ == "ToolMessage":
        return "tool"
    return "assistant"


def _serialize_message(message: BaseMessage) -> HistoryMessage:
    tool_calls = []
    for tc in getattr(message, "tool_calls", None) or []:
        tool_calls.append(
            ToolCallEntry(
                id=tc.get("id") or "",
                name=tc.get("name") or "",
                args=tc.get("args") or {},
            )
        )
    tool_call_id = getattr(message, "tool_call_id", None)
    return HistoryMessage(
        role=_role_name(message),
        content=_content_text(message),
        tool_calls=tool_calls,
        tool_call_id=tool_call_id,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    graph = agent_graph.get_graph()
    conversation_id = request.conversation_id or str(uuid4())
    config = {"configurable": {"thread_id": conversation_id}}
    tool_module.set_user_id(request.user_id)

    pending = _pending_interrupt(graph, config)
    if pending is not None:
        result = graph.invoke(Command(resume={"answer": request.message}), config)
    else:
        result = graph.invoke(
            {"messages": [HumanMessage(content=request.message)]}, config
        )

    try:
        agent_graph.get_conversation_index().upsert(
            request.user_id, conversation_id, request.message.strip()[:80]
        )
    except Exception:  # noqa: BLE001 - the index is a convenience, not critical
        pass

    pending_after = _pending_interrupt(graph, config)
    if pending_after is not None:
        return ChatResponse(
            conversation_id=conversation_id,
            user_id=request.user_id,
            reply=pending_after.get("question", ""),
            status="awaiting_approval",
            pending_approval=PendingApproval(
                question=pending_after.get("question", ""),
                options=pending_after.get("options", []),
            ),
        )

    last = result["messages"][-1]
    return ChatResponse(
        conversation_id=conversation_id,
        user_id=request.user_id,
        reply=_content_text(last),
        status="completed",
    )


@app.get("/conversations/{conversation_id}", response_model=ConversationResponse)
def get_conversation(conversation_id: str) -> ConversationResponse:
    graph = agent_graph.get_graph()
    config = {"configurable": {"thread_id": conversation_id}}
    snapshot = graph.get_state(config)
    messages = (snapshot.values or {}).get("messages", [])
    return ConversationResponse(
        messages=[_serialize_message(m) for m in messages]
    )


@app.get("/users/{user_id}/preferences", response_model=PreferencesResponse)
def get_preferences(user_id: str) -> PreferencesResponse:
    return PreferencesResponse(
        preferences=agent_graph.get_preference_store().get(user_id)
    )


@app.delete("/users/{user_id}/preferences", response_model=PreferencesResponse)
def delete_preferences(user_id: str) -> PreferencesResponse:
    agent_graph.get_preference_store().clear(user_id)
    return PreferencesResponse(preferences=[])


@app.get("/users/{user_id}/conversations")
def list_conversations(user_id: str) -> dict:
    return {
        "conversations": agent_graph.get_conversation_index().list_for_user(user_id)
    }


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_frontend_dir() -> str:
    explicit = os.environ.get("FRONTEND_DIR")
    if explicit:
        return explicit
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    return os.path.join(root, "ui")


_frontend_dir = _resolve_frontend_dir()
if os.path.isdir(_frontend_dir):
    app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")
