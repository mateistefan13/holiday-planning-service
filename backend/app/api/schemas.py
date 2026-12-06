"""Pydantic schemas for the conversational API contract."""

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    user_id: str
    conversation_id: str | None = None
    message: str


class PendingApproval(BaseModel):
    question: str
    options: list[str] = Field(default_factory=list)


class ChatResponse(BaseModel):
    conversation_id: str
    user_id: str
    reply: str
    status: str
    pending_approval: PendingApproval | None = None


class ToolCallEntry(BaseModel):
    id: str
    name: str
    args: dict = Field(default_factory=dict)


class HistoryMessage(BaseModel):
    role: str
    content: str = ""
    tool_calls: list[ToolCallEntry] = Field(default_factory=list)
    tool_call_id: str | None = None


class ConversationResponse(BaseModel):
    messages: list[HistoryMessage]


class PreferencesResponse(BaseModel):
    preferences: list[str]
