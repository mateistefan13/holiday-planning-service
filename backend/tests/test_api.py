"""API contract tests: /health, /chat, HITL pause/resume, history, preferences."""

import json

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from backend.app.agent.graph import build_graph
from backend.app.api.main import app
from backend.app.memory.store import ConversationIndex, PreferenceStore
from backend.tests.conftest import FakeLLM, ai_text, ai_tool_call


def _make_client(responses, tmp_path, monkeypatch):
    graph = build_graph(MemorySaver(), llm=FakeLLM(responses))
    store = PreferenceStore(str(tmp_path / "prefs.sqlite"))
    conv_index = ConversationIndex(str(tmp_path / "conversations.sqlite"))
    monkeypatch.setattr("backend.app.agent.graph.get_graph", lambda: graph)
    monkeypatch.setattr("backend.app.agent.graph.get_preference_store", lambda: store)
    monkeypatch.setattr(
        "backend.app.agent.graph.get_conversation_index", lambda: conv_index
    )
    return TestClient(app)


def test_health():
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_chat_completed(tmp_path, monkeypatch):
    client = _make_client([ai_text("Buna! Cu ce te ajut?")], tmp_path, monkeypatch)
    resp = client.post(
        "/chat",
        json={"user_id": "u1", "conversation_id": None, "message": "salut"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "completed"
    assert data["reply"] == "Buna! Cu ce te ajut?"
    assert data["conversation_id"]


def test_chat_requires_message(tmp_path, monkeypatch):
    client = _make_client([], tmp_path, monkeypatch)
    resp = client.post("/chat", json={"user_id": "u1"})
    assert resp.status_code == 422


def test_hitl_pause_and_resume(tmp_path, monkeypatch):
    responses = [
        ai_tool_call(
            "request_approval",
            {"question": "Vrei sa adaug calatoria in calendar?", "options": ["Da", "Nu"]},
            call_id="call_1",
        ),
        ai_text("Am adaugat calatoria in calendar."),
    ]
    client = _make_client(responses, tmp_path, monkeypatch)

    first = client.post(
        "/chat",
        json={"user_id": "u1", "conversation_id": None, "message": "adauga calatoria"},
    ).json()
    assert first["status"] == "awaiting_approval"
    assert first["pending_approval"]["question"] == "Vrei sa adaug calatoria in calendar?"
    assert first["pending_approval"]["options"] == ["Da", "Nu"]

    second = client.post(
        "/chat",
        json={
            "user_id": "u1",
            "conversation_id": first["conversation_id"],
            "message": "Da",
        },
    ).json()
    assert second["status"] == "completed"
    assert second["reply"] == "Am adaugat calatoria in calendar."


def test_history_exposes_tool_messages(tmp_path, monkeypatch):
    responses = [
        ai_tool_call(
            "request_approval",
            {"question": "Q?", "options": ["Da"]},
            call_id="call_1",
        ),
        ai_text("done"),
    ]
    client = _make_client(responses, tmp_path, monkeypatch)
    first = client.post(
        "/chat", json={"user_id": "u1", "conversation_id": None, "message": "x"}
    ).json()
    client.post(
        "/chat",
        json={"user_id": "u1", "conversation_id": first["conversation_id"], "message": "Da"},
    )

    history = client.get(f"/conversations/{first['conversation_id']}").json()
    roles = [m["role"] for m in history["messages"]]
    assert "tool" in roles
    tool_msg = next(m for m in history["messages"] if m["role"] == "tool")
    assert tool_msg["tool_call_id"] == "call_1"
    assert json.loads(tool_msg["content"]) == {"answer": "Da"}

    assistant = next(
        m for m in history["messages"] if m["role"] == "assistant" and m["tool_calls"]
    )
    assert assistant["tool_calls"][0]["name"] == "request_approval"


def test_resume_answer_reaches_tool_result(tmp_path, monkeypatch):
    responses = [
        ai_tool_call("request_approval", {"question": "Q?", "options": ["Da", "Nu"]}, "c1"),
        ai_text("ok"),
    ]
    client = _make_client(responses, tmp_path, monkeypatch)
    first = client.post(
        "/chat", json={"user_id": "u1", "conversation_id": None, "message": "x"}
    ).json()
    client.post(
        "/chat",
        json={"user_id": "u1", "conversation_id": first["conversation_id"], "message": "Nu"},
    )
    history = client.get(f"/conversations/{first['conversation_id']}").json()
    tool_msg = next(m for m in history["messages"] if m["role"] == "tool")
    assert json.loads(tool_msg["content"]) == {"answer": "Nu"}


def test_preferences_endpoint(tmp_path, monkeypatch):
    client = _make_client([], tmp_path, monkeypatch)
    assert client.get("/users/u1/preferences").json() == {"preferences": []}


def test_get_graph_builds_with_sqlite_checkpointer(tmp_path, monkeypatch):
    import backend.app.agent.graph as graph_mod
    from backend.app.config.settings import Settings

    graph_mod._graph = None
    monkeypatch.setattr(
        graph_mod, "get_settings", lambda: Settings(_env_file=None, data_dir=str(tmp_path))
    )
    built = graph_mod.get_graph()
    assert built is not None
    graph_mod._graph = None


def test_memory_tool_persists_preference(tmp_path, monkeypatch):
    responses = [
        ai_tool_call(
            "save_preferences", {"preferences": ["prefer direct flights"]}, "call_1"
        ),
        ai_text("Am salvat preferinta."),
    ]
    client = _make_client(responses, tmp_path, monkeypatch)
    client.post(
        "/chat", json={"user_id": "u1", "conversation_id": None, "message": "salveaza"}
    )
    assert client.get("/users/u1/preferences").json() == {
        "preferences": ["prefer direct flights"]
    }


def test_served_ui_is_the_provided_one():
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Vacation Planning Assistant" in resp.text


def test_delete_preferences(tmp_path, monkeypatch):
    client = _make_client([], tmp_path, monkeypatch)
    import backend.app.agent.graph as graph_mod

    graph_mod.get_preference_store().save("u1", ["prefer direct flights"])
    assert client.get("/users/u1/preferences").json()["preferences"] == [
        "prefer direct flights"
    ]
    resp = client.delete("/users/u1/preferences")
    assert resp.status_code == 200
    assert resp.json() == {"preferences": []}
    assert client.get("/users/u1/preferences").json() == {"preferences": []}


def test_list_conversations_after_chat(tmp_path, monkeypatch):
    client = _make_client([ai_text("hi")], tmp_path, monkeypatch)
    cid = client.post(
        "/chat", json={"user_id": "u1", "conversation_id": None, "message": "hello there"}
    ).json()["conversation_id"]
    data = client.get("/users/u1/conversations").json()
    assert any(c["conversation_id"] == cid for c in data["conversations"])
