"""Long-term memory (preference store) tests."""

from backend.app.memory.store import PreferenceStore


def test_save_get_and_dedupe(tmp_path):
    store = PreferenceStore(str(tmp_path / "p.sqlite"))
    assert store.get("u1") == []
    saved = store.save("u1", ["direct flights", "direct flights", "breakfast included"])
    assert saved == ["direct flights", "breakfast included"]
    assert store.get("u1") == ["direct flights", "breakfast included"]


def test_clear(tmp_path):
    store = PreferenceStore(str(tmp_path / "p.sqlite"))
    store.save("u1", ["direct flights"])
    store.clear("u1")
    assert store.get("u1") == []


def test_users_are_isolated(tmp_path):
    store = PreferenceStore(str(tmp_path / "p.sqlite"))
    store.save("u1", ["a"])
    store.save("u2", ["b"])
    assert store.get("u1") == ["a"]
    assert store.get("u2") == ["b"]


def test_empty_save_is_noop(tmp_path):
    store = PreferenceStore(str(tmp_path / "p.sqlite"))
    assert store.save("u1", ["", "  "]) == []
    assert store.get("u1") == []
