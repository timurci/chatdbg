from __future__ import annotations

import copy
import json
import logging

import pytest

from chatdbg.sessions import FileSessionStore, InMemorySessionStore

COMPLETE_OPTIONS = {
    "max_new_tokens": 256,
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 0,
    "repetition_penalty": 1.0,
    "seed": None,
}

DEFAULT_STATE = {
    "version": 1,
    "activeSessionId": None,
    "sessionCounter": 0,
    "sessions": [],
}


def make_result(**overrides) -> dict:
    result = {
        "prompt_text": "user: Hi",
        "prompt_tokens": [
            {
                "index": 0,
                "id": 2,
                "text": "user:",
                "display": "user:",
                "is_special": False,
            }
        ],
        "completion_tokens": [
            {
                "index": 0,
                "id": 3,
                "text": "Hello",
                "display": "Hello",
                "is_special": False,
            }
        ],
        "completion_text": "Hello",
        "options": dict(COMPLETE_OPTIONS),
        "model_id": "fake-model",
        "hit_max_new_tokens": False,
        "tools": [
            {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        "tool_calls": [
            {"name": "get_weather", "arguments": {"city": "Paris"}, "raw": "{}"}
        ],
        "prompt_token_count": 1,
        "completion_token_count": 1,
        "total_token_count": 2,
    }
    result.update(overrides)
    return result


def make_session(session_id: str = "session-1", **overrides) -> dict:
    number = session_id.rsplit("-", 1)[-1]
    session = {
        "version": 1,
        "id": session_id,
        "name": f"Session {number}",
        "systemPrompt": "You are helpful.",
        "messages": [{"role": "user", "content": "Hi"}],
        "tools": [
            {
                "name": "get_weather",
                "description": "Get weather",
                "params": [
                    {
                        "name": "city",
                        "type": "string",
                        "required": True,
                        "description": "City",
                        "pattern": "",
                        "itemType": "string",
                    }
                ],
            }
        ],
        "options": dict(COMPLETE_OPTIONS),
        "result": make_result(),
    }
    session.update(overrides)
    return session


def make_state(sessions=None, **overrides) -> dict:
    if sessions is None:
        sessions = [make_session()]
    state = {
        "version": 1,
        "activeSessionId": sessions[0]["id"] if sessions else None,
        "sessionCounter": 1,
        "sessions": sessions,
    }
    state.update(overrides)
    return state


def test_file_store_empty_directory_yields_default_state(tmp_path) -> None:
    store = FileSessionStore(tmp_path / "data")
    assert store.load_state() == DEFAULT_STATE


def test_file_store_round_trip_across_instances_and_layout(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    state = make_state(
        [make_session("session-2"), make_session("session-1")],
        activeSessionId="session-2",
        sessionCounter=2,
    )
    store.save_state(state)

    assert (directory / "state.json").is_file()
    assert (directory / "sessions" / "session-1.json").is_file()
    assert (directory / "sessions" / "session-2.json").is_file()
    state_on_disk = json.loads((directory / "state.json").read_text(encoding="utf-8"))
    assert state_on_disk == {
        "version": 1,
        "activeSessionId": "session-2",
        "sessionCounter": 2,
    }
    session_on_disk = json.loads(
        (directory / "sessions" / "session-1.json").read_text(encoding="utf-8")
    )
    assert session_on_disk == make_session("session-1")

    fresh = FileSessionStore(directory)
    loaded = fresh.load_state()
    # Sessions come back sorted by numeric id regardless of save order.
    assert [s["id"] for s in loaded["sessions"]] == ["session-1", "session-2"]
    assert loaded["activeSessionId"] == "session-2"
    assert loaded["sessionCounter"] == 2
    assert loaded["version"] == 1
    assert loaded["sessions"][0] == make_session("session-1")


def test_file_store_save_omitting_session_deletes_its_file(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    store.save_state(
        make_state(
            [make_session("session-1"), make_session("session-2")],
            sessionCounter=2,
        )
    )
    store.save_state(make_state([make_session("session-1")], sessionCounter=2))

    assert (directory / "sessions" / "session-1.json").is_file()
    assert not (directory / "sessions" / "session-2.json").exists()
    assert [s["id"] for s in store.load_state()["sessions"]] == ["session-1"]


def test_file_store_leaves_no_temp_files(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    store.save_state(make_state())
    names = sorted(
        str(p.relative_to(directory)) for p in directory.rglob("*") if p.is_file()
    )
    assert names == ["sessions/session-1.json", "state.json"]


def test_file_store_materialises_partial_options_on_save(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    session = make_session(options={"temperature": 1.2})
    session["result"] = make_result(options={"max_new_tokens": 16})
    store.save_state(make_state([session]))

    loaded = store.load_state()
    assert loaded["sessions"][0]["options"] == {
        **COMPLETE_OPTIONS,
        "temperature": 1.2,
    }
    assert loaded["sessions"][0]["result"]["options"] == {
        **COMPLETE_OPTIONS,
        "max_new_tokens": 16,
    }
    on_disk = json.loads(
        (directory / "sessions" / "session-1.json").read_text(encoding="utf-8")
    )
    assert on_disk["options"] == {**COMPLETE_OPTIONS, "temperature": 1.2}
    assert on_disk["result"]["options"] == {
        **COMPLETE_OPTIONS,
        "max_new_tokens": 16,
    }


def test_file_store_skips_corrupt_and_wrong_version_sessions(tmp_path, caplog) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    store.save_state(make_state())
    sessions_dir = directory / "sessions"
    (sessions_dir / "session-2.json").write_text("{not json", encoding="utf-8")
    bad_version = make_session("session-3")
    bad_version["version"] = 2
    (sessions_dir / "session-3.json").write_text(
        json.dumps(bad_version), encoding="utf-8"
    )
    (sessions_dir / "session-4.json").write_text("[1, 2]", encoding="utf-8")
    mismatch = make_session("session-6")
    (sessions_dir / "session-5.json").write_text(json.dumps(mismatch), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="chatdbg.sessions"):
        loaded = FileSessionStore(directory).load_state()

    assert [s["id"] for s in loaded["sessions"]] == ["session-1"]
    assert loaded["sessions"][0] == make_session("session-1")
    assert "session-2" in caplog.text


def test_file_store_corrupt_state_json_falls_back_to_max_id(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    store.save_state(
        make_state(
            [make_session("session-1"), make_session("session-3")],
            activeSessionId="session-3",
            sessionCounter=3,
        )
    )
    (directory / "state.json").write_text("{broken", encoding="utf-8")

    loaded = FileSessionStore(directory).load_state()
    assert loaded["activeSessionId"] is None
    assert loaded["sessionCounter"] == 3
    assert [s["id"] for s in loaded["sessions"]] == ["session-1", "session-3"]


def test_file_store_missing_state_json_falls_back(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    store.save_state(make_state(sessionCounter=1))
    (directory / "state.json").unlink()

    loaded = FileSessionStore(directory).load_state()
    assert loaded["activeSessionId"] is None
    assert loaded["sessionCounter"] == 1


def test_file_store_deep_copy_isolation(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    state = make_state()
    store.save_state(state)
    # Mutating the input after save must not affect stored state.
    state["sessions"][0]["name"] = "Mutated input"
    state["sessions"][0]["messages"].append({"role": "user", "content": "late"})
    loaded = store.load_state()
    assert loaded["sessions"][0] == make_session("session-1")
    # Mutating a returned dict must not affect stored state.
    loaded["sessions"][0]["name"] = "Mutated output"
    loaded["sessions"][0]["result"]["prompt_tokens"].append(
        {"index": 9, "id": 9, "text": "x", "display": "x", "is_special": False}
    )
    assert store.load_state()["sessions"][0] == make_session("session-1")


def test_in_memory_store_round_trip_and_deep_copy_isolation() -> None:
    store = InMemorySessionStore()
    assert store.load_state() == DEFAULT_STATE
    state = make_state()
    store.save_state(state)
    state["sessions"][0]["name"] = "Mutated input"
    loaded = store.load_state()
    assert loaded["sessions"][0] == make_session("session-1")
    loaded["sessions"][0]["tools"][0]["params"][0]["name"] = "mutated"
    assert store.load_state()["sessions"][0] == make_session("session-1")


def _invalid_states() -> dict[str, dict]:
    duplicate = make_state([make_session("session-1"), make_session("session-1")])
    dangling = make_state(activeSessionId="session-9")
    active_empty = {
        "version": 1,
        "activeSessionId": "session-1",
        "sessionCounter": 0,
        "sessions": [],
    }
    bad_id = make_state([make_session("session-1")])
    bad_id["sessions"][0]["id"] = "../x"
    bad_version = make_state(version=2)
    bad_session_version = make_state()
    bad_session_version["sessions"][0]["version"] = 2
    unknown_top = make_state()
    unknown_top["bogus"] = 1
    unknown_session = make_state()
    unknown_session["sessions"][0]["bogus"] = 1
    return {
        "duplicate ids": duplicate,
        "dangling active id": dangling,
        "active with no sessions": active_empty,
        "bad session id": bad_id,
        "bad version": bad_version,
        "bad session version": bad_session_version,
        "unknown top-level field": unknown_top,
        "unknown session field": unknown_session,
    }


@pytest.mark.parametrize(
    "state", _invalid_states().values(), ids=_invalid_states().keys()
)
def test_file_store_invalid_state_raises_and_writes_nothing(tmp_path, state) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    with pytest.raises(ValueError):
        store.save_state(copy.deepcopy(state))
    assert not (directory / "state.json").exists()
    assert not (directory / "sessions" / "session-1.json").exists()
    assert store.load_state() == DEFAULT_STATE


def test_file_store_invalid_save_preserves_previous_state(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    store.save_state(make_state())
    with pytest.raises(ValueError):
        store.save_state(make_state(activeSessionId="session-9"))
    assert store.load_state()["sessions"][0] == make_session("session-1")
    assert store.load_state()["activeSessionId"] == "session-1"


def test_file_store_unserializable_state_raises_and_writes_nothing(tmp_path) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    state = make_state()
    state["sessions"][0]["result"]["tools"][0]["parameters"] = {"bad": object()}
    with pytest.raises(ValueError):
        store.save_state(state)
    assert not (directory / "state.json").exists()
    assert store.load_state() == DEFAULT_STATE


def test_in_memory_store_invalid_state_raises() -> None:
    store = InMemorySessionStore()
    with pytest.raises(ValueError):
        store.save_state(make_state(activeSessionId="session-9"))
    assert store.load_state() == DEFAULT_STATE


def _missing_field_states() -> dict[str, dict]:
    cases: dict[str, dict] = {}

    def add(label: str, mutate) -> None:
        state = make_state()
        mutate(state)
        cases[label] = state

    for field in ("sessions", "sessionCounter", "activeSessionId"):
        add(f"missing {field}", lambda s, f=field: s.pop(f))
    for field in ("systemPrompt", "messages", "tools", "options", "result"):
        add(
            f"missing session {field}",
            lambda s, f=field: s["sessions"][0].pop(f),
        )
    for field in (
        "model_id",
        "hit_max_new_tokens",
        "tools",
        "tool_calls",
        "prompt_token_count",
        "completion_token_count",
        "total_token_count",
    ):
        add(
            f"missing result {field}",
            lambda s, f=field: s["sessions"][0]["result"].pop(f),
        )
    for field in ("description", "parameters"):
        add(
            f"missing result tool {field}",
            lambda s, f=field: s["sessions"][0]["result"]["tools"][0].pop(f),
        )
    for field in ("arguments", "raw"):
        add(
            f"missing tool call {field}",
            lambda s, f=field: s["sessions"][0]["result"]["tool_calls"][0].pop(f),
        )
    for field in ("description", "params"):
        add(
            f"missing tool draft {field}",
            lambda s, f=field: s["sessions"][0]["tools"][0].pop(f),
        )
    for field in ("name", "type", "required", "description", "pattern", "itemType"):
        add(
            f"missing tool param {field}",
            lambda s, f=field: s["sessions"][0]["tools"][0]["params"][0].pop(f),
        )
    return cases


@pytest.mark.parametrize(
    "state", _missing_field_states().values(), ids=_missing_field_states().keys()
)
def test_file_store_missing_field_raises_and_writes_nothing(tmp_path, state) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    with pytest.raises(ValueError):
        store.save_state(copy.deepcopy(state))
    assert not (directory / "state.json").exists()
    assert not (directory / "sessions" / "session-1.json").exists()
    assert store.load_state() == DEFAULT_STATE


def test_file_store_partial_session_file_is_skipped_on_load(tmp_path, caplog) -> None:
    directory = tmp_path / "data"
    store = FileSessionStore(directory)
    store.save_state(
        make_state(
            [make_session("session-1"), make_session("session-2")],
            sessionCounter=2,
        )
    )
    partial = make_session("session-2")
    del partial["result"]
    (directory / "sessions" / "session-2.json").write_text(
        json.dumps(partial), encoding="utf-8"
    )

    with caplog.at_level(logging.WARNING, logger="chatdbg.sessions"):
        loaded = FileSessionStore(directory).load_state()

    assert [s["id"] for s in loaded["sessions"]] == ["session-1"]
    assert loaded["sessions"][0] == make_session("session-1")
    assert "session-2" in caplog.text
