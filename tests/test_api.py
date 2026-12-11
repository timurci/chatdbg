from __future__ import annotations

import pytest
from conftest import FakeRuntime
from fastapi.testclient import TestClient

from chatdbg.app import create_app
from chatdbg.types import GenerationOptions, ToolDefinition

REQUIRED_UI_IDS = [
    "session-list",
    "new-session",
    "system-prompt",
    "messages",
    "add-message",
    "clear-conversation",
    "send",
    "error-banner",
    "model-info",
    "config-model-info",
    "opt-max-new-tokens",
    "opt-do-sample",
    "opt-temperature",
    "opt-top-p",
    "opt-top-k",
    "opt-repetition-penalty",
    "opt-seed",
    "conversation-panel",
    "tools-panel",
    "generation-panel",
    "tools",
    "add-tool",
    "tool-modal",
    "tool-modal-title",
    "tool-modal-name",
    "tool-modal-description",
    "tool-params",
    "add-param",
    "tool-schema-preview",
    "tool-modal-error",
    "tool-modal-save",
    "tool-modal-cancel",
]

DEFAULT_OPTIONS = {
    "max_new_tokens": 256,
    "do_sample": True,
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 0,
    "repetition_penalty": 1.0,
    "seed": None,
}


def _messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
    ]


def test_health(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info(client: TestClient) -> None:
    response = client.get("/api/model-info")
    assert response.status_code == 200
    assert response.json() == {
        "model_id": "fake-model",
        "device": "cpu",
        "default_options": DEFAULT_OPTIONS,
    }


def test_chat_returns_full_debug_result_with_default_options(
    client: TestClient,
) -> None:
    response = client.post("/api/chat", json={"messages": _messages()})
    assert response.status_code == 200
    body = response.json()

    assert body["model_id"] == "fake-model"
    assert body["prompt_text"] == "system: You are helpful.\nuser: Hi"
    assert body["completion_text"] == "Hello world</s>"
    assert body["options"] == DEFAULT_OPTIONS
    assert body["hit_max_new_tokens"] is False

    assert body["prompt_token_count"] == len(body["prompt_tokens"])
    assert body["completion_token_count"] == len(body["completion_tokens"])
    assert body["total_token_count"] == (
        body["prompt_token_count"] + body["completion_token_count"]
    )
    assert body["completion_token_count"] > 0

    for key in ("prompt_tokens", "completion_tokens"):
        tokens = body[key]
        assert [t["index"] for t in tokens] == list(range(len(tokens)))
        for token in tokens:
            assert set(token) == {"index", "id", "text", "display", "is_special"}


def test_chat_echoes_explicit_options_and_fills_defaults(client: TestClient) -> None:
    response = client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "options": {"max_new_tokens": 16, "do_sample": False, "seed": 7},
        },
    )
    assert response.status_code == 200
    assert response.json()["options"] == {
        **DEFAULT_OPTIONS,
        "max_new_tokens": 16,
        "do_sample": False,
        "seed": 7,
    }


def _client_with_model_defaults() -> tuple[TestClient, FakeRuntime]:
    runtime = FakeRuntime(
        default_options=GenerationOptions(
            max_new_tokens=512,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            top_k=40,
            repetition_penalty=1.1,
        )
    )
    return TestClient(create_app(runtime)), runtime


_MODEL_DEFAULT_OPTIONS = {
    **DEFAULT_OPTIONS,
    "max_new_tokens": 512,
    "temperature": 0.6,
    "top_p": 0.95,
    "top_k": 40,
    "repetition_penalty": 1.1,
}


def test_chat_without_options_uses_runtime_default_options() -> None:
    client, runtime = _client_with_model_defaults()
    response = client.post("/api/chat", json={"messages": _messages()})
    assert response.status_code == 200
    assert response.json()["options"] == _MODEL_DEFAULT_OPTIONS
    assert runtime.last_options == GenerationOptions(
        max_new_tokens=512,
        temperature=0.6,
        top_p=0.95,
        top_k=40,
        repetition_penalty=1.1,
    )


def test_chat_partial_options_merge_over_runtime_defaults() -> None:
    client, _runtime = _client_with_model_defaults()
    response = client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "options": {"temperature": 1.2},
        },
    )
    assert response.status_code == 200
    assert response.json()["options"] == {**_MODEL_DEFAULT_OPTIONS, "temperature": 1.2}


def test_chat_explicit_null_option_means_unspecified() -> None:
    client, _runtime = _client_with_model_defaults()
    response = client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "options": {"temperature": None, "max_new_tokens": 128, "seed": None},
        },
    )
    assert response.status_code == 200
    assert response.json()["options"] == {
        **_MODEL_DEFAULT_OPTIONS,
        "max_new_tokens": 128,
    }


def test_chat_rejects_empty_message_list(client: TestClient) -> None:
    assert client.post("/api/chat", json={"messages": []}).status_code == 422


def test_chat_rejects_empty_content(client: TestClient) -> None:
    response = client.post(
        "/api/chat", json={"messages": [{"role": "user", "content": ""}]}
    )
    assert response.status_code == 422


def test_chat_rejects_too_many_messages(client: TestClient) -> None:
    messages = [{"role": "user", "content": "x"} for _ in range(51)]
    assert client.post("/api/chat", json={"messages": messages}).status_code == 422


def test_chat_rejects_system_not_first(client: TestClient) -> None:
    response = client.post(
        "/api/chat",
        json={
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "system", "content": "late"},
            ]
        },
    )
    assert response.status_code == 422


def test_chat_rejects_two_system_messages(client: TestClient) -> None:
    response = client.post(
        "/api/chat",
        json={
            "messages": [
                {"role": "system", "content": "one"},
                {"role": "user", "content": "Hi"},
                {"role": "system", "content": "two"},
            ]
        },
    )
    assert response.status_code == 422


def test_chat_rejects_unknown_role(client: TestClient) -> None:
    response = client.post(
        "/api/chat", json={"messages": [{"role": "tool", "content": "x"}]}
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "options",
    [
        {"temperature": 2.5},
        {"top_p": 0.0},
        {"top_k": 1001},
        {"max_new_tokens": 0},
        {"max_new_tokens": 4097},
        {"repetition_penalty": 0.01},
        {"seed": -1},
    ],
)
def test_chat_rejects_out_of_range_options(client: TestClient, options: dict) -> None:
    response = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi"}], "options": options},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "options",
    [
        {"bogus": 1},
        {"temperature": "0.7"},
        {"do_sample": "true"},
        {"do_sample": 1},
        {"max_new_tokens": 16.0},
        {"seed": 2**64},
        {"seed": "42"},
    ],
)
def test_chat_rejects_coerced_or_unknown_options(
    client: TestClient, options: dict
) -> None:
    response = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi"}], "options": options},
    )
    assert response.status_code == 422


def test_chat_rejects_unknown_message_and_top_level_fields(client: TestClient) -> None:
    response = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi", "bogus": 1}]},
    )
    assert response.status_code == 422

    response = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi"}], "bogus": 1},
    )
    assert response.status_code == 422


def test_chat_accepts_seed_at_max(client: TestClient) -> None:
    from chatdbg.types import MAX_SEED

    response = client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "options": {"seed": MAX_SEED},
        },
    )
    assert response.status_code == 200
    assert response.json()["options"]["seed"] == MAX_SEED


def _weather_tool_payload() -> dict:
    return {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    }


def test_chat_with_tools_echoes_tools_and_records_last_tools() -> None:
    runtime = FakeRuntime()
    client = TestClient(create_app(runtime))
    payload = _weather_tool_payload()
    response = client.post(
        "/api/chat",
        json={"messages": _messages(), "tools": [payload]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["tools"] == [payload]
    assert body["tool_calls"] == []
    assert runtime.last_tools == (
        ToolDefinition(
            name="get_weather",
            description="Get current weather for a city",
            parameters=payload["parameters"],
        ),
    )


def test_chat_with_tools_and_tool_call_completion_echoes_tool_calls() -> None:
    completion = (
        '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>'
    )
    runtime = FakeRuntime(completion_text=completion)
    client = TestClient(create_app(runtime))
    response = client.post(
        "/api/chat",
        json={"messages": _messages(), "tools": [_weather_tool_payload()]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["completion_text"] == completion
    assert body["tools"] == [_weather_tool_payload()]
    assert body["tool_calls"] == [
        {
            "name": "get_weather",
            "arguments": {"city": "Paris"},
            "raw": completion,
        }
    ]


def test_chat_without_tools_returns_empty_tools_and_calls() -> None:
    runtime = FakeRuntime()
    client = TestClient(create_app(runtime))
    response = client.post("/api/chat", json={"messages": _messages()})
    assert response.status_code == 200
    body = response.json()
    assert body["tools"] == []
    assert body["tool_calls"] == []
    assert runtime.last_tools == ()


def test_chat_tool_defaults_and_name_stripping() -> None:
    runtime = FakeRuntime()
    client = TestClient(create_app(runtime))
    response = client.post(
        "/api/chat",
        json={
            "messages": _messages(),
            "tools": [{"name": "  ping  "}],
        },
    )
    assert response.status_code == 200
    assert response.json()["tools"] == [
        {
            "name": "ping",
            "description": "",
            "parameters": {"type": "object", "properties": {}},
        }
    ]
    assert runtime.last_tools == (ToolDefinition(name="ping"),)


@pytest.mark.parametrize(
    "tools",
    [
        # duplicate names
        [
            {"name": "dup", "parameters": {"type": "object", "properties": {}}},
            {"name": "dup", "parameters": {"type": "object", "properties": {}}},
        ],
        # duplicate after stripping
        [
            {"name": " dup "},
            {"name": "dup"},
        ],
        # whitespace-only name
        [{"name": "   "}],
        # name with internal whitespace
        [{"name": "get weather"}],
        # parameters as list / string / scalar
        [{"name": "t", "parameters": []}],
        [{"name": "t", "parameters": "{}"}],
        [{"name": "t", "parameters": 42}],
        [{"name": "t", "parameters": None}],
        # unknown field inside a tool object
        [{"name": "t", "bogus": 1}],
        # missing name
        [{"description": "no name"}],
        # name too long
        [{"name": "x" * 129}],
        # description too long (boundary model limit)
        [{"name": "t", "description": "x" * 2001}],
    ],
)
def test_chat_rejects_invalid_tools(client: TestClient, tools: list) -> None:
    response = client.post(
        "/api/chat",
        json={"messages": _messages(), "tools": tools},
    )
    assert response.status_code == 422


def test_chat_rejects_twenty_one_tools(client: TestClient) -> None:
    tools = [{"name": f"tool_{index}"} for index in range(21)]
    response = client.post(
        "/api/chat",
        json={"messages": _messages(), "tools": tools},
    )
    assert response.status_code == 422


def test_chat_template_missing_maps_to_422() -> None:
    client = TestClient(create_app(FakeRuntime(fail_mode="template")))
    response = client.post("/api/chat", json={"messages": _messages()})
    assert response.status_code == 422
    assert "chat template" in response.json()["detail"]


def test_generation_error_maps_to_500_without_traceback() -> None:
    client = TestClient(create_app(FakeRuntime(fail_mode="generation")))
    response = client.post("/api/chat", json={"messages": _messages()})
    assert response.status_code == 500
    assert "fake generation failed" in response.json()["detail"]
    assert "Traceback" not in response.text


def test_generation_error_detail_is_bounded() -> None:
    from chatdbg.types import GenerationError

    class LongErrorRuntime(FakeRuntime):
        def generate(self, messages, options, tools=()):
            raise GenerationError("X" * 5000)

    client = TestClient(create_app(LongErrorRuntime()))
    response = client.post("/api/chat", json={"messages": _messages()})
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert len(detail) <= 500
    assert detail.endswith("...")
    assert "X" * 5000 not in response.text
    assert "Traceback" not in response.text


def test_temperature_zero_sampling_maps_to_500_through_http() -> None:
    from test_runtime_fake import make_runtime

    runtime, _tokenizer, _model = make_runtime(
        error=ValueError(
            "`temperature` (=0.0) has to be a strictly positive float, "
            "otherwise your next token scores will be invalid."
        )
    )
    client = TestClient(create_app(runtime))
    response = client.post(
        "/api/chat",
        json={
            "messages": _messages(),
            "options": {"do_sample": True, "temperature": 0.0},
        },
    )
    assert response.status_code == 500
    assert "strictly positive" in response.json()["detail"]
    assert "Traceback" not in response.text


def test_value_error_maps_to_422() -> None:
    client = TestClient(create_app(FakeRuntime(fail_mode="value")))
    response = client.post("/api/chat", json={"messages": _messages()})
    assert response.status_code == 422
    assert "fake bad options" in response.json()["detail"]


def test_index_serves_ui_with_required_ids(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    for element_id in REQUIRED_UI_IDS:
        assert f'id="{element_id}"' in response.text
    assert "tool-modal-overlay" not in response.text


def test_missing_static_fails_loudly_at_app_creation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chatdbg.app as app_module

    monkeypatch.setattr(app_module, "STATIC_DIR", tmp_path)
    with pytest.raises(RuntimeError, match=r"index\.html"):
        create_app(FakeRuntime())


@pytest.mark.parametrize("missing", ["index.html", "app.js", "styles.css"])
def test_missing_any_static_file_fails_loudly_at_app_creation(
    tmp_path, monkeypatch: pytest.MonkeyPatch, missing: str
) -> None:
    import re

    import chatdbg.app as app_module
    from chatdbg.app import REQUIRED_STATIC_FILES

    for name in REQUIRED_STATIC_FILES:
        if name != missing:
            (tmp_path / name).write_text("x", encoding="utf-8")
    monkeypatch.setattr(app_module, "STATIC_DIR", tmp_path)
    with pytest.raises(RuntimeError, match=re.escape(missing)):
        create_app(FakeRuntime())


def test_static_assets_served(client: TestClient) -> None:
    script = client.get("/static/app.js")
    assert script.status_code == 200
    assert "/api/chat" in script.text
    assert "token-detail" in script.text
    assert "default_options" in script.text
    assert "/api/model-info" in script.text
    assert "renderTools" in script.text
    assert "readTools" in script.text
    assert "tool_calls" in script.text
    assert "openToolModal" in script.text
    assert "buildParametersSchema" in script.text
    assert "param-row" in script.text
    assert "param-name" in script.text
    assert "param-pattern" in script.text
    assert "param-item-type" in script.text
    assert "tool-schema-preview" in script.text
    assert "refreshSchemaPreview" in script.text
    assert "items" in script.text
    assert "pattern" in script.text
    assert "Duplicate parameter name" in script.text
    assert "invalid pattern" in script.text
    assert "Escape" in script.text
    assert "closeToolModal" in script.text
    assert "tool-summary" in script.text
    # B1: a plain {} would swallow a "__proto__" param name; the null-
    # prototype properties object keeps it as a real serialized key.
    assert "Object.create(null)" in script.text
    # B2: Delete is appended before the full-width conditional fields so
    # it stays in the first grid row and pattern/item-type wrap below.
    row_append = script.text.split("nameInput,", 1)[1].split(");", 1)[0]
    assert row_append.index("deleteButton") < row_append.index("patternField")
    assert row_append.index("deleteButton") < row_append.index("itemTypeField")
    # Structured rows are the single source of truth: the old free-form
    # JSON Schema textarea flow must be gone.
    assert "formatToolParameters" not in script.text

    styles = client.get("/static/styles.css")
    assert styles.status_code == 200
    assert ".token" in styles.text
    assert ".tool-summary" in styles.text
    assert ".tool-call" in styles.text
    assert ".tool-row" not in styles.text
    assert "#tool-modal-error" in styles.text
    assert "#tool-schema-preview" in styles.text


# --- CLI (parser / main guard, without serving) ---------------------------


def test_build_parser_defaults() -> None:
    from chatdbg.cli import build_parser

    args = build_parser().parse_args(["--model", "some/model"])
    assert args.model == "some/model"
    assert args.host == "127.0.0.1"
    assert args.port == 8000
    assert args.device == "auto"


def test_build_parser_custom_values() -> None:
    from chatdbg.cli import build_parser

    args = build_parser().parse_args(
        ["--model", "m", "--host", "0.0.0.0", "--port", "9000", "--device", "cpu"]
    )
    assert (args.host, args.port, args.device) == ("0.0.0.0", 9000, "cpu")


def test_main_requires_model_flag_or_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from chatdbg.cli import main

    monkeypatch.delenv("CHATDBG_MODEL", raising=False)
    with pytest.raises(SystemExit):
        main([])


def test_main_uses_env_model_and_serves_without_real_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uvicorn

    from chatdbg import cli

    monkeypatch.setenv("CHATDBG_MODEL", "env/model")
    captured: dict = {}

    def fake_load(model_id: str, device: str = "auto"):
        captured["model_id"] = model_id
        captured["device"] = device
        return FakeRuntime()

    def fake_run(app, host: str, port: int) -> None:
        captured["host"] = host
        captured["port"] = port
        captured["app"] = app

    monkeypatch.setattr(
        cli.HuggingFaceRuntime,
        "load",
        classmethod(lambda cls, *a, **k: fake_load(*a, **k)),
    )
    monkeypatch.setattr(uvicorn, "run", fake_run)

    cli.main(["--device", "cpu", "--port", "8765"])

    assert captured["model_id"] == "env/model"
    assert captured["device"] == "cpu"
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8765
    assert captured["app"] is not None


def test_main_missing_static_exits_cleanly_not_traceback(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    import chatdbg.app as app_module
    from chatdbg import cli

    monkeypatch.setattr(app_module, "STATIC_DIR", tmp_path)
    monkeypatch.setattr(
        cli.HuggingFaceRuntime,
        "load",
        classmethod(lambda cls, *a, **k: FakeRuntime()),
    )

    def fail_run(*a, **k):  # pragma: no cover - must never be reached
        raise AssertionError("uvicorn.run must not start when static UI is missing")

    monkeypatch.setattr(uvicorn, "run", fail_run)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(["--model", "fake/model", "--device", "cpu"])
    assert excinfo.value.code == 2


# --- Session persistence API + CLI data dir -------------------------------


def _persisted_result(**overrides) -> dict:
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
        "options": dict(DEFAULT_OPTIONS),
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


def _persisted_session(**overrides) -> dict:
    session = {
        "version": 1,
        "id": "session-1",
        "name": "Session 1",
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
        "options": dict(DEFAULT_OPTIONS),
        "result": _persisted_result(),
    }
    session.update(overrides)
    return session


def _persisted_state(**overrides) -> dict:
    state = {
        "version": 1,
        "activeSessionId": "session-1",
        "sessionCounter": 1,
        "sessions": [_persisted_session()],
    }
    state.update(overrides)
    return state


def test_sessions_get_returns_default_empty_state(client: TestClient) -> None:
    response = client.get("/api/sessions")
    assert response.status_code == 200
    assert response.json() == {
        "version": 1,
        "activeSessionId": None,
        "sessionCounter": 0,
        "sessions": [],
    }


def test_sessions_put_then_get_round_trips_and_materialises_options(
    client: TestClient,
) -> None:
    session = _persisted_session(options={"temperature": 1.2})
    session["result"] = _persisted_result(options={"max_new_tokens": 16})
    state = _persisted_state(sessions=[session])

    put = client.put("/api/sessions", json=state)
    assert put.status_code == 200
    assert put.json() == {"status": "ok"}

    response = client.get("/api/sessions")
    assert response.status_code == 200
    body = response.json()
    expected_session = _persisted_session(
        options={**DEFAULT_OPTIONS, "temperature": 1.2}
    )
    expected_session["result"] = _persisted_result(
        options={**DEFAULT_OPTIONS, "max_new_tokens": 16}
    )
    assert body == _persisted_state(sessions=[expected_session])


def test_sessions_put_accepts_real_chat_result(client: TestClient) -> None:
    chat = client.post("/api/chat", json={"messages": _messages()})
    assert chat.status_code == 200
    session = _persisted_session(result=chat.json())
    state = _persisted_state(sessions=[session])

    put = client.put("/api/sessions", json=state)
    assert put.status_code == 200

    loaded = client.get("/api/sessions").json()
    assert loaded["sessions"][0]["result"] == chat.json()


def test_sessions_put_accepts_empty_content_message(client: TestClient) -> None:
    session = _persisted_session(messages=[{"role": "user", "content": ""}])
    put = client.put("/api/sessions", json=_persisted_state(sessions=[session]))
    assert put.status_code == 200
    loaded = client.get("/api/sessions").json()
    assert loaded["sessions"][0]["messages"] == [{"role": "user", "content": ""}]


def test_sessions_survive_restart_with_file_store(tmp_path) -> None:
    from chatdbg.sessions import FileSessionStore

    directory = tmp_path / "data"
    first = TestClient(create_app(FakeRuntime(), FileSessionStore(directory)))
    state = _persisted_state()
    assert first.put("/api/sessions", json=state).status_code == 200

    second = TestClient(create_app(FakeRuntime(), FileSessionStore(directory)))
    response = second.get("/api/sessions")
    assert response.status_code == 200
    assert response.json() == state


def _mutated_persisted_state(kind: str) -> dict:
    import copy

    state = copy.deepcopy(_persisted_state())
    if kind == "unknown_top":
        state["bogus"] = 1
    elif kind == "unknown_session":
        state["sessions"][0]["bogus"] = 1
    elif kind == "unknown_token_piece":
        state["sessions"][0]["result"]["prompt_tokens"][0]["bogus"] = 1
    elif kind == "duplicate_ids":
        state["sessions"].append(copy.deepcopy(state["sessions"][0]))
    elif kind == "dangling_active":
        state["activeSessionId"] = "session-9"
    elif kind == "version_2":
        state["version"] = 2
    elif kind == "session_version_2":
        state["sessions"][0]["version"] = 2
    elif kind == "bad_option":
        state["sessions"][0]["options"]["temperature"] = 2.5
    elif kind == "bad_result_option":
        state["sessions"][0]["result"]["options"]["top_p"] = 0.0
    elif kind == "tool_role":
        state["sessions"][0]["messages"][0]["role"] = "tool"
    elif kind == "bad_id":
        state["sessions"][0]["id"] = "../x"
        state["activeSessionId"] = "session-1"
    elif kind == "active_empty":
        state["sessions"] = []
    elif kind == "missing_sessions":
        del state["sessions"]
    elif kind == "missing_session_counter":
        del state["sessionCounter"]
    elif kind == "missing_active_session_id":
        del state["activeSessionId"]
    elif kind == "missing_session_system_prompt":
        del state["sessions"][0]["systemPrompt"]
    elif kind == "missing_session_messages":
        del state["sessions"][0]["messages"]
    elif kind == "missing_session_tools":
        del state["sessions"][0]["tools"]
    elif kind == "missing_session_options":
        del state["sessions"][0]["options"]
    elif kind == "missing_session_result":
        del state["sessions"][0]["result"]
    elif kind == "missing_result_model_id":
        del state["sessions"][0]["result"]["model_id"]
    elif kind == "missing_result_hit_max_new_tokens":
        del state["sessions"][0]["result"]["hit_max_new_tokens"]
    elif kind == "missing_result_tools":
        del state["sessions"][0]["result"]["tools"]
    elif kind == "missing_result_tool_calls":
        del state["sessions"][0]["result"]["tool_calls"]
    elif kind == "missing_result_prompt_token_count":
        del state["sessions"][0]["result"]["prompt_token_count"]
    elif kind == "missing_result_completion_token_count":
        del state["sessions"][0]["result"]["completion_token_count"]
    elif kind == "missing_result_total_token_count":
        del state["sessions"][0]["result"]["total_token_count"]
    else:  # pragma: no cover - test helper misuse
        raise AssertionError(kind)
    return state


@pytest.mark.parametrize(
    "kind",
    [
        "unknown_top",
        "unknown_session",
        "unknown_token_piece",
        "duplicate_ids",
        "dangling_active",
        "version_2",
        "session_version_2",
        "bad_option",
        "bad_result_option",
        "tool_role",
        "bad_id",
        "active_empty",
        "missing_sessions",
        "missing_session_counter",
        "missing_active_session_id",
        "missing_session_system_prompt",
        "missing_session_messages",
        "missing_session_tools",
        "missing_session_options",
        "missing_session_result",
        "missing_result_model_id",
        "missing_result_hit_max_new_tokens",
        "missing_result_tools",
        "missing_result_tool_calls",
        "missing_result_prompt_token_count",
        "missing_result_completion_token_count",
        "missing_result_total_token_count",
    ],
)
def test_sessions_put_rejects_invalid_states(client: TestClient, kind: str) -> None:
    response = client.put("/api/sessions", json=_mutated_persisted_state(kind))
    assert response.status_code == 422


def test_sessions_put_accepts_null_result_and_null_active_id(
    client: TestClient,
) -> None:
    session = _persisted_session(result=None)
    state = _persisted_state(sessions=[session], activeSessionId=None)
    put = client.put("/api/sessions", json=state)
    assert put.status_code == 200
    loaded = client.get("/api/sessions").json()
    assert loaded["sessions"][0]["result"] is None
    assert loaded["activeSessionId"] is None


def test_build_parser_data_dir_defaults_to_none() -> None:
    from chatdbg.cli import build_parser

    args = build_parser().parse_args(["--model", "some/model"])
    assert args.data_dir is None
    args = build_parser().parse_args(
        ["--model", "some/model", "--data-dir", "/tmp/chatdbg-data"]
    )
    assert args.data_dir == "/tmp/chatdbg-data"


def test_resolve_data_dir_precedence(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    from pathlib import Path

    from chatdbg.cli import resolve_data_dir

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("CHATDBG_DATA_DIR", raising=False)
    assert resolve_data_dir(str(tmp_path / "flag")) == tmp_path / "flag"

    monkeypatch.setenv("CHATDBG_DATA_DIR", str(tmp_path / "env"))
    assert resolve_data_dir(None) == tmp_path / "env"
    assert resolve_data_dir(str(tmp_path / "flag")) == tmp_path / "flag"

    monkeypatch.delenv("CHATDBG_DATA_DIR", raising=False)
    assert resolve_data_dir(None) == tmp_path / "xdg" / "chatdbg"

    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert (
        resolve_data_dir(None)
        == Path(tmp_path / "home") / ".local" / "share" / "chatdbg"
    )


def test_main_uncreatable_data_dir_exits_2_without_serving(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    from chatdbg import cli

    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    monkeypatch.setattr(
        cli.HuggingFaceRuntime,
        "load",
        classmethod(lambda cls, *a, **k: FakeRuntime()),
    )

    def fail_run(*a, **k):  # pragma: no cover - must never be reached
        raise AssertionError("uvicorn.run must not start when data dir is unusable")

    monkeypatch.setattr(uvicorn, "run", fail_run)

    with pytest.raises(SystemExit) as excinfo:
        cli.main(
            [
                "--model",
                "fake/model",
                "--data-dir",
                str(blocker / "data"),
            ]
        )
    assert excinfo.value.code == 2


def test_main_builds_file_store_from_data_dir(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import uvicorn

    from chatdbg import cli

    captured: dict = {}
    data_dir = tmp_path / "data"

    monkeypatch.setattr(
        cli.HuggingFaceRuntime,
        "load",
        classmethod(lambda cls, *a, **k: FakeRuntime()),
    )

    def fake_run(app, host: str, port: int) -> None:
        captured["app"] = app

    monkeypatch.setattr(uvicorn, "run", fake_run)

    cli.main(["--model", "fake/model", "--data-dir", str(data_dir)])

    assert data_dir.is_dir()
    client = TestClient(captured["app"])
    response = client.get("/api/sessions")
    assert response.status_code == 200
    assert response.json() == {
        "version": 1,
        "activeSessionId": None,
        "sessionCounter": 0,
        "sessions": [],
    }


# --- Static UI: persistence wiring / chat layout / notes ------------------


def test_static_js_persistence_wiring(client: TestClient) -> None:
    script = client.get("/static/app.js")
    assert script.status_code == 200
    for needle in [
        "/api/sessions",
        "serializeState",
        "schedulePersist",
        "persistNow",
        "loadPersistedState",
        "setSaveStatus",
        "keepalive",
        "visibilitychange",
        "Unsaved changes",
        "Saving…",
        "Saved",
        "Save failed",
        # Disk/in-memory sync: saves are debounced (restarted by the
        # next change) and skipped entirely when the in-memory state
        # matches the last persisted snapshot.
        "clearTimeout",
        "lastPersistedStateJson",
        "persistedStateJson",
    ]:
        assert needle in script.text

    index = client.get("/")
    assert index.status_code == 200
    assert 'id="save-status"' in index.text


def test_static_chat_layout_and_per_message_tokens(client: TestClient) -> None:
    index = client.get("/")
    assert index.status_code == 200
    for element_id in [
        "config-model-info",
        *REQUIRED_UI_IDS,
    ]:
        assert f'id="{element_id}"' in index.text
    # Per-message tokens/details replace the global toggle, the
    # whole-chat token mode, and the bottom result panel.
    for gone in [
        "toggle-token-view",
        "token-mode-view",
        "result-panel",
        "completion-text",
        "rendered-template",
        "options-echo",
    ]:
        assert f'id="{gone}"' not in index.text

    script = client.get("/static/app.js")
    assert script.status_code == 200
    for needle in [
        "message-bubble",
        "message-edit-input",
        "message-tokens-toggle",
        "message-details-toggle",
        "message-token-view",
        "message-token-detail",
        "message-details",
        "renderMessageTokens",
        "renderMessageDetails",
        "promptTokenSlices",
        "generatedMessageIndex",
        "config-model-info",
        "Last completion model",
    ]:
        assert needle in script.text
    assert "message-row" not in script.text
    assert "toggleTokenView" not in script.text
    assert "renderTokenMode" not in script.text
    assert "Show tokens" not in script.text
    assert "Show chat" not in script.text

    styles = client.get("/static/styles.css")
    assert styles.status_code == 200
    assert "prefers-color-scheme" in styles.text
    assert ".message-bubble" in styles.text
    assert "--accent" in styles.text
    assert ".message-row" not in styles.text
    # Long tokens must wrap inside their wrapper, not overflow it.
    assert "overflow-wrap: anywhere" in styles.text
    assert ".message-token-view" in styles.text
    assert ".message-details" in styles.text
    assert ".config-model" in styles.text


def test_static_session_rename_and_result_notes(client: TestClient) -> None:
    script = client.get("/static/app.js")
    assert script.status_code == 200
    for needle in [
        "session-rename-input",
        "Rename",
        "staleSessionIds",
        "currentModelId",
        "Edited since last Send",
        "Send again to regenerate",
    ]:
        assert needle in script.text

    index = client.get("/")
    assert index.status_code == 200
    assert 'id="result-stale-note"' in index.text
    assert 'id="result-model-note"' in index.text
    # The model used for the last completion is shown alongside the
    # configuration rail, not in a bottom result panel.
    assert 'id="config-model-info"' in index.text
    assert "config-model-info" in script.text


def test_readme_documents_session_persistence_and_roadmap_updated() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "CHATDBG_DATA_DIR" in readme
    assert "--data-dir" in readme
    assert "state.json" in readme
    roadmap = (root / "docs" / "ROADMAP.md").read_text(encoding="utf-8")
    assert "Session persistence" not in roadmap
