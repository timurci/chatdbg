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
    "result-panel",
    "completion-text",
    "token-view",
    "token-detail",
    "rendered-template",
    "counts",
    "options-echo",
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
    "tool-calls-section",
    "tool-calls",
    "result-details",
    "tools-echo",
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
        '<tool_call>{"name": "get_weather", '
        '"arguments": {"city": "Paris"}}</tool_call>'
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


def test_missing_static_fails_loudly_at_app_creation(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import chatdbg.app as app_module

    monkeypatch.setattr(app_module, "STATIC_DIR", tmp_path)
    with pytest.raises(RuntimeError, match=r"index\.html"):
        create_app(FakeRuntime())


@pytest.mark.parametrize(
    "missing", ["index.html", "app.js", "styles.css"]
)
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

    styles = client.get("/static/styles.css")
    assert styles.status_code == 200
    assert ".token" in styles.text
    assert ".tool-row" in styles.text
    assert ".tool-call" in styles.text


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
