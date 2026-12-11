"use strict";

const $ = (id) => document.getElementById(id);

let DEFAULT_OPTIONS = {
  max_new_tokens: 256,
  do_sample: true,
  temperature: 0.7,
  top_p: 0.9,
  top_k: 0,
  repetition_penalty: 1.0,
  seed: null,
};

let sessionCounter = 0;
let sessions = [];
let activeSessionId = null;

function createSession() {
  sessionCounter += 1;
  return {
    id: `session-${sessionCounter}`,
    name: `Session ${sessionCounter}`,
    systemPrompt: "",
    messages: [{ role: "user", content: "" }],
    options: { ...DEFAULT_OPTIONS },
    result: null,
  };
}

function activeSession() {
  return sessions.find((session) => session.id === activeSessionId) || null;
}

function readOptions() {
  const numberValue = (id, fallback) => {
    const value = $(id).valueAsNumber;
    return Number.isFinite(value) ? value : fallback;
  };
  const seedRaw = $("opt-seed").value.trim();
  return {
    max_new_tokens: Math.trunc(
      numberValue("opt-max-new-tokens", DEFAULT_OPTIONS.max_new_tokens),
    ),
    do_sample: $("opt-do-sample").checked,
    temperature: numberValue("opt-temperature", DEFAULT_OPTIONS.temperature),
    top_p: numberValue("opt-top-p", DEFAULT_OPTIONS.top_p),
    top_k: Math.trunc(numberValue("opt-top-k", DEFAULT_OPTIONS.top_k)),
    repetition_penalty: numberValue(
      "opt-repetition-penalty",
      DEFAULT_OPTIONS.repetition_penalty,
    ),
    seed: seedRaw === "" ? null : Math.trunc(Number(seedRaw)),
  };
}

function writeOptions(options) {
  const opts = { ...DEFAULT_OPTIONS, ...(options || {}) };
  $("opt-max-new-tokens").value = opts.max_new_tokens;
  $("opt-do-sample").checked = opts.do_sample;
  $("opt-temperature").value = opts.temperature;
  $("opt-top-p").value = opts.top_p;
  $("opt-top-k").value = opts.top_k;
  $("opt-repetition-penalty").value = opts.repetition_penalty;
  $("opt-seed").value = opts.seed === null || opts.seed === undefined ? "" : opts.seed;
}

function saveEditorToSession() {
  const session = activeSession();
  if (!session) return;
  session.systemPrompt = $("system-prompt").value;
  session.options = readOptions();
}

function showError(message) {
  const banner = $("error-banner");
  banner.textContent = message;
  banner.hidden = false;
}

function hideError() {
  const banner = $("error-banner");
  banner.textContent = "";
  banner.hidden = true;
}

function renderSessions() {
  const list = $("session-list");
  list.replaceChildren();
  sessions.forEach((session) => {
    const item = document.createElement("li");

    const selectButton = document.createElement("button");
    selectButton.type = "button";
    selectButton.className =
      "session-name" + (session.id === activeSessionId ? " active" : "");
    selectButton.textContent = session.name;
    selectButton.addEventListener("click", () => selectSession(session.id));

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.textContent = "Delete";
    deleteButton.setAttribute("aria-label", `Delete ${session.name}`);
    deleteButton.addEventListener("click", () => deleteSession(session.id));

    item.append(selectButton, deleteButton);
    list.appendChild(item);
  });
}

function renderMessages() {
  const container = $("messages");
  container.replaceChildren();
  const session = activeSession();
  if (!session) return;

  if (session.messages.length === 0) {
    const hint = document.createElement("p");
    hint.textContent = "No messages. Use “Add message” to add one.";
    container.appendChild(hint);
    return;
  }

  session.messages.forEach((message, index) => {
    const row = document.createElement("div");
    row.className = "message-row";

    const roleSelect = document.createElement("select");
    ["system", "user", "assistant"].forEach((role) => {
      const option = document.createElement("option");
      option.value = role;
      option.textContent = role;
      roleSelect.appendChild(option);
    });
    roleSelect.value = message.role;
    roleSelect.addEventListener("change", () => {
      message.role = roleSelect.value;
    });

    const contentInput = document.createElement("textarea");
    contentInput.rows = 2;
    contentInput.value = message.content;
    contentInput.placeholder = "Message content";
    contentInput.addEventListener("input", () => {
      message.content = contentInput.value;
    });

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.textContent = "Delete";
    deleteButton.addEventListener("click", () => {
      session.messages.splice(index, 1);
      renderMessages();
    });

    row.append(roleSelect, contentInput, deleteButton);
    container.appendChild(row);
  });
}

function renderResult(result) {
  $("result-panel").hidden = false;
  $("completion-text").textContent = result.completion_text;
  $("counts").textContent =
    `Prompt tokens: ${result.prompt_token_count} · ` +
    `Completion tokens: ${result.completion_token_count} · ` +
    `Total tokens: ${result.total_token_count}` +
    (result.hit_max_new_tokens ? " · hit max_new_tokens" : "");
  $("rendered-template").textContent = result.prompt_text;
  $("options-echo").textContent = JSON.stringify(result.options, null, 2);

  const tokenView = $("token-view");
  tokenView.replaceChildren();
  result.completion_tokens.forEach((token) => renderToken(tokenView, token));

  const promptTokenView = $("prompt-token-view");
  promptTokenView.replaceChildren();
  result.prompt_tokens.forEach((token) => renderToken(promptTokenView, token));

  $("token-detail").textContent = "Select a token to inspect it.";
}

function hideResult() {
  $("result-panel").hidden = true;
}

function renderToken(container, token) {
  const span = document.createElement("span");
  span.className = "token" + (token.is_special ? " special" : "");
  span.title = `id ${token.id}`;
  span.textContent = token.display;
  span.addEventListener("click", () => {
    $("token-detail").textContent =
      `#${token.index} id=${token.id} raw=${JSON.stringify(token.text)} ` +
      `special=${token.is_special}`;
  });
  container.appendChild(span);
}

function renderEditor() {
  const session = activeSession();
  if (!session) return;
  $("system-prompt").value = session.systemPrompt;
  writeOptions(session.options);
  renderMessages();
  if (session.result) {
    renderResult(session.result);
  } else {
    hideResult();
  }
  renderSessions();
}

function selectSession(id) {
  saveEditorToSession();
  activeSessionId = id;
  hideError();
  renderEditor();
}

function deleteSession(id) {
  sessions = sessions.filter((session) => session.id !== id);
  if (sessions.length === 0) {
    sessions.push(createSession());
  }
  if (activeSessionId === id) {
    activeSessionId = sessions[0].id;
  }
  hideError();
  renderEditor();
}

async function loadModelInfo() {
  try {
    const response = await fetch("/api/model-info");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const info = await response.json();
    if (info && info.default_options && typeof info.default_options === "object") {
      DEFAULT_OPTIONS = { ...DEFAULT_OPTIONS, ...info.default_options, seed: null };
    }
    $("model-info").textContent = `${info.model_id} (${info.device})`;
  } catch (error) {
    $("model-info").textContent = "model info unavailable";
    showError(
      `Could not load model info: ${error && error.message ? error.message : error}`,
    );
  }
}

async function send() {
  const session = activeSession();
  if (!session) return;
  saveEditorToSession();

  const messages = [];
  const systemPrompt = session.systemPrompt.trim();
  if (systemPrompt !== "") {
    messages.push({ role: "system", content: systemPrompt });
  }
  session.messages
    .filter((message) => message.content.trim() !== "")
    .forEach((message) => {
      messages.push({ role: message.role, content: message.content });
    });

  if (messages.length === 0) {
    showError("Add at least one non-empty message before sending.");
    return;
  }

  hideError();
  const sendButton = $("send");
  sendButton.disabled = true;
  sendButton.textContent = "Sending…";

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages, options: session.options }),
    });

    let data = null;
    try {
      data = await response.json();
    } catch {
      data = null;
    }

    if (!response.ok) {
      const detail = data ? data.detail : null;
      let message;
      if (typeof detail === "string") {
        message = detail;
      } else if (Array.isArray(detail)) {
        message = detail
          .map((entry) => (entry && entry.msg ? entry.msg : JSON.stringify(entry)))
          .join("; ");
      } else {
        message = `Request failed (HTTP ${response.status})`;
      }
      throw new Error(message);
    }

    session.result = data;
    renderResult(data);

    const completionContent = data.completion_tokens
      .filter((token) => !token.is_special)
      .map((token) => token.text)
      .join("");
    session.messages.push({ role: "assistant", content: completionContent });
    renderMessages();
  } catch (error) {
    showError(error && error.message ? error.message : String(error));
  } finally {
    sendButton.disabled = false;
    sendButton.textContent = "Send";
  }
}

$("new-session").addEventListener("click", () => {
  saveEditorToSession();
  const session = createSession();
  sessions.push(session);
  activeSessionId = session.id;
  hideError();
  renderEditor();
});

$("add-message").addEventListener("click", () => {
  const session = activeSession();
  if (!session) return;
  session.messages.push({ role: "user", content: "" });
  renderMessages();
});

$("clear-conversation").addEventListener("click", () => {
  const session = activeSession();
  if (!session) return;
  session.messages = [{ role: "user", content: "" }];
  renderMessages();
});

$("system-prompt").addEventListener("input", () => {
  const session = activeSession();
  if (session) session.systemPrompt = $("system-prompt").value;
});

[
  "opt-max-new-tokens",
  "opt-do-sample",
  "opt-temperature",
  "opt-top-p",
  "opt-top-k",
  "opt-repetition-penalty",
  "opt-seed",
].forEach((id) => {
  $(id).addEventListener("input", () => {
    const session = activeSession();
    if (session) session.options = readOptions();
  });
  $(id).addEventListener("change", () => {
    const session = activeSession();
    if (session) session.options = readOptions();
  });
});

$("send").addEventListener("click", send);

async function init() {
  try {
    await loadModelInfo();
  } catch {
    // Keep the hardcoded DEFAULT_OPTIONS fallback.
  }
  if (sessions.length === 0) {
    const initialSession = createSession();
    sessions = [initialSession];
    activeSessionId = initialSession.id;
  }
  renderEditor();
}

init();
