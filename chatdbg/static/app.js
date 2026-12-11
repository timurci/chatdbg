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
let expandedTokenMessageIndex = -1;
let expandedDetailsMessageIndex = -1;
let editingMessageIndex = -1;
const staleSessionIds = new Set();
let currentModelId = null;
let persistDirty = false;
let persistTimer = null;
let persistInFlight = false;
// Serialised state last known to match the server (set on load and
// after each successful PUT). Saves are only written when the
// in-memory state differs from this snapshot, so interactions that
// end where they started (switch away and back, cancel an edit,
// re-type the same value) never touch the disk.
let lastPersistedStateJson = null;
let renamingSessionId = null;

function createSession() {
  sessionCounter += 1;
  return {
    id: `session-${sessionCounter}`,
    name: `Session ${sessionCounter}`,
    systemPrompt: "",
    messages: [{ role: "user", content: "" }],
    tools: [],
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

function serializeState() {
  return {
    version: 1,
    activeSessionId,
    sessionCounter,
    sessions: sessions.map((session) => ({
      version: 1,
      id: session.id,
      name: session.name,
      systemPrompt: session.systemPrompt || "",
      messages: (Array.isArray(session.messages) ? session.messages : []).map(
        (message) => ({ role: message.role, content: message.content }),
      ),
      tools: (Array.isArray(session.tools) ? session.tools : []).map(copyTool),
      options: { ...session.options },
      result: session.result || null,
    })),
  };
}

function setSaveStatus(text) {
  const status = $("save-status");
  if (status) status.textContent = text;
}

function persistedStateJson() {
  return JSON.stringify(serializeState());
}

// Debounced save: every new change restarts the 500 ms delay
// (clearTimeout below interrupts any pending save), and persistNow
// only writes when the in-memory state differs from the snapshot
// last synced with the server.
function schedulePersist() {
  persistDirty = true;
  setSaveStatus("Unsaved changes");
  if (persistTimer !== null) clearTimeout(persistTimer);
  persistTimer = setTimeout(() => {
    persistTimer = null;
    persistNow();
  }, 500);
}

async function persistNow(options) {
  if (persistInFlight) return;
  if (!persistDirty) return;
  persistInFlight = true;
  let succeeded = false;
  try {
    while (persistDirty) {
      persistDirty = false;
      const payload = persistedStateJson();
      if (lastPersistedStateJson !== null && payload === lastPersistedStateJson) {
        // In-memory state already matches the disk snapshot: nothing
        // to write (e.g. switched sessions and back within the delay).
        succeeded = true;
        break;
      }
      setSaveStatus("Saving…");
      try {
        const request = {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: payload,
        };
        if (options && options.keepalive) request.keepalive = true;
        const response = await fetch("/api/sessions", request);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        lastPersistedStateJson = payload;
        succeeded = true;
      } catch (error) {
        succeeded = false;
        persistDirty = true;
        setSaveStatus("Save failed");
        showError(
          `Could not save sessions: ${error && error.message ? error.message : error}`,
        );
        break;
      }
    }
    if (succeeded) setSaveStatus("Saved");
  } finally {
    persistInFlight = false;
  }
}

function flushPersist() {
  if (persistTimer !== null) {
    clearTimeout(persistTimer);
    persistTimer = null;
  }
  if (!persistInFlight && persistDirty) {
    persistNow({ keepalive: true });
  }
}

document.addEventListener("visibilitychange", () => {
  if (document.hidden) flushPersist();
});

window.addEventListener("beforeunload", () => {
  flushPersist();
});

async function loadPersistedState() {
  try {
    const response = await fetch("/api/sessions");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    if (!data || data.version !== 1 || !Array.isArray(data.sessions)) {
      throw new Error("unexpected sessions response");
    }
    sessions = data.sessions;
    if (typeof data.sessionCounter === "number" && Number.isFinite(data.sessionCounter)) {
      sessionCounter = data.sessionCounter;
    } else {
      sessionCounter = sessions.reduce((max, session) => {
        const parsed = Number(String(session.id).split("-").pop());
        return Number.isFinite(parsed) ? Math.max(max, parsed) : max;
      }, 0);
    }
    if (
      data.activeSessionId &&
      sessions.some((session) => session.id === data.activeSessionId)
    ) {
      activeSessionId = data.activeSessionId;
    } else {
      activeSessionId = sessions.length > 0 ? sessions[0].id : null;
    }
    lastPersistedStateJson = persistedStateJson();
    setSaveStatus("Saved");
    return true;
  } catch (error) {
    showError(
      `Could not load saved sessions: ${error && error.message ? error.message : error}`,
    );
    return false;
  }
}

function renderResultNotes() {
  const session = activeSession();
  const configModel = $("config-model-info");
  if (configModel) {
    if (session && session.result && session.result.model_id) {
      configModel.textContent = `Last completion model: ${session.result.model_id}`;
    } else if (currentModelId) {
      configModel.textContent = `Model: ${currentModelId}`;
    } else {
      configModel.textContent = "Model: …";
    }
  }
  const staleNote = $("result-stale-note");
  if (staleNote) {
    const stale = Boolean(
      session && session.result && staleSessionIds.has(session.id),
    );
    staleNote.hidden = !stale;
    if (stale) {
      staleNote.textContent =
        "Edited since last Send — per-message tokens and details are from the last Send.";
    }
  }
  const modelNote = $("result-model-note");
  if (modelNote) {
    const mismatch = Boolean(
      session &&
        session.result &&
        currentModelId &&
        session.result.model_id &&
        session.result.model_id !== currentModelId,
    );
    modelNote.hidden = !mismatch;
    if (mismatch) {
      modelNote.textContent =
        `Result generated with ${session.result.model_id}; ` +
        `server now serves ${currentModelId}. Send again to regenerate.`;
    }
  }
}

function markStale() {
  const session = activeSession();
  if (session && session.result) staleSessionIds.add(session.id);
  renderResultNotes();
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

    if (renamingSessionId === session.id) {
      const renameField = document.createElement("input");
      renameField.type = "text";
      renameField.className = "session-rename-input";
      renameField.value = session.name;
      renameField.maxLength = 128;
      renameField.setAttribute("aria-label", "Session name");

      const commitRename = () => {
        const trimmed = renameField.value.trim();
        renamingSessionId = null;
        if (trimmed !== "" && trimmed !== session.name) {
          session.name = trimmed;
          renderSessions();
          schedulePersist();
          return;
        }
        renderSessions();
      };
      const cancelRename = () => {
        renamingSessionId = null;
        renderSessions();
      };

      renameField.addEventListener("keydown", (event) => {
        if (event.key === "Enter") {
          event.preventDefault();
          commitRename();
        } else if (event.key === "Escape") {
          event.stopPropagation();
          cancelRename();
        }
      });

      const saveRenameButton = document.createElement("button");
      saveRenameButton.type = "button";
      saveRenameButton.textContent = "Save";
      saveRenameButton.setAttribute("aria-label", `Save name for ${session.name}`);
      saveRenameButton.addEventListener("click", commitRename);

      const cancelRenameButton = document.createElement("button");
      cancelRenameButton.type = "button";
      cancelRenameButton.textContent = "Cancel";
      cancelRenameButton.setAttribute(
        "aria-label",
        `Cancel renaming ${session.name}`,
      );
      cancelRenameButton.addEventListener("click", cancelRename);

      item.append(renameField, saveRenameButton, cancelRenameButton);
      list.appendChild(item);
      renameField.focus();
      renameField.select();
      return;
    }

    const selectButton = document.createElement("button");
    selectButton.type = "button";
    selectButton.className =
      "session-name" + (session.id === activeSessionId ? " active" : "");
    selectButton.textContent = session.name;
    selectButton.addEventListener("click", () => selectSession(session.id));

    const renameButton = document.createElement("button");
    renameButton.type = "button";
    renameButton.textContent = "Rename";
    renameButton.setAttribute("aria-label", `Rename ${session.name}`);
    renameButton.addEventListener("click", () => {
      renamingSessionId = session.id;
      renderSessions();
    });

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.textContent = "Delete";
    deleteButton.setAttribute("aria-label", `Delete ${session.name}`);
    deleteButton.addEventListener("click", () => deleteSession(session.id));

    item.append(selectButton, renameButton, deleteButton);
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

  const generatedIndex = generatedMessageIndex(session);
  const promptSlices = promptTokenSlices(session, generatedIndex);

  session.messages.forEach((message, index) => {
    const bubble = document.createElement("div");
    bubble.className = `message-bubble ${message.role}`;

    if (index === editingMessageIndex) {
      const roleSelect = document.createElement("select");
      roleSelect.className = "message-role-select";
      roleSelect.setAttribute("aria-label", "Message role");
      ["system", "user", "assistant"].forEach((role) => {
        const option = document.createElement("option");
        option.value = role;
        option.textContent = role;
        roleSelect.appendChild(option);
      });
      roleSelect.value = message.role;

      const editInput = document.createElement("textarea");
      editInput.className = "message-edit-input";
      editInput.rows = 3;
      editInput.value = message.content;
      editInput.placeholder = "Message content";
      editInput.setAttribute("aria-label", "Message content");

      const actions = document.createElement("div");
      actions.className = "message-actions";

      const saveButton = document.createElement("button");
      saveButton.type = "button";
      saveButton.textContent = "Save";
      saveButton.addEventListener("click", () => {
        message.role = roleSelect.value;
        message.content = editInput.value;
        editingMessageIndex = -1;
        renderMessages();
        markStale();
        schedulePersist();
      });

      const cancelButton = document.createElement("button");
      cancelButton.type = "button";
      cancelButton.textContent = "Cancel";
      cancelButton.addEventListener("click", () => {
        editingMessageIndex = -1;
        renderMessages();
        schedulePersist();
      });

      const deleteButton = document.createElement("button");
      deleteButton.type = "button";
      deleteButton.textContent = "Delete";
      deleteButton.addEventListener("click", () => {
        session.messages.splice(index, 1);
        editingMessageIndex = -1;
        expandedTokenMessageIndex = -1;
        expandedDetailsMessageIndex = -1;
        renderMessages();
        markStale();
        schedulePersist();
      });

      actions.append(saveButton, cancelButton, deleteButton);
      bubble.append(roleSelect, editInput, actions);
    } else {
      const roleLabel = document.createElement("span");
      roleLabel.className = "message-role";
      roleLabel.textContent = message.role;

      const content = document.createElement("div");
      content.className = "message-content";
      if (message.content === "") {
        content.classList.add("empty");
        content.textContent = "(empty message)";
      } else {
        content.textContent = message.content;
      }

      const actions = document.createElement("div");
      actions.className = "message-actions";
      const editButton = document.createElement("button");
      editButton.type = "button";
      editButton.textContent = "Edit";
      editButton.setAttribute("aria-label", `Edit ${message.role} message`);
      editButton.addEventListener("click", () => {
        editingMessageIndex = index;
        renderMessages();
      });

      const displayDeleteButton = document.createElement("button");
      displayDeleteButton.type = "button";
      displayDeleteButton.textContent = "Delete";
      displayDeleteButton.setAttribute(
        "aria-label",
        `Delete ${message.role} message`,
      );
      displayDeleteButton.addEventListener("click", () => {
        session.messages.splice(index, 1);
        expandedTokenMessageIndex = -1;
        expandedDetailsMessageIndex = -1;
        renderMessages();
        markStale();
        schedulePersist();
      });

      const tokensButton = document.createElement("button");
      tokensButton.type = "button";
      tokensButton.className = "message-tokens-toggle";
      tokensButton.textContent = "Tokens";
      tokensButton.setAttribute("aria-label", `Tokens for ${message.role} message`);
      tokensButton.setAttribute(
        "aria-pressed",
        String(expandedTokenMessageIndex === index),
      );
      tokensButton.disabled = !session.result;
      tokensButton.addEventListener("click", () => {
        expandedTokenMessageIndex =
          expandedTokenMessageIndex === index ? -1 : index;
        renderMessages();
      });

      const detailsButton = document.createElement("button");
      detailsButton.type = "button";
      detailsButton.className = "message-details-toggle";
      detailsButton.textContent = "Details";
      detailsButton.setAttribute("aria-label", `Details for ${message.role} message`);
      detailsButton.setAttribute(
        "aria-pressed",
        String(expandedDetailsMessageIndex === index),
      );
      detailsButton.addEventListener("click", () => {
        expandedDetailsMessageIndex =
          expandedDetailsMessageIndex === index ? -1 : index;
        renderMessages();
      });

      actions.append(editButton, displayDeleteButton, tokensButton, detailsButton);

      bubble.append(roleLabel, content, actions);
      if (expandedTokenMessageIndex === index) {
        renderMessageTokens(bubble, session, index, promptSlices, generatedIndex);
      }
      if (expandedDetailsMessageIndex === index) {
        renderMessageDetails(bubble, session, index, promptSlices, generatedIndex);
      }
    }
    container.appendChild(bubble);
  });

  if (editingMessageIndex >= 0) {
    const editInput = container.querySelector(".message-edit-input");
    if (editInput) editInput.focus();
  }
}

const PARAM_TYPES = ["string", "integer", "number", "boolean", "array"];
const SCALAR_TYPES = ["string", "integer", "number", "boolean"];

let toolDraft = null;
let editingToolIndex = -1;

function createParameter() {
  return {
    name: "",
    type: "string",
    required: false,
    description: "",
    pattern: "",
    itemType: "string",
  };
}

function copyTool(tool) {
  return {
    name: tool.name || "",
    description: tool.description || "",
    params: (Array.isArray(tool.params) ? tool.params : []).map((param) => ({
      name: param.name || "",
      type: param.type || "string",
      required: param.required === true,
      description: param.description || "",
      pattern: param.pattern || "",
      itemType: param.itemType || "string",
    })),
  };
}

function buildParametersSchema(params) {
  const properties = Object.create(null);
  const required = [];
  (Array.isArray(params) ? params : []).forEach((param) => {
    const name = (param.name || "").trim();
    if (name === "") return;
    const property = { type: param.type };
    const description = (param.description || "").trim();
    if (description !== "") property.description = description;
    if (param.type === "string" && param.pattern) {
      property.pattern = param.pattern;
    }
    if (param.type === "array") {
      property.items = { type: param.itemType || "string" };
    }
    properties[name] = property;
    if (param.required === true) required.push(name);
  });
  const schema = { type: "object", properties };
  if (required.length > 0) schema.required = required;
  return schema;
}

function paramSummary(tool) {
  const params = Array.isArray(tool.params) ? tool.params : [];
  if (params.length === 0) return "No parameters";
  return params
    .map((param) => {
      const name = (param.name || "").trim();
      const typeLabel =
        param.type === "array"
          ? `array<${param.itemType || "string"}>`
          : param.type || "string";
      return `${name}: ${typeLabel}${param.required ? " (required)" : ""}`;
    })
    .join(", ");
}

function renderTools() {
  const container = $("tools");
  container.replaceChildren();
  const session = activeSession();
  if (!session) return;
  if (!Array.isArray(session.tools)) session.tools = [];

  session.tools.forEach((tool, index) => {
    const name = (tool.name || "").trim();
    const summary = document.createElement("div");
    summary.className = "tool-summary";

    const title = document.createElement("strong");
    title.textContent = name;

    const paramsText = document.createElement("span");
    paramsText.className = "tool-summary-params";
    paramsText.textContent = paramSummary(tool);

    const editButton = document.createElement("button");
    editButton.className = "tool-edit";
    editButton.type = "button";
    editButton.textContent = "Edit";
    editButton.setAttribute("aria-label", `Edit tool ${name}`);
    editButton.addEventListener("click", () => openToolModal(index));

    const deleteButton = document.createElement("button");
    deleteButton.className = "tool-delete";
    deleteButton.type = "button";
    deleteButton.textContent = "Delete";
    deleteButton.setAttribute("aria-label", `Delete tool ${name}`);
    deleteButton.addEventListener("click", () => {
      session.tools.splice(index, 1);
      renderTools();
      markStale();
      schedulePersist();
    });

    summary.append(title, paramsText, editButton, deleteButton);
    container.appendChild(summary);
  });
}

function refreshSchemaPreview() {
  if (!toolDraft) return;
  $("tool-schema-preview").textContent = JSON.stringify(
    buildParametersSchema(toolDraft.params),
    null,
    2,
  );
}

function renderParameterRows() {
  const container = $("tool-params");
  container.replaceChildren();
  if (!toolDraft) return;

  toolDraft.params.forEach((param, index) => {
    const row = document.createElement("div");
    row.className = "param-row";

    const nameInput = document.createElement("input");
    nameInput.className = "param-name";
    nameInput.type = "text";
    nameInput.placeholder = "Parameter name";
    nameInput.value = param.name || "";
    nameInput.setAttribute("aria-label", "Parameter name");
    nameInput.addEventListener("input", () => {
      param.name = nameInput.value;
      refreshSchemaPreview();
    });

    const typeSelect = document.createElement("select");
    typeSelect.className = "param-type";
    typeSelect.setAttribute("aria-label", "Parameter type");
    PARAM_TYPES.forEach((type) => {
      const option = document.createElement("option");
      option.value = type;
      option.textContent = type;
      typeSelect.appendChild(option);
    });
    typeSelect.value = param.type || "string";

    const requiredLabel = document.createElement("label");
    requiredLabel.className = "param-required-label";
    const requiredInput = document.createElement("input");
    requiredInput.className = "param-required";
    requiredInput.type = "checkbox";
    requiredInput.checked = param.required === true;
    requiredInput.addEventListener("change", () => {
      param.required = requiredInput.checked;
      refreshSchemaPreview();
    });
    requiredLabel.append(requiredInput, document.createTextNode(" Required"));

    const descriptionInput = document.createElement("input");
    descriptionInput.className = "param-description";
    descriptionInput.type = "text";
    descriptionInput.placeholder = "Description";
    descriptionInput.value = param.description || "";
    descriptionInput.setAttribute("aria-label", "Parameter description");
    descriptionInput.addEventListener("input", () => {
      param.description = descriptionInput.value;
      refreshSchemaPreview();
    });

    const patternField = document.createElement("label");
    patternField.className = "param-pattern-field";
    const patternInput = document.createElement("input");
    patternInput.className = "param-pattern";
    patternInput.type = "text";
    patternInput.placeholder = "Pattern (regex)";
    patternInput.value = param.pattern || "";
    patternInput.setAttribute("aria-label", "Parameter pattern");
    patternInput.addEventListener("input", () => {
      param.pattern = patternInput.value;
      refreshSchemaPreview();
    });
    patternField.append(document.createTextNode("Pattern "), patternInput);
    patternField.hidden = param.type !== "string";

    const itemTypeField = document.createElement("label");
    itemTypeField.className = "param-item-type-field";
    const itemTypeSelect = document.createElement("select");
    itemTypeSelect.className = "param-item-type";
    itemTypeSelect.setAttribute("aria-label", "Parameter item type");
    SCALAR_TYPES.forEach((type) => {
      const option = document.createElement("option");
      option.value = type;
      option.textContent = type;
      itemTypeSelect.appendChild(option);
    });
    itemTypeSelect.value = param.itemType || "string";
    itemTypeSelect.addEventListener("change", () => {
      param.itemType = itemTypeSelect.value;
      refreshSchemaPreview();
    });
    itemTypeField.append(document.createTextNode("Item type "), itemTypeSelect);
    itemTypeField.hidden = param.type !== "array";

    typeSelect.addEventListener("change", () => {
      param.type = typeSelect.value;
      patternField.hidden = param.type !== "string";
      itemTypeField.hidden = param.type !== "array";
      refreshSchemaPreview();
    });

    const deleteButton = document.createElement("button");
    deleteButton.className = "param-delete";
    deleteButton.type = "button";
    deleteButton.textContent = "Delete";
    deleteButton.setAttribute("aria-label", "Delete parameter");
    deleteButton.addEventListener("click", () => {
      toolDraft.params.splice(index, 1);
      renderParameterRows();
      refreshSchemaPreview();
    });

    row.append(
      nameInput,
      typeSelect,
      requiredLabel,
      descriptionInput,
      deleteButton,
      patternField,
      itemTypeField,
    );
    container.appendChild(row);
  });
}

function openToolModal(toolIndexOrNull) {
  const session = activeSession();
  if (!session) return;
  if (!Array.isArray(session.tools)) session.tools = [];
  if (toolIndexOrNull === null || toolIndexOrNull === undefined) {
    editingToolIndex = -1;
    toolDraft = { name: "", description: "", params: [] };
    $("tool-modal-title").textContent = "Add tool";
  } else {
    editingToolIndex = toolIndexOrNull;
    toolDraft = copyTool(session.tools[toolIndexOrNull]);
    $("tool-modal-title").textContent = "Edit tool";
  }
  $("tool-modal-name").value = toolDraft.name;
  $("tool-modal-description").value = toolDraft.description;
  const error = $("tool-modal-error");
  error.textContent = "";
  error.hidden = true;
  renderParameterRows();
  refreshSchemaPreview();
  $("tool-modal").hidden = false;
  $("tool-modal-name").focus();
}

function closeToolModal() {
  toolDraft = null;
  editingToolIndex = -1;
  $("tool-modal").hidden = true;
}

function saveToolModal() {
  const session = activeSession();
  if (!session || !toolDraft) return;
  const error = $("tool-modal-error");
  const name = toolDraft.name.trim();
  if (name === "") {
    error.textContent = "Tool needs a name.";
    error.hidden = false;
    return;
  }
  const duplicate = session.tools.some(
    (tool, index) => index !== editingToolIndex && (tool.name || "").trim() === name,
  );
  if (duplicate) {
    error.textContent = `Duplicate tool name "${name}".`;
    error.hidden = false;
    return;
  }
  for (const param of toolDraft.params) {
    if ((param.name || "").trim() === "") {
      error.textContent = "Every parameter needs a name.";
      error.hidden = false;
      return;
    }
  }
  const seenParams = new Set();
  for (const param of toolDraft.params) {
    const paramName = (param.name || "").trim();
    if (seenParams.has(paramName)) {
      error.textContent = `Duplicate parameter name "${paramName}".`;
      error.hidden = false;
      return;
    }
    seenParams.add(paramName);
  }
  for (const param of toolDraft.params) {
    if (param.type !== "string" || !param.pattern) continue;
    try {
      new RegExp(param.pattern);
    } catch (patternError) {
      const paramName = (param.name || "").trim();
      error.textContent = `Parameter "${paramName}" has an invalid pattern: ${patternError.message}`;
      error.hidden = false;
      return;
    }
  }
  const committed = copyTool(toolDraft);
  if (editingToolIndex >= 0) {
    session.tools[editingToolIndex] = committed;
  } else {
    session.tools.push(committed);
  }
  closeToolModal();
  renderTools();
  markStale();
  schedulePersist();
}

function readTools() {
  const session = activeSession();
  if (!session || !Array.isArray(session.tools)) return [];
  const seen = new Set();
  return session.tools.map((tool, index) => {
    const label = `Tool ${index + 1}`;
    const name = (tool.name || "").trim();
    if (name === "") {
      throw new Error(`${label} needs a name.`);
    }
    if (seen.has(name)) {
      throw new Error(`Duplicate tool name "${name}".`);
    }
    seen.add(name);
    return {
      name,
      description: tool.description || "",
      parameters: buildParametersSchema(tool.params || []),
    };
  });
}

function completionBubbleText(result) {
  return (result.completion_tokens || [])
    .filter((token) => !token.is_special)
    .map((token) => token.text)
    .join("");
}

// The generated assistant bubble is the (last) assistant message whose
// content is the last completion's text: send() appends exactly that.
function generatedMessageIndex(session) {
  const result = session && session.result;
  if (!result) return -1;
  const text = completionBubbleText(result);
  if (text === "") return -1;
  let found = -1;
  session.messages.forEach((message, index) => {
    if (message.role === "assistant" && message.content === text) found = index;
  });
  return found;
}

// Slice the last Send's global prompt tokens per message by locating
// each message's content, in order, inside the rendered prompt text
// (token texts concatenate to prompt_text). The configured system
// prompt was prepended by send() but is not a bubble, so its span is
// consumed without assigning it. Messages added/edited since the
// last Send simply find no span and get no slice.
function promptTokenSlices(session, generatedIndex) {
  const slices = {};
  const result = session && session.result;
  if (!result || !Array.isArray(result.prompt_tokens)) return slices;
  const promptText = result.prompt_text || "";
  const spans = [];
  let offset = 0;
  let joined = "";
  result.prompt_tokens.forEach((token) => {
    const text = token.text || "";
    spans.push({ start: offset, end: offset + text.length, token });
    offset += text.length;
    joined += text;
  });
  if (joined !== promptText) return slices;

  let cursor = 0;
  const consume = (content) => {
    if (!content) return null;
    const start = promptText.indexOf(content, cursor);
    if (start === -1) return null;
    const end = start + content.length;
    cursor = end;
    return spans
      .filter((span) => span.start < end && span.end > start)
      .map((span) => span.token);
  };

  const systemPrompt = (session.systemPrompt || "").trim();
  if (systemPrompt) consume(systemPrompt);
  session.messages.forEach((message, index) => {
    if (index === generatedIndex) return;
    if (!message.content || message.content.trim() === "") return;
    const tokens = consume(message.content);
    if (tokens) slices[index] = tokens;
  });
  return slices;
}

function renderToolCalls(container, result) {
  container.replaceChildren();
  (result.tool_calls || []).forEach((call) => {
    const card = document.createElement("div");
    card.className = "tool-call";

    const name = document.createElement("strong");
    name.textContent = call.name;

    const argumentsPre = document.createElement("pre");
    argumentsPre.textContent = JSON.stringify(call.arguments ?? {}, null, 2);

    const rawDetails = document.createElement("details");
    const rawSummary = document.createElement("summary");
    rawSummary.textContent = "Raw matched text";
    const rawPre = document.createElement("pre");
    rawPre.textContent = call.raw || "";
    rawDetails.append(rawSummary, rawPre);

    card.append(name, argumentsPre, rawDetails);
    container.appendChild(card);
  });
}

function renderToken(container, token, detailEl) {
  const span = document.createElement("span");
  span.className = "token" + (token.is_special ? " special" : "");
  span.title = `id ${token.id}`;
  span.textContent = token.display;
  span.addEventListener("click", () => {
    const detail =
      `#${token.index} id=${token.id} raw=${JSON.stringify(token.text)} ` +
      `special=${token.is_special}`;
    const target = detailEl || $("token-detail");
    if (target) target.textContent = detail;
  });
  container.appendChild(span);
}

function renderMessageTokens(bubble, session, index, promptSlices, generatedIndex) {
  const panel = document.createElement("div");
  panel.className = "message-tokens";
  const result = session.result;
  const isGenerated = index === generatedIndex;
  const tokens = isGenerated
    ? result.completion_tokens || []
    : promptSlices[index] || null;

  const note = document.createElement("p");
  if (!result) {
    note.textContent = "No completion has been generated for this session yet.";
    panel.appendChild(note);
  } else if (tokens && tokens.length > 0) {
    const heading = document.createElement("h4");
    heading.textContent = isGenerated ? "Completion tokens" : "Prompt tokens";
    const view = document.createElement("div");
    view.className = "message-token-view";
    const detail = document.createElement("p");
    detail.className = "message-token-detail token-detail-line";
    detail.textContent = "Select a token to inspect it.";
    tokens.forEach((token) => renderToken(view, token, detail));
    panel.append(heading, view, detail);
  } else {
    note.textContent =
      "No tokens from the last Send match this message " +
      "(it may have been added or edited since).";
    panel.appendChild(note);
  }
  bubble.appendChild(panel);
}

function renderMessageDetails(bubble, session, index, promptSlices, generatedIndex) {
  const panel = document.createElement("div");
  panel.className = "message-details";
  const result = session.result;
  const isGenerated = index === generatedIndex && Boolean(result);

  const addPre = (label, text) => {
    const heading = document.createElement("h4");
    heading.textContent = label;
    const pre = document.createElement("pre");
    pre.textContent = text;
    panel.append(heading, pre);
  };

  if (isGenerated) {
    const summary = document.createElement("p");
    summary.textContent =
      `Model: ${result.model_id} · ` +
      `Prompt tokens: ${result.prompt_token_count} · ` +
      `Completion tokens: ${result.completion_token_count} · ` +
      `Total tokens: ${result.total_token_count}` +
      (result.hit_max_new_tokens ? " · hit max_new_tokens" : "");
    panel.appendChild(summary);
    addPre("Options used", JSON.stringify(result.options, null, 2));
    addPre("Tools", JSON.stringify(result.tools ?? [], null, 2));
    if (Array.isArray(result.tool_calls) && result.tool_calls.length > 0) {
      const heading = document.createElement("h4");
      heading.textContent = "Tool calls";
      const container = document.createElement("div");
      renderToolCalls(container, result);
      panel.append(heading, container);
    }
    addPre("Rendered chat template", result.prompt_text);
  } else {
    const note = document.createElement("p");
    const slice = promptSlices[index];
    if (!result) {
      note.textContent =
        "No completion has been generated yet. Send the conversation " +
        "to record generation details on the generated assistant message.";
    } else if (slice && slice.length > 0) {
      note.textContent =
        `Included in the last Send prompt (${slice.length} prompt tokens). ` +
        "Generation options, tools, and model for that completion are " +
        "shown on the generated assistant message.";
    } else {
      note.textContent =
        "Not part of the last Send prompt (added or edited since the " +
        "last Send, or empty). Generation details are shown on the " +
        "generated assistant message.";
    }
    panel.appendChild(note);
  }
  bubble.appendChild(panel);
}

function renderEditor() {
  const session = activeSession();
  if (!session) return;
  expandedTokenMessageIndex = -1;
  expandedDetailsMessageIndex = -1;
  editingMessageIndex = -1;
  $("system-prompt").value = session.systemPrompt;
  writeOptions(session.options);
  renderMessages();
  renderTools();
  renderResultNotes();
  renderSessions();
}

function selectSession(id) {
  saveEditorToSession();
  closeToolModal();
  activeSessionId = id;
  hideError();
  renderEditor();
  schedulePersist();
}

function deleteSession(id) {
  sessions = sessions.filter((session) => session.id !== id);
  if (sessions.length === 0) {
    sessions.push(createSession());
  }
  if (activeSessionId === id) {
    activeSessionId = sessions[0].id;
  }
  closeToolModal();
  hideError();
  renderEditor();
  schedulePersist();
}

async function loadModelInfo() {
  try {
    const response = await fetch("/api/model-info");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const info = await response.json();
    if (info && info.default_options && typeof info.default_options === "object") {
      DEFAULT_OPTIONS = { ...DEFAULT_OPTIONS, ...info.default_options, seed: null };
    }
    currentModelId = info && info.model_id ? info.model_id : null;
    $("model-info").textContent = `${info.model_id} (${info.device})`;
    renderResultNotes();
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

  let tools;
  try {
    tools = readTools();
  } catch (error) {
    showError(error && error.message ? error.message : String(error));
    return;
  }

  hideError();
  const sendButton = $("send");
  sendButton.disabled = true;
  sendButton.textContent = "Sending…";

  try {
    const payload = { messages, options: session.options };
    if (tools.length > 0) {
      payload.tools = tools;
    }
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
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
    staleSessionIds.delete(session.id);
    expandedTokenMessageIndex = -1;
    expandedDetailsMessageIndex = -1;
    editingMessageIndex = -1;

    const completionContent = completionBubbleText(data);
    session.messages.push({ role: "assistant", content: completionContent });
    renderMessages();
    renderResultNotes();
    schedulePersist();
  } catch (error) {
    showError(error && error.message ? error.message : String(error));
  } finally {
    sendButton.disabled = false;
    sendButton.textContent = "Send";
  }
}

$("new-session").addEventListener("click", () => {
  saveEditorToSession();
  closeToolModal();
  const session = createSession();
  sessions.push(session);
  activeSessionId = session.id;
  hideError();
  renderEditor();
  schedulePersist();
});

$("add-message").addEventListener("click", () => {
  const session = activeSession();
  if (!session) return;
  session.messages.push({ role: "user", content: "" });
  editingMessageIndex = session.messages.length - 1;
  renderMessages();
  markStale();
  schedulePersist();
});

$("add-tool").addEventListener("click", () => {
  openToolModal(null);
});

$("add-param").addEventListener("click", () => {
  if (!toolDraft) return;
  toolDraft.params.push(createParameter());
  renderParameterRows();
  refreshSchemaPreview();
  const nameInputs = $("tool-params").querySelectorAll(".param-name");
  const last = nameInputs[nameInputs.length - 1];
  if (last) last.focus();
});

$("tool-modal-name").addEventListener("input", () => {
  if (toolDraft) toolDraft.name = $("tool-modal-name").value;
});

$("tool-modal-description").addEventListener("input", () => {
  if (toolDraft) toolDraft.description = $("tool-modal-description").value;
});

$("tool-modal-save").addEventListener("click", saveToolModal);
$("tool-modal-cancel").addEventListener("click", closeToolModal);

$("tool-modal").addEventListener("click", (event) => {
  if (event.target === $("tool-modal")) closeToolModal();
});

document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !$("tool-modal").hidden) closeToolModal();
});

$("clear-conversation").addEventListener("click", () => {
  const session = activeSession();
  if (!session) return;
  session.messages = [{ role: "user", content: "" }];
  editingMessageIndex = 0;
  expandedTokenMessageIndex = -1;
  expandedDetailsMessageIndex = -1;
  renderMessages();
  markStale();
  schedulePersist();
});

$("system-prompt").addEventListener("input", () => {
  const session = activeSession();
  if (session) session.systemPrompt = $("system-prompt").value;
  markStale();
  schedulePersist();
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
    markStale();
    schedulePersist();
  });
  $(id).addEventListener("change", () => {
    const session = activeSession();
    if (session) session.options = readOptions();
    markStale();
    schedulePersist();
  });
});

$("send").addEventListener("click", send);

async function init() {
  try {
    await loadModelInfo();
  } catch {
    // Keep the hardcoded DEFAULT_OPTIONS fallback.
  }
  await loadPersistedState();
  if (sessions.length === 0) {
    const initialSession = createSession();
    sessions = [initialSession];
    activeSessionId = initialSession.id;
    schedulePersist();
  }
  renderEditor();
}

init();
