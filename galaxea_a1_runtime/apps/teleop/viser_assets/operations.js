"use strict";

(() => {
  const launch = document.getElementById("launch-collection");
  const setup = document.getElementById("collection-setup");
  const collection = document.getElementById("collection-form");
  const settings = document.getElementById("password-settings");
  const password = document.getElementById("password-form");
  let collectionFields;

  function message(form, content) {
    const output = form.querySelector("output");
    output.textContent = content;
    output.hidden = !content;
  }

  async function json(url, values) {
    const options = values ? {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(values),
    } : {};
    const response = await fetch(url, options);
    if (response.status === 401) {
      window.location.assign("/login");
      throw new Error("Sign in to continue.");
    }
    const body = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(body.error || "Request failed. Try again.");
    return body;
  }

  function option({value, label}) {
    return new Option(label || value, value);
  }

  function showExperiments() {
    const field = collectionFields.find(({name}) => name === "experiment");
    const config = collection.elements.config.value;
    const options = (field?.options || []).filter(
      (entry) => !field.depends_on || entry.depends_value === config,
    );
    document.getElementById("experiment-options").replaceChildren(...options.map(option));
  }

  launch.addEventListener("click", async () => {
    const submit = collection.querySelector("[type=submit]");
    message(collection, "");
    submit.disabled = true;
    setup.showModal();
    try {
      const catalog = await json("/api/catalog");
      collectionFields = catalog.workflows.find(({id}) => id === "collect")?.fields;
      const config = collectionFields?.find(({name}) => name === "config");
      if (!config?.options.length) throw new Error("No validated collection config is available.");
      collection.elements.config.replaceChildren(...config.options.map(option));
      if (config.default) collection.elements.config.value = config.default;
      showExperiments();
      const prompts = collectionFields.find(({name}) => name === "task")?.options || [];
      const promptSelect = document.getElementById("prompt-options");
      promptSelect.replaceChildren(new Option("Choose a prompt", ""), ...prompts.map(option));
      promptSelect.closest("label").hidden = !prompts.length;
      submit.disabled = false;
      if (setup.open) collection.elements.experiment.focus();
    } catch (error) {
      message(collection, error.message);
    }
  });

  collection.elements.config.addEventListener("change", showExperiments);
  document.getElementById("prompt-options").addEventListener("change", (event) => {
    if (event.target.value) collection.elements.task.value = event.target.value;
  });

  collection.addEventListener("submit", async (event) => {
    event.preventDefault();
    const submit = collection.querySelector("[type=submit]");
    submit.disabled = true;
    message(collection, "Starting…");
    try {
      await json("/api/collect", Object.fromEntries(new FormData(collection)));
      launch.disabled = true;
      setup.close();
    } catch (error) {
      message(collection, error.message);
    } finally {
      submit.disabled = false;
    }
  });

  const tools = document.getElementById("workspace-operations");
  const workflowForm = document.getElementById("workflow-form");
  const workflowSelect = document.getElementById("workflow-select");
  const workflowFields = document.getElementById("workflow-fields");
  const workflowStart = document.getElementById("workflow-start");
  const workflowMessage = document.getElementById("workflow-message");
  const workflowInputs = document.getElementById("workflow-inputs");
  const cameraControls = document.getElementById("camera-controls");
  let catalog;
  let snapshot;
  let activeForm;
  let pending = false;
  let polling = false;
  let renderedInputs;

  function workflowError(text) {
    workflowMessage.textContent = text;
    workflowMessage.hidden = !text;
  }

  function button(label, callback, className = "") {
    const item = document.createElement("button");
    item.type = "button";
    item.textContent = label;
    item.className = className;
    item.addEventListener("click", callback);
    return item;
  }

  function renderFields() {
    activeForm = catalog.workflows.find(({id}) => id === workflowSelect.value);
    workflowFields.replaceChildren();
    for (const field of activeForm?.fields || []) {
      const {name, type, required, placeholder} = field;
      const label = document.createElement("label");
      label.textContent = field.label;
      const control = document.createElement(type === "select" ? "select" : "input");
      control.name = name;
      control.required = required === true;
      if (type !== "select") control.type = type === "checkbox" ? "checkbox" : "text";
      if (placeholder) control.placeholder = placeholder;
      if (type === "checkbox") {
        label.className = "workflow-check";
        control.checked = field.default === true;
        label.prepend(control);
      } else {
        label.append(control);
      }
      if (type === "combobox") {
        const suggestions = document.createElement("datalist");
        suggestions.id = "workflow-options-" + name;
        control.setAttribute("list", suggestions.id);
        label.append(suggestions);
      }
      workflowFields.append(label);
    }
    updateOptions();
    workflowStart.textContent = activeForm?.submit_label || "Start";
    updateButtons();
  }

  function updateOptions(rebuild = true) {
    for (const field of activeForm?.fields || []) {
      const control = workflowForm.elements[field.name];
      if (!control || (!rebuild && !field.depends_on)) continue;
      const dependency = workflowForm.elements[field.depends_on]?.value;
      const options = (field.options || []).filter(
        (entry) => !field.depends_on || entry.depends_value === dependency,
      );
      if (field.type === "select") {
        const prior = control.value || field.default || "";
        const empty = options.some(({value}) => !value) ? [] : [new Option("Choose…", "")];
        control.replaceChildren(...empty, ...options.map(option));
        control.value = options.some(({value}) => value === prior) ? prior : "";
      } else if (field.type === "combobox") {
        control.list.replaceChildren(...options.map(option));
      } else if (rebuild && field.type === "text" && field.default) {
        control.value = field.default;
      }
    }
  }

  function updateButtons() {
    const busy = !snapshot?.control_enabled || snapshot.active || pending;
    workflowStart.disabled = busy || !activeForm;
    for (const control of cameraControls.querySelectorAll("button")) control.disabled = busy;
    for (const control of workflowInputs.querySelectorAll("button")) control.disabled = pending || !snapshot?.control_enabled;
  }

  function renderSnapshot(next) {
    snapshot = next;
    document.getElementById("workflow-state").textContent = next.state.replaceAll("_", " ");
    document.getElementById("workflow-label").textContent = next.status_line || next.name || "";
    const log = document.getElementById("workflow-log");
    const lines = next.logs.join("\n");
    if (log.textContent !== lines) {
      const atBottom = log.scrollHeight - log.scrollTop <= log.clientHeight + 16;
      log.textContent = lines;
      if (atBottom) log.scrollTop = log.scrollHeight;
    }
    const signature = JSON.stringify([next.run_id, next.input_revision, next.active, next.state, next.input_actions]);
    if (renderedInputs !== signature) {
      renderedInputs = signature;
      const inputs = [];
      if (next.active && next.state !== "stopping") {
        if (next.workflow !== "collect") {
          for (const action of next.input_actions) {
            inputs.push(button(action.label, () => run("/api/input", {
              action: action.id, run_id: next.run_id, input_revision: next.input_revision,
            }, action.tone === "danger" ? "Run " + action.label + "?" : null)));
          }
        }
        inputs.push(button("Stop workflow", () => run("/api/stop", {run_id: next.run_id},
          "Stop the active workflow?"), "danger-action"));
      }
      workflowInputs.replaceChildren(...inputs);
    }
    updateButtons();
  }

  async function run(path, values, confirmation) {
    if (pending || !snapshot?.control_enabled) return;
    if (confirmation && !window.confirm(confirmation)) return;
    pending = true;
    updateButtons();
    workflowError("");
    try {
      await json(path, values);
      renderSnapshot(await json("/api/status"));
    } catch (error) {
      workflowError(error.message);
    } finally {
      pending = false;
      updateButtons();
    }
  }

  workflowSelect.addEventListener("change", renderFields);
  workflowFields.addEventListener("change", () => updateOptions(false));
  workflowForm.addEventListener("submit", (event) => {
    event.preventDefault();
    if (!activeForm || snapshot?.active) return;
    const values = Object.fromEntries(activeForm.fields.flatMap(({name, type, required}) => {
      const control = workflowForm.elements[name];
      if (type === "checkbox") return [[name, control.checked]];
      const value = control.value.trim();
      return value || required ? [[name, value]] : [];
    }));
    const confirmation = activeForm.confirm || (["evaluate", "batch"].includes(activeForm.id)
      ? "Start this workflow? A1 may move." : null);
    void run("/api/start", {workflow:activeForm.id, values}, confirmation);
  });

  async function pollTools() {
    if (tools.hidden || polling) return;
    polling = true;
    try {
      if (!catalog) {
        catalog = await json("/api/catalog");
        workflowSelect.append(...catalog.workflows.filter(({id}) => id !== "collect")
          .map(({id, label}) => new Option(label, id)));
        cameraControls.replaceChildren(...catalog.camera_controls.map((control) =>
          button(control.label, () => run("/api/start",
            {workflow:control.workflow, values:control.values}, control.confirm))));
      }
      renderSnapshot(await json("/api/status"));
    } catch (error) {
      snapshot = null;
      updateButtons();
      workflowError(error.message);
    } finally {
      polling = false;
    }
  }

  document.addEventListener("workspace-tab-change", pollTools);
  setInterval(pollTools, 750);

  document.getElementById("password-action").addEventListener("click", () => {
    password.reset();
    message(password, "");
    settings.showModal();
  });

  password.addEventListener("submit", async (event) => {
    event.preventDefault();
    const submit = password.querySelector("[type=submit]");
    submit.disabled = true;
    try {
      await json("/api/password", Object.fromEntries(new FormData(password)));
      password.reset();
      message(password, "Password changed.");
    } catch (error) {
      message(password, error.message);
    } finally {
      submit.disabled = false;
    }
  });
  settings.addEventListener("close", () => password.reset());
  document.querySelectorAll("[data-close]").forEach((button) => {
    button.addEventListener("click", () => button.closest("dialog").close());
  });
})();
