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
