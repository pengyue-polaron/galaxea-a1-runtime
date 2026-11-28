"use strict";

const $ = (id) => document.getElementById(id);
const darkScheme = matchMedia("(prefers-color-scheme: dark)");
const phases = {
  ready: "Ready", preparing: "Preparing", recording: "Recording", saving: "Saving",
  discarding: "Discarding", resetting: "Resetting", stopping: "Stopping", stopped: "Stopped",
  succeeded: "Completed", completed: "Completed", failed: "Failed",
};
const prompts = {
  reset: ["Reset position", "Move the powered robot to its tracked collection start pose?"],
  discard: ["Discard episode", "Discard the current episode without saving it?"],
  stop: ["End session", "Stop the active collection session?"],
};
const signalTokens = ["--signal-1", "--signal-2", "--signal-3", "--signal-4", "--signal-5", "--signal-6"];
const tones = ["ok", "warning", "error", "error"];
const levels = ["OK", "Warning", "Error", "Stale"];

let latest = null;
let pending = false;
let acceptedGate = "";
let resetAfterSave = null;
let previousRun = "";
let selectedDiagnostic = "A1/Relay";
let diagnosticSignature = "";
let transformSignature = "";
let progressSignature = "";
let joints = [];
let samples = [];
let cursor = 0;

function node(tag, value, className) {
  const element = document.createElement(tag);
  if (value !== undefined) element.textContent = value;
  if (className) element.className = className;
  return element;
}

function text(element, value) {
  if (element.textContent !== value) element.textContent = value;
}

function state(id, label, tone) {
  text($(id), label);
  $(id).dataset.tone = tone;
}

function setupTabs(tablist, onSelect) {
  const tabs = Array.from(tablist.querySelectorAll("[role=tab]"));
  function select(tab) {
    for (const item of tabs) {
      const selected = item === tab;
      item.setAttribute("aria-selected", selected);
      item.tabIndex = selected ? 0 : -1;
      $(item.getAttribute("aria-controls")).hidden = !selected;
    }
    onSelect(tab.id);
  }
  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => select(tab));
    tab.addEventListener("keydown", (event) => {
      const next = {
        ArrowLeft: (index + tabs.length - 1) % tabs.length,
        ArrowRight: (index + 1) % tabs.length,
        Home: 0, End: tabs.length - 1,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      tabs[next].focus();
      select(tabs[next]);
    });
  });
}

function showCameras(cameras, devices) {
  const visible = !$("overview").hidden;
  for (const name of ["front", "wrist"]) {
    const streaming = cameras?.[name] === true;
    const fresh = visible && streaming;
    const online = devices?.[name];
    const image = $(name + "-image");
    image.hidden = !fresh;
    $(name + "-empty").hidden = fresh;
    const label = streaming ? "Live" : online === true ? "Online"
      : online === false ? "No signal" : "Unknown";
    state(name + "-status", label, streaming || online === true ? "ok" : "neutral");
    $(name + "-status").title = online === true && !streaming
      ? "Camera driver online; waiting for the paired preview" : "";
    if (fresh && !image.hasAttribute("src")) image.src = "/camera/" + name;
    if (!visible && image.hasAttribute("src")) image.removeAttribute("src");
  }
}

function showArms(devices) {
  for (const id of ["leader", "follower"]) {
    const online = devices?.[id];
    const label = online === true ? "Online" : online === false ? "No feedback" : "Unknown";
    state(id + "-device", label, online === true ? "ok" : "neutral");
  }
}

function gate(workflow) {
  return workflow.run_id + ":" + workflow.input_revision;
}

function showCollection(workflow, enabled) {
  const session = workflow?.available && workflow.workflow === "collect";
  const launch = $("launch-collection");
  launch.hidden = workflow?.active === true;
  launch.disabled = !enabled || !workflow?.available || workflow.active;
  const actions = new Set(workflow?.input_actions?.map(({id}) => id));
  const allowed = enabled && session && workflow.active && workflow.state !== "stopping"
    && !pending && acceptedGate !== gate(workflow);
  const progress = session ? workflow.progress : [];
  const collection = progress.find(({id}) => id === "collection");
  const phase = session ? workflow.input_phase || collection?.phase || progress.at(-1)?.phase : "idle";
  const display = session ? phases[workflow.state] || phases[phase] || "Running" : "Standby";
  const tone = {Ready: "ok", Recording: "error", Failed: "error", Stopping: "warning"}[display];
  state("collection-phase", display, tone || "neutral");
  $("session-title").hidden = !session;
  text($("session-title"), session ? workflow.name || "Collection session" : "");
  const description = session
    ? [...new Set([workflow.input_detail, workflow.status_line].filter(Boolean))].join(" · ")
    : workflow?.available ? "" : "Waiting for the local Operator Session.";
  $("session-summary").hidden = !session && !description;
  text($("session-detail"), description);

  const signature = JSON.stringify(progress);
  if (progressSignature !== signature) {
    progressSignature = signature;
    const updates = progress.map((item) => {
      const card = node("div", undefined, "progress-item");
      const count = item.current == null ? null
        : item.total == null ? String(item.current) : item.current + " / " + item.total;
      card.append(node("strong", item.label),
        node("span", [count, item.detail || item.phase].filter(Boolean).join(" · ")));
      return card;
    });
    $("progress").replaceChildren(...updates);
    $("progress").hidden = !updates.length;
  }

  const record = $("record-action");
  record.dataset.action = workflow?.input_phase === "recording" ? "save" : "start";
  text(record, phase === "recording" ? "Stop & save" : "Start recording");
  for (const button of document.querySelectorAll("[data-action]")) {
    const action = button.dataset.action;
    button.disabled = !allowed || (action !== "stop" && !actions.has(action));
  }

  if (workflow?.run_id !== previousRun) {
    resetAfterSave = null;
    previousRun = workflow?.run_id;
  }
  if (actions.has("disable_reset_after_save")) resetAfterSave = true;
  if (actions.has("enable_reset_after_save")) resetAfterSave = false;
  const toggle = $("reset-toggle");
  toggle.checked = resetAfterSave ?? false;
  toggle.disabled = !allowed || workflow.input_phase !== "ready"
    || !actions.has(resetAfterSave ? "disable_reset_after_save" : "enable_reset_after_save");
}

function showDiagnostics(diagnostics) {
  const signature = JSON.stringify(diagnostics);
  if (diagnosticSignature === signature) return;
  diagnosticSignature = signature;
  const list = $("diagnostic-list");
  const detail = $("diagnostic-detail");
  const focused = document.activeElement?.dataset.diagnostic;
  if (!diagnostics.length) {
    list.replaceChildren(node("p", "No diagnostics received", "empty"));
    detail.replaceChildren(node("p", "Waiting for diagnostics", "empty"));
    return;
  }
  const selected = diagnostics.find(({name}) => name === selectedDiagnostic) || diagnostics[0];
  const sorted = [...diagnostics].sort((a, b) => b.level - a.level || a.name.localeCompare(b.name));
  const entries = sorted.map((item) => {
    const button = node("button");
    button.type = "button";
    button.dataset.diagnostic = item.name;
    button.setAttribute("aria-pressed", item === selected);
    const name = node("span", item.name.replace(/^A1\//, ""), "state");
    name.dataset.tone = tones[item.level] || "neutral";
    button.append(name);
    button.addEventListener("click", () => {
      selectedDiagnostic = item.name;
      diagnosticSignature = "";
      showDiagnostics(diagnostics);
    });
    return button;
  });
  list.replaceChildren(...entries);
  if (focused) entries.find((button) => button.dataset.diagnostic === focused)?.focus();
  const status = node("p", (levels[selected.level] || "Unknown") + " · " + selected.message);
  status.dataset.tone = tones[selected.level] || "neutral";
  const values = node("dl");
  for (const [key, value] of Object.entries(selected.values)) {
    values.append(node("dt", key), node("dd", value));
  }
  detail.replaceChildren(node("h3", selected.name), status, values);
}

function showTransforms(frames) {
  const signature = JSON.stringify(frames);
  if (transformSignature === signature) return;
  transformSignature = signature;
  text($("tf-count"), String(frames.length || ""));
  const openFrames = new Set(Array.from(
    $("tf-list").querySelectorAll("details[open]"), ({dataset}) => dataset.frame,
  ));
  const items = frames.map(({parent, child, static: retained, position, quaternion}) => {
    const frame = node("details");
    frame.dataset.frame = child;
    frame.open = openFrames.has(child);
    const label = node("summary", parent + " → " + child + (retained ? " · static" : ""));
    const coords = position.map((value) => value.toFixed(3)).join(", ");
    const rotation = quaternion.map((value) => value.toFixed(3)).join(", ");
    frame.append(label, node("code", "XYZ (m) " + coords + " · Quaternion XYZW " + rotation));
    return frame;
  });
  $("tf-list").replaceChildren(...(items.length ? items : [node("p", "No live transforms")]));
}

function showLogs() {
  if ($("signals").hidden || !latest) return;
  text($("raw"), JSON.stringify(latest[$("raw-source").value], null, 2));
  const threshold = Number($("log-level").value);
  const logs = latest.logs.filter(({level}) => level >= threshold).reverse();
  $("log-list").replaceChildren(...(logs.length ? logs.map((item) => {
    const line = node("div", undefined, "log-line");
    const time = new Date(item.seconds * 1000).toLocaleTimeString();
    line.append(node("strong", time + "  " + item.name), node("div", item.message));
    return line;
  }) : [node("p", "No messages at this level", "empty")]));
}

async function readState() {
  try {
    const response = await fetch("/api/state", {cache: "no-store", signal: AbortSignal.timeout(3000)});
    if (response.status === 401) {
      window.location.assign("/login");
      return;
    }
    if (!response.ok) throw new Error("Telemetry unavailable");
    latest = await response.json();
    state("connection", "Connected", "ok");
    showCameras(latest.cameras, latest.devices);
    showArms(latest.devices);
    showCollection(latest.workflow, latest.control_enabled);
    state("robot-status", latest.robot_live ? "Joint feedback live" : "No joint feedback",
      latest.robot_live ? "ok" : "neutral");
    showDiagnostics(latest.diagnostics);
    showTransforms(latest.transforms);
    showLogs();
  } catch (_error) {
    latest = null;
    cursor = 0;
    samples = [];
    state("connection", "Disconnected", "error");
    showCameras(null);
    showArms(null);
    showCollection(null, false);
    state("robot-status", "No joint feedback", "neutral");
    showDiagnostics([]);
    showTransforms([]);
    text($("raw"), "");
    $("log-list").replaceChildren();
    drawCharts();
  }
}

function confirmAction(action) {
  if (!prompts[action]) return Promise.resolve(true);
  const dialog = $("confirmation");
  const [title, detail] = prompts[action];
  text($("confirm-title"), title);
  text($("confirm-detail"), detail);
  dialog.returnValue = "cancel";
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "confirm"), {once: true});
  });
}

async function sendAction(action) {
  if (!latest || pending) return;
  const {workflow, control_enabled: enabled} = latest;
  if (!enabled || !workflow.active || !workflow.run_id) return;
  pending = true;
  showCollection(workflow, enabled);
  const result = $("action-message");
  result.hidden = true;
  try {
    if (!(await confirmAction(action))) return;
    const response = await fetch("/api/action", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, run_id: workflow.run_id, revision: workflow.input_revision}),
      signal: AbortSignal.timeout(5000),
    });
    const reply = await response.json();
    if (!response.ok) throw new Error(reply.error || "Action rejected");
    acceptedGate = gate(workflow);
    result.dataset.error = "false";
    text(result, "Action accepted");
    result.hidden = false;
  } catch (error) {
    result.dataset.error = "true";
    text(result, error.message);
    result.hidden = false;
  } finally {
    pending = false;
    if (latest) showCollection(latest.workflow, latest.control_enabled);
  }
}

function selectedSeries(id) {
  return Array.from($(id).querySelectorAll("input:checked"), ({value}) => Number(value));
}

function paint(canvas, series, palette) {
  const {width, height} = canvas.getBoundingClientRect();
  if (width < 100 || height < 70) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const values = series.flatMap((entry) => entry.values.filter(Number.isFinite));
  canvas.nextElementSibling.hidden = values.length > 0;
  if (!values.length) return;

  const low = Math.min(...values);
  const high = Math.max(...values);
  const margin = Math.max((high - low) * 0.1, 0.01);
  const min = low - margin;
  const max = high + margin;
  const start = samples[0][1];
  const duration = Math.max(samples.at(-1)[1] - start, 1);
  const left = 45, right = width - 12, top = 9, bottom = height - 24;
  const x = (time) => left + (time - start) / duration * (right - left);
  const y = (value) => bottom - (value - min) / (max - min) * (bottom - top);
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillStyle = palette.axis;
  ctx.strokeStyle = palette.grid;
  for (let tick = 0; tick <= 4; tick++) {
    const fraction = tick / 4;
    const value = min + (max - min) * fraction;
    const time = start + duration * fraction;
    ctx.beginPath();
    ctx.moveTo(left, y(value));
    ctx.lineTo(right, y(value));
    ctx.moveTo(x(time), top);
    ctx.lineTo(x(time), bottom);
    ctx.stroke();
    ctx.fillText(value.toFixed(2), 1, y(value) + 3);
    const timeLabel = time.toFixed(1) + "s";
    ctx.fillText(timeLabel, Math.min(x(time), right - ctx.measureText(timeLabel).width), bottom + 17);
  }
  for (const entry of series) {
    ctx.strokeStyle = entry.color;
    ctx.setLineDash(entry.dash);
    ctx.lineWidth = 1.7;
    ctx.beginPath();
    let connected = false;
    entry.values.forEach((value, index) => {
      if (!Number.isFinite(value)) {
        connected = false;
        return;
      }
      const method = connected ? "lineTo" : "moveTo";
      ctx[method](x(samples[index][1]), y(value));
      connected = true;
    });
    ctx.stroke();
  }
}

function drawCharts() {
  if ($("signals").hidden) return;
  const styles = getComputedStyle(document.documentElement);
  const colors = signalTokens.map((name) => styles.getPropertyValue(name).trim());
  const palette = {axis: styles.getPropertyValue("--muted"), grid: styles.getPropertyValue("--line")};
  const selected = $("joint").value;
  const indices = selected === "all" ? joints.map((_, index) => index) : [Number(selected)];
  paint($("joint-chart"), selectedSeries("joint-series").flatMap((source) => indices.map((index) => ({
    color: colors[index], dash: [[], [6, 4], [2, 4]][source],
    values: samples.map((row) => row[2][source]?.[index]),
  }))), palette);
  const gripperColors = [colors[0], colors[2], colors[1]];
  paint($("gripper-chart"), selectedSeries("gripper-series").map((source) => ({
    color: gripperColors[source], dash: [], values: samples.map((row) => row[3][source]?.[0]),
  })), palette);
}

async function readPlots() {
  if ($("signals").hidden || !latest) return;
  try {
    const response = await fetch("/api/signals?after=" + cursor, {
      cache: "no-store", signal: AbortSignal.timeout(3000),
    });
    if (!response.ok) return;
    const data = await response.json();
    if (joints.join() !== data.joints.join()) {
      joints = data.joints;
      $("joint-legend").replaceChildren(...joints.map((name, index) => {
        const entry = node("span", name, "state");
        entry.style.setProperty("--trace", "var(" + signalTokens[index] + ")");
        return entry;
      }));
      const all = node("option", "All joints");
      all.value = "all";
      $("joint").replaceChildren(all, ...joints.map((name, index) => {
        const option = node("option", name);
        option.value = index;
        return option;
      }));
    }
    if (data.latest < cursor) samples = [];
    samples.push(...data.samples);
    samples = samples.filter(([sequence]) => sequence >= data.oldest);
    cursor = data.latest;
    drawCharts();
  } catch (_error) {
    cursor = 0;
    samples = [];
    drawCharts();
  }
}

function loadModel() {
  if ($("overview").hidden || $("model").hidden) return;
  const socket = new URL("/model/socket", window.location.href);
  socket.protocol = location.protocol === "https:" ? "wss:" : "ws:";
  const params = new URLSearchParams({websocket: socket.href});
  if (darkScheme.matches) params.set("darkMode", "");
  const frame = $("model-frame");
  const url = "/model/?" + params;
  if (frame.getAttribute("src") !== url) frame.src = url;
}

setupTabs(document.querySelector(".primary-tabs"), () => {
  showCameras(latest?.cameras, latest?.devices);
  loadModel();
  showLogs();
  drawCharts();
  document.dispatchEvent(new Event("workspace-tab-change"));
});
setupTabs(document.querySelector(".inspector-tabs"), (id) => {
  $("robot-status").hidden = id !== "model-tab";
  loadModel();
});
darkScheme.addEventListener("change", () => {
  loadModel();
  drawCharts();
});
document.querySelectorAll("[data-action]").forEach((button) => {
  button.addEventListener("click", () => void sendAction(button.dataset.action));
});
$("reset-toggle").addEventListener("input", (event) => {
  const enable = event.target.checked;
  event.target.checked = resetAfterSave ?? false;
  void sendAction(enable ? "enable_reset_after_save" : "disable_reset_after_save");
});
document.querySelectorAll("img[data-camera]").forEach((image) => {
  image.addEventListener("error", () => image.removeAttribute("src"));
});
document.querySelectorAll(".expand").forEach((button) => {
  const panel = $(button.dataset.camera);
  button.hidden = !panel.requestFullscreen;
  button.addEventListener("click", () => {
    if (document.fullscreenElement === panel) void document.exitFullscreen();
    else void panel.requestFullscreen();
  });
  document.addEventListener("fullscreenchange", () => {
    text(button, document.fullscreenElement === panel ? "Exit fullscreen" : "Expand");
  });
});
$("raw-source").addEventListener("change", showLogs);
$("log-level").addEventListener("change", showLogs);
for (const id of ["joint", "joint-series", "gripper-series"]) $(id).addEventListener("change", drawCharts);
new ResizeObserver(drawCharts).observe($("signals"));

async function poll() {
  await readState();
  await readPlots();
  setTimeout(poll, 500);
}
void poll();
