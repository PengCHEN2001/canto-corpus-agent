"use strict";

const byId = (id) => document.getElementById(id);
const kinds = ["generation", "translation"];
const jobs = {};
const active = new Set();
const formErrors = {};
const topicRows = byId("topic-rows");
const corpusFile = byId("corpus-file");
const language = byId("language");
let selected = "generation";
let strings = messages.en;
let numbers = new Intl.NumberFormat("en");

function translateElements(root) {
  for (const element of root.querySelectorAll("[data-msg]")) {
    element.textContent = strings[element.dataset.msg];
  }
  for (const [suffix, attribute] of [["label", "aria-label"], ["placeholder", "placeholder"], ["title", "title"]]) {
    for (const element of root.querySelectorAll(`[data-msg-${suffix}]`)) {
      element.setAttribute(attribute, strings[element.getAttribute(`data-msg-${suffix}`)]);
    }
  }
}

function setLanguage(locale) {
  const selectedLocale = Object.hasOwn(messages, locale) ? locale : "en";
  strings = messages[selectedLocale];
  numbers = new Intl.NumberFormat(selectedLocale);
  language.value = selectedLocale;
  document.documentElement.lang = selectedLocale;
  document.title = strings.brand;
  translateElements(document);
  updateTopics();
  render();
}

function format(key, values) {
  return strings[key].replace(/\{(\w+)\}/g, (_, name) => numbers.format(values[name]));
}

function updateTopics() {
  const rows = [...topicRows.children];
  const total = rows.reduce((sum, row) => sum + (Number(row.querySelector('[name="count"]').value) || 0), 0);
  byId("total-pairs").textContent = numbers.format(total);
  rows.forEach((row) => { row.querySelector(".remove-topic").disabled = rows.length === 1; });
}

function addTopic(focus = false) {
  const row = byId("topic-row").content.firstElementChild.cloneNode(true);
  translateElements(row);
  row.querySelector(".remove-topic").addEventListener("click", () => {
    const neighbor = row.previousElementSibling || row.nextElementSibling;
    row.remove();
    updateTopics();
    neighbor.querySelector('[name="topic"]').focus();
  });
  topicRows.append(row);
  updateTopics();
  if (focus) row.querySelector('[name="topic"]').focus();
}

function text(id, value) {
  const element = byId(id);
  element.textContent = value;
  element.hidden = !value;
}

function render() {
  const job = jobs[selected];
  const state = job?.state || "idle";
  const {states, stages, reasons, errors} = strings;
  text("job-state", states[state]);
  byId("job-state").dataset.state = state;
  const progress = byId("job-progress");
  progress.hidden = state !== "running";
  const stageTotal = job?.stage_total ?? job?.total;
  const counted = Number.isInteger(job?.processed) && stageTotal > 0;
  if (counted) {
    progress.max = stageTotal;
    progress.value = job.processed;
  } else {
    progress.removeAttribute("value");
  }

  let detail = strings.idleHint;
  if (job?.exported !== undefined) {
    const key = selected === "generation" ? "pairsExported" : "translationsExported";
    detail = format(key, {count: job.exported, total: job.total});
  } else if (job) {
    detail = stages[job.stage] || states[state];
    if (counted) detail += ` · ${numbers.format(job.processed)} / ${numbers.format(stageTotal)}`;
  }
  text("job-detail", detail);
  const error = job?.error_code;
  text("job-note", error
    ? errors[error] || reasons[error] || errors.job_failed
    : job?.review_failures ? format("reviewFailures", {count: job.review_failures}) : "");

  const topics = byId("topic-status");
  topics.replaceChildren();
  topics.hidden = !job?.topics?.length;
  for (const topic of job?.topics || []) {
    const row = document.createElement("div");
    row.className = "topic-result";
    const line = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = topic.topic;
    const count = document.createElement("span");
    const key = topic.exported === undefined ? "topicGenerated" : "topicExported";
    count.textContent = format(key, {count: topic.exported ?? topic.generated, total: topic.target});
    line.append(name, count);
    row.append(line);
    if (reasons[topic.reason]) {
      const hint = document.createElement("p");
      hint.textContent = reasons[topic.reason];
      row.append(hint);
    }
    topics.append(row);
  }

  const download = byId("download");
  download.hidden = !job?.download;
  if (job?.download) download.href = job.download;
  text("file-name", corpusFile.files[0]?.name || strings.noFile);
  for (const kind of kinds) {
    byId(kind).querySelector('button[type="submit"]').disabled = active.has(kind);
    text(`${kind}-error`, formErrors[kind] ? errors[formErrors[kind]] || errors.submission_failed : "");
  }
}

function select(kind) {
  selected = kind;
  for (const tab of document.querySelectorAll(".tab")) {
    const current = tab.dataset.kind === kind;
    tab.setAttribute("aria-pressed", String(current));
    byId(tab.dataset.kind).hidden = !current;
  }
  render();
}

function forget(kind) {
  active.delete(kind);
  sessionStorage.removeItem(`corpus-${kind}`);
}

async function poll(kind, id) {
  try {
    const response = await fetch(`/api/jobs/${id}`);
    const job = await response.json();
    if (!response.ok) {
      if (response.status !== 404) throw new Error("Status request failed");
      forget(kind);
      jobs[kind] = {state: "failed", error_code: job.error_code || "not_found"};
      render();
      return;
    }
    const changed = JSON.stringify(jobs[kind]) !== JSON.stringify(job);
    jobs[kind] = job;
    if (job.state === "queued" || job.state === "running") {
      setTimeout(() => poll(kind, id), 850);
    } else {
      active.delete(kind);
    }
    if (changed) render();
  } catch {
    jobs[kind] = {...jobs[kind], error_code: "connection_lost"};
    render();
    setTimeout(() => poll(kind, id), 2500);
  }
}

async function submit(kind, body, type) {
  if (active.has(kind)) return;
  delete formErrors[kind];
  active.add(kind);
  render();
  try {
    const response = await fetch(`/api/jobs/${kind}`, {method: "POST", headers: {"Content-Type": type}, body});
    const job = await response.json();
    if (!response.ok) {
      formErrors[kind] = job.error_code || "submission_failed";
      active.delete(kind);
      render();
      return;
    }
    sessionStorage.setItem(`corpus-${kind}`, job.id);
    jobs[kind] = {state: "queued", stage: "queued"};
    render();
    await poll(kind, job.id);
  } catch {
    active.delete(kind);
    formErrors[kind] = "submission_failed";
    render();
  }
}

addTopic();
language.addEventListener("change", () => {
  localStorage.setItem("corpus-language", language.value);
  setLanguage(language.value);
});
byId("add-topic").addEventListener("click", () => addTopic(true));
topicRows.addEventListener("input", updateTopics);
corpusFile.addEventListener("change", () => {
  delete formErrors.translation;
  render();
});
for (const tab of document.querySelectorAll(".tab")) {
  tab.addEventListener("click", () => select(tab.dataset.kind));
}
byId("generation").addEventListener("submit", (event) => {
  event.preventDefault();
  const targets = [...topicRows.children].map((row) => ({
    topic: row.querySelector('[name="topic"]').value.trim(),
    target_pairs: row.querySelector('[name="count"]').valueAsNumber,
  }));
  if (targets.some(({topic, target_pairs}) => !topic || !Number.isSafeInteger(target_pairs) || target_pairs < 1)) {
    formErrors.generation = "invalid_topics";
    render();
    return;
  }
  submit("generation", JSON.stringify({topic_targets: targets}), "application/json");
});
byId("translation").addEventListener("submit", (event) => {
  event.preventDefault();
  const file = corpusFile.files[0];
  if (!file) {
    formErrors.translation = "missing_file";
    render();
    return;
  }
  const formats = {csv: "text/csv", json: "application/json"};
  const type = formats[file.name.split(".").pop().toLowerCase()];
  if (!type) {
    formErrors.translation = "unsupported_format";
    render();
    return;
  }
  submit("translation", file, type);
});

for (const kind of kinds) {
  const id = sessionStorage.getItem(`corpus-${kind}`);
  if (id) {
    active.add(kind);
    jobs[kind] = {state: "queued", stage: "queued"};
    poll(kind, id);
  }
}
setLanguage(localStorage.getItem("corpus-language"));
