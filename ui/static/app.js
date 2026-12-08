const teams = ["Radiant", "Dire"];
const storageKey = "draft-room-v1";
const $ = (id) => document.getElementById(id);
const number = (value) => `${(100 * value).toFixed(1)}%`;

let config;
let heroes = new Map();
let state = { first: 0, history: [], rosters: [[], []] };
let result = null;
let error = "";
let pending = null;
let continuation = null;
let pressingRecommendation = false;

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function portrait(hero) {
  const fallback = element("span", "initials", hero.name.split(/[\s-]+/).slice(0, 2).map(word => word[0]).join(""));
  fallback.setAttribute("aria-hidden", "true");
  if (!hero.image) return [fallback];
  const image = element("img", "hero-art");
  image.alt = "";
  image.loading = "lazy";
  image.decoding = "async";
  image.draggable = false;
  image.addEventListener("error", () => image.remove(), { once: true });
  image.src = hero.image;
  return [fallback, image];
}

function save() {
  try { localStorage.setItem(storageKey, JSON.stringify(state)); } catch { /* Storage can be disabled locally. */ }
}

function restore() {
  try {
    const saved = JSON.parse(localStorage.getItem(storageKey));
    if (!saved || ![0, 1].includes(saved.first) || !Array.isArray(saved.history)) return;
    const history = saved.history;
    if (history.length <= 24 && history.every(id => heroes.has(id)) && new Set(history).size === history.length) {
      state.first = saved.first;
      state.history = history;
    }
    if (Array.isArray(saved.rosters) && saved.rosters.length === 2 && saved.rosters.every(team =>
      Array.isArray(team) && team.length <= 5 && team.every(id => Number.isSafeInteger(id) && id >= 0))) {
      state.rosters = saved.rosters;
    }
  } catch { /* Ignore a stale draft from another session. */ }
}

function schedule() { return config.schedules[state.first]; }

function turn() { return schedule()[state.history.length]; }

function record(hero) {
  if (!config || !turn() || !heroes.has(hero) || state.history.includes(hero)) return;
  state.history.push(hero);
  $("hero-search").value = "";
  refresh();
}

function renderTeams() {
  const order = schedule();
  const boards = teams.map((name, side) => {
    const picks = [], bans = [];
    state.history.forEach((hero, index) => {
      const step = order[index];
      if (step.team === side) (step.action === "pick" ? picks : bans).push(heroes.get(hero));
    });
    const board = element("div", side === 0 ? "radiant" : "dire");
    const heading = element("div", "team-heading");
    heading.append(element("strong", "", `${name} lineup`), element("span", "", `${picks.length}/5 picks`));
    const lineup = element("div", "lineup");
    for (let i = 0; i < 5; i++) {
      const hero = picks[i];
      const slot = element("div", `slot${hero ? " filled" : ""}`);
      slot.title = hero ? hero.name : "Open pick slot";
      slot.setAttribute("aria-label", slot.title);
      slot.append(...(hero ? portrait(hero) : [element("small", "", "–")]));
      lineup.append(slot);
    }
    const banLine = element("div", "banned");
    banLine.append(element("span", "banned-label", "Bans"));
    for (let i = 0; i < 7; i++) {
      const hero = bans[i];
      const slot = element("div", `ban-slot${hero ? " filled" : ""}`);
      slot.title = hero ? `Banned: ${hero.name}` : "Open ban slot";
      if (hero) slot.append(...portrait(hero));
      banLine.append(slot);
    }
    board.append(heading, lineup, banLine);
    return board;
  });
  $("teams").replaceChildren(...boards);
}

function renderPool() {
  const grid = $("hero-grid");
  const used = new Set(state.history);
  const query = $("hero-search").value.trim().toLowerCase();
  const available = config.heroes.filter(hero => !used.has(hero.id));
  const found = available.filter(hero => hero.name.toLowerCase().includes(query));
  $("hero-count").textContent = `${available.length} available`;
  if (!turn()) {
    grid.replaceChildren(element("p", "empty", "Undo a move or reset to start another draft."));
    return;
  }
  const cards = found.map(hero => {
    const card = element("button", "hero");
    card.type = "button";
    const label = `${turn().action === "pick" ? "Pick" : "Ban"} ${hero.name}`;
    card.title = label;
    card.setAttribute("aria-label", label);
    card.append(...portrait(hero), element("span", "hero-name", hero.name));
    card.addEventListener("click", () => record(hero.id));
    return card;
  });
  grid.replaceChildren(...(cards.length ? cards : [element("p", "empty", "No available heroes match your search.")]));
}

function renderDraft() {
  const current = turn();
  $("turn-heading").textContent = current ? `${teams[current.team]} to ${current.action}` : "Draft complete";
  $("turn-indicator").className = `turn-icon ${current ? teams[current.team].toLowerCase() : ""}`;
  $("turn-label").textContent = current ? `Action ${state.history.length + 1} of ${schedule().length}` : `${schedule().length} actions recorded`;
  $("timeline").replaceChildren(...schedule().map((step, index) => {
    const progress = index < state.history.length ? "done" : index === state.history.length ? "current" : "";
    const bar = element("span", `draft-step ${teams[step.team].toLowerCase()} ${step.action} ${progress}`);
    bar.title = `${index + 1}. ${teams[step.team]} ${step.action}${progress === "done" ? ` · ${heroes.get(state.history[index]).name}` : ""}`;
    if (progress === "current") bar.setAttribute("aria-current", "step");
    return bar;
  }));
  $("first-pick").disabled = state.history.length > 0;
  $("undo").disabled = $("reset").disabled = state.history.length === 0;
  $("first-pick").value = String(state.first);
  $("hero-search").disabled = !current;
  renderTeams();
  renderPool();
}

function renderForecast() {
  const current = turn();
  const list = $("recommendations");
  const status = $("search-status");
  $("search-progress").hidden = !current || !pending || Boolean(error);
  const context = $("recommend-context");
  $("radiant-value").textContent = result ? number(result.radiant) : "—";
  $("dire-value").textContent = result ? number(result.dire) : "—";
  $("radiant-bar").style.width = `${result ? 100 * result.radiant : 50}%`;
  $("probability-track").setAttribute("aria-label", result
    ? `Radiant ${number(result.radiant)}, Dire ${number(result.dire)}` : "Win probabilities pending");
  $("forecast-type").textContent = result
    ? `${current ? "Sampled draft endings" : "Completed lineups"}${result.roster_used ? " · Player ratings" : ""}`
    : error ? "Forecast unavailable" : "Updating forecast";
  context.textContent = current
    ? `${current.action === "pick" ? "Picks · Change for " + teams[current.team] : "Bans · Change for rival " + teams[1 - current.team]}`
    : "Final lineup forecast";
  if (error) {
    delete list.dataset.order;
    const message = element("div", "empty", error);
    const retry = element("button", "button retry", "Retry analysis");
    retry.addEventListener("click", analyze);
    message.append(retry);
    list.replaceChildren(message);
    status.textContent = "Search unavailable";
    return;
  }
  if (!result || !current) {
    delete list.dataset.order;
    list.replaceChildren(element("p", "empty", result ? "All picks and bans are recorded." : "Evaluating legal draft continuations…"));
    status.textContent = result ? "Final forecast" : "Search in progress";
    return;
  }
  if (result.method) {
    const label = result.method === "exact_endgame" ? "Exact endgame" : "One-ply";
    status.textContent = `${label} · ${result.evaluated.toLocaleString()} evaluated · ${result.seconds.toFixed(1)} s`;
  } else {
    const reused = result.inherited_visits ? ` · ${result.inherited_visits.toLocaleString()} carried over` : "";
    status.textContent = `${result.visits.toLocaleString()} tree visits · +${result.visits_added.toLocaleString()} latest${reused} · ${result.seconds.toFixed(1)} s`;
  }
  const order = result.recommendations.map(item => item.hero).join(",");
  if (list.dataset.order === order || pressingRecommendation || list.contains(document.activeElement)) return;
  list.dataset.order = order;
  const rows = result.recommendations.map(item => {
    const hero = heroes.get(item.hero);
    const row = element("button", "recommendation");
    row.type = "button";
    row.setAttribute("aria-label", `${current.action === "pick" ? "Pick" : "Ban"} ${hero.name}`);
    const image = element("span", "recommend-art");
    image.append(...portrait(hero));
    const detail = element("span");
    detail.append(element("span", "recommend-name", hero.name),
      element("span", "recommend-after", `${teams[item.team]} at ${number(item.after)} after ${current.action}`));
    const change = Math.round(item.delta_pp * 10) / 10;
    const benefit = current.action === "ban" ? -change : change;
    const style = benefit > 0 ? "good" : benefit < 0 ? "bad" : "";
    const delta = element("span", `delta ${style}`, `${change > 0 ? "+" : ""}${change.toFixed(1)} pp`);
    row.append(image, detail, delta);
    row.addEventListener("click", () => record(item.hero));
    return row;
  });
  list.replaceChildren(...(rows.length ? rows : [element("p", "empty", "No recommendations available.")]));
}

async function analyze() {
  pending?.abort();
  const request = new AbortController();
  pending = request;
  result = null;
  error = "";
  renderForecast();
  try {
    const response = await fetch("/api/analyze/live", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...state, continuation }), signal: request.signal,
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || "The draft server couldn't finish the analysis.");
    }
    if (request !== pending) return;
    continuation = response.headers.get("X-Draft-Continuation");
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    while (request === pending) {
      const { value, done } = await reader.read();
      if (done || request !== pending) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      if (lines.length) {
        result = JSON.parse(lines.at(-1));
        renderForecast();
      }
    }
    if (request === pending && !result) throw new Error("Analysis disconnected. Retry to start a new search.");
  } catch (failure) {
    if (request === pending && failure.name !== "AbortError") error = failure.message;
  } finally {
    if (request === pending) {
      pending = null;
      renderForecast();
    }
  }
}

function refresh() {
  pressingRecommendation = false;
  save();
  renderDraft();
  analyze();
}

function readRoster(field) {
  if (!field.value.trim()) return [];
  const values = field.value.split(",").map(value => value.trim());
  const ids = values.map(Number);
  if (values.length > 5 || values.some(value => !/^\d+$/.test(value)) || ids.some(id => !Number.isSafeInteger(id))) {
    throw new Error("Enter up to five numeric account IDs per team, separated by commas.");
  }
  return ids;
}

async function main() {
  try {
    const response = await fetch("/api/config");
    if (!response.ok) throw new Error("Draft server is unavailable. Reload after starting the backend.");
    config = await response.json();
    heroes = new Map(config.heroes.map(hero => [hero.id, hero]));
    restore();
    $("patch").textContent = config.patch;
    $("radiant-ids").value = state.rosters[0].join(", ");
    $("dire-ids").value = state.rosters[1].join(", ");
    $("first-pick").addEventListener("change", event => { state.first = Number(event.target.value); refresh(); });
    $("hero-search").addEventListener("input", renderPool);
    $("undo").addEventListener("click", () => { state.history.pop(); refresh(); });
    $("reset").addEventListener("click", () => { state.history = []; refresh(); });
    $("recommendations").addEventListener("pointerdown", () => { pressingRecommendation = true; });
    const releaseRecommendation = () => {
      pressingRecommendation = false;
      setTimeout(renderForecast, 0);
    };
    $("recommendations").addEventListener("focusout", () => setTimeout(renderForecast, 0));
    addEventListener("pointerup", () => { if (pressingRecommendation) releaseRecommendation(); });
    addEventListener("pointercancel", () => { if (pressingRecommendation) releaseRecommendation(); });
    $("roster-form").addEventListener("submit", event => {
      event.preventDefault();
      try {
        const rosters = [readRoster($("radiant-ids")), readRoster($("dire-ids"))];
        const accounts = rosters.flat().filter(Boolean);
        if (new Set(accounts).size !== accounts.length) throw new Error("Each account ID can appear only once.");
        $("roster-error").textContent = "";
        state.rosters = rosters;
        refresh();
      } catch (failure) { $("roster-error").textContent = failure.message; }
    });
    refresh();
  } catch (failure) {
    $("turn-heading").textContent = "Draft server unavailable";
    $("search-status").textContent = failure.message;
  }
}

main();
