// The ChessScout page: ask the API for a report, follow its progress, then let the reader walk
// through the player's likely moves on a board. No libraries: the report gives each move's
// squares (uci) and the position after it (fen), so the page needs no rules of chess.
//
// The static demo (deploy/static_site.py) has no API: it sets window.CHESSSCOUT_DEMO to the
// players whose reports it was built with, and the page reads their reports from files instead.
"use strict";

// {players: [{username, file, scouted}]} in the static demo, null with the API.
const DEMO = window.CHESSSCOUT_DEMO || null;

const START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const FILES = "abcdefgh";
const POLL_MS = 1500;
const STAGES = ["queued", "download", "fine-tune", "evaluate", "report"];
// Each glyph is followed by U+FE0E, which asks for the plain text form rather than an emoji.
const GLYPHS = { k: "♚\uFE0E", q: "♛\uFE0E", r: "♜\uFE0E", b: "♝\uFE0E", n: "♞\uFE0E", p: "♟\uFE0E" };

// What a report is built with (services/scouting.py). Reports say so themselves; these are for
// reports saved before they did.
const DEFAULT_SETTINGS = { min_games: 3, spot_games: 10 };
const DEFAULT_OPENING_PLIES = 24;
const DEFAULT_MIDDLEGAME_PLIES = 60;

// Moves less likely than this get no arrow, so the board isn't covered in faint ones.
const MIN_ARROW = 0.05;
// How many leaning lines to show when no line is clearly weak (or strong).
const LEANING = 3;

const page = {
  report: null,      // the report, as the API gives it
  colour: "white",   // which side of the report is shown
  path: [],          // the moves walked so far: report nodes, from the first move
  polling: null,
  startedAt: 0,
  request: 0,        // counts the reports asked for, so an answer to an earlier one is ignored
};

const $ = (id) => document.getElementById(id);

// Make an element. Text is always set as text, never parsed as HTML: names come from Lichess.
function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children) node.append(child);
  return node;
}

// ---------------------------------------------------------------- formatting

function moveLabel(move, ply) {
  return `${Math.floor(ply / 2) + 1}${ply % 2 === 0 ? "." : "..."} ${move}`;
}

// A move as written in a line from the start: White's with its number, Black's without.
function lineMove(move, i) {
  return i % 2 === 0 ? `${i / 2 + 1}. ${move}` : move;
}

function lineText(moves) {
  return moves.map(lineMove).join(" ");
}

function points(value) {
  const rounded = Math.round(value * 100);
  return rounded > 0 ? `+${rounded}` : `${rounded === 0 ? 0 : "−" + Math.abs(rounded)}`;
}

// A value against level (0 for a difference in points, 0.5 for a win chance), in points per 100
// games, with its 95% range if it has one. tone is weak if the whole range is below level, and
// strong if above. text, the value with its range, is blank without a range: with too few games,
// the value alone would mostly be luck.
function ranged(value, low, high, level = 0) {
  const hasRange = low !== null && low !== undefined && high !== null && high !== undefined;
  const main = points(value - level);
  const range = hasRange ? `${points(low - level)} to ${points(high - level)}` : "";
  const tone = hasRange && high < level ? "weak" : hasRange && low > level ? "strong" : "";
  return { text: hasRange ? `${main} (${range})` : "", main, range, tone };
}

// The score against the ratings' prediction (see ranged).
function vsExpected(p) {
  return p ? ranged(p.difference, p.low, p.high) : { text: "", tone: "" };
}

// How good their position was after the opening, against a level one (see ranged).
function afterOpening(position) {
  return position ? ranged(position.value, position.low, position.high, 0.5) : { text: "", tone: "" };
}

// A table cell with a number, and its 95% range on a smaller line under it.
function rangeCell(value, extra = "") {
  const cell = el("td", { class: `vs ${extra} ${value.tone}`.trim() });
  if (value.text) cell.append(el("span", { text: value.main }), el("span", { class: "range", text: value.range }));
  return cell;
}

// Why a weak (or strong) spot happens, as services/scouting.py's cause() decides it.
function causeOf(position, weak) {
  if (!position) return null;
  if (weak) {
    if (position.high !== null && position.high < 0.5) return "opening";
    return position.value >= 0.5 ? "later" : "unclear";
  }
  if (position.low !== null && position.low > 0.5) return "opening";
  return position.value <= 0.5 ? "later" : "unclear";
}

// The move the opening is taken to end after, and the middlegame.
function openingMove() {
  return Math.floor((page.report.opening_plies || DEFAULT_OPENING_PLIES) / 2);
}

function middlegameMove() {
  return Math.floor((page.report.middlegame_plies || DEFAULT_MIDDLEGAME_PLIES) / 2);
}

function colourName(colour) {
  return colour === "white" ? "White" : "Black";
}

function settings() {
  return { ...DEFAULT_SETTINGS, ...(page.report.settings || {}) };
}

// An amount per game, in points per 100 games, with its 95% range if there is one.
function share(s) {
  return ranged(s.value, s.low, s.high);
}

// Where their points go: the opening, the middlegame and the rest, from a level start.
function showPhases(side) {
  const box = $("phases");
  const ph = side.phases;
  box.hidden = !ph;
  if (!ph) return;
  const cells = $("phase-cells");
  cells.replaceChildren();
  const total = { value: ph.opening.value + ph.middlegame.value + ph.late.value, low: null, high: null };
  for (const [label, s, extra] of [
    [`Opening, to move ${openingMove()}`, ph.opening, ""],
    [`Middlegame, to move ${middlegameMove()}`, ph.middlegame, ""],
    [`After move ${middlegameMove()}`, ph.late, ""],
    [`In all, ${ph.games} games`, total, " total"]]) {
    const v = share(s);
    cells.append(el("div", { class: `phase${extra}` },
      el("span", { class: "label", text: label }),
      el("span", { class: `num ${v.tone}`.trim(), text: v.main }),
      el("span", { class: "range", text: v.range || " " })));
  }
  const facts = $("phase-facts");
  facts.replaceChildren();
  const c = side.conversion;
  if (c && c.winning_score !== null) {
    facts.append(el("li", { text: `Winning after move ${middlegameMove()} in ${c.winning} games: scored ${percent(c.winning_score)}.` }));
  }
  if (c && c.losing_score !== null) {
    facts.append(el("li", { text: `Losing after move ${middlegameMove()} in ${c.losing} games: scored ${percent(c.losing_score)}.` }));
  }
  if (side.losses || side.wins) {
    const part = (count, onTime) => (onTime ? `${onTime} on time (${percent(onTime / count)})` : "none on time");
    facts.append(el("li", { text: `Lost ${side.losses} games, ${part(side.losses, side.time_losses)}; ` +
      `won ${side.wins}, ${part(side.wins, side.time_wins)}.` }));
  }
}

function causeText(spot, weak) {
  const cause = spot.cause || causeOf(spot.position, weak);
  const after = afterOpening(spot.position).text;
  if (!cause || !after) return null;
  const move = openingMove();
  const middle = afterOpening(spot.middlegame).text;
  const then = middle ? ` By move ${middlegameMove()}: ${middle}.` : "";
  if (cause === "opening") return ["The opening: ", `they're ${weak ? "worse" : "better"} after move ${move}, ${after}.${then}`];
  if (cause === "later") return ["Later: ", `they're ${weak ? "level or better" : "level or worse"} after move ${move}, ${after}, so the points go after the opening.${then}`];
  return ["Unclear: ", `after move ${move}, ${after}.${then}`];
}

// A headline number on a card: a label, the value, and a line under it.
function kpi(label, value, note = "", tone = "") {
  const card = el("div", { class: "card kpi" },
    el("span", { class: "kpi-label", text: label }),
    el("span", { class: `kpi-value ${tone}`.trim(), text: value }));
  if (note) card.append(el("span", { class: "kpi-note", text: note }));
  return card;
}

// Which of the artwork colours (--art-1 to --art-6) a player gets: always the same for a name.
function artIndex(name) {
  let hash = 5381;
  for (const ch of name.toLowerCase()) hash = (Math.imul(hash, 31) + ch.charCodeAt(0)) >>> 0;
  return (hash % 6) + 1;
}

function percent(x) {
  return `${Math.round(x * 100)}%`;
}

// ---------------------------------------------------------------- asking the API

function reportUrl(username, speeds) {
  const query = speeds ? `?speeds=${encodeURIComponent(speeds)}` : "";
  return `/api/reports/${encodeURIComponent(username)}${query}`;
}

async function callApi(method, url) {
  const response = await fetch(url, { method, headers: { Accept: "application/json" } });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.detail || `The server answered ${response.status}.`);
  }
  return body;
}

// Start a new request for a report, and return a check of whether it is still the latest one.
// An answer that arrives after another report was asked for belongs to the old one, and is dropped.
function newRequest() {
  stopPolling();
  const request = ++page.request;
  return () => request === page.request;
}

async function scout(username, speeds) {
  if (DEMO) return showDemoReport(username);
  const current = newRequest();
  showOnly("progress");
  $("try").hidden = true;
  $("go").disabled = true;
  $("progress-title").textContent = `Scouting ${username}…`;
  page.startedAt = Date.now();
  showStage({ state: "queued", place: null });
  const query = new URLSearchParams({ u: username });
  if (speeds) query.set("speeds", speeds);
  history.replaceState(null, "", `?${query}`);
  try {
    const status = await callApi("POST", reportUrl(username, speeds));
    if (current()) follow(status, username, speeds, current);
  } catch (error) {
    if (current()) fail(error.message);
  }
}

function follow(status, username, speeds, current) {
  showStage(status);
  if (status.state === "done") {
    $("go").disabled = false;
    showReport(status.report);
    return;
  }
  if (status.state === "failed") {
    fail(status.error || "Building the report failed.");
    return;
  }
  page.polling = setTimeout(async () => {
    try {
      const next = await callApi("GET", reportUrl(username, speeds));
      if (current()) follow(next, username, speeds, current);
    } catch (error) {
      if (current()) fail(error.message);
    }
  }, POLL_MS);
}

// ---------------------------------------------------------------- the static demo

function demoPlayer(username) {
  return DEMO.players.find((player) => player.username.toLowerCase() === username.toLowerCase());
}

async function showDemoReport(username) {
  const current = newRequest();
  const player = demoPlayer(username);
  if (!player) {
    const names = DEMO.players.map((p) => p.username).join(", ");
    fail(`This demo only has reports on ${names}, so there's none on ${username}.`);
    return;
  }
  history.replaceState(null, "", `?${new URLSearchParams({ u: player.username })}`);
  $("username").value = player.username;
  try {
    const response = await fetch(player.file);
    if (!response.ok) throw new Error(`The report on ${player.username} couldn't be loaded (${response.status}).`);
    const report = await response.json();
    if (current()) showReport(report, player.scouted);
  } catch (error) {
    if (current()) fail(error.message);
  }
}

// The demo can only show the players it has reports on: the gallery drops any others, and the
// card that invites scouting anyone.
function setUpDemo() {
  $("demo").hidden = false;
  $("speeds-field").hidden = true;
  $("username").placeholder = "a player below";
  $("gallery-cta").hidden = true;
  document.querySelectorAll(".players-grid [data-scout]").forEach((card) => {
    if (!demoPlayer(card.dataset.scout)) card.closest("li").hidden = true;
  });
}

// With the API, a player to try first, whose report is quick to make. It goes once any scout starts.
function setUpTry() {
  const button = document.querySelector("#try button");
  $("try").hidden = false;
  button.addEventListener("click", () => {
    $("username").value = button.dataset.username;
    $("speeds").value = "";
    scout(button.dataset.username, "");
  });
}

function stopPolling() {
  if (page.polling) clearTimeout(page.polling);
  page.polling = null;
}

function showStage(status) {
  const reached = STAGES.indexOf(status.state);
  document.querySelectorAll(".steps li").forEach((item) => {
    const index = STAGES.indexOf(item.dataset.stage);
    item.classList.toggle("done", status.state === "done" || (reached >= 0 && index < reached));
    item.classList.toggle("current", index === reached);
  });
  $("place").textContent = status.state === "queued" && status.place > 1 ? ` (${status.place - 1} ahead)` : "";
  $("elapsed").textContent = Math.round((Date.now() - page.startedAt) / 1000);
}

function fail(message) {
  stopPolling();
  $("go").disabled = false;
  $("problem").textContent = message;
  showOnly("problem");
}

// The page is the Home page until a report is asked for; then it shows the progress, the
// problem, or the report instead.
function showOnly(id) {
  const leavingHome = !$("home").hidden && id !== "home";
  for (const section of ["home", "progress", "problem", "report"]) {
    $(section).hidden = section !== id;
  }
  // A player card is far down the Home page: start what replaces it from the top.
  if (leavingHome) window.scrollTo(0, 0);
  // If the focused button was just hidden, keyboard focus moves to what replaced it.
  if (document.activeElement && document.activeElement.closest("[hidden]")) {
    const target = $(id).querySelector("h2") || $(id);
    target.tabIndex = -1;
    target.focus({ preventScroll: true });
  }
}

// Back to the Home page, with the username box ready. A report still on its way is dropped.
function showHome() {
  newRequest();
  $("go").disabled = false;
  history.replaceState(null, "", location.pathname);
  showOnly("home");
}

function focusScout() {
  if ($("home").hidden) showHome();
  window.scrollTo({ top: 0, behavior: "smooth" });
  $("username").focus({ preventScroll: true });
}

// ---------------------------------------------------------------- the report

function showReport(report, scouted = null) {
  page.report = report;
  page.path = [];
  $("report-title").textContent = report.username;
  const avatar = $("report-avatar");
  avatar.textContent = report.username.charAt(0).toUpperCase();
  avatar.style.background = `var(--art-${artIndex(report.username)})`;
  const seconds = Object.values(report.seconds || {}).reduce((a, b) => a + b, 0);
  const speeds = report.speeds ? report.speeds.replaceAll(",", ", ") : "every speed";
  $("report-meta").textContent = `${report.games} recent games (${speeds})` +
    (scouted ? `, scouted on ${scouted}` : seconds ? `, scouted in ${Math.round(seconds)} s` : "") + "." +
    (report.engine ? ` Positions evaluated by ${report.engine}.` : "");
  const evaluated = Boolean(report.engine);
  document.querySelector("table.options").classList.toggle("no-positions", !evaluated);
  $("after-help").hidden = !evaluated;
  // The column's heading, and its line under "Reading the numbers", name the move the opening ends after.
  for (const label of [$("after-head"), $("after-help").querySelector("b")]) {
    if (label) label.textContent = `After move ${openingMove()}`;
  }
  // Show the colour they've played more as, first.
  setColour(report.black.games > report.white.games ? "black" : "white");
  showOnly("report");
}

function setColour(colour) {
  page.colour = colour;
  page.path = [];
  document.querySelectorAll(".tabs button").forEach((tab) => {
    tab.setAttribute("aria-selected", String(tab.dataset.colour === colour));
  });
  const side = page.report[colour];
  const name = colourName(colour);
  // The side's headline numbers, one card each.
  const summary = $("summary");
  summary.replaceChildren(kpi(`Games as ${name}`, String(side.games)));
  if (side.rating) summary.append(kpi("Rating", String(side.rating)));
  if (side.performance) {
    const p = side.performance;
    const vs = vsExpected(p);
    summary.append(kpi("Scored", percent(p.score), `against ${percent(p.expected)} expected from the ratings`));
    if (vs.text) summary.append(kpi("Vs expected", vs.main, `per 100 games, ${vs.range}`, vs.tone));
  }
  const after = afterOpening(side.position);
  if (after.text) {
    summary.append(kpi(`Position after move ${openingMove()}`, after.main,
      `per 100 games against a level one, ${after.range}`, after.tone));
  }
  showPhases(side);
  showSpots(side);
  showPosition();
}

function currentChildren() {
  const side = page.report[page.colour];
  return page.path.length ? page.path[page.path.length - 1].children : side.moves;
}

function showPosition() {
  const node = page.path[page.path.length - 1];
  const ply = page.path.length;
  const theirTurn = (page.colour === "white") === (ply % 2 === 0);
  const options = currentChildren();
  drawBoard(node ? node.fen : START_FEN, node ? node.uci : "", options, theirTurn);
  showLine();

  $("turn").textContent = theirTurn
    ? `Their move${ply ? ` after ${lineText(page.path.map((n) => n.move))}` : ""}: what they're likely to play`
    : `Their opponent's move: replies they've faced`;
  $("chance-head").textContent = theirTurn ? "Chance" : "Faced";
  $("opening").textContent = node && node.opening ? node.opening : "";

  const rows = $("options");
  rows.replaceChildren();
  for (const option of options) {
    const vs = vsExpected(option.performance);
    const row = el("tr", { class: "pick", tabindex: "0", title: "Show this move" },
      el("td", { class: "move", text: moveLabel(option.move, option.ply) }),
      el("td", { class: "chance" },
        el("div", { class: `bar${theirTurn ? "" : " faced"}` },
          el("span", { style: `width: ${Math.max(2, Math.round(option.probability * 100))}%` }),
          el("b", { text: percent(option.probability) }))),
      el("td", { text: String(option.games) }),
      rangeCell(vs),
      rangeCell(afterOpening(option.position), "after"));
    row.addEventListener("click", () => go(option));
    row.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") {
        event.preventDefault();
        go(option);
      }
    });
    rows.append(row);
  }
  const none = $("no-options");
  none.hidden = options.length > 0;
  if (!options.length) {
    if (!node && page.report[page.colour].games === 0) {
      none.textContent = `None of their recent games were with ${colourName(page.colour)}.`;
    } else if (node && node.games === 0) {
      none.textContent = "They haven't played this here; the network expects it from their other games. " +
        "The tree stops here.";
    } else {
      none.textContent = `Fewer than ${settings().min_games} of their games went further this way, so the tree stops here.`;
    }
  }
}

function go(node) {
  page.path.push(node);
  showPosition();
}

function back(steps = 1) {
  page.path.splice(Math.max(0, page.path.length - steps));
  showPosition();
}

function showLine() {
  const line = $("line");
  line.replaceChildren();
  if (!page.path.length) line.append(el("li", { class: "empty", text: "Starting position: pick a move to begin." }));
  page.path.forEach((node, i) => {
    const button = el("button", { type: "button", text: lineMove(node.move, i),
      onclick: () => back(page.path.length - i - 1) });
    if (i === page.path.length - 1) button.setAttribute("aria-current", "step");
    line.append(el("li", {}, button));
  });
  $("back").disabled = page.path.length === 0;
  $("start").disabled = page.path.length === 0;
}

// When no line is clearly weak (or strong), the lines that lean that way the most, so there is
// always something to look at. They're marked as not clear: their 95% range still crosses zero.
function leaningSpots(side, weak) {
  const found = [];
  const spotGames = settings().spot_games;
  const visit = (nodes, line) => {
    for (const node of nodes) {
      const longer = [...line, node.move];
      const p = node.performance;
      if (p && p.low !== null && p.games >= spotGames && (weak ? p.difference < 0 : p.difference > 0)) {
        found.push({ line: longer, opening: node.opening, performance: p, position: node.position || null,
          middlegame: node.middlegame || null });
      }
      visit(node.children, longer);
    }
  };
  visit(side.moves, []);
  found.sort((a, b) => (weak ? a.performance.difference - b.performance.difference
                              : b.performance.difference - a.performance.difference));
  const chosen = [];
  const overlaps = (a, b) => a.slice(0, b.length).join() === b.join() || b.slice(0, a.length).join() === a.join();
  for (const spot of found) {
    if (chosen.some((c) => overlaps(spot.line, c.line))) continue;
    chosen.push(spot);
    if (chosen.length === LEANING) break;
  }
  return chosen;
}

function showSpots(side) {
  for (const [id, spots, kind] of [["weak", side.weak_spots, "weak"], ["strong", side.strong_spots, "strong"]]) {
    const list = $(id);
    list.className = `spot-list ${kind}-list`;
    list.replaceChildren();
    const leaning = spots.length ? [] : leaningSpots(side, kind === "weak");
    if (!spots.length && !leaning.length) {
      list.append(el("li", { class: "none", text: "None yet: no line has enough games." }));
      continue;
    }
    if (leaning.length) {
      list.append(el("li", { class: "spot-note muted",
        text: `None clear yet. These lean ${kind === "weak" ? "worst" : "best"}, but could still be luck:` }));
    }
    for (const spot of spots.length ? spots : leaning) {
      const p = spot.performance;
      const vs = vsExpected(p);
      const button = el("button", { type: "button", title: "Show this line", onclick: () => walk(spot.line) },
        el("span", { class: "spot-line", text: lineText(spot.line) }),
        el("span", { class: "spot-name", text: spot.opening || "" }),
        el("span", { class: "spot-stats",
          text: `${p.games} games, scored ${percent(p.score)} vs ${percent(p.expected)} expected: ${vs.text}` }));
      const why = causeText(spot, kind === "weak");
      if (why) button.append(el("span", { class: "spot-cause" }, el("b", { text: why[0] }), why[1]));
      list.append(el("li", { class: spots.length ? "" : "leaning" }, button));
    }
  }
}

// Go to the position after a line of moves, following the tree as far as it goes.
function walk(moves) {
  page.path = [];
  let options = page.report[page.colour].moves;
  for (const move of moves) {
    const next = options.find((node) => node.move === move);
    if (!next) break;
    page.path.push(next);
    options = next.children;
  }
  showPosition();
}

// ---------------------------------------------------------------- the board

function squareXY(square, flipped) {
  const file = square.charCodeAt(0) - 97;
  const rank = Number(square[1]) - 1;
  return flipped ? [7 - file, rank] : [file, 7 - rank];
}

function drawBoard(fen, lastUci, options, theirTurn) {
  const flipped = page.colour === "black";
  const pieces = piecesOf(fen);
  const last = lastUci ? [lastUci.slice(0, 2), lastUci.slice(2, 4)] : [];
  const board = $("board");
  board.replaceChildren();
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const file = flipped ? 7 - x : x;
      const rank = flipped ? y : 7 - y;
      const square = `${FILES[file]}${rank + 1}`;
      const cell = el("div", { class: `square ${(file + rank) % 2 ? "light" : "dark"}` });
      if (last.includes(square)) cell.classList.add("last");
      // Clicking where a move lands plays it: the likeliest, if several land there.
      const landing = options.filter((option) => option.uci && option.uci.slice(2, 4) === square);
      if (landing.length) {
        const best = landing.reduce((a, b) => (b.probability > a.probability ? b : a));
        cell.classList.add("target");
        cell.title = `Play ${best.move}`;
        cell.addEventListener("click", () => go(best));
      }
      const piece = pieces[square];
      if (piece) {
        const white = piece === piece.toUpperCase();
        cell.append(el("span", { class: `piece ${white ? "w" : "b"}`, text: GLYPHS[piece.toLowerCase()],
          "aria-label": `${white ? "white" : "black"} ${piece.toLowerCase()} on ${square}` }));
      }
      if (y === 7) cell.append(el("span", { class: "coord file", text: FILES[file] }));
      if (x === 0) cell.append(el("span", { class: "coord rank", text: String(rank + 1) }));
      board.append(cell);
    }
  }
  drawArrows($("arrows"), options, theirTurn ? "--arrow-player" : "--arrow-faced", flipped);
}

// The pieces of a position, by square, from its FEN.
function piecesOf(fen) {
  const pieces = {};
  fen.split(" ")[0].split("/").forEach((row, r) => {
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) file += Number(ch);
      else pieces[`${FILES[file++]}${8 - r}`] = ch;
    }
  });
  return pieces;
}

// An arrow on svg for each move offered, thicker the likelier it is, in the colour named by token.
function drawArrows(svg, options, token, flipped) {
  const ns = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  const colour = getComputedStyle(document.documentElement).getPropertyValue(token).trim();
  const head = `${svg.id}-head`;
  const defs = document.createElementNS(ns, "defs");
  const marker = document.createElementNS(ns, "marker");
  for (const [k, v] of Object.entries({ id: head, viewBox: "0 0 10 10", refX: "5", refY: "5", markerWidth: "3",
    markerHeight: "3", orient: "auto-start-reverse", markerUnits: "strokeWidth" })) marker.setAttribute(k, v);
  const tip = document.createElementNS(ns, "path");
  tip.setAttribute("d", "M 0 0 L 10 5 L 0 10 z");
  tip.setAttribute("fill", colour);
  marker.append(tip);
  defs.append(marker);
  svg.append(defs);
  for (const option of options) {
    if (!option.uci || option.probability < MIN_ARROW) continue;
    const [x1, y1] = squareXY(option.uci.slice(0, 2), flipped);
    const [x2, y2] = squareXY(option.uci.slice(2, 4), flipped);
    const dx = x2 - x1, dy = y2 - y1;
    const length = Math.hypot(dx, dy);
    const shorten = 0.3 / length;  // stop short of the centre, so the head sits on the square
    const line = document.createElementNS(ns, "line");
    const width = 0.07 + 0.16 * option.probability;
    for (const [k, v] of Object.entries({ x1: x1 + 0.5, y1: y1 + 0.5, x2: x2 + 0.5 - dx * shorten,
      y2: y2 + 0.5 - dy * shorten, stroke: colour, "stroke-width": width, "stroke-linecap": "round",
      "marker-end": `url(#${head})`, opacity: String(0.45 + 0.55 * option.probability) })) line.setAttribute(k, v);
    svg.append(line);
  }
}

// The Home page's board: the starting position, with Fins's first moves as White, from the demo
// report made on 26 November 2026 (the same numbers as the list under it).
const HERO_MOVES = [
  { move: "Nf3", uci: "g1f3", probability: 0.736 },
  { move: "e4", uci: "e2e4", probability: 0.122 },
  { move: "d4", uci: "d2d4", probability: 0.1 },
];

function drawHeroBoard() {
  const board = $("hero-board");
  const pieces = piecesOf(START_FEN);
  board.replaceChildren();
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const square = `${FILES[x]}${8 - y}`;
      const cell = el("div", { class: `square ${(x + 7 - y) % 2 ? "light" : "dark"}` });
      const piece = pieces[square];
      if (piece) {
        const white = piece === piece.toUpperCase();
        cell.append(el("span", { class: `piece ${white ? "w" : "b"}`, text: GLYPHS[piece.toLowerCase()], "aria-hidden": "true" }));
      }
      board.append(cell);
    }
  }
  drawArrows($("hero-arrows"), HERO_MOVES, "--arrow-player", false);
}

// ---------------------------------------------------------------- wiring up

document.addEventListener("DOMContentLoaded", () => {
  // Old links to the About and Maia-2 dialogs now go to the Research page.
  if (location.hash === "#about") return location.replace("research.html");
  if (location.hash === "#maia-2") return location.replace("research.html#maia-2");
  if (DEMO) setUpDemo();
  else setUpTry();
  drawHeroBoard();
  // A player card (or the Home board) opens that player's report.
  document.querySelectorAll("[data-scout]").forEach((button) => {
    button.addEventListener("click", () => {
      $("username").value = button.dataset.scout;
      $("speeds").value = "";
      scout(button.dataset.scout, "");
    });
  });
  $("scout").addEventListener("submit", (event) => {
    event.preventDefault();
    const username = $("username").value.trim();
    if (username) scout(username, $("speeds").value);
  });
  document.querySelectorAll(".tabs button").forEach((tab) => {
    tab.addEventListener("click", () => setColour(tab.dataset.colour));
  });
  // "How it works" opens on top of the page. Esc, the ×, or a click outside closes it.
  // #how-it-works in the address opens it straight away.
  for (const [links, id] of [[["how-link", "how-more"], "intro"]]) {
    const dialog = $(id);
    for (const link of links) {
      $(link).addEventListener("click", (event) => {
        event.preventDefault();
        dialog.showModal();
        dialog.scrollTop = 0;
      });
    }
    // A click on the dimmed page around it closes it. The dialog's own padding counts as inside.
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      const inside = event.clientX >= box.left && event.clientX <= box.right &&
        event.clientY >= box.top && event.clientY <= box.bottom;
      if (!inside) dialog.close();
    });
  }
  // "Scout a player" takes the reader to the username box on the Home page, ready to type.
  for (const link of [$("scout-link"), ...document.querySelectorAll("[data-focus-scout]")]) {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      focusScout();
    });
  }
  // The brand goes Home without reloading, when a report is showing.
  document.querySelector(".brand").addEventListener("click", (event) => {
    if ($("home").hidden) {
      event.preventDefault();
      showHome();
      window.scrollTo(0, 0);
    }
  });
  if (location.hash === "#how-it-works") $("intro").showModal();
  // The arrows take their colour from the theme: draw them again when it changes.
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    drawHeroBoard();
    if (page.report) showPosition();
  });
  // Players is a section of the Home page: from a report, go back Home first.
  document.querySelector('.nav-links a[href="#players"]').addEventListener("click", (event) => {
    if (!$("home").hidden) return;
    event.preventDefault();
    showHome();
    $("players").scrollIntoView();
  });
  $("back").addEventListener("click", () => back());
  $("start").addEventListener("click", () => back(page.path.length));
  // ← goes back a move, unless the reader is typing, or reading How it works over the board.
  document.addEventListener("keydown", (event) => {
    if (!page.report || $("report").hidden || document.querySelector("dialog[open]")) return;
    if (event.target instanceof Element && event.target.closest("input, select, textarea")) return;
    if (event.key === "ArrowLeft") back();
  });

  // A shared link, ?u=name&speeds=blitz, scouts straight away.
  const params = new URLSearchParams(location.search);
  const username = params.get("u");
  if (username) {
    $("username").value = username;
    $("speeds").value = params.get("speeds") || "";
    scout(username, params.get("speeds") || "");
  } else if (location.hash === "#scout") {
    $("username").focus();
  }
});
