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
const POLL_MS = 1500;
const STAGES = ["queued", "download", "fine-tune", "evaluate", "report"];
const GLYPHS = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };

const page = {
  report: null,      // the report, as the API gives it
  colour: "white",   // which side of the report is shown
  path: [],          // the moves walked so far: report nodes, from the first move
  polling: null,
  startedAt: 0,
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

function lineText(moves) {
  return moves.map((move, i) => (i % 2 === 0 ? `${i / 2 + 1}. ${move}` : move)).join(" ");
}

function points(value) {
  const rounded = Math.round(value * 100);
  return rounded > 0 ? `+${rounded}` : `${rounded === 0 ? 0 : "−" + Math.abs(rounded)}`;
}

// The score against the ratings' prediction, in points per 100 games, with its 95% range.
// Blank with too few games for a range, as the difference alone would mostly be luck.
function vsExpected(p) {
  if (!p || p.low === null || p.high === null) return { text: "", tone: "" };
  const tone = p.high < 0 ? "weak" : p.low > 0 ? "strong" : "";
  const range = `${points(p.low)} to ${points(p.high)}`;
  return { text: `${points(p.difference)} (${range})`, main: points(p.difference), range, tone };
}

// How good their position was after the opening, against a level one, in points per 100 games,
// with its 95% range. Blank with too few games for a range.
function afterOpening(position) {
  if (!position || position.low === null || position.high === null) return { text: "", tone: "" };
  const tone = position.high < 0.5 ? "weak" : position.low > 0.5 ? "strong" : "";
  const range = `${points(position.low - 0.5)} to ${points(position.high - 0.5)}`;
  return { text: `${points(position.value - 0.5)} (${range})`, main: points(position.value - 0.5), range, tone };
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

function openingMove() {
  return page.report.opening_plies ? Math.floor(page.report.opening_plies / 2) : 12;
}

function middlegameMove() {
  return page.report.middlegame_plies ? Math.floor(page.report.middlegame_plies / 2) : 30;
}

// An amount per game, in points per 100 games, with its 95% range if there is one.
function share(s) {
  const hasRange = s.low !== null && s.high !== null;
  const tone = hasRange && s.high < 0 ? "weak" : hasRange && s.low > 0 ? "strong" : "";
  return { main: points(s.value), range: hasRange ? `${points(s.low)} to ${points(s.high)}` : "", tone };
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

async function scout(username, speeds) {
  if (DEMO) return showDemoReport(username);
  stopPolling();
  showOnly("progress");
  $("go").disabled = true;
  $("progress-title").textContent = `Scouting ${username}…`;
  page.startedAt = Date.now();
  showStage({ state: "queued", place: null });
  const query = new URLSearchParams({ u: username });
  if (speeds) query.set("speeds", speeds);
  history.replaceState(null, "", `?${query}`);
  try {
    const status = await callApi("POST", reportUrl(username, speeds));
    follow(status, username, speeds);
  } catch (error) {
    fail(error.message);
  }
}

function follow(status, username, speeds) {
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
      follow(await callApi("GET", reportUrl(username, speeds)), username, speeds);
    } catch (error) {
      fail(error.message);
    }
  }, POLL_MS);
}

// ---------------------------------------------------------------- the static demo

function demoPlayer(username) {
  return DEMO.players.find((player) => player.username.toLowerCase() === username.toLowerCase());
}

async function showDemoReport(username) {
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
    showReport(await response.json(), player.scouted);
  } catch (error) {
    fail(error.message);
  }
}

function setUpDemo() {
  $("demo").hidden = false;
  $("speeds-field").hidden = true;
  $("username").placeholder = "a player below";
  // The page's owner, if the demo has a report on them, gets a line of their own.
  const mine = demoPlayer($("demo-mine").dataset.username || "");
  $("demo-mine").hidden = !mine;
  for (const player of DEMO.players) {
    const button = el("button", { type: "button", text: player.username, onclick: () => showDemoReport(player.username) });
    $(player === mine ? "demo-featured" : "demo-players").append(el("li", {}, button));
  }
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

function showOnly(id) {
  for (const section of ["progress", "problem", "report"]) {
    $(section).hidden = section !== id;
  }
}

// ---------------------------------------------------------------- the report

function showReport(report, scouted = null) {
  page.report = report;
  page.path = [];
  $("report-title").textContent = report.username;
  const seconds = Object.values(report.seconds || {}).reduce((a, b) => a + b, 0);
  const speeds = report.speeds ? report.speeds.replaceAll(",", ", ") : "every speed";
  $("report-meta").textContent = `${report.games} recent games (${speeds})` +
    (scouted ? `, scouted on ${scouted}` : seconds ? `, scouted in ${Math.round(seconds)} s` : "") + "." +
    (report.engine ? ` Positions evaluated by ${report.engine}.` : "");
  const evaluated = Boolean(report.engine);
  document.querySelector("table.options").classList.toggle("no-positions", !evaluated);
  $("after-help").hidden = !evaluated;
  $("after-head").textContent = `After move ${evaluated ? openingMove() : 12}`;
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
  const name = colour === "white" ? "White" : "Black";
  const summary = $("summary");
  summary.replaceChildren();
  summary.append(el("b", { text: `As ${name}: ${side.games} games` }));
  if (side.rating) summary.append(`, rating ${side.rating}`);
  if (side.performance) {
    const p = side.performance;
    const vs = vsExpected(p);
    summary.append(`. Scored ${percent(p.score)} against ${percent(p.expected)} expected from the ratings`);
    if (vs.text) summary.append(": ", el("span", { class: `vs ${vs.tone}`, text: vs.text }), " per 100 games");
    summary.append(".");
  }
  const after = afterOpening(side.position);
  if (after.text) {
    summary.append(` After move ${openingMove()}, their position is worth `,
      el("span", { class: `vs ${after.tone}`, text: after.text }), " per 100 games against a level one.");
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
      none.textContent = `None of their recent games were with ${page.colour === "white" ? "White" : "Black"}.`;
    } else if (node && node.games === 0) {
      none.textContent = "They haven't played this here; the network expects it from their other games. " +
        "The tree stops here.";
    } else {
      none.textContent = "Fewer than 3 of their games went further this way, so the tree stops here.";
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
    const label = i % 2 === 0 ? `${i / 2 + 1}. ${node.move}` : node.move;
    const button = el("button", { type: "button", text: label, onclick: () => back(page.path.length - i - 1) });
    if (i === page.path.length - 1) button.setAttribute("aria-current", "step");
    line.append(el("li", {}, button));
  });
  $("back").disabled = page.path.length === 0;
  $("start").disabled = page.path.length === 0;
}

// When no line is clearly weak (or strong), the lines that lean that way the most, so there is
// always something to look at. They're marked as not clear: their 95% range still crosses zero.
const SPOT_GAMES = 10;
const LEANING = 3;

function leaningSpots(side, weak) {
  const found = [];
  const visit = (nodes, line) => {
    for (const node of nodes) {
      const longer = [...line, node.move];
      const p = node.performance;
      if (p && p.low !== null && p.games >= SPOT_GAMES && (weak ? p.difference < 0 : p.difference > 0)) {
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
  const rows = fen.split(" ")[0].split("/");
  const pieces = {};
  rows.forEach((row, r) => {
    let file = 0;
    for (const ch of row) {
      if (/\d/.test(ch)) file += Number(ch);
      else pieces[`${"abcdefgh"[file++]}${8 - r}`] = ch;
    }
  });
  const last = lastUci ? [lastUci.slice(0, 2), lastUci.slice(2, 4)] : [];
  const board = $("board");
  board.replaceChildren();
  for (let y = 0; y < 8; y++) {
    for (let x = 0; x < 8; x++) {
      const file = flipped ? 7 - x : x;
      const rank = flipped ? y : 7 - y;
      const square = `${"abcdefgh"[file]}${rank + 1}`;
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
      if (y === 7) cell.append(el("span", { class: "coord file", text: "abcdefgh"[file] }));
      if (x === 0) cell.append(el("span", { class: "coord rank", text: String(rank + 1) }));
      board.append(cell);
    }
  }
  drawArrows(options, theirTurn, flipped);
}

// An arrow for each move offered, thicker the likelier it is.
function drawArrows(options, theirTurn, flipped) {
  const svg = $("arrows");
  const ns = "http://www.w3.org/2000/svg";
  svg.replaceChildren();
  const colour = getComputedStyle(document.documentElement)
    .getPropertyValue(theirTurn ? "--arrow-player" : "--arrow-faced").trim();
  const defs = document.createElementNS(ns, "defs");
  const marker = document.createElementNS(ns, "marker");
  for (const [k, v] of Object.entries({ id: "head", viewBox: "0 0 10 10", refX: "5", refY: "5", markerWidth: "3",
    markerHeight: "3", orient: "auto-start-reverse", markerUnits: "strokeWidth" })) marker.setAttribute(k, v);
  const tip = document.createElementNS(ns, "path");
  tip.setAttribute("d", "M 0 0 L 10 5 L 0 10 z");
  tip.setAttribute("fill", colour);
  marker.append(tip);
  defs.append(marker);
  svg.append(defs);
  for (const option of options) {
    if (!option.uci || option.probability < 0.05) continue;
    const [x1, y1] = squareXY(option.uci.slice(0, 2), flipped);
    const [x2, y2] = squareXY(option.uci.slice(2, 4), flipped);
    const dx = x2 - x1, dy = y2 - y1;
    const length = Math.hypot(dx, dy);
    const shorten = 0.3 / length;  // stop short of the centre, so the head sits on the square
    const line = document.createElementNS(ns, "line");
    const width = 0.07 + 0.16 * option.probability;
    for (const [k, v] of Object.entries({ x1: x1 + 0.5, y1: y1 + 0.5, x2: x2 + 0.5 - dx * shorten,
      y2: y2 + 0.5 - dy * shorten, stroke: colour, "stroke-width": width, "stroke-linecap": "round",
      "marker-end": "url(#head)", opacity: String(0.45 + 0.55 * option.probability) })) line.setAttribute(k, v);
    svg.append(line);
  }
}

// ---------------------------------------------------------------- wiring up

document.addEventListener("DOMContentLoaded", () => {
  if (DEMO) setUpDemo();
  $("scout").addEventListener("submit", (event) => {
    event.preventDefault();
    const username = $("username").value.trim();
    if (username) scout(username, $("speeds").value);
  });
  document.querySelectorAll(".tabs button").forEach((tab) => {
    tab.addEventListener("click", () => setColour(tab.dataset.colour));
  });
  // "About" and "How it works" open on top of the page. Esc, the ×, or a click outside closes them.
  // #about or #how-it-works in the address opens one straight away.
  for (const [link, id] of [["about-link", "about"], ["how-link", "intro"]]) {
    const dialog = $(id);
    $(link).addEventListener("click", (event) => {
      event.preventDefault();
      dialog.showModal();
      dialog.scrollTop = 0;
    });
    // A click on the dimmed page around it closes it. The dialog's own padding counts as inside.
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      const inside = event.clientX >= box.left && event.clientX <= box.right &&
        event.clientY >= box.top && event.clientY <= box.bottom;
      if (!inside) dialog.close();
    });
  }
  // The About contents list scrolls the write-up to a section, without changing the address.
  document.querySelectorAll(".about-toc a").forEach((link) => {
    link.addEventListener("click", (event) => {
      event.preventDefault();
      document.querySelector(link.getAttribute("href")).scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
  if (location.hash === "#about") $("about").showModal();
  if (location.hash === "#how-it-works") $("intro").showModal();
  $("back").addEventListener("click", () => back());
  $("start").addEventListener("click", () => back(page.path.length));
  document.addEventListener("keydown", (event) => {
    if (!page.report || $("report").hidden || (event.target instanceof Element && event.target.closest("input, select, textarea"))) return;
    if (event.key === "ArrowLeft") back();
  });

  // A shared link, ?u=name&speeds=blitz, scouts straight away.
  const params = new URLSearchParams(location.search);
  const username = params.get("u");
  if (username) {
    $("username").value = username;
    $("speeds").value = params.get("speeds") || "";
    scout(username, params.get("speeds") || "");
  }
});
