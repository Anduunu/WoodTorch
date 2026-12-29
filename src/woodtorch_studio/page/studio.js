// The Studio's page. The server keeps the room, design and tools: this shows them, and
// asks it to make every change. See workspace.py for what it can be asked to do.

import { Camera, Sketch, add, dot, shifted, stretched } from "./pencil.js";
import { drawIdea, ideaPoints } from "./ideas.js";

const $ = (id) => document.getElementById(id);
const canvas = $("sketch"), notes = $("notes");
const RED = "#d3301f", INK = "#33302e";
const STEP = 10; // Dragging moves things by whole steps, in mm.
const SNAP = 12; // How close to something, in page pixels, before a thing jumps to it.
const START = {
  box: () => ({ kind: "box", width: 400, depth: 300, height: 700 }),
  cylinder: (room) => ({ kind: "cylinder", width: 50, height: room.height, x: round(room.width * 0.2, STEP), y: room.depth - 50 }),
  slope: (room) => ({
    kind: "slope", width: Math.min(900, room.width), depth: 600, height: 600, x: room.width - Math.min(900, room.width),
    y: room.depth - 600, z: Math.max(0, room.height - 600), upside_down: true,
  }),
};

let view = null; // The server's latest view of everything.
let chosen = null; // {type: "shape" | "space" | "wood" | "room", name, part}
let hover = null, drag = null, sketch = null;
let trying = null; // The name of the rough idea that is shown in the room.
const camera = new Camera();

/** Make an element. Text is always set as text, so names can't add anything to the page. */
function make(tag, options = {}, ...children) {
  const element = document.createElement(tag);
  for (const [name, value] of Object.entries(options)) {
    if (name.startsWith("on")) element.addEventListener(name.slice(2), value);
    else if (name in element) element[name] = value;
    else element.setAttribute(name, value);
  }
  element.append(...children.filter((child) => child !== null && child !== undefined));
  return element;
}

// Talking to the server.

let messageTimer = 0;
function tell(text) {
  $("message").textContent = text;
  $("message").hidden = !text;
  clearTimeout(messageTimer);
  if (text) messageTimer = setTimeout(() => tell(""), 9000);
}

async function send(path, body) {
  const raw = body instanceof Blob;
  const response = await fetch(path, body === undefined ? {} : {
    method: "POST", body: raw ? body : JSON.stringify(body),
    headers: { "Content-Type": raw ? "application/octet-stream" : "application/json" },
  });
  const answer = await response.json();
  if (!response.ok) throw new Error(answer.error);
  return answer;
}

/** Ask for a change. Returns whether it worked, and says why if it didn't. */
async function act(name, args = {}) {
  try {
    show(await send("/api/do", { name, arguments: args }));
    tell("");
    return true;
  } catch (error) {
    tell(error instanceof TypeError ? "Can't reach WoodTorch. Is it still running?" : error.message);
    show(view); // Put back anything that was only a preview.
    return false;
  }
}

async function watch() {
  for (;;) {
    try {
      const { version } = await send(`/api/changes?after=${view.version}`);
      if (version !== view.version) {
        const latest = await send("/api/view");
        if (!drag) show(latest);
        else drag.latest = latest;
      }
    } catch {
      await new Promise((done) => setTimeout(done, 2000));
    }
  }
}

// Working out where things are.

const bounds = (points) => ({
  low: [0, 1, 2].map((i) => Math.min(...points.map((p) => p[i]))),
  high: [0, 1, 2].map((i) => Math.max(...points.map((p) => p[i]))),
});
function shapeBounds(name) {
  const s = view.shapes.find((shape) => shape.name === name);
  // Pipes are drawn with flat sides, which stick out by a hair. Use their true size.
  if (s.kind === "cylinder") return { low: [s.x, s.y, s.z], high: [s.x + s.width, s.y + s.depth, s.z + s.height] };
  return bounds(sketch.find(name, "shape").corners);
}
const woodBounds = () => ({ low: view.design.low, high: view.design.high });
const roomPoints = () => {
  const { width, depth, height, wall } = view.room;
  return [0, width + wall].flatMap((x) => [0, depth + wall].flatMap((y) => [0, height].map((z) => [x, y, z])));
};
/** The box that a space in a wall fills. */
function spaceBox(space, room = view.room) {
  const long = space.wall === "back" ? room.width : room.depth, near = space.wall === "back" ? room.depth : room.width;
  const end = long - space.from_corner, start = end - space.width;
  return space.wall === "back"
    ? { low: [start, near, space.up], high: [end, near + space.depth, space.up + space.height] }
    : { low: [near, start, space.up], high: [near + space.depth, end, space.up + space.height] };
}
const thing = () => chosen && view[chosen.type === "space" ? "spaces" : "shapes"].find((t) => t.name === chosen.name);
const round = (value, step = 1) => Math.round(value / step) * step;
const words = (name) => { const text = name.replaceAll("_", " "); return text[0].toUpperCase() + text.slice(1); };
const mm = (value) => `${round(value)} mm`;
const exact = (value) => String(+value.toFixed(2)); // Without zeros at the end.

// Drawing.

let waiting = false;
function redraw() {
  if (waiting || !sketch) return;
  waiting = true;
  requestAnimationFrame(() => {
    waiting = false;
    const size = canvas.getBoundingClientRect();
    camera.width = Math.max(1, Math.round(size.width));
    camera.height = Math.max(1, Math.round(size.height));
    let target = null;
    if (chosen?.type === "shape") target = { name: chosen.name, group: "shape" };
    if (chosen?.type === "wood" && chosen.part) target = { name: chosen.part, group: "wood" };
    if (chosen?.type === "space") {
      const index = view.spaces.findIndex((s) => s.name === chosen.name);
      target = { name: `${view.spaces[index].wall} wall`, group: "wall", part: index };
    }
    sketch.fadeWood = Boolean(idea());
    sketch.draw(camera, target);
    drawNotes();
  });
}

function svg(tag, options, text) {
  const element = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(options)) element.setAttribute(name, value);
  if (text !== undefined) element.textContent = text;
  return element;
}

/** Handwriting on a patch of paper, as in the booklet. */
function write(x, y, text, size = 21) {
  const width = text.length * size * 0.46 + 8;
  x = Math.min(Math.max(x, width / 2 + 2), camera.width - width / 2 - 2);
  y = Math.min(Math.max(y, 14), camera.height - 14);
  notes.append(
    svg("rect", { x: x - width / 2, y: y - size * 0.45, width, height: size * 0.9, rx: 6, fill: "#fffdf8" }),
    svg("text", { x, y: y + size * 0.3, "font-size": size, "text-anchor": "middle", fill: INK }, text),
  );
}

/** A measurement in red pencil, drawn to one side of two points. */
function measure(from, to, side, text) {
  const a = camera.flatten(from), b = camera.flatten(to), s = camera.flatten(add(from, side));
  let away = [s[0] - a[0], s[1] - a[1]];
  const reach = Math.hypot(...away), long = Math.hypot(b[0] - a[0], b[1] - a[1]);
  if (long < 14) return; // It points straight at us.
  away = reach < 1e-3 ? [0, 0] : away.map((v) => (v / reach) * 20);
  const [p, q] = [a, b].map((v) => [v[0] + away[0], v[1] + away[1]]);
  const line = (m, n, width) => svg("line", { x1: m[0], y1: m[1], x2: n[0], y2: n[1], stroke: RED, "stroke-width": width });
  notes.append(line(a, p, 1), line(b, q, 1), line(p, q, 1.8));
  if (long > 24) {
    const d = [(q[0] - p[0]) / long, (q[1] - p[1]) / long];
    for (const [end, way] of [[q, 1], [p, -1]]) {
      const [dx, dy] = [d[0] * way * 8, d[1] * way * 8];
      notes.append(svg("polygon", { fill: RED, points: `${end[0]},${end[1]} ${end[0] - dx - dy / 2},${end[1] - dy + dx / 2} ${end[0] - dx + dy / 2},${end[1] - dy - dx / 2}` }));
    }
  }
  const beside = long > text.length * 10 + 26 ? 0 : 1.1;
  write((p[0] + q[0]) / 2 + away[0] * beside, (p[1] + q[1]) / 2 + away[1] * beside, text);
}

function measureBox({ low, high }) {
  const [x0, y0, z0] = low, [x1, y1, z1] = high, t = camera.towards;
  // Measure along the edges nearest to us.
  const x = t[0] < 0 ? x0 : x1, y = t[1] < 0 ? y0 : y1, sx = t[0] < 0 ? -100 : 100, sy = t[1] < 0 ? -100 : 100;
  measure([x0, y, z0], [x1, y, z0], [0, sy, 0], mm(x1 - x0));
  measure([x, y0, z0], [x, y1, z0], [sx, 0, 0], mm(y1 - y0));
  const tall = t[0] < 0 ? [x1, y0] : [x0, y0];
  measure([...tall, z0], [...tall, z1], [-sx, 0, 0], mm(z1 - z0));
}

/** The ways a thing can be stretched: where to hold it, which way it grows, and which size. */
function handles() {
  const entry = thing();
  if (!entry) return [];
  if (chosen.type === "space") {
    const { low, high } = spaceBox(entry), back = entry.wall === "back";
    const middle = add(low, add(high, low, -1), 0.5), i = back ? 0 : 1, wall = back ? 1 : 0;
    const at = (axis, value, onWall = true) => { const p = [...middle]; if (onWall) p[wall] = low[wall]; p[axis] = value; return p; };
    const way = (axis, sign) => [0, 1, 2].map((k) => (k === axis ? sign : 0));
    return [
      { at: at(i, low[i]), way: way(i, -1), field: "width" },
      { at: at(i, high[i]), way: way(i, 1), field: "width", moves: { from_corner: -1 } },
      { at: at(2, high[2]), way: way(2, 1), field: "height" },
      { at: at(wall, high[wall], false), way: way(wall, 1), field: "depth" },
    ];
  }
  const turn = (entry.turn * Math.PI) / 180, [c, s] = [Math.cos(turn), Math.sin(turn)];
  const middle = [entry.x + entry.width / 2, entry.y + entry.depth / 2, entry.z + entry.height / 2];
  const spin = (x, y) => [x * c - y * s, x * s + y * c, 0];
  const sides = entry.kind === "cylinder" ? [["width", 1, 0]] : [["width", 1, 0], ["width", -1, 0], ["depth", 0, -1], ["depth", 0, 1]];
  return [
    ...sides.map(([field, x, y]) => ({ at: add(middle, spin(x, y), entry[field] / 2), way: spin(x, y), field, round: entry.kind === "cylinder" })),
    { at: [middle[0], middle[1], entry.z + entry.height], way: [0, 0, 1], field: "height" },
  ];
}

/** What a thing would be after pulling a handle by some distance. */
function pulled(entry, handle, by) {
  const size = Math.max(STEP, round(entry[handle.field] + (handle.round ? 2 : 1) * by, STEP));
  const grown = size - entry[handle.field], next = { ...entry, [handle.field]: size };
  if ("from_corner" in entry) {
    for (const [field, sign] of Object.entries(handle.moves || {})) next[field] = entry[field] + sign * grown;
    return next;
  }
  if (handle.round) return { ...next, depth: size, x: entry.x - grown / 2, y: entry.y - grown / 2 };
  if (handle.field === "height") return next;
  // Its position is from before it is turned about its middle, which has moved.
  const middle = [entry.x + entry.width / 2 + (handle.way[0] * grown) / 2, entry.y + entry.depth / 2 + (handle.way[1] * grown) / 2];
  return { ...next, x: middle[0] - next.width / 2, y: middle[1] - next.depth / 2 };
}

function outline({ low, high }) {
  const p = [low, high], corner = (i, j, k) => camera.flatten([p[i][0], p[j][1], p[k][2]]);
  for (const [a, b] of [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]]) {
    const [m, n] = [a, b].map((v) => corner(v & 1, (v >> 1) & 1, (v >> 2) & 1));
    notes.append(svg("line", { x1: m[0], y1: m[1], x2: n[0], y2: n[1], stroke: RED, "stroke-width": 2, "stroke-dasharray": "7 5" }));
  }
}

function drawNotes() {
  notes.replaceChildren();
  if (idea()) drawIdea(notes, idea(), camera, ideaStarted.get(ideaKey(idea())), 1.7);
  if (chosen?.type === "room") {
    const { width, depth, height } = view.room;
    measure([0, 0, 0], [width, 0, 0], [0, -100, 0], mm(width));
    measure([0, 0, 0], [0, depth, 0], [-100, 0, 0], mm(depth));
    measure([0, depth, 0], [0, depth, height], [-100, 0, 0], mm(height));
  } else if (chosen?.type === "space") {
    const box = spaceBox(drag?.next || thing());
    if (drag?.next) outline(box);
    const back = thing().wall === "back", [a, b] = [box.low, box.high];
    measure([...(back ? [a[0], a[1]] : [a[0], a[1]]), b[2]], back ? [b[0], a[1], b[2]] : [a[0], b[1], b[2]], [0, 0, 100], mm(back ? b[0] - a[0] : b[1] - a[1]));
    measure(a, [a[0], a[1], b[2]], back ? [-100, 0, 0] : [0, -100, 0], mm(b[2] - a[2]));
    const end = back ? [b[0], a[1], a[2]] : [a[0], b[1], a[2]];
    measure(end, back ? [b[0], b[1], a[2]] : [b[0], b[1], a[2]], back ? [100, 0, 0] : [0, 100, 0], `${mm(back ? b[1] - a[1] : b[0] - a[0])} deep`);
  } else if (chosen?.type === "shape") {
    const change = sketch.find(chosen.name, "shape").change;
    const box = shapeBounds(chosen.name);
    if (!change) measureBox(box);
    else if (drag?.kind === "move") { measureBox({ low: add(box.low, change.shift), high: add(box.high, change.shift) }); gaps({ low: add(box.low, change.shift), high: add(box.high, change.shift) }); }
    else if (drag?.next) write(...drag.at, `${words(drag.handle.field)}: ${mm(drag.next[drag.handle.field])}`, 24);
  } else if (chosen?.type === "wood" && view.design) {
    const by = drag?.shift || [0, 0, 0], box = woodBounds();
    const moved = { low: add(box.low, by), high: add(box.high, by) };
    measureBox(moved);
    if (drag?.shift) gaps(moved);
  }
  if (chosen && !drag) {
    for (const handle of handles()) {
      const p = camera.flatten(handle.at), q = camera.flatten(add(handle.at, handle.way));
      if (Math.hypot(q[0] - p[0], q[1] - p[1]) < camera.scale * 0.2) continue; // It would point at us.
      const spot = svg("circle", { cx: p[0], cy: p[1], r: 8, fill: RED, stroke: "#fffdf8", "stroke-width": 2, class: "handle", cursor: "grab" });
      spot.addEventListener("pointerdown", (event) => startPull(event, handle));
      notes.append(spot);
    }
  }
  if (hover && !drag) write(hover.x, hover.y - 24, hover.text);
}

/** While moving something, show how far it is from the walls. */
function gaps({ low, high }) {
  const { width, depth } = view.room, z = low[2];
  if (width - high[0] > 1) measure([high[0], high[1], z], [width, high[1], z], [0, 1, 0], mm(width - high[0]));
  if (depth - high[1] > 1) measure([high[0], high[1], z], [high[0], depth, z], [1, 0, 0], mm(depth - high[1]));
}

// Moving things.

/** How far to move so that something follows the pointer, along the floor or up and down. */
function follow(dx, dy, upwards) {
  const [a, b] = [dx / camera.scale, -dy / camera.scale], { right, up, towards } = camera;
  if (upwards) return [0, 0, b / Math.max(up[2], 0.2)];
  if (towards[2] < 0.3) { // Looking from the front or side, so move across and up.
    const axis = Math.abs(right[0]) > Math.abs(right[1]) ? 0 : 1, move = [0, 0, b / up[2]];
    move[axis] = a / right[axis];
    return move;
  }
  const t = -(b * up[2]) / towards[2];
  return add(add(right.map((v) => v * a), up, b), towards, t);
}

/** Round a move, or jump to nearby walls, floors, alcoves and shapes. */
function snap({ low, high }, move, ignore) {
  const { width, depth, height } = view.room, stops = [[width], [depth], [0, height]];
  for (const space of view.spaces) {
    const box = spaceBox(space);
    [0, 1, 2].forEach((i) => stops[i].push(box.low[i], box.high[i]));
  }
  for (const shape of view.shapes) {
    if (shape.name === ignore) continue;
    const box = shapeBounds(shape.name);
    [0, 1, 2].forEach((i) => stops[i].push(box.low[i], box.high[i]));
  }
  const near = SNAP / camera.scale;
  return move.map((by, i) => {
    if (Math.abs(by) < 1e-6) return 0;
    let best = null;
    for (const stop of stops[i])
      for (const edge of [low[i], high[i]])
        if (Math.abs(stop - edge - by) < Math.abs(best === null ? near : best - by)) best = stop - edge;
    if (best !== null) return best;
    // Otherwise keep a round distance from the corner, or from the floor.
    const from = i === 2 ? low[2] : high[i] - [width, depth][i];
    return round(from + by, STEP) - from;
  });
}

canvas.addEventListener("pointerdown", (event) => {
  if (!view || !sketch) return;
  const at = [event.offsetX, event.offsetY], hit = event.button === 0 ? sketch.pick(...at) : null;
  canvas.setPointerCapture(event.pointerId);
  hover = null;
  drag = { kind: event.button === 0 && !event.ctrlKey ? "look" : "slide", start: at, last: at, hit, far: false };
  if (hit?.group === "shape") { drag.kind = "move"; drag.name = hit.name; }
  if (hit?.group === "wood") { drag.kind = "move"; drag.wood = true; }
  if (hit?.group === "wall" && hit.part !== undefined) { drag.kind = "space"; drag.name = view.spaces[hit.part].name; }
});

canvas.addEventListener("pointermove", (event) => {
  const at = [event.offsetX, event.offsetY];
  if (!drag) { hoverOver(at, event); return; }
  if (!drag.start) return;
  const total = [at[0] - drag.start[0], at[1] - drag.start[1]];
  if (!drag.far && Math.hypot(...total) < 4) return;
  if (!drag.far) { drag.far = true; canvas.classList.add("moving"); chooseHit(drag.hit); }
  if (drag.kind === "look") {
    camera.yaw -= (at[0] - drag.last[0]) * 0.008;
    camera.tilt = Math.min(1.565, Math.max(0, camera.tilt + (at[1] - drag.last[1]) * 0.008));
  } else if (drag.kind === "slide") {
    camera.target = add(add(camera.target, camera.right, -(at[0] - drag.last[0]) / camera.scale), camera.up, (at[1] - drag.last[1]) / camera.scale);
  } else if (drag.kind === "move") {
    const box = drag.wood ? woodBounds() : shapeBounds(drag.name);
    drag.shift = snap(box, follow(...total, event.shiftKey), drag.name);
    for (const item of sketch.items)
      if (drag.wood ? item.group === "wood" : item.group === "shape" && item.name === drag.name) item.change = shifted(drag.shift);
  } else if (drag.kind === "space") drag.next = slideSpace(thing(), total);
  drag.last = at;
  redraw();
});

/** Move a space along its wall and up it. */
function slideSpace(space, [dx, dy]) {
  const [a, b] = [dx / camera.scale, -dy / camera.scale], { right, up, towards } = camera;
  const wall = space.wall === "back" ? 1 : 0, along = 1 - wall;
  const t = Math.abs(towards[wall]) < 0.15 ? 0 : -(a * right[wall] + b * up[wall]) / towards[wall];
  const move = add(add(right.map((v) => v * a), up, b), towards, t);
  const long = space.wall === "back" ? view.room.width : view.room.depth, near = SNAP / camera.scale;
  const keep = (value, most) => {
    value = Math.min(Math.max(value, 0), most);
    return value < near ? 0 : most - value < near ? most : round(value, STEP);
  };
  return { ...space, from_corner: keep(space.from_corner - move[along], long - space.width), up: keep(space.up + move[2], view.room.height - space.height) };
}

async function drop() {
  const done = drag;
  drag = null;
  canvas.classList.remove("moving");
  if (!done) return;
  if (!done.far) { if (done.start) chooseHit(done.hit, true); }
  else if (done.kind === "move" && done.shift.some((v) => Math.abs(v) > 1e-6)) {
    const [x, y, z] = done.shift;
    if (done.wood) {
      const { middle, back, bottom } = view.design.stand;
      await act("move_design", { middle: middle + x, back: back + y, bottom: bottom + z });
    } else {
      const shape = view.shapes.find((s) => s.name === done.name);
      await act("change_thing", { name: done.name, x: shape.x + x, y: shape.y + y, z: shape.z + z });
    }
  } else if (done.next) await act("change_thing", changesTo(done.next));
  if (done.latest && done.latest.version > view.version) show(done.latest);
  redraw();
}
canvas.addEventListener("pointerup", drop);
canvas.addEventListener("pointercancel", () => { drag = null; canvas.classList.remove("moving"); show(view); });
canvas.addEventListener("contextmenu", (event) => event.preventDefault());

function changesTo(next) {
  const before = thing(), changes = { name: next.name };
  for (const [field, value] of Object.entries(next)) if (value !== before[field]) changes[field] = value;
  return changes;
}

function startPull(event, handle) {
  event.preventDefault();
  const entry = thing(), from = [event.clientX, event.clientY];
  const p = camera.flatten(handle.at), q = camera.flatten(add(handle.at, handle.way));
  const along = [q[0] - p[0], q[1] - p[1]], size = along[0] ** 2 + along[1] ** 2;
  drag = { kind: "pull", handle, far: true, at: p };
  const move = (e) => {
    const [dx, dy] = [e.clientX - from[0], e.clientY - from[1]];
    drag.next = pulled(entry, handle, (dx * along[0] + dy * along[1]) / size);
    drag.at = [p[0] + dx, p[1] + dy - 26];
    if (chosen.type === "shape") {
      const next = drag.next, ratio = ["width", "depth", "height"].map((f) => next[f] / entry[f]);
      sketch.find(entry.name, "shape").change = stretched(
        (entry.turn * Math.PI) / 180, ratio,
        [entry.x + entry.width / 2, entry.y + entry.depth / 2, entry.z], [next.x + next.width / 2, next.y + next.depth / 2, next.z],
      );
    }
    redraw();
  };
  const stop = () => {
    for (const [name, listener] of [["pointermove", move], ["pointerup", stop], ["pointercancel", stop]]) window.removeEventListener(name, listener);
    if (drag && !drag.next) drag = null;
    drop();
  };
  for (const [name, listener] of [["pointermove", move], ["pointerup", stop], ["pointercancel", stop]]) window.addEventListener(name, listener);
}

function hoverOver(at, event) {
  if (event.pointerType === "touch" || !sketch) return;
  const hit = sketch.pick(...at);
  const text = hit?.group === "wood" || hit?.group === "shape" ? hit.name : hit?.part !== undefined ? view.spaces[hit.part]?.name : "";
  canvas.classList.toggle("over", Boolean(text));
  if (!text && !hover) return;
  hover = text ? { text, x: at[0], y: at[1] } : null;
  drawNotes();
}
canvas.addEventListener("pointerleave", () => { hover = null; drawNotes(); });
canvas.addEventListener("wheel", (event) => {
  event.preventDefault();
  zoom(Math.exp(-event.deltaY * 0.0012), [event.offsetX, event.offsetY]);
}, { passive: false });

/** Zoom while keeping one place on the page still. */
function zoom(by, at = [camera.width / 2, camera.height / 2]) {
  const next = Math.min(5, Math.max(0.02, camera.scale * by)), change = 1 / camera.scale - 1 / next;
  camera.target = add(add(camera.target, camera.right, (at[0] - camera.width / 2) * change), camera.up, (camera.height / 2 - at[1]) * change);
  camera.scale = next;
  redraw();
}

function look(from) {
  const ways = { corner: [-0.7, -1, 0.85], front: [0, -1, 0], side: [-1, 0, 0], above: [0, -0.001, 1] };
  if (ways[from]) camera.look(...ways[from]);
  let points = roomPoints();
  if (from === "wood" && view.design) points = sketch.items.filter((i) => i.group === "wood").flatMap((i) => i.corners);
  // Keep clear of the panel on the left, and of the card at the bottom.
  const edge = from === "wood" ? 60 : 24, wide = camera.width > 700;
  const card = [$("ideas"), $("empty")].find((c) => !c.hidden);
  camera.frame(points, {
    left: edge + (wide ? 250 : 0), right: edge, top: edge + 40, bottom: edge + (card ? card.offsetHeight + 12 : 0),
  });
  redraw();
}

// Choosing things, and their details.

function chooseHit(hit, clicked = false) {
  if (hit?.group === "shape") choose({ type: "shape", name: hit.name });
  else if (hit?.group === "wood") choose({ type: "wood", part: clicked ? hit.name : undefined });
  else if (hit?.part !== undefined) choose({ type: "space", name: view.spaces[hit.part].name });
  else if (clicked) choose(null);
}

function choose(next) {
  if (next?.type === "wood" && idea()) { trying = null; showIdeas(); } // Look at the real design again.
  chosen = next;
  showDetails();
  showThings();
  redraw();
}

function field(text, value, change, unit = "mm", step = 1) {
  const input = make("input", { type: "number", step: "any", value: round(value, 0.1).toFixed(1).replace(/\.0$/, "") });
  const before = input.value;
  input.addEventListener("change", () => {
    const number = input.valueAsNumber;
    if (Number.isFinite(number) && input.value !== before) change(number);
    else input.value = before;
  });
  return make("label", { className: "field" }, make("span", {}, text), input, make("i", {}, unit));
}

/** How far something is from a wall, or how far past it, as inside an alcove. */
function gapField(wall, gap, change) {
  return gap < -0.05 ? field(`Past the ${wall} wall's surface`, -gap, (value) => change(-value)) : field(`Gap to ${wall} wall`, gap, change);
}

function showDetails() {
  const box = $("details"), open = document.activeElement;
  // Remember which box was being used, so that Tab still works after a change.
  const place = box.contains(open) ? [...box.querySelectorAll("input,button")].indexOf(open) : -1;
  box.replaceChildren();
  box.hidden = !chosen;
  $("about").hidden = !chosen || chosen.type === "room" || tab() !== "design";
  if (!chosen) return;
  box.append(make("button", { className: "close", ariaLabel: "Close", onclick: () => choose(null) }, "×"));
  if (chosen.type === "room") roomDetails(box);
  else if (chosen.type === "wood") woodDetails(box);
  else thingDetails(box);
  $("about").textContent = `Your helper will know you have chosen: ${chosen.part || chosen.name || view.design?.name || ""}`;
  if (place >= 0) box.querySelectorAll("input,button")[place]?.focus();
}

function roomDetails(box) {
  const names = { width: "Left to right", depth: "Front to back", height: "Floor to ceiling", wall: "Wall thickness" };
  box.append(make("h3", {}, "Room size"));
  for (const [name, text] of Object.entries(names)) box.append(field(text, view.room[name], (value) => act("set_room", { [name]: value })));
  box.append(make("p", {}, "Thick walls leave room to carve out an alcove."));
}

function thingDetails(box) {
  const entry = thing(), change = (changes) => act("change_thing", { name: entry.name, ...changes });
  box.append(make("input", {
    value: entry.name, maxLength: 40, ariaLabel: "Name",
    onchange: async (event) => {
      const name = event.target.value.trim();
      if (!name || name === entry.name) { event.target.value = entry.name; return; }
      const before = chosen;
      chosen = { ...chosen, name };
      try { show(await send("/api/do", { name: "change_thing", arguments: { name: entry.name, new_name: name } })); }
      catch (error) { chosen = before; tell(error.message); show(view); }
    },
  }));
  const size = (text, name) => box.append(field(text, entry[name], (value) => change({ [name]: value })));
  if (chosen.type === "space") {
    size("Width", "width"); size("Height", "height"); size("Depth into the wall", "depth");
    size("From the corner", "from_corner"); size("Up from the floor", "up");
    box.append(make("p", {}, entry.depth >= view.room.wall ? "This goes right through the wall." : `The wall is ${mm(view.room.wall)} thick.`));
  } else {
    if (entry.kind === "cylinder") size("Across", "width");
    else { size("Width", "width"); size("Depth", "depth"); }
    size("Height", "height");
    const { high } = shapeBounds(entry.name);
    const gapX = view.room.width - high[0], gapY = view.room.depth - high[1];
    box.append(
      gapField("right", gapX, (value) => change({ x: entry.x + gapX - value })),
      gapField("back", gapY, (value) => change({ y: entry.y + gapY - value })),
    );
    size("Up from the floor", "z");
    if (entry.kind !== "cylinder") box.append(field("Turned by", entry.turn, (value) => change({ turn: value }), "°"));
    if (entry.kind === "slope") box.append(make("div", { className: "row" }, make("button", { onclick: () => change({ upside_down: !entry.upside_down }) }, entry.upside_down ? "Make it a ramp" : "Make it a ceiling")));
  }
  box.append(make("div", { className: "row" }, make("button", { onclick: () => act("remove_thing", { name: entry.name }) }, "Remove")));
}

function woodDetails(box) {
  const { design, room } = view, part = chosen.part && design.parts[chosen.part];
  if (part) {
    box.append(
      make("h3", {}, part.letter ? `${part.letter}: ${chosen.part}` : chosen.part),
      make("p", {}, `${round(part.length)} × ${round(part.width)} × ${round(part.thickness)} mm, ${part.wood}`),
      part.from ? make("p", {}, `Cut from ${part.from}.`) : null,
      ...part.joined.map((joint) => make("p", {}, `Joined to ${joint.to} with ${joint.how}. ${joint.advice}`)),
      make("div", { className: "row" }, make("button", { onclick: () => choose({ type: "wood" }) }, "See the whole design")),
    );
    return;
  }
  box.append(make("h3", {}, design.name));
  for (const { name, value } of design.sizes) box.append(field(words(name), value, (next) => act("change_sizes", { sizes: { [name]: next } }), ""));
  const { middle, back, bottom, turn } = design.stand, gap = room.width - design.high[0];
  box.append(
    make("p", {}, make("b", {}, "Where it stands")),
    gapField("right", gap, (value) => act("move_design", { middle: middle + gap - value })),
    gapField("back", room.depth - back, (value) => act("move_design", { back: room.depth - value })),
    field("Up from the floor", bottom, (value) => act("move_design", { bottom: value })),
    make("div", { className: "row" },
      make("button", { onclick: () => act("move_design", { turn: (turn + 270) % 360 }) }, "Turn"),
      make("button", { onclick: () => act("remove_design") }, "Remove")),
  );
}

// Rough ideas, to choose from before anything is designed.

const ideaStarted = new Map(); // When each idea began to be drawn, so that it is only drawn once.
const ideaKey = (one) => JSON.stringify(one);
const idea = () => view?.ideas.find((one) => one.name === trying);

/** Take in the ideas in a new view, and try out the newest one. */
function newIdeas(first) {
  const keys = new Set(view.ideas.map(ideaKey));
  for (const key of ideaStarted.keys()) if (!keys.has(key)) ideaStarted.delete(key);
  for (const one of view.ideas) {
    if (ideaStarted.has(ideaKey(one))) continue;
    ideaStarted.set(ideaKey(one), first ? -Infinity : performance.now());
    trying = one.name;
    if (chosen?.type === "wood") chosen = null;
    // Show it, unless they are in the middle of adding a tool.
    if (!first && tab() !== "design" && !document.querySelector("dialog[open]")) location.hash = "#design";
  }
  if (view.picked) trying = view.picked;
  else if (trying && !idea()) trying = null;
}

const busy = () => $("ask").querySelector("button").disabled; // Also when there is no helper.
let ideasShown = "";
function showIdeas() {
  const now = JSON.stringify([view.ideas, view.picked, trying, busy()]);
  if (now === ideasShown) return;
  ideasShown = now;
  const opened = $("ideas").hidden && view.ideas.length > 0;
  $("ideas").hidden = !view.ideas.length;
  $("ideas").parentElement.classList.toggle("sketching", view.ideas.length > 0);
  const seen = idea();
  $("ideas-tip").textContent = view.picked && busy()
    ? ready ? `Making “${view.picked}”` : "Chosen. If your AI doesn't start, tell it: “Make the one I chose.”"
    : seen?.about || "A quick sketch, so details may change.";
  $("idea-make").hidden = !seen || (Boolean(view.picked) && busy());
  $("idea-cards").replaceChildren(...view.ideas.map((one) => {
    const picture = svg("svg", { "aria-hidden": "true", viewBox: "0 0 104 56" }), small = new Camera();
    [small.width, small.height] = [104, 56];
    small.frame(ideaPoints(one), { left: 4, right: 4, top: 4, bottom: 4 });
    drawIdea(picture, one, small, ideaStarted.get(ideaKey(one)), 1);
    return make("button", {
      className: "card", ariaPressed: String(one.name === trying), title: `${one.name}. ${one.about}`,
      onclick: () => { trying = one.name; if (chosen?.type === "wood") choose(null); showIdeas(); redraw(); },
    }, picture, make("b", {}, one.name));
  }));
  if (opened && sketch) {
    if ($("ideas").offsetParent) look("corner");
    else framed = false; // Fit the view when the tab is next shown.
  }
}

async function pick(name) {
  if (!await act("choose_idea", { name }) || !ready) return;
  // If the helper is still answering, it will see the choice and carry on by itself.
  if (!busy()) ask(`Make “${name}”, the sketch I chose.`, true);
}

// The rest of the page.

function show(next) {
  if (!next) return;
  const first = !view;
  view = next;
  newIdeas(first);
  if (sketch) {
    sketch.setItems(view.items);
    const clashing = new Set(view.problems.flatMap((p) => p.parts));
    for (const item of sketch.items) item.clash = item.group === "wood" && clashing.has(item.name);
  }
  if (chosen && ((["shape", "space"].includes(chosen.type) && !thing()) || (chosen.type === "wood" && !view.design))) chosen = null;
  if (chosen?.part && !view.design.parts[chosen.part]) chosen = { type: "wood" };
  $("undo").disabled = !view.undo;
  $("redo").disabled = !view.redo;
  $("empty").hidden = Boolean(view.design) || view.ideas.length > 0;
  $("look-wood").disabled = !view.design;
  showIdeas();
  showDetails();
  showThings();
  showProblems();
  showBooklet();
  showWood();
  showWorkshop();
  redraw();
}

function showThings() {
  const button = (text, next) => make("button", {
    ariaPressed: String(chosen?.type === next.type && chosen?.name === next.name), onclick: () => choose(next),
  }, text);
  $("things").replaceChildren(
    ...(view.design ? [button(view.design.name, { type: "wood", name: undefined })] : []),
    ...view.shapes.map(({ name }) => button(name, { type: "shape", name })),
    ...view.spaces.map(({ name }) => button(name, { type: "space", name })),
  );
}

const some = (tool) => tool === "wood glue" ? "some" : "a";
/** A message for each tool that the design needs but the workshop doesn't have. */
const missingTools = () => view.missing.map(({ text, tools }) => make("div", { className: "warn" },
  make("b", {}, "Missing tool: "), text,
  make("div", { className: "row" }, ...tools.map((kind) => make("button", { onclick: () => act("add_tool", { kind }) }, `I have ${some(kind)} ${kind}`))),
));

function showProblems() {
  const box = $("problems");
  box.replaceChildren(...view.problems.map(({ text }) => make("p", { className: "warn" }, make("b", {}, "Fix this: "), text)));
  if (!view.design) return;
  box.append(...missingTools());
  if (view.to_do) box.append(make("p", { className: "note" }, make("b", {}, "Still to do: "), view.to_do));
  if (view.advice.length) box.append(make("div", { className: "note" }, make("b", {}, "Worth improving:"), make("ul", {}, ...view.advice.map((a) => make("li", {}, a)))));
  if (!view.problems.length && !view.to_do && !view.missing.length)
    box.append(make("p", { className: "good" }, make("b", {}, "It fits. "), "WoodTorch doesn't check whether it is strong enough. Ask someone experienced before relying on it."));
}

function showBooklet() {
  const { state, message, current } = view.booklet, button = $("booklet");
  button.disabled = state === "making" || !view.design || view.problems.length > 0 || Boolean(view.to_do) || view.missing.length > 0;
  button.textContent = state === "making" ? "Drawing your instructions…" : state === "ready" && current ? "Open instructions" : "Make instructions";
  button.title = !view.design ? "Design something first" : view.problems.length ? "Fix the problems first" : view.to_do || (view.missing.length ? "Your workshop is missing a tool" : "");
  if (state === "failed" && current) tell(message);
}

/** Draw the whole workshop, keeping the last picture until the new one is ready. */
let workshopDrawn = "", workshopDrawing = false;
async function drawWorkshop() {
  if (workshopDrawing || tab() !== "workshop" || view.workshop_key === workshopDrawn) return;
  workshopDrawing = true;
  $("drawing").hidden = false;
  const key = view.workshop_key, next = new Image();
  next.src = `/api/workshop-picture?key=${key}`;
  const ok = await next.decode().then(() => true, () => false);
  if (ok) {
    [next.id, next.width, next.height] = ["workshop-picture", 1300, 860];
    $("workshop-picture").replaceWith(next);
    next.alt = `Your workshop, with ${view.jobs.flatMap((job) => job.tools.map((t) => t.name)).join(", ") || "no tools yet"}`;
  }
  workshopDrawn = key;
  workshopDrawing = false;
  $("drawing").hidden = true;
  if (view.workshop_key !== key) drawWorkshop(); // The tools changed while it was being drawn.
}

/** Load pictures of wood and tools one at a time, because browsers allow only a few requests at once and
 * clicks shouldn't have to wait for drawings. */
let pictures = [];
async function loadPictures() {
  // Start with those on the open tab. Keep any that are already drawn.
  const mine = [...document.querySelectorAll("img[data-src]:not([src])")].sort((a, b) => Boolean(a.closest("[hidden]")) - Boolean(b.closest("[hidden]")));
  pictures = mine;
  for (const image of mine) {
    if (pictures !== mine) return; // Newer ones have replaced these.
    await new Promise((done) => { image.onload = image.onerror = done; image.src = image.dataset.src; });
  }
}

let woodShown = "";
function showWood() {
  const now = JSON.stringify(view.materials);
  if (now === woodShown) return;
  woodShown = now;
  $("wood-tip").textContent = view.materials.length
    ? "Your helper designs with these, and your shopping list uses their names."
    : "Add the wood you can buy, such as 1x2s that are 1.8 m long, and your helper will design with it. Until then, it will choose common sizes.";
  $("wood").replaceChildren(...view.materials.map((wood) => make("div", { className: "job" },
    make("h3", {}, wood.name),
    make("img", { "data-src": `/api/wood-picture?name=${encodeURIComponent(wood.name)}`, alt: "", width: 132, height: 88 }),
    make("b", {}, words(wood.wood)),
    ...["thickness", "width", "length"].map((size) => make("p", { className: "size" }, `${words(size)}: ${exact(wood[size])} mm`)),
    make("button", { onclick: () => act("remove_material", { name: wood.name }) }, "Remove this wood"),
  )));
  loadPictures();
}

const toolPicture = (name) => `/api/tool-picture?name=${encodeURIComponent(name)}`;
let workshopShown = "";
function showWorkshop() {
  $("lacking").replaceChildren(...missingTools());
  drawWorkshop();
  const link = document.querySelector('.tabs a[href="#workshop"]');
  link.replaceChildren("Workshop", ...(view.missing.length ? [make("span", { className: "count", title: "Tools your design needs" }, String(view.missing.length))] : []));
  // Leave the tools alone unless they change, so that pictures don't flicker.
  const now = JSON.stringify([view.jobs, view.not_owned]);
  if (now === workshopShown) return;
  workshopShown = now;
  $("saved-in").textContent = view.workshop_file;
  $("tools").replaceChildren(...view.jobs.flatMap((job) => job.tools.map((tool) => make("div", { className: "tool" },
    make("span", { className: "job-name" }, job.title),
    make("h3", {}, words(tool.name)),
    make("img", { "data-src": toolPicture(tool.name), alt: "", width: 270, height: 180 }),
    tool.name !== tool.kind ? make("p", { className: "kind" }, words(tool.kind)) : null,
    ...tool.sizes.map((size) => make("p", { className: "size" }, `${size.text}: ${exact(size.value)} mm`)),
    make("p", {}, tool.use),
    tool.safety ? make("p", { className: "safe" }, tool.safety) : null,
    make("div", { className: "row" },
      job.tools.length > 1
        ? make("button", { ariaPressed: String(tool.name === job.chosen), onclick: () => act("choose_tool", { name: tool.name }) }, job.uses_all
          ? (tool.name === job.chosen ? "Used first" : "Use first")
          : (tool.name === job.chosen ? "Using this one" : "Use this one"))
        : null,
      job.uses_all && tool.name === tool.kind ? make("button", { ariaLabel: `I have another ${tool.kind}`, onclick: () => act("add_tool", { kind: tool.kind }) }, "I have another") : null,
      make("button", { ariaLabel: `Take out ${tool.name}`, onclick: () => act("remove_tool", { name: tool.name }) }, "Take out")),
  ))));
  if (!$("tools").children.length) $("tools").append(make("p", {}, "Your workshop is empty. Add the tools you have."));
  $("more").hidden = !view.not_owned.length;
  $("more-tools").replaceChildren(...view.not_owned.map((kind) => make("div", { className: "tool spare" },
    make("h3", {}, words(kind)),
    make("img", { "data-src": toolPicture(kind), alt: "", width: 270, height: 180 }),
    make("p", {}, view.kinds.find((k) => k.name === kind).use),
    make("div", { className: "row" }, make("button", { ariaLabel: `I have ${some(kind)} ${kind}`, onclick: () => act("add_tool", { kind }) }, "+ I have this")),
  )));
  loadPictures();
}

// Tabs. The chat stays beside both.

const tab = () => location.hash === "#workshop" ? "workshop" : "design";
let framed = false; // Whether the sketch has been fitted to its window, which needs it to be on show.
function showTab() {
  for (const section of document.querySelectorAll("[data-tab]")) section.hidden = section.dataset.tab !== tab();
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.hash === `#${tab()}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (tab() === "design" && sketch && !framed) {
    framed = true;
    const size = canvas.getBoundingClientRect();
    [camera.width, camera.height] = [size.width, size.height];
    look("corner");
  }
  showDetails();
  drawWorkshop();
  loadPictures();
}
addEventListener("hashchange", showTab);

// Adding wood.

let woodNamed = false; // Whether the person has typed a name of their own.
function nameWood() {
  const common = $("wood-common").value, long = $("wood-length").valueAsNumber / 1000;
  if (!woodNamed) $("wood-name").value = common && long ? `${common}, ${+long.toFixed(2)} m` : "";
}
function showCommonWood() {
  const wood = view.common_wood.find((w) => w.name === $("wood-common").value);
  $("wood-thickness").value = wood?.thickness ?? "";
  $("wood-width").value = wood?.width ?? "";
  nameWood();
}
$("add-wood").addEventListener("click", () => {
  $("wood-form").reset();
  $("wood-common").replaceChildren(...view.common_wood.map((w) => make("option", { value: w.name }, w.name)), make("option", { value: "" }, "Another size"));
  $("wood-kind").replaceChildren(...view.woods.map((w) => make("option", { value: w }, words(w))));
  $("wood-length").value = 1800;
  $("wood-problem").hidden = true;
  woodNamed = false;
  showCommonWood();
  $("wood-box").showModal();
});
$("wood-common").addEventListener("change", showCommonWood);
$("wood-length").addEventListener("input", nameWood);
$("wood-name").addEventListener("input", () => { woodNamed = $("wood-name").value !== ""; });
$("wood-cancel").addEventListener("click", () => $("wood-box").close());
$("wood-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const problem = $("wood-problem"), save = $("wood-save");
  save.disabled = true;
  problem.hidden = true;
  try {
    const args = { name: $("wood-name").value.trim(), wood: $("wood-kind").value };
    if (!args.name) throw new Error("Give this wood a name, so that you know what to ask for.");
    for (const size of ["thickness", "width", "length"]) {
      args[size] = $(`wood-${size}`).valueAsNumber;
      if (!Number.isFinite(args[size])) throw new Error("Fill in every size.");
    }
    show(await send("/api/do", { name: "add_material", arguments: args }));
    $("wood-box").close();
  } catch (error) {
    problem.textContent = error.message;
    problem.hidden = false;
  } finally {
    save.disabled = false;
  }
});

// Adding a tool.

function showToolSizes() {
  const kind = view.kinds.find((k) => k.name === $("tool-kind").value), owned = !view.not_owned.includes(kind.name);
  $("tool-preview").src = toolPicture(kind.name);
  $("tool-use").textContent = kind.use;
  $("tool-name").placeholder = owned ? "My other one" : words(kind.name);
  $("tool-sizes").replaceChildren(...kind.sizes.map((size) => make("label", { className: "field" },
    make("span", {}, size.text), make("input", { type: "number", min: 0, step: "any", value: size.usual, name: size.name }), make("i", {}, "mm"))));
}
$("add-tool").addEventListener("click", () => {
  $("tool-form").reset();
  $("tool-kind").replaceChildren(...view.kinds.map((k) => make("option", { value: k.name }, words(k.name))));
  $("tool-kind").value = view.not_owned[0] ?? view.kinds[0].name;
  $("tool-problem").hidden = true;
  showToolSizes();
  $("tool-box").showModal();
});
$("tool-kind").addEventListener("change", showToolSizes);
$("tool-cancel").addEventListener("click", () => $("tool-box").close());
$("tool-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const problem = $("tool-problem"), file = $("tool-model").files[0], save = $("tool-save");
  save.disabled = true;
  problem.hidden = true;
  try {
    const kind = $("tool-kind").value, name = $("tool-name").value.trim() || kind;
    const isBench = view.jobs.find((job) => job.uses_all).tools.some((t) => t.kind === kind);
    if (name === kind && !isBench && !view.not_owned.includes(kind)) throw new Error(`You already have ${some(kind)} ${kind}. Give this one a name of its own.`);
    const sizes = {};
    for (const input of $("tool-sizes").querySelectorAll("input")) {
      if (!Number.isFinite(input.valueAsNumber)) throw new Error("Fill in every size.");
      sizes[input.name] = input.valueAsNumber;
    }
    const args = { kind, sizes, ...(name === kind ? {} : { name }) };
    if (file) {
      save.textContent = "Reading the model…";
      args.model = (await send("/api/model", file)).model;
    }
    show(await send("/api/do", { name: "add_tool", arguments: args }));
    $("tool-box").close();
  } catch (error) {
    problem.textContent = error.message;
    problem.hidden = false;
  } finally {
    save.disabled = false;
    save.textContent = "Add it";
  }
});

// Chat.

let ready = false;
function say(who, text) {
  const bubble = make("div", { className: who }, text);
  $("said").append(bubble);
  $("said").scrollTop = $("said").scrollHeight;
  return bubble;
}

async function startChat() {
  const chat = await send("/api/chat");
  ready = chat.ready;
  $("said").replaceChildren();
  if (!ready) {
    say("helper", "This chat needs Claude Code, which isn't on this computer or is turned off. Install it, then start the Studio again.\n\nYou can still set up your room, your wood and your Workshop. Or use another AI app that works with MCP. Type to it in its own window, and its designs will appear here. Give it this address:").append(make("br"), make("code", {}, chat.mcp));
    $("words").disabled = true;
    $("ask").querySelector("button").disabled = true;
  } else if (!chat.said.length) say("helper", "Hello! Tell me about your space and what you'd like to make. For example: “I have an alcove 700 mm wide and 200 mm deep. I'd like two shelves in it.”" + (chat.about ? `\n\n${chat.about}` : ""));
  for (const { who, text } of chat.said) if (text) say(who, text);
}

$("ask").addEventListener("submit", (event) => {
  event.preventDefault();
  const message = $("words").value.trim();
  if (!message || !ready || busy()) return;
  $("words").value = "";
  ask(message);
});

async function ask(message, making = false) {
  const button = $("ask").querySelector("button");
  button.disabled = $("new-chat").disabled = true;
  showIdeas();
  say("you", message);
  const doing = say("doing", "Thinking…");
  let bubble = null;
  try {
    const selected = tab() === "design" && chosen && chosen.type !== "room" ? chosen.part || chosen.name || view.design?.name : undefined;
    const response = await fetch("/api/chat", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ message, selected, making }),
    });
    if (!response.ok) throw new Error((await response.json()).error);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const line of lines) {
        const { kind, text } = JSON.parse(line);
        if (kind === "text") {
          bubble ||= say("helper", "");
          bubble.textContent += text;
        } else if (kind === "doing") {
          bubble = null;
          doing.textContent = `${text}…`;
        } else say("problem", text);
        $("said").append(doing);
        $("said").scrollTop = $("said").scrollHeight;
      }
    }
  } catch (error) {
    say("problem", error instanceof TypeError ? "Lost touch with WoodTorch. Is it still running?" : error.message);
  } finally {
    doing.remove();
    button.disabled = $("new-chat").disabled = false;
    $("words").focus();
    showIdeas();
  }
}
$("words").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("ask").requestSubmit(); }
});
$("new-chat").addEventListener("click", async () => {
  try { await send("/api/chat/new", {}); await startChat(); } catch (error) { tell(error.message); }
});

// Buttons.

$("adders").addEventListener("click", async (event) => {
  const kind = event.target.dataset.add;
  if (!kind) return;
  const { room } = view;
  const ok = kind === "alcove"
    ? await act("add_space", { wall: "back", width: Math.min(700, room.width), height: Math.min(900, room.height), depth: round(room.wall * 0.7, 10) || room.wall })
    : await act("add_shape", { ...START[kind](room), ...(kind === "cylinder" ? { name: freeName("Pipe") } : kind === "slope" ? { name: freeName("Sloping ceiling") } : {}) });
  if (!ok) return;
  const list = kind === "alcove" ? view.spaces : view.shapes;
  choose({ type: kind === "alcove" ? "space" : "shape", name: list.at(-1).name });
});
function freeName(name) {
  const taken = new Set([...view.shapes, ...view.spaces].map((t) => t.name));
  let next = name;
  for (let i = 2; taken.has(next); i++) next = `${name} ${i}`;
  return next;
}
$("room").addEventListener("click", () => choose({ type: "room" }));
$("idea-make").addEventListener("click", () => pick(trying));
$("ideas-away").addEventListener("click", () => act("clear_ideas"));
$("undo").addEventListener("click", () => act("undo"));
$("redo").addEventListener("click", () => act("redo"));
$("example").addEventListener("click", async () => { if (await act("load_example")) { choose({ type: "wood" }); look("corner"); } });
document.querySelector(".views").addEventListener("click", ({ target }) => {
  if (target.dataset.look) look(target.dataset.look);
  if (target.dataset.zoom) zoom(Number(target.dataset.zoom));
});
$("booklet").addEventListener("click", async () => {
  if (view.booklet.state === "ready" && view.booklet.current) { window.open("/instructions", "_blank", "noopener"); return; }
  try { show(await send("/api/booklet", {})); } catch (error) { tell(error.message); }
});
document.addEventListener("keydown", (event) => {
  const typing = event.target.matches("input,textarea,select") || document.querySelector("dialog[open]");
  const designing = tab() === "design";
  if (event.key === "Escape" && designing && !document.querySelector("dialog[open]")) choose(null);
  if (typing) return;
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") { event.preventDefault(); act(event.shiftKey ? "redo" : "undo"); }
  if (event.key === "Delete" && designing && ["shape", "space"].includes(chosen?.type)) act("remove_thing", { name: chosen.name });
});

/** Say what is being loaded until the Studio is ready to use. */
async function load() {
  for (;;) {
    try {
      const { ready: done, steps, problem } = await send("/api/loading");
      if (done) break;
      const now = steps.findIndex((step) => !step.done);
      $("loading-steps").replaceChildren(...steps.map((step, i) => make("li", { className: step.done ? "done" : i === now && !problem ? "now" : "" }, step.text)));
      $("loading-problem").textContent = problem;
      $("loading-problem").hidden = !problem;
      if (problem) return false;
    } catch { /* It may only be busy, so try again. */ }
    await new Promise((done) => setTimeout(done, 300));
  }
  $("loading").remove();
  for (const part of document.querySelectorAll("[inert]")) part.inert = false;
  return true;
}

async function start() {
  if (!await load()) return;
  try { sketch = new Sketch(canvas); } catch (error) { tell(error.message); clearTimeout(messageTimer); }
  show(await send("/api/view"));
  showTab();
  new ResizeObserver(redraw).observe(canvas);
  await startChat();
  watch();
}
start();
