// The Studio's page. The server keeps the room, design and workshop: this shows them, and
// asks it to make every change. See workspace/workspace.py for what it can be asked to do.

import { Camera, Sketch, add, dot, moved, placed, shifted, stretched } from "./pencil.js";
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
let chosen = null; // {type: "shape" | "space" | "wood" | "kept" | "room", name, part}
let hover = null, drag = null, sketch = null;
let resizing = null; // The box that a design will fill, while the server works it out.
let trying = null; // The name of the rough idea that is shown in the room.
let camera = new Camera(); // Each tab has its own.

// Both tabs show the corner of a room, with the same ways to look at it and change it.
const tab = () => location.hash === "#workshop" ? "workshop" : "design";
const inShop = () => tab() === "workshop";
const area = () => inShop() ? view.workshop : view;
/** Ask for a change to whichever room is on show. */
const actHere = (name, args) => act(name, inShop() ? { ...args, in_workshop: true } : args);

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
  // An open box covers the rest of the page, so the message has to be inside it.
  const front = [...document.querySelectorAll("dialog[open]")].at(-1) ?? document.body;
  if ($("message").parentElement !== front) front.prepend($("message"));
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
  const s = area().shapes.find((shape) => shape.name === name);
  // Pipes are drawn with flat sides, which stick out by a hair. Use their true size.
  if (s.kind === "cylinder") return { low: [s.x, s.y, s.z], high: [s.x + s.width, s.y + s.depth, s.z + s.height] };
  return bounds(sketch.find(name, "shape").corners);
}
const woodBounds = () => ({ low: view.design.low, high: view.design.high });
const roomPoints = () => {
  const { width, depth, height, wall } = area().room;
  return [0, width + wall].flatMap((x) => [0, depth + wall].flatMap((y) => [0, height].map((z) => [x, y, z])));
};
/** The box that a space in a wall fills. */
function spaceBox(space, room = area().room) {
  const long = space.wall === "back" ? room.width : room.depth, near = space.wall === "back" ? room.depth : room.width;
  const end = long - space.from_corner, start = end - space.width;
  return space.wall === "back"
    ? { low: [start, near, space.up], high: [end, near + space.depth, space.up + space.height] }
    : { low: [near, start, space.up], high: [near + space.depth, end, space.up + space.height] };
}
const thing = () => chosen && area()[chosen.type === "space" ? "spaces" : "shapes"].find((t) => t.name === chosen.name);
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
    if (chosen?.type === "kept") target = { name: chosen.name, group: "kept" };
    if (chosen?.type === "space") {
      const index = area().spaces.findIndex((s) => s.name === chosen.name);
      target = { name: `${area().spaces[index].wall} wall`, group: "wall", part: index };
    }
    sketch.fadeWood = Boolean(idea()) && !inShop();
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

/** Lettering on a patch of paper, as in the booklet. */
function write(x, y, text, size = 21) {
  const width = text.length * size * 0.4 + 8;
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
  if (chosen.type === "wood") return woodHandles();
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

/** The same for a design that is made to measure, along the room's own directions. */
function woodHandles() {
  const { measured, stand, low, high } = view.design, turned = ((stand.turn % 180) + 180) % 180;
  if (!measured || chosen.part || resizing) return [];
  const middle = add(low, add(high, low, -1), 0.5), sides = { x: turned === 90 ? 1 : 0, y: turned === 90 ? 0 : 1, z: 2 };
  return measured.choices.filter(({ kind, axis }) => kind === "size" && (axis === "z" || turned % 90 === 0)).flatMap((size) => {
    const axis = sides[size.axis];
    return (axis === 2 ? [1] : [-1, 1]).map((sign) => {
      const at = axis === 2 ? [middle[0], low[1], high[2]] : [...middle], way = [0, 0, 0];
      at[axis] = sign > 0 ? high[axis] : low[axis];
      way[axis] = sign;
      return { at, way, axis, sign, size };
    });
  });
}

/** What a design would be after pulling one of its sides, which jumps to walls, alcoves and shapes nearby. */
function pulledWood({ at, axis, sign, size }, by) {
  const near = SNAP / camera.scale, edge = at[axis] + sign * by;
  const stop = stops()[axis].filter((one) => Math.abs(one - edge) < near).sort((a, b) => Math.abs(a - edge) - Math.abs(b - edge))[0];
  const wanted = stop === undefined ? round(size.value + by, STEP) : round(size.value + sign * (stop - at[axis]));
  const value = Math.min(Math.max(wanted, Math.ceil(size.least)), Math.floor(size.most)), low = [...view.design.low], high = [...view.design.high];
  (sign > 0 ? high : low)[axis] += sign * (value - size.value);
  return { value, low, high };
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
  if (idea() && !inShop()) drawIdea(notes, idea(), camera, ideaStarted.get(ideaKey(idea())), 1.7);
  if (chosen?.type === "room") {
    const { width, depth, height } = area().room;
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
    const now = drag?.next || resizing || { low: add(box.low, by), high: add(box.high, by) };
    if (drag?.next || resizing) outline(now);
    measureBox(now);
    if (drag?.shift) gaps(now);
  } else if (chosen?.type === "kept") {
    const item = kept(chosen.name), box = keptBox(item, drag?.spot);
    if (item.kept === "floor") measureBox(box);
    if (drag?.spot && item.kept === "floor") gaps(box);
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
  const { width, depth } = area().room, z = low[2];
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

/** Where walls, floors, alcoves and shapes are, left to right, front to back and upwards. */
function stops(ignore) {
  const { width, depth, height } = area().room, found = [[width], [depth], [0, height]];
  for (const space of area().spaces) {
    const box = spaceBox(space);
    [0, 1, 2].forEach((i) => found[i].push(box.low[i], box.high[i]));
  }
  for (const shape of area().shapes) {
    if (shape.name === ignore) continue;
    const box = shapeBounds(shape.name);
    [0, 1, 2].forEach((i) => found[i].push(box.low[i], box.high[i]));
  }
  if (inShop()) for (const item of area().items.filter((i) => i.kept === "floor" && i.name !== ignore)) {
    const box = keptBox(item);
    [0, 1].forEach((i) => found[i].push(box.low[i], box.high[i]));
  }
  return found;
}

/** Round a move, or jump to what is nearby. */
function snap({ low, high }, move, ignore) {
  const { width, depth } = area().room, places = stops(ignore);
  const near = SNAP / camera.scale;
  return move.map((by, i) => {
    if (Math.abs(by) < 1e-6) return 0;
    let best = null;
    for (const stop of places[i])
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
  if (hit?.group === "kept") { drag.kind = "kept"; drag.name = hit.name; }
  if (hit?.group === "wall" && hit.part !== undefined) { drag.kind = "space"; drag.name = area().spaces[hit.part].name; }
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
  } else if (drag.kind === "kept") {
    const next = slideKept(kept(drag.name), drag.start, at);
    if (next) Object.assign(drag, next);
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
  const long = space.wall === "back" ? area().room.width : area().room.depth, near = SNAP / camera.scale;
  const keep = (value, most) => {
    value = Math.min(Math.max(value, 0), most);
    return value < near ? 0 : most - value < near ? most : round(value, STEP);
  };
  return { ...space, from_corner: keep(space.from_corner - move[along], long - space.width), up: keep(space.up + move[2], area().room.height - space.height) };
}

// Moving things in the workshop. Tools stay on the walls, benches on the floor, and small things on a
// worktop. The server works out the same places in workshop/arranging, so keep the two alike.

const kept = (key) => area().items.find((item) => item.group === "kept" && item.name === key);
const clamp = (value, half, low, high) => high - low < 2 * half ? (low + high) / 2 : Math.min(Math.max(value, low + half), high - half);
const stepped = (value) => round(value, STEP);
const spun = ([x, y], turn) => { const [px, py] = moved(placed(0, 0, 0, turn), [x, y, 0]); return [px, py]; };
const reach = (size, turn) => { const [a, b] = [spun([size[0], 0], turn), spun([0, size[1]], turn)]; return [Math.abs(a[0]) + Math.abs(b[0]), Math.abs(a[1]) + Math.abs(b[1])]; };
/** The middle of a worktop from its bench's own middle, which for a shelf is on the wall. */
const topMiddle = (bench) => bench.kept === "wall" ? -bench.size[1] / 2 : 0;

/** Where a saved place is: x, y, z and turn. ``under`` is where its bench is, if that is moving. */
function spotOf(item, place, under) {
  const { width, depth } = area().room;
  if (place.on === "back") return [width - place.from_corner, depth, place.up, 0];
  if (place.on === "right") return [width, depth - place.from_corner, place.up, -90];
  if (place.on === "floor") return [place.x, place.y, 0, place.turn];
  const bench = kept(place.bench), [x, y, z, turn] = under || bench.spot;
  const [dx, dy] = spun([place.x, place.y + topMiddle(bench)], turn);
  return [x + dx, y + dy, z + bench.size[2], turn + place.turn];
}

function keptBox(item, spot = item.spot) {
  const [x, y, z, turn] = spot, [w, d, h] = item.size, behind = ["wall", "lean"].includes(item.kept) ? 0 : d / 2;
  return bounds([-w / 2, w / 2].flatMap((a) => [behind - d, behind].flatMap((b) => [0, h].map((c) => moved(placed(x, y, z, turn), [a, b, c])))));
}

/** Where the pointer meets a flat surface, or null if we are looking along it. */
function onSurface(at, axis, value) {
  const { right, up, towards, target, scale, width, height } = camera;
  if (Math.abs(towards[axis]) < 0.1) return null;
  const p = add(add(target, right, (at[0] - width / 2) / scale), up, (height / 2 - at[1]) / scale);
  return add(p, towards, (value - p[axis]) / towards[axis]);
}

/** Follow the pointer to a new place, moving everything that stands on it too. */
function slideKept(item, start, at) {
  const place = (item.kept === "floor" ? slideOnFloor : item.kept === "top" ? slideOnTop : slideOnWall)(item, start, at);
  if (!place) return null;
  const spot = spotOf(item, place), riders = new Map([[item.name, spot]]);
  for (const other of area().items) if (other.place?.bench === item.name) riders.set(other.name, spotOf(other, other.place, spot));
  for (const one of sketch.items) if (riders.has(one.name) && one.group === "kept") one.change = placed(...riders.get(one.name));
  return { place, spot };
}

function slideOnFloor(item, start, at) {
  const { width, depth } = area().room, [x, y] = item.spot, [w, d] = reach(item.size, item.spot[3]);
  const [dx, dy] = snap(keptBox(item), follow(at[0] - start[0], at[1] - start[1]).map((v, i) => i === 2 ? 0 : v), item.name);
  return { on: "floor", x: clamp(x + dx, w / 2, 0, width), y: clamp(y + dy, d / 2, 0, depth), turn: item.place.turn };
}

function slideOnWall(item, start, at) {
  const { width, depth, height } = area().room, [w, , h] = item.size, before = item.place;
  // Walls can't be seen from behind, so nothing can be put on them from there.
  const meet = (p) => ({ back: camera.towards[1] < 0 ? onSurface(p, 1, depth) : null, right: camera.towards[0] < 0 ? onSurface(p, 0, width) : null });
  const from = meet(start)[before.on], to = meet(at);
  const on = to.back && (!to.right || to.back[0] <= width) ? "back" : to.right ? "right" : null;
  if (!on) return null;
  const corner = (p, wall) => wall === "back" ? width - p[0] : depth - p[1];
  const grabbed = from && on === before.on ? before.from_corner - corner(from, on) : 0, lift = from ? before.up - from[2] : 0;
  let up = stepped(to[on][2] + lift);
  // Hang it level with its neighbours.
  for (const other of area().items) {
    const level = other.spot && other.name !== item.name && other.place.on === on && other.kept === "wall" ? other.spot[2] + other.size[2] - h : null;
    if (level !== null && Math.abs(level - to[on][2] - lift) < SNAP / camera.scale) { up = level; break; }
  }
  return {
    on, from_corner: clamp(stepped(corner(to[on], on) + grabbed), w / 2, 0, on === "back" ? width : depth),
    up: item.kept === "lean" ? 0 : clamp(up + h / 2, h / 2, 0, height) - h / 2,
  };
}

function slideOnTop(item, start, at) {
  const [x, y, z] = item.spot, from = onSurface(start, 2, z);
  let best = null, nearest = Infinity;
  for (const bench of area().items.filter((one) => one.top)) {
    const [bx, by, bz, turn] = bench.spot, to = onSurface(at, 2, bz + bench.size[2]);
    let p;
    if (from && to) p = [to[0] + x - from[0], to[1] + y - from[1]];
    else { // Looking from the front or side, so only slide it along.
      if (bench.name !== item.place.bench) continue;
      const by_ = follow(at[0] - start[0], at[1] - start[1]);
      p = [x + by_[0], y + by_[1]];
    }
    const [lx, ly] = spun([p[0] - bx, p[1] - by], -turn), own = ly - topMiddle(bench), [w, d] = reach(item.size, item.place.turn);
    const place = {
      on: "top", bench: bench.name, turn: item.place.turn,
      x: clamp(stepped(lx), w / 2, -bench.top[0] / 2, bench.top[0] / 2), y: clamp(stepped(own), d / 2, -bench.top[1] / 2, bench.top[1] / 2),
    };
    const far = Math.hypot(place.x - lx, place.y - own);
    if (far < nearest) [best, nearest] = [place, far];
  }
  return best;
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
      const shape = area().shapes.find((s) => s.name === done.name);
      await actHere("change_thing", { name: done.name, x: shape.x + x, y: shape.y + y, z: shape.z + z });
    }
  } else if (done.handle?.size) await resizeWood(done.handle, done.next);
  else if (done.place) await act("move_in_workshop", { key: done.name, ...done.place });
  else if (done.next) await actHere("change_thing", changesTo(done.next));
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

/** Make the design as big as it was pulled. The side across from the one that was pulled stays where it is. */
function resizeWood({ axis, sign, size }, next) {
  const { middle, back } = view.design.stand, grown = next.value - size.value;
  if (!grown) return;
  return changeSizes({ [size.name]: next.value }, next, axis === 0 ? { middle: middle + (sign * grown) / 2 } : axis === 1 && sign > 0 ? { back: back + grown } : {});
}

/** Ask for other sizes, and show how big it will be until it has been worked out. */
async function changeSizes(sizes, box = null, stands = {}) {
  resizing = box;
  redraw();
  const done = await act("change_sizes", { sizes, ...stands });
  resizing = null;
  if (done && !inView()) lookAtSizes();
  redraw();
  return done;
}

/** Look at the whole design, with room to pull its sides further out. */
function lookAtSizes() {
  look("wood");
  zoom(0.75, [camera.width / 2 + (camera.width > 700 ? 125 : 0), camera.height / 2]);
}
/** Whether all of the design can be seen, beside the panel. */
function inView() {
  const { low, high } = view.design, left = camera.width > 700 ? 250 : 0;
  return [low[0], high[0]].every((x) => [low[1], high[1]].every((y) => [low[2], high[2]].every((z) => {
    const [across, down] = camera.flatten([x, y, z]);
    return across > left && across < camera.width && down > 0 && down < camera.height;
  })));
}

function startPull(event, handle) {
  event.preventDefault();
  const entry = thing(), from = [event.clientX, event.clientY];
  const p = camera.flatten(handle.at), q = camera.flatten(add(handle.at, handle.way));
  const along = [q[0] - p[0], q[1] - p[1]], size = along[0] ** 2 + along[1] ** 2;
  drag = { kind: "pull", handle, far: true, at: p };
  const move = (e) => {
    const [dx, dy] = [e.clientX - from[0], e.clientY - from[1]];
    const by = (dx * along[0] + dy * along[1]) / size;
    drag.next = handle.size ? pulledWood(handle, by) : pulled(entry, handle, by);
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
  const text = hit?.group === "kept" ? called(kept(hit.name)) : hit?.group === "wood" || hit?.group === "shape" ? hit.name : hit?.part !== undefined ? area().spaces[hit.part]?.name : "";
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
  const card = [$("ideas"), $("empty")].find((c) => !c.hidden && c.offsetParent);
  camera.frame(points, {
    left: edge + (wide ? 250 : 0), right: edge, top: edge + 40, bottom: edge + (card ? card.offsetHeight + 12 : 0),
  });
  redraw();
}

// Choosing things, and their details.

function chooseHit(hit, clicked = false) {
  if (hit?.group === "shape") choose({ type: "shape", name: hit.name });
  else if (hit?.group === "kept") choose({ type: "kept", name: hit.name });
  else if (hit?.group === "wood") choose({ type: "wood", part: clicked ? hit.name : undefined });
  else if (hit?.part !== undefined) choose({ type: "space", name: area().spaces[hit.part].name });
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
  input.dataset.sent = input.value; // So that a size is never sent twice, and showDetails can tell if one is half typed.
  input.addEventListener("change", () => {
    const number = input.valueAsNumber;
    if (!Number.isFinite(number)) input.value = input.dataset.sent;
    else if (input.value !== input.dataset.sent) { input.dataset.sent = input.value; change(number); }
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
  const place = box.contains(open) ? [...box.querySelectorAll("input,select,button")].indexOf(open) : -1;
  const typed = place >= 0 && open.type === "number" && open.value !== open.dataset.sent ? open.value : null;
  if (typed !== null) open.dataset.sent = typed; // Taking the box away mustn't send what is only half typed.
  box.replaceChildren();
  box.hidden = !chosen;
  $("about").hidden = !chosen || chosen.type === "room" || inShop();
  if (!chosen) return;
  box.append(make("button", { className: "close", ariaLabel: "Close", onclick: () => choose(null) }, "×"));
  if (chosen.type === "room") roomDetails(box);
  else if (chosen.type === "wood") woodDetails(box);
  else if (chosen.type === "kept") keptDetails(box);
  else thingDetails(box);
  $("about").textContent = `Your helper will know you have chosen: ${chosen.part || chosen.name || view.design?.name || ""}`;
  const now = place >= 0 && box.querySelectorAll("input,select,button")[place];
  if (!now) return;
  now.focus();
  if (now.type !== "number") return;
  if (typed === null || now.parentElement.textContent !== open.parentElement.textContent) { now.select(); return; }
  // They began the next size while the last one was being worked out, so keep what they have typed. Browsers don't notice that it changed.
  now.value = typed;
  const send = () => now.dispatchEvent(new Event("change"));
  now.addEventListener("blur", send);
  now.addEventListener("keydown", (event) => { if (event.key === "Enter") send(); });
}

function roomDetails(box) {
  const names = { width: "Left to right", depth: "Front to back", height: "Floor to ceiling", wall: "Wall thickness" };
  box.append(make("h3", {}, "Room size"));
  for (const [name, text] of Object.entries(names)) box.append(field(text, area().room[name], (value) => actHere("set_room", { [name]: value })));
  box.append(make("p", {}, "Thick walls leave room to carve out an alcove."));
}

function thingDetails(box) {
  const entry = thing(), change = (changes) => actHere("change_thing", { name: entry.name, ...changes });
  box.append(make("input", {
    value: entry.name, maxLength: 40, ariaLabel: "Name",
    onchange: async (event) => {
      const name = event.target.value.trim();
      if (!name || name === entry.name) { event.target.value = entry.name; return; }
      const before = chosen;
      chosen = { ...chosen, name };
      try { show(await send("/api/do", { name: "change_thing", arguments: { name: entry.name, new_name: name, ...(inShop() ? { in_workshop: true } : {}) } })); }
      catch (error) { chosen = before; tell(error.message); show(view); }
    },
  }));
  const size = (text, name) => box.append(field(text, entry[name], (value) => change({ [name]: value })));
  if (chosen.type === "space") {
    size("Width", "width"); size("Height", "height"); size("Depth into the wall", "depth");
    size("From the corner", "from_corner"); size("Up from the floor", "up");
    box.append(make("p", {}, entry.depth >= area().room.wall ? "This goes right through the wall." : `The wall is ${mm(area().room.wall)} thick.`));
  } else {
    if (entry.kind === "cylinder") size("Across", "width");
    else { size("Width", "width"); size("Depth", "depth"); }
    size("Height", "height");
    const { high } = shapeBounds(entry.name);
    const gapX = area().room.width - high[0], gapY = area().room.depth - high[1];
    box.append(
      gapField("right", gapX, (value) => change({ x: entry.x + gapX - value })),
      gapField("back", gapY, (value) => change({ y: entry.y + gapY - value })),
    );
    size("Up from the floor", "z");
    if (entry.kind !== "cylinder") box.append(field("Turned by", entry.turn, (value) => change({ turn: value }), "°"));
    if (entry.kind === "slope") box.append(make("div", { className: "row" }, make("button", { onclick: () => change({ upside_down: !entry.upside_down }) }, entry.upside_down ? "Make it a ramp" : "Make it a ceiling")));
  }
  box.append(make("div", { className: "row" }, make("button", { onclick: () => actHere("remove_thing", { name: entry.name }) }, "Remove")));
}

// Things in the workshop.

const nameOf = (key) => key.slice(key.indexOf(":") + 1);
const supply = (key) => (key.startsWith("wood:") ? view.materials : key.startsWith("screws:") ? view.screws : []).find((s) => s.name === nameOf(key));
const toolCalled = (name) => view.jobs.flatMap((job) => job.tools).find((tool) => tool.name === name);
/** What to write beside something, with how many there are. */
function called(item) {
  const clamps = item.name.startsWith("tool:") && toolCalled(item.label)?.have;
  const have = supply(item.name)?.have || (clamps > 1 ? clamps : 0);
  return item.to_buy ? `${item.label} (to buy)` : have ? `${item.label} (you have ${have})` : words(item.label);
}

function keptDetails(box) {
  const item = kept(chosen.name), entry = supply(item.name);
  box.append(make("h3", {}, words(item.label)));
  if (item.name.startsWith("tool:")) toolDetails(box, item.label);
  else if (!entry) box.append(make("p", {}, "Somewhere for small things to stand, because you have no bench or table."));
  else {
    const uses = view.uses[entry.name] || 0, short = uses - entry.have;
    if (entry.wood) box.append(make("p", {}, `${words(entry.wood)}, ${exact(entry.length)} × ${exact(entry.width)} × ${exact(entry.thickness)} mm`));
    box.append(
      field("How many you have", entry.have, (value) => act("set_amount", { name: entry.name, have: value }), ""),
      make("p", {}, uses ? `Your design uses ${uses}${short > 0 ? `, so you need to buy ${short}` : ", and you have enough"}.`
        : entry.have ? "Your design doesn't use this." : "It is dotted because you can buy it, but don't have it yet."),
      make("div", { className: "row" }, make("button", { onclick: () => act("remove_material", { name: entry.name }) }, "Take out")),
    );
  }
  placeDetails(box, item);
}

function toolDetails(box, name) {
  const job = view.jobs.find((one) => one.tools.some((t) => t.name === name)), tool = job.tools.find((t) => t.name === name);
  const first = name === job.chosen;
  box.append(
    ...(tool.name !== tool.kind ? [make("p", { className: "size" }, words(tool.kind))] : []),
    ...tool.sizes.map((size) => make("p", { className: "size" }, `${size.text}: ${exact(size.value)} mm`)),
    make("p", {}, tool.use),
    job.not_used_yet ? make("p", {}, "Your instructions can't use this yet, so designs are still cut with a hand saw.") : "",
    job.counted ? field("How many you have", tool.have, (value) => act("set_amount", { name, have: value }), "") : "",
    ...(tool.safety ? [make("p", { className: "safe" }, tool.safety)] : []),
    make("div", { className: "row" },
      job.tools.length > 1 && !job.not_used_yet
        ? make("button", { ariaPressed: String(first), onclick: () => act("choose_tool", { name }) }, job.uses_all ? (first ? "Used first" : "Use first") : first ? "Using this one" : "Use this one")
        : null,
      job.several && name === tool.kind ? make("button", { onclick: () => act("add_tool", { kind: tool.kind }) }, "I have another") : null,
      make("button", { onclick: () => act("remove_tool", { name }) }, "Take out")),
  );
}

/** Boxes and buttons that do the same as dragging. */
function placeDetails(box, item) {
  const { place, size } = item, move = (changes) => act("move_in_workshop", { key: item.name, ...place, ...changes });
  const other = place.on === "back" ? "right" : "back", turn = () => move({ turn: (place.turn + 270) % 360 });
  box.append(make("p", {}, make("b", {}, "Where it is")));
  if (place.on === "floor") {
    const { width, depth } = area().room, { high } = keptBox(item);
    box.append(
      gapField("right", width - high[0], (value) => move({ x: place.x + width - high[0] - value })),
      gapField("back", depth - high[1], (value) => move({ y: place.y + depth - high[1] - value })),
      make("div", { className: "row" }, make("button", { onclick: turn }, "Turn")),
    );
  } else if (place.on === "top") {
    const bench = kept(place.bench), others = area().items.filter((one) => one.top && one !== bench);
    box.append(
      make("p", {}, `On the ${bench.label.toLowerCase()}`),
      field("From its left", place.x + bench.top[0] / 2, (value) => move({ x: value - bench.top[0] / 2 })),
      field("From its front", place.y + bench.top[1] / 2, (value) => move({ y: value - bench.top[1] / 2 })),
      make("div", { className: "row" }, make("button", { onclick: turn }, "Turn"),
        ...others.map((one) => make("button", { onclick: () => move({ bench: one.name, x: 0, y: 0 }) }, `Move to the ${one.label.toLowerCase()}`))),
    );
  } else {
    box.append(
      field("From the corner", place.from_corner - size[0] / 2, (value) => move({ from_corner: value + size[0] / 2 })),
      item.kept === "wall" ? field("Up from the floor", place.up, (value) => move({ up: value })) : "",
      make("div", { className: "row" }, make("button", { onclick: () => move({ on: other }) }, `Move to the ${other} wall`)),
    );
  }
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
  if (design.measured) measuredDetails(box, design.measured);
  else for (const { name, value } of design.sizes) box.append(field(words(name), value, (next) => changeSizes({ [name]: next }), ""));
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

// Choosing the sizes of a design that is made to measure.

let woodFor = null; // What wood is being described for, if it is for a design.

function measuredDetails(box, { choices, notes: worthKnowing }) {
  const sizes = choices.filter((one) => one.kind === "size");
  box.append(make("p", {}, "Type any size, or drag the red dots."));
  for (const one of sizes) {
    const whole = field(one.text, one.value, (value) => changeSizes({ [one.name]: value }));
    whole.title = `${Math.ceil(one.least)} to ${Math.floor(one.most)} mm`;
    box.append(whole);
  }
  // Say each range once, with everything that it is for.
  const ranges = new Map();
  for (const one of sizes) ranges.set(one.least + "-" + one.most, [...(ranges.get(one.least + "-" + one.most) || []), one]);
  box.append(make("p", { className: "size" }, [...ranges.values()].map((alike) =>
    `${words(alike.map((one) => one.text.toLowerCase()).join(" and "))}: ${Math.ceil(alike[0].least)} to ${Math.floor(alike[0].most)} mm.`).join(" ")));
  for (const one of choices) if (one.kind === "count") box.append(countField(one)); else if (one.kind === "wood") box.append(woodField(one));
  for (const text of worthKnowing) box.append(make("p", { className: "note" }, make("b", {}, "Good to know: "), `${text}.`));
}

/** A list to choose from. ``options`` are each [text, what choosing it does], and the one that is chosen does nothing. */
function listField(text, options, now) {
  const list = make("select", {}, ...options.map(([label], i) => make("option", { value: i }, label)));
  list.value = now;
  list.addEventListener("change", () => { const choose = options[list.value][1]; list.value = now; choose?.(); });
  return make("label", { className: "choose" }, make("span", {}, text), list);
}

const countField = ({ text, name, value, given, options }) => listField(text, [
  [given ? "Worked out for you" : `Worked out for you (${value})`, () => changeSizes({ [name]: null })],
  ...options.map((one) => [one.text, () => changeSizes({ [name]: one.value })]),
], given ? 1 + options.findIndex((one) => one.value === value) : 0);

function woodField(one) {
  const { text, name, thickness, width, length, section, options } = one;
  const size = { [name]: length, ...(section ? { [section[0]]: thickness, [section[1]]: width } : {}) };
  const now = options.findIndex(({ sizes }) => Object.entries(size).every(([key, value]) => Math.abs(sizes[key] - value) < 0.05));
  return listField(text, [
    ...(now < 0 ? [[`${exact(thickness)} × ${exact(width)} mm, ${exact(length / 1000)} m`, null]] : []),
    ...options.map(({ name: wood, have, sizes }) => [`${wood}${have ? ` (you have ${have})` : ""}`, () => changeSizes(sizes)]),
    [section ? "Another size…" : "Another length…", () => { describeWood({ thickness, width, length }); woodFor = one; }],
  ], Math.max(0, now));
}

/** Use wood that has just been added to the workshop, if it was for the design. */
function useWood({ text, name, section, thickness, width }, added) {
  const found = view.design?.measured?.choices.find((one) => one.name === name)?.options.find((one) => one.name === added.name);
  if (found) changeSizes(found.sizes);
  else if (section) changeSizes({ [section[0]]: added.thickness, [section[1]]: added.width, [name]: added.length }); // It says why it can't.
  else tell(`${added.name} is in your workshop now, but the ${text.toLowerCase()} has to be ${exact(thickness)} × ${exact(width)} mm pine.`);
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
  $("ideas").closest(".window").classList.toggle("sketching", view.ideas.length > 0);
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
    else spots.design.framed = false; // Fit the view when the tab is next shown.
  }
}

async function pick(name) {
  if (!await act("choose_idea", { name }) || !ready) return;
  // If the helper is still answering, it will see the choice and carry on by itself.
  if (!busy()) ask(`Make “${name}”, the sketch I chose.`, true);
}

// The rest of the page.

function showItems() {
  if (!sketch) return;
  sketch.setItems(area().items);
  const clashing = new Set(view.problems.flatMap((p) => p.parts));
  for (const item of sketch.items) item.clash = item.group === "wood" && clashing.has(item.name);
}

/** Forget what was chosen if it has gone. */
function keepChosen() {
  if (chosen && ((["shape", "space"].includes(chosen.type) && !thing()) || (chosen.type === "wood" && !view.design) || (chosen.type === "kept" && !kept(chosen.name)))) chosen = null;
  if (chosen?.part && !view.design.parts[chosen.part]) chosen = { type: "wood" };
}

function show(next) {
  if (!next) return;
  const first = !view;
  view = next;
  newIdeas(first);
  showItems();
  keepChosen();
  $("undo").disabled = !view.undo;
  $("redo").disabled = !view.redo;
  $("only-theirs").checked = view.only_theirs;
  $("empty").hidden = Boolean(view.design) || view.ideas.length > 0;
  $("look-wood").disabled = !view.design;
  showIdeas();
  showDetails();
  showThings();
  showProblems();
  showBooklet();
  showDesignButtons();
  showWorkshop();
  showAsks();
  redraw();
}

function showThings() {
  const button = (text, next, className = "") => make("button", {
    className, ariaPressed: String(chosen?.type === next.type && chosen?.name === next.name), onclick: () => choose(next),
  }, text);
  const group = (title, start) => {
    const items = area().items.filter((item) => item.group === "kept" && item.name.startsWith(start));
    return items.length ? [make("b", {}, title), ...items.map((item) => button(called(item), { type: "kept", name: item.name }, item.to_buy ? "to-buy" : ""))] : [];
  };
  $("things").replaceChildren(
    ...(inShop() ? [...group("Tools", "tool:"), ...group("Wood", "wood:"), ...group("Screws", "screws:"), ...group("Room", "shelf")] : []),
    ...(!inShop() && view.design ? [button(view.design.name, { type: "wood", name: undefined })] : []),
    ...area().shapes.map(({ name }) => button(name, { type: "shape", name })),
    ...area().spaces.map(({ name }) => button(name, { type: "space", name })),
  );
}

const some = (tool) => tool === "wood glue" || tool.endsWith("s") ? "some" : tool.startsWith("F-") ? "an" : "a";
/** A message for each tool that the design needs but the workshop doesn't have. */
const missingTools = () => view.missing.map(({ text, tools }) => make("div", { className: "warn" },
  make("b", {}, "Missing tool: "), text,
  make("div", { className: "row" }, ...tools.map((kind) => haveTool(kind))),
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

/** A button to say that they have a tool, or another of one that is in the workshop. */
function haveTool(kind, className = "") {
  const owned = toolCalled(kind);
  return make("button", { className, onclick: () => owned?.have ? act("set_amount", { name: kind, have: owned.have + 1 }) : act("add_tool", { kind }) },
    `I have ${owned ? "another" : some(kind)} ${kind}`);
}

function showDesignButtons() {
  // The helper could put back a design that was removed while it was working.
  const working = ready && busy();
  $("start-again").disabled = working || (!view.design && !view.ideas.length);
  $("load-design").disabled = $("load-first").disabled = working;
  $("save-design").disabled = !view.design;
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

const toolPicture = (name) => `/api/tool-picture?name=${encodeURIComponent(name)}`;
function showWorkshop() {
  const link = document.querySelector('.tabs a[href="#workshop"]');
  link.replaceChildren("Workshop", ...(view.missing.length ? [make("span", { className: "count", title: "Tools your design needs" }, String(view.missing.length))] : []));
  $("saved-in").textContent = view.workshop_file;
  showPickers();
}

// Choosing tools, wood and screws, from cards in sections.

/** Add a section of cards to a box, and a link to it. */
function addSection(box, title, about, ...cards) {
  const list = box.querySelector(".list"), grid = make("div", { className: "tools" }, ...cards);
  const section = make("section", { ariaLabel: title }, make("h3", {}, title), make("p", { className: "tips" }, about), grid);
  const link = make("button", { onclick: () => list.scrollTo({ top: section.offsetTop, behavior: "smooth" }) }, title, make("i"));
  list.append(section);
  box.querySelector("nav").append(link);
  return { grid, link };
}

/** Mark the section that is on show. */
function showSection(box) {
  const list = box.querySelector(".list"), links = [...box.querySelector("nav").children];
  const atEnd = list.scrollTop + list.clientHeight > list.scrollHeight - 4 && list.scrollTop > 0;
  const now = atEnd ? links.length - 1 : [...list.children].findLastIndex((section) => section.offsetTop <= list.scrollTop + 60);
  links.forEach((link, i) => i === Math.max(0, now) ? link.setAttribute("aria-current", "true") : link.removeAttribute("aria-current"));
}

function openPicker(name, layOut) {
  const box = $(`${name}-box`);
  if (!box.querySelector(".list").childElementCount) {
    layOut(box); // Only once, so that pictures don't flicker when something changes.
    box.querySelector(".list").addEventListener("scroll", () => showSection(box));
    box.querySelector("[data-close]").addEventListener("click", () => box.close());
  }
  box.showModal();
  showPickers();
  showSection(box);
}

/** Bring whichever box is open up to date. */
function showPickers() {
  const focused = document.activeElement?.dataset?.does;
  if ($("tools-box").open) showTools();
  if ($("designs-box").open) showDesigns();
  for (const name of ["wood", "screws"]) if ($(`${name}-box`).open) showSupplies(name);
  // Buttons are made again, so remember which one had the keyboard.
  if (focused && document.activeElement?.dataset?.does !== focused) document.querySelector(`[data-does="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
}

// Each change can take a second or two, so show it at once and let people carry on choosing.
const changing = new Set();
const amounts = new Map(); // How many of something the person has just said they have, by its name.
let lastChange = Promise.resolve();
function changeLater(does, name, args) {
  if (changing.has(does)) return;
  changing.add(does);
  showPickers();
  lastChange = lastChange.then(() => act(name, args)).finally(() => { changing.delete(does); showPickers(); });
  return lastChange;
}
function setAmount(name, have) {
  amounts.set(name, have);
  showPickers();
  lastChange = lastChange.then(async () => {
    const now = amounts.get(name);
    if (now === undefined) return; // Several quick clicks are one change.
    await act("set_amount", { name, have: now });
    if (amounts.get(name) === now) amounts.delete(name);
    showPickers();
  });
}
const amountOf = (entry) => amounts.get(entry.name) ?? entry.have;

/** Buttons and a box for how many of something there are. */
function stepper(entry, least = 0) {
  const have = amountOf(entry), does = (what) => `${what} ${entry.name}`;
  const input = make("input", { type: "number", min: least, step: 1, defaultValue: String(have), ariaLabel: `How many ${entry.name} you have`, "data-does": does("count") });
  input.addEventListener("change", () => {
    const count = input.valueAsNumber;
    if (!Number.isInteger(count) || count < least) { input.value = input.defaultValue; return; }
    input.defaultValue = input.value;
    setAmount(entry.name, count);
  });
  return make("div", { className: "stepper" }, make("span", {}, "You have"),
    make("button", { disabled: have <= least, ariaLabel: `One fewer ${entry.name}`, "data-does": does("fewer"), onclick: () => setAmount(entry.name, have - 1) }, "−"),
    input,
    make("button", { ariaLabel: `One more ${entry.name}`, "data-does": does("more"), onclick: () => setAmount(entry.name, have + 1) }, "+"));
}
/** Whether someone is part of the way through typing here, so that it must be left alone. */
const typingIn = (element) => {
  const input = document.activeElement;
  return element.contains(input) && input.matches("input") && input.value !== input.defaultValue;
};

const cards = new Map(); // The part of each tool's card that changes, by its kind.
function card(title, picture, about) {
  const state = make("div", { className: "state" });
  const whole = make("div", { className: "tool", role: "group", ariaLabel: title },
    make("h3", {}, title), make("img", { "data-src": picture, alt: "", width: 270, height: 180 }), make("p", {}, about), state);
  return { card: whole, state };
}
function layOutTools(box) {
  for (const { title, about, kinds } of view.sections) addSection(box, title, about, ...kinds.map((kind) => {
    cards.set(kind, card(words(kind), toolPicture(kind), view.kinds.find((k) => k.name === kind).use));
    return cards.get(kind).card;
  }));
  loadPictures();
}

function showTools() {
  const tools = view.jobs.flatMap((job) => job.tools);
  for (const [kind, { card, state }] of cards) {
    const job = view.jobs.find((one) => one.kinds.includes(kind)), mine = tools.filter((tool) => tool.kind === kind), usual = mine.find((tool) => tool.name === kind);
    const owned = Boolean(usual) !== changing.has(`have ${kind}`), needed = view.missing.find((one) => one.tools.includes(kind));
    const button = (what, text, name, args, options = {}) => {
      const does = `${what} ${kind}`;
      return make("button", { ...options, "data-does": does, ariaBusy: String(changing.has(does)), onclick: () => changeLater(does, name, args) }, text);
    };
    card.classList.toggle("owned", owned || mine.some((tool) => tool.name !== kind));
    if (typingIn(state)) continue;
    state.replaceChildren(
      ...(needed ? [make("p", { className: "needed" }, mine.length && job.counted ? "Your design needs another clamp" : needed.tools.length > 1 ? "Your design needs one of these" : "Your design needs this")] : []),
      ...mine.filter((tool) => tool.name !== kind).flatMap((tool) => [
        make("p", { className: "own" }, tool.name,
          make("button", { ariaLabel: `Take out ${tool.name}`, onclick: () => changeLater(`out ${tool.name}`, "remove_tool", { name: tool.name }) }, "Take out")),
        ...(job.counted ? [stepper(tool, 1)] : []),
      ]),
      ...(job.uses_all && job.tools.length > 1 && mine.some((tool) => tool.name === job.chosen) ? [make("p", {}, make("b", {}, "Used first, wherever it fits"))] : []),
      ...(job.counted && owned && usual ? [stepper(usual, 1)] : []),
      make("div", { className: "row" },
        button("have", owned ? "✓ I have this" : "+ I have this", owned ? "remove_tool" : "add_tool", owned ? { name: kind } : { kind },
          { className: "have", ariaPressed: String(owned), title: owned ? "Choose this again to take it out" : "" }),
        owned && job.several ? button("another", "+ Another", "add_tool", { kind }) : null,
        owned && job.uses_all && job.chosen !== kind ? button("first", "Use first", "choose_tool", { name: kind }) : null,
        make("button", { className: "plain", "data-does": `own ${kind}`, onclick: () => describeTool(kind) }, "My own version…")),
    );
  }
  view.sections.forEach(({ kinds }, i) => {
    const link = $("tools-box").querySelector("nav").children[i], count = tools.filter((tool) => kinds.includes(tool.kind)).length;
    const needs = view.missing.some((one) => one.tools.some((kind) => kinds.includes(kind)));
    link.classList.toggle("needs", needs);
    link.lastChild.textContent = needs ? "needed" : count || "";
  });
}
$("choose-tools").addEventListener("click", () => openPicker("tools", layOutTools));

// Wood and screws. What someone has comes first, then common sizes to add.

const pictureOf = (entry) => entry.diameter
  ? `/api/screw-picture?${new URLSearchParams({ length: entry.length, diameter: entry.diameter })}`
  : `/api/wood-picture?${new URLSearchParams({ length: entry.length, width: entry.width, thickness: entry.thickness, wood: entry.wood })}`;
const sizeOf = (entry) => entry.diameter ? `${exact(entry.diameter)} mm thick and ${exact(entry.length)} mm long`
  : `${words(entry.wood)}, ${exact(entry.length)} × ${exact(entry.width)} × ${exact(entry.thickness)} mm`;
const mine = { wood: new Map(), screws: new Map() }; // The cards for what they have, by name and size.
const shelf = {}; // The section with those cards, for wood and for screws.
const suppliesOf = (sort) => sort === "wood" ? view.materials : view.screws;

function layOutSupplies(sort, box, about, describe) {
  shelf[sort] = addSection(box, sort === "wood" ? "Your wood" : "Your screws", about);
  shelf[sort].other = make("button", { className: "tool other", onclick: describe }, make("b", {}, "+ Another size…"), make("span", {}, "Type in the size of yours."));
}
function layOutWood(box) {
  layOutSupplies("wood", box, "One card for each size. If you have none of it yet, it is one to buy.", () => describeWood());
  const thin = view.common_wood.filter((wood) => wood.name.startsWith("1x")), thick = view.common_wood.filter((wood) => !thin.includes(wood));
  const about = "These are real sizes in the US. Wood is sold by its size before planing, so a 1x2 isn't really 1 by 2 inches.";
  for (const [title, woods] of [["Add thin boards", thin], ["Add thick boards", thick]]) addSection(box, title, about, ...woods.map((wood) => {
    const one = card(wood.name, pictureOf({ ...wood, length: 1800, wood: "pine" }), `${exact(wood.width)} mm wide and ${exact(wood.thickness)} mm thick`);
    one.state.append(make("div", { className: "row" }, make("button", { ariaLabel: `Add ${wood.name}`, onclick: () => describeWood(wood) }, "+ Add…")));
    return one.card;
  }));
}
const commonScrews = []; // Each card for a size that can be added.
function layOutScrews(box) {
  layOutSupplies("screws", box, "One card for each size. If you have none yet, they are ones to buy.", () => describeScrews());
  addSection(box, "Add common sizes", "Thicker screws hold bigger pieces, but split thin ones more easily.", ...view.common_screws.map((screw) => {
    const one = card(`${exact(screw.diameter)} × ${exact(screw.length)} mm`, pictureOf(screw), sizeOf(screw));
    commonScrews.push({ ...one, screw });
    return one.card;
  }));
}

function showSupplies(sort) {
  const entries = suppliesOf(sort), { grid, link, other } = shelf[sort], known = mine[sort];
  const now = entries.map((entry) => {
    const key = `${entry.name} ${pictureOf(entry)}`;
    if (!known.has(key)) known.set(key, card(entry.name, pictureOf(entry), sizeOf(entry)));
    const one = known.get(key), have = amountOf(entry), uses = view.uses[entry.name] || 0, does = `out ${entry.name}`;
    one.card.classList.toggle("owned", have > 0);
    one.card.dataset.name = entry.name;
    if (!typingIn(one.state)) one.state.replaceChildren(
      make("p", { className: uses > have ? "needed" : "" }, uses ? `Your design uses ${uses}, ${uses > have ? `so buy ${uses - have}` : "and you have enough"}.` : have ? "Your design doesn't use this." : "To buy, if a design needs it."),
      stepper(entry),
      make("div", { className: "row" }, make("button", { className: "plain", ariaLabel: `Take out ${entry.name}`, ariaBusy: String(changing.has(does)), "data-does": does, onclick: () => changeLater(does, "remove_material", { name: entry.name }) }, "Take out")),
    );
    return one.card;
  });
  // Moving a card would lose the keyboard's place, so only do it when they change.
  if ([...now, other].some((one, i) => grid.children[i] !== one) || grid.children.length !== now.length + 1) {
    grid.replaceChildren(...now, other);
    loadPictures();
  }
  link.lastChild.textContent = entries.length || "";
  if (sort === "screws") for (const { state, screw } of commonScrews) {
    const added = entries.some((one) => one.diameter === screw.diameter && one.length === screw.length), does = `add ${screw.diameter} ${screw.length}`;
    state.replaceChildren(make("div", { className: "row" }, make("button", {
      disabled: added, ariaBusy: String(changing.has(does)), ariaLabel: `Add ${exact(screw.diameter)} by ${exact(screw.length)} mm screws`, "data-does": does,
      onclick: async () => { await changeLater(does, "add_screws", screw); showNew("screws", screw); },
    }, added ? "✓ Added" : "+ Add")));
  }
}
/** Go to something that was just added, ready to say how many there are. */
function showNew(sort, sizes) {
  const entry = suppliesOf(sort).findLast((one) => Object.entries(sizes).every(([name, value]) => one[name] === value));
  const box = $(`${sort}-box`), found = entry && box.querySelector(`[data-name="${CSS.escape(entry.name)}"]`);
  if (!found) return;
  found.scrollIntoView({ behavior: "smooth", block: "center" });
  const count = found.querySelector("input");
  count.focus({ preventScroll: true });
  count.select();
}
$("choose-wood").addEventListener("click", () => openPicker("wood", layOutWood));
$("choose-screws").addEventListener("click", () => openPicker("screws", layOutScrews));

// Asking whether to add what a design needs.

let asksShown = "";
function showAsks() {
  const box = $("asks"), [ask] = view.asks, wait = ready && busy();
  // A sketch may be about to replace the design, so don't ask about wood that it may not need.
  const sketching = view.ideas.length > 0;
  const now = JSON.stringify([view.asks, wait, sketching]);
  if (now === asksShown) return; // Keep anything that is being typed.
  asksShown = now;
  box.hidden = !ask || wait || sketching; // The design may still change while the helper is working.
  if (box.hidden) { box.replaceChildren(); return; }
  const { kind, what, entry, text } = ask, more = view.asks.length - 1;
  const have = make("input", { type: "number", min: 0, step: 1, value: 0 });
  const picture = kind === "tool" ? toolPicture(ask.tools[0]) : pictureOf(entry);
  const add = () => {
    const count = have.valueAsNumber || 0;
    return kind === "wood" ? act("add_material", { ...entry, have: count }) : act("add_screws", { length: entry.length, diameter: entry.diameter, have: count });
  };
  box.replaceChildren(make("div", { className: "ask" },
    make("img", { src: picture, alt: "", width: 132, height: 88 }),
    make("h3", {}, kind === "tool" ? "Do you have this?" : "Add this to your workshop?"),
    make("p", {}, text),
    kind === "tool" ? null : make("label", { className: "field" }, make("span", {}, "How many do you have? Leave it at 0 if you'll buy them."), have),
    make("div", { className: "row" },
      ...(kind === "tool"
        ? ask.tools.map((one) => haveTool(one, "main"))
        : [make("button", { className: "main", onclick: add }, "Add it")]),
      make("button", { onclick: () => sayNo(what) }, "No, use something else")),
    more ? make("p", { className: "tips" }, `Then ${more} more thing${more > 1 ? "s" : ""} to ask about.`) : null,
  ));
}

async function sayNo(what) {
  if (!await act("say_no", { what })) return;
  if (ready && !busy()) ask(`I can't get this: ${what}. Change the design to use something else.`, true);
  else say("helper", "OK. If you use another AI app, ask it to change the design to use something else.");
}

// Tabs. The chat stays beside both.

const spots = { design: { camera, chosen: null, framed: false }, workshop: { camera: new Camera(), chosen: null, framed: false } };
let shown = "design";
/** Fit the view to its window, once it is on show. */
function frame() {
  const spot = spots[tab()];
  if (!sketch || spot.framed) return;
  spot.framed = true;
  const size = canvas.getBoundingClientRect();
  [camera.width, camera.height] = [size.width, size.height];
  look("corner");
}
function showTab() {
  if (shown !== tab()) { // Each tab keeps its own view, and what was chosen in it.
    spots[shown].chosen = chosen;
    shown = tab();
    ({ camera, chosen } = spots[shown]);
    hover = drag = null;
  }
  for (const part of document.querySelectorAll("[data-tab]")) part.hidden = part.dataset.tab !== tab();
  for (const link of document.querySelectorAll(".tabs a")) {
    if (link.hash === `#${tab()}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  $("space-title").textContent = inShop() ? "Your workshop" : "Your space";
  canvas.setAttribute("aria-label", `A sketch of ${inShop() ? "your workshop" : "your room and design"}. Everything in it can also be changed with the buttons and boxes beside it.`);
  showItems();
  keepChosen();
  showDetails();
  showThings();
  frame();
  redraw();
  loadPictures();
}
addEventListener("hashchange", showTab);

// Loading and saving designs.

let designsShown = "";
function openDesigns() {
  designsShown = "";
  $("designs-box").showModal();
  showDesigns();
}
/** Close the box and look at the design, if it was loaded. */
async function loadWith(name, args) {
  if (!await act(name, args)) return false;
  $("designs-box").close();
  choose({ type: "wood" });
  look("corner");
  return true;
}
function designCard({ key, name, look: looks, personal }) {
  const { card: whole, state } = card(name, `/api/design-picture?key=${encodeURIComponent(key)}&look=${looks}`, "");
  whole.classList.add("owned"); // Dotted cards are for things that they don't have.
  let sure = false; // Deleting can't be undone, so it takes two presses.
  state.append(make("div", { className: "row" },
    make("button", { className: "main", ariaLabel: `Load ${name}`, onclick: () => loadWith("load_design", { key }) }, "Load"),
    personal ? make("button", { className: "plain", ariaLabel: `Delete ${name}`, onclick: ({ target }) => {
      if (sure) { act("delete_saved", { key }); return; }
      sure = true;
      target.textContent = target.ariaLabel = `Delete for good?`;
    } }, "Delete") : null));
  return whole;
}
function measuredCard({ key, name, about, look: looks }) {
  const { card: whole, state } = card(name, `/api/design-picture?key=${encodeURIComponent(key)}&look=${looks}`, about);
  whole.classList.add("owned");
  state.append(make("div", { className: "row" }, make("button", { className: "main", ariaLabel: `Choose a size for ${name}`, onclick: async () => {
    if (!await loadWith("load_design", { key })) return;
    lookAtSizes();
    $("details").querySelector("input")?.select(); // Ready to type how big it is.
  } }, "Choose a size")));
  return whole;
}
function showDesigns() {
  const now = JSON.stringify(view.designs);
  if (now === designsShown) return; // So that pictures don't flicker.
  designsShown = now;
  const section = (title, about, ...cards) => make("section", { ariaLabel: title }, make("h3", {}, title), make("p", { className: "tips" }, about), make("div", { className: "tools" }, ...cards));
  const mine = view.designs.filter((one) => one.personal);
  const personal = section("Personal designs", `${mine.length ? "" : "Nothing yet. “Save design” adds the one you are working on. "}Kept only on your computer, in ${view.personal_folder}`, ...mine.map(designCard),
    make("button", { className: "tool other", onclick: () => $("design-file").click() }, make("b", {}, "From a file…"), make("span", {}, "Such as one that someone sent you.")));
  const measured = section("Made to measure", "Choose how big it is, and WoodTorch works out the rest.", ...view.made_to_measure.map(measuredCard));
  const examples = section("Example designs", "Load one as it is, then change its sizes to suit you.", ...view.designs.filter((one) => !one.personal).map(designCard));
  $("designs-box").querySelector(".list").replaceChildren(...(view.made_to_measure.length ? [measured] : []), ...(mine.length ? [personal, examples] : [examples, personal]));
  loadPictures();
}
for (const id of ["load-design", "load-first"]) $(id).addEventListener("click", openDesigns);
$("designs-close").addEventListener("click", () => $("designs-box").close());
$("design-file").addEventListener("change", async ({ target }) => {
  const [file] = target.files;
  if (!file) return;
  const text = await file.text();
  target.value = ""; // So that the same file can be opened again.
  loadWith("open_design", { text });
});

/** Say when saving would replace something. */
const replaces = () => view.designs.some((one) => one.personal && one.name === $("save-name").value.trim());
const nameSave = () => { $("save-keep").textContent = replaces() ? "Replace the saved one" : "Save"; $("save-problem").hidden = true; };
$("save-name").addEventListener("input", nameSave);
$("save-design").addEventListener("click", () => {
  $("save-name").value = view.design.name.slice(0, 40);
  nameSave();
  $("save-box").showModal();
  $("save-name").select();
});
$("save-cancel").addEventListener("click", () => $("save-box").close());
$("save-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    show(await send("/api/do", { name: "keep_design", arguments: { name: $("save-name").value, replace: replaces() } }));
    $("save-box").close();
    $("save-design").textContent = "Saved ✓";
    setTimeout(() => { $("save-design").textContent = "Save design"; }, 2500);
  } catch (error) {
    $("save-problem").textContent = error instanceof TypeError ? "Can't reach WoodTorch. Is it still running?" : error.message;
    $("save-problem").hidden = false;
  }
});
$("save-file").addEventListener("click", () => {
  const name = view.design.name.replace(/[^\p{L}\p{N}]+/gu, "-").replace(/^-|-$/g, "").toLowerCase();
  make("a", { href: "/api/design", download: `${name || "design"}.json` }).click();
  $("save-box").close();
});

// Describing wood of any size.

let woodNamed = false; // Whether the person has typed a name of their own.
/** Suggest a name such as "1x2, 1.8 m", as supplies/wood_name.py does. */
function nameWood() {
  const [thickness, width, long] = ["thickness", "width", "length"].map((size) => $(`wood-${size}`).valueAsNumber), kind = $("wood-kind").value;
  if (woodNamed) return;
  const common = view.common_wood.find((w) => Math.abs(w.thickness - thickness) <= 0.5 && Math.abs(w.width - width) <= 0.5);
  $("wood-name").value = thickness && width && long
    ? `${kind === "pine" ? "" : `${kind} `}${common?.name ?? `${+width.toFixed(2)} x ${+thickness.toFixed(2)}`}, ${+(long / 1000).toFixed(2)} m` : "";
}
function describeWood(common) {
  woodFor = null;
  $("wood-form").reset();
  $("new-wood-title").textContent = common?.name ? `Add ${common.name}` : "Add wood";
  $("wood-kind").replaceChildren(...view.woods.map((w) => make("option", { value: w }, words(w))));
  $("wood-thickness").value = common?.thickness ?? "";
  $("wood-width").value = common?.width ?? "";
  $("wood-length").value = common?.length ?? 1800;
  $("wood-problem").hidden = true;
  woodNamed = false;
  nameWood();
  $("new-wood-box").showModal();
  $(common ? "wood-length" : "wood-thickness").select();
}
for (const id of ["wood-thickness", "wood-width", "wood-length", "wood-kind"]) $(id).addEventListener("input", nameWood);
$("wood-name").addEventListener("input", () => { woodNamed = $("wood-name").value !== ""; });
function describeScrews() {
  $("screws-form").reset();
  $("screws-problem").hidden = true;
  $("new-screws-box").showModal();
}

/** Send a form that adds some wood or screws, and show its new card. */
async function addSupplies(event, sort, action, numbers, args) {
  event.preventDefault();
  const problem = $(`${sort}-problem`), save = $(`${sort}-save`);
  save.disabled = true;
  problem.hidden = true;
  try {
    for (const size of numbers) {
      args[size] = $(`${sort}-${size}`).valueAsNumber;
      if (!Number.isFinite(args[size])) throw new Error("Fill in every number.");
    }
    if (args.name === "") throw new Error("Give this wood a name, so that you know what to ask for.");
    await lastChange;
    show(await send("/api/do", { name: action, arguments: args }));
    $(`new-${sort}-box`).close();
    showNew(sort, sort === "wood" ? { name: args.name } : { length: args.length, diameter: args.diameter });
    if (sort === "wood" && woodFor) useWood(woodFor, args);
  } catch (error) {
    problem.textContent = error.message;
    problem.hidden = false;
  } finally {
    save.disabled = false;
  }
}
$("wood-form").addEventListener("submit", (event) => addSupplies(event, "wood", "add_material", ["thickness", "width", "length", "have"],
  { name: $("wood-name").value.trim(), wood: $("wood-kind").value }));
$("screws-form").addEventListener("submit", (event) => addSupplies(event, "screws", "add_screws", ["diameter", "length", "have"], {}));
for (const sort of ["wood", "screws"]) $(`${sort}-cancel`).addEventListener("click", () => $(`new-${sort}-box`).close());

// Adding someone's own version of a tool.

let describing = null; // The kind of tool.
function describeTool(name) {
  const kind = view.kinds.find((k) => k.name === name), owned = !view.not_owned.includes(name);
  describing = kind;
  $("tool-form").reset();
  $("tool-problem").hidden = true;
  $("tool-box-title").textContent = `Your own ${name}`;
  $("tool-preview").src = toolPicture(name);
  $("tool-use").textContent = kind.use;
  $("tool-name").placeholder = owned ? "My other one" : words(kind.name);
  $("tool-sizes").replaceChildren(...kind.sizes.map((size) => make("label", { className: "field" },
    make("span", {}, size.text), make("input", { type: "number", min: 0, step: "any", value: size.usual, name: size.name }), make("i", {}, "mm"))));
  $("tool-box").showModal();
}
$("tool-cancel").addEventListener("click", () => $("tool-box").close());
$("tool-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const problem = $("tool-problem"), file = $("tool-model").files[0], save = $("tool-save");
  save.disabled = true;
  problem.hidden = true;
  try {
    const { name: kind, several } = describing, name = $("tool-name").value.trim() || kind;
    if (name === kind && !several && !view.not_owned.includes(kind)) throw new Error(`You already have ${some(kind)} ${kind}. Give this one a name of its own.`);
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
    const before = new Set(view.workshop.items.map((item) => item.name));
    show(await send("/api/do", { name: "add_tool", arguments: args }));
    $("tool-box").close();
    const added = view.workshop.items.find((item) => item.group === "kept" && !before.has(item.name));
    if (added) choose({ type: "kept", name: added.name });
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
  showAsks();
  if (!ready) {
    say("helper", "This chat needs Claude Code, which isn't on this computer or is turned off. Install it, then start the Studio again.\n\nYou can still set up your room and your workshop. Or use another AI app that works with MCP. Type to it in its own window, and its designs will appear here. Give it this address:").append(make("br"), make("code", {}, chat.mcp));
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
  showAsks();
  showDesignButtons();
  say("you", message);
  const doing = say("doing", "Thinking…");
  let bubble = null;
  try {
    const selected = !inShop() && chosen && chosen.type !== "room" ? chosen.part || chosen.name || view.design?.name : undefined;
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
    showAsks();
    showDesignButtons();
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
  const { room } = area();
  const ok = kind === "alcove"
    ? await actHere("add_space", { wall: "back", width: Math.min(700, room.width), height: Math.min(900, room.height), depth: round(room.wall * 0.7, 10) || room.wall })
    : await actHere("add_shape", { ...START[kind](room), ...(kind === "cylinder" ? { name: freeName("Pipe") } : kind === "slope" ? { name: freeName("Sloping ceiling") } : {}) });
  if (!ok) return;
  const list = kind === "alcove" ? area().spaces : area().shapes;
  choose({ type: kind === "alcove" ? "space" : "shape", name: list.at(-1).name });
});
function freeName(name) {
  const taken = new Set([...area().shapes, ...area().spaces].map((t) => t.name));
  let next = name;
  for (let i = 2; taken.has(next); i++) next = `${name} ${i}`;
  return next;
}
$("room").addEventListener("click", () => choose({ type: "room" }));
$("idea-make").addEventListener("click", () => pick(trying));
$("ideas-away").addEventListener("click", () => act("clear_ideas"));
$("undo").addEventListener("click", () => act("undo"));
$("redo").addEventListener("click", () => act("redo"));
$("only-theirs").addEventListener("change", ({ target }) => act("use_only_theirs", { on: target.checked }));
$("start-again").addEventListener("click", async () => { if (await act("start_again")) look("corner"); });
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
  if (event.key === "Escape" && !document.querySelector("dialog[open]")) choose(null);
  if (typing) return;
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") { event.preventDefault(); act(event.shiftKey ? "redo" : "undo"); }
  if (event.key === "Delete" && ["shape", "space"].includes(chosen?.type)) actHere("remove_thing", { name: chosen.name });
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
  try {
    sketch = new Sketch(canvas);
    sketch.changed = redraw;
  } catch (error) { tell(error.message); clearTimeout(messageTimer); }
  show(await send("/api/view"));
  showTab();
  new ResizeObserver(redraw).observe(canvas);
  await startChat();
  watch();
}
start();
