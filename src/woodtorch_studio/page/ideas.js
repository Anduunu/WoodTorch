// Draws rough ideas stroke by stroke, like someone sketching while they talk.

import { add, cross, dot, unit } from "./pencil.js";

const STROKE = 45, LONGEST = 2200; // Milliseconds between strokes, and for a whole idea.
// The corners around each side of a box. scene.py gives corners in the order x, then y, then z.
const SIDES = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];

export const ideaPoints = (idea) => [...idea.boxes, ...idea.lines].flat();

/** Always the same for the same number, so that lines keep still while the view turns. */
const random = (seed) => { const v = Math.sin(seed * 127.1 + 11.7) * 43758.5453; return (v - Math.floor(v)) * 2 - 1; };

/** The edges of a box that can be seen from somewhere. Rough sketches leave out the rest. */
function edges(box, towards) {
  const middle = box.reduce((sum, p) => add(sum, p, 1 / 8), [0, 0, 0]), found = new Map();
  for (const side of SIDES) {
    const [a, b, , d] = side.map((i) => box[i]);
    let out = unit(cross(add(b, a, -1), add(d, a, -1)));
    if (dot(out, add(a, middle, -1)) < 0) out = out.map((v) => -v);
    if (dot(out, towards) < 0.01) continue;
    side.forEach((i, k) => {
      const ends = [i, side[(k + 1) % 4]].sort();
      found.set(ends.join(), ends.map((e) => box[e]));
    });
  }
  return [...found.values()];
}

/** Add an idea to an SVG. ``started`` is when drawing it began, so redrawing carries on from there. */
export function drawIdea(svg, idea, camera, started, width) {
  const strokes = [
    ...idea.boxes.flatMap((box, i) => edges(box, camera.towards).map((ends, k) => [ends, i * 40 + k])),
    ...idea.lines.map((ends, i) => [ends, 5000 + i]),
  ];
  const wait = Math.min(STROKE, LONGEST / strokes.length), since = performance.now() - started;
  strokes.forEach(([ends, seed], index) => {
    const [a, b] = ends.map((p) => camera.flatten(p)), long = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (long < 1) return;
    const along = [(b[0] - a[0]) / long, (b[1] - a[1]) / long], over = Math.min(6, long * 0.05), bend = Math.min(3, long * 0.02);
    // Go over every line twice, a little differently, and past its ends.
    for (const pass of [0, 1]) {
      const r = (n) => random(seed * 13 + pass * 7 + n);
      const [p, q] = [[a, -1, 1], [b, 1, 2]].map(([end, way, n]) => [0, 1].map((i) =>
        end[i] + along[i] * way * over * (0.6 + 0.4 * r(n)) + r(n * 4 + i) * bend * 0.5));
      const m = [(p[0] + q[0]) / 2 - along[1] * bend * 2 * r(3), (p[1] + q[1]) / 2 + along[0] * bend * 2 * r(3)];
      const path = document.createElementNS("http://www.w3.org/2000/svg", "path"), fixed = (v) => v.map((n) => n.toFixed(1)).join(" ");
      for (const [name, value] of Object.entries({
        class: "stroke", pathLength: 1, d: `M${fixed(p)}Q${fixed(m)} ${fixed(q)}`, "stroke-width": pass ? width * 0.7 : width, opacity: pass ? 0.55 : 0.9,
      })) path.setAttribute(name, value);
      const delay = (index + pass * 0.5) * wait - since;
      if (delay < -400) path.style.animation = "none";
      else path.style.animationDelay = `${delay}ms`;
      svg.append(path);
    }
  });
}
