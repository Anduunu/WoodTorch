// Draws the room as a pencil sketch, on the graphics card so that it can be turned live.
// It copies the style of woodtorch/render ("Andy's Pencil"), so keep the two alike.

const PAPER = [0.98, 0.965, 0.925], WHITE = [1.0, 0.992, 0.973];
const WOOD = [0.84, 0.69, 0.5], WOOD_END = [0.73, 0.56, 0.38]; // BRIGHT in guides/colours.py.
const LIGHT = [-0.75, -0.3, 0.8];
const TONES = { floor: [0.955, 0.935, 0.89], wall: [1, 1, 1], shape: [0.975, 0.965, 0.945] };
const DEEP = 40000; // How far the view reaches, in mm.
const SHADOW_SIZE = 2048;

// Small vector helpers. Points are arrays of three numbers.
export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const add = (a, b, by = 1) => [a[0] + b[0] * by, a[1] + b[1] * by, a[2] + b[2] * by];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const unit = (a) => { const n = Math.hypot(...a) || 1; return a.map((v) => v / n); };

/** A view with no perspective, like Camera in render/camera.py. */
export class Camera {
  constructor() {
    this.home();
    this.target = [0, 0, 0];
    this.scale = 0.2; // Page pixels for each mm.
    this.width = this.height = 1;
  }
  home() { this.look(-0.7, -1.0, 0.85); }
  look(x, y, z) {
    this.yaw = Math.atan2(y, x);
    this.tilt = Math.atan2(z, Math.hypot(x, y));
  }
  get towards() {
    const c = Math.cos(this.tilt);
    return [c * Math.cos(this.yaw), c * Math.sin(this.yaw), Math.sin(this.tilt)];
  }
  get right() { return [-Math.sin(this.yaw), Math.cos(this.yaw), 0]; }
  get up() { return cross(this.towards, this.right); }
  /** Where a point is on the page. */
  flatten(point) {
    const p = add(point, this.target, -1);
    return [this.width / 2 + dot(p, this.right) * this.scale, this.height / 2 - dot(p, this.up) * this.scale];
  }
  /** Fill the page with some points, leaving margins around them. */
  frame(points, { left, right, top, bottom }) {
    const xs = points.map((p) => dot(p, this.right)), ys = points.map((p) => dot(p, this.up));
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    this.scale = Math.min(
      Math.max(50, this.width - left - right) / Math.max(x1 - x0, 100),
      Math.max(50, this.height - top - bottom) / Math.max(y1 - y0, 100),
    );
    const depth = points.reduce((sum, p) => sum + dot(p, this.towards), 0) / points.length;
    const x = (x0 + x1) / 2 - (left - right) / 2 / this.scale, y = (y0 + y1) / 2 - (bottom - top) / 2 / this.scale;
    this.target = add(add(this.right.map((v) => v * x), this.up, y), this.towards, depth);
  }
}

const SCENE_VERTEX = `#version 300 es
precision highp float;
in vec3 position; in vec3 normal; in vec3 colour; in float owner;
uniform vec3 right, up, towards, target; uniform vec2 stretch;
uniform mat3 change, changeNormal; uniform vec3 shift;
uniform vec3 corner; uniform mat3 board;
out vec3 world; out vec3 onBoard; flat out vec3 facing; flat out vec3 paint; flat out float pick;
void main() {
  world = change * position + shift;
  vec3 p = world - target;
  gl_Position = vec4(dot(p, right) * stretch.x, dot(p, up) * stretch.y, -dot(p, towards) / ${DEEP.toFixed(1)}, 1.0);
  facing = normalize(changeNormal * normal); paint = colour; pick = owner;
  onBoard = (position - corner) * board;
}`;

const SCENE_FRAGMENT = `#version 300 es
precision highp float;
in vec3 world; in vec3 onBoard; flat in vec3 facing; flat in vec3 paint; flat in float pick;
uniform float item; uniform bool wood, toBuy; uniform vec3 size; uniform vec3 towards; uniform float clash, fade;
layout(location = 0) out vec4 colour; layout(location = 1) out vec4 surface; layout(location = 2) out vec4 place;

// How dark the grain is, as in render/painting/_grain.py.
float grain(vec3 p) {
  float seed = size.x * 0.013 + size.y * 0.07;
  float middle = size.y * (0.5 + 0.3 * sin(seed));
  float bend = 9.0 * sin(p.x / 170.0 + seed) + 4.0 * sin(p.x / 61.0 + 2.0 * seed);
  float across = p.y - middle - bend;
  float rings = length(vec2(across, p.z + 28.0));
  float lines = pow(0.5 + 0.5 * sin(rings * 0.42 + 1.2 * sin(p.x / 240.0 + seed)), 9.0);
  float fade = 0.6 + 0.4 * sin(p.x / 95.0 + rings * 0.13 + seed);
  float steep = pow(min(abs(across) / rings * 2.2, 1.0), 2.0);
  return lines * fade * (abs(p.z - size.z) < 0.5 ? steep : 1.0);
}
void main() {
  vec3 n = dot(facing, towards) < 0.0 ? -facing : facing;
  vec3 tinted = mix(paint, vec3(0.90, 0.30, 0.22), clash);
  tinted = mix(tinted, vec3(${WHITE}), toBuy ? 0.8 : fade);
  colour = vec4(tinted, wood && !toBuy ? grain(onBoard) * (1.0 - fade) : 0.0);
  surface = vec4(n, pick * 4.0 + (toBuy ? 2.0 : wood ? 1.0 : 0.0));
  place = vec4(world, item);
}`;

const PAGE_VERTEX = `#version 300 es
void main() { gl_Position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0); }`;

// Finds edges: red is every line, and green is the outline of what is selected. Things that
// aren't owned yet have dashed lines, which are measured along the thing so that they stay still.
const LINES_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D surfaces, places; uniform int thin, thick; uniform float pixel, dash, chosen, chosenPick;
uniform vec3 towards;
out vec4 found;
bool isChosen(vec4 surface, vec4 place) {
  return chosen > 0.5 && place.w == chosen && (chosenPick < 0.5 || floor(surface.w / 4.0) == chosenPick);
}
bool drawn(vec4 s, vec4 p, vec4 s2, vec4 p2) {
  bool nearer = p2.w < 0.5 || (p.w > 0.5 && dot(p.xyz - p2.xyz, towards) >= 0.0);
  vec4 surface = nearer ? s : s2, place = nearer ? p : p2;
  return mod(floor(surface.w / 2.0), 2.0) < 0.5 || fract(dot(place.xyz, vec3(1.0)) / dash) < 0.55;
}
void main() {
  ivec2 here = ivec2(gl_FragCoord.xy), last = textureSize(places, 0) - 1;
  vec4 s = texelFetch(surfaces, here, 0), p = texelFetch(places, here, 0);
  bool mine = isChosen(s, p);
  float line = 0.0, red = 0.0;
  for (int i = 0; i < 16; i++) {
    ivec2 way = ivec2[8](ivec2(1,0), ivec2(-1,0), ivec2(0,1), ivec2(0,-1), ivec2(1,1), ivec2(-1,1), ivec2(1,-1), ivec2(-1,-1))[i % 8];
    bool wide = i > 7;
    ivec2 there = clamp(here + way * (wide ? thick : thin), ivec2(0), last);
    vec4 s2 = texelFetch(surfaces, there, 0), p2 = texelFetch(places, there, 0);
    bool edge = false;
    if (p.w != p2.w) edge = true;
    else if (!wide && p.w > 0.5) {
      float same = dot(s.xyz, s2.xyz);
      // A crease, or a step between two surfaces that face the same way.
      edge = same < 0.9 || abs(dot(s.xyz, p.xyz - p2.xyz)) > 1.5 * pixel + 0.2 || floor(s.w / 4.0) != floor(s2.w / 4.0);
    }
    if (edge && drawn(s, p, s2, p2)) line = 1.0;
    if (mine != isChosen(s2, p2)) red = 1.0;
  }
  found = vec4(line, red, 0.0, 1.0);
}`;

const SHADOW_VERTEX = `#version 300 es
precision highp float;
in vec3 position; uniform mat3 change; uniform vec3 shift;
uniform vec3 sunRight, sunUp, sun; uniform vec4 sunFrame;
void main() {
  vec3 p = change * position + shift;
  gl_Position = vec4((vec2(dot(p, sunRight), dot(p, sunUp)) - sunFrame.xy) * sunFrame.zw, -dot(p, sun) / ${DEEP.toFixed(1)}, 1.0);
}`;
const SHADOW_FRAGMENT = `#version 300 es
precision highp float;
void main() {}`;

const PENCIL_FRAGMENT = `#version 300 es
precision highp float;
uniform sampler2D colours, surfaces, places, lines; uniform highp sampler2D shadows;
uniform vec2 page; uniform float dots; // Page size, and screen dots for each page pixel.
uniform vec3 sunRight, sunUp, sun; uniform vec4 sunFrame;
out vec4 result;
const vec3 PAPER = vec3(${PAPER}), WHITE = vec3(${WHITE});
const vec3 GRAPHITE = vec3(0.20, 0.19, 0.18), HATCHING = vec3(0.42, 0.38, 0.36), RED = vec3(0.83, 0.19, 0.12);

float random(vec2 p, float seed) {
  vec3 q = fract(vec3(p.xyx + seed * 17.13) * 0.1031);
  q += dot(q, q.yzx + 33.33);
  return fract((q.x + q.y) * q.z);
}
// Smooth random values, mostly from -1 to 1, with blobs of a given size.
float noise(vec2 p, float size, float seed) {
  p /= size;
  vec2 cell = floor(p), f = fract(p);
  float low = mix(random(cell, seed), random(cell + vec2(1, 0), seed), f.x);
  float high = mix(random(cell + vec2(0, 1), seed), random(cell + vec2(1, 1), seed), f.x);
  return (mix(low, high, f.y) - 0.5) * 3.4;
}
float hatch(vec2 p, float angle) {
  const float spacing = 3.0;
  float across = p.x * cos(angle) + p.y * sin(angle) + noise(p, spacing * 12.0, 1.0);
  float strokes = clamp(sin(across * 6.28318 / spacing) * 1.6 + 0.2, 0.0, 1.0);
  return strokes * clamp(0.85 + 0.25 * noise(p, 3.0, 2.0), 0.0, 1.0);
}
float inShadow(vec3 point, vec3 normal) {
  if (dot(normal, sun) < 0.05) return 0.0;
  point += normal * 4.0;
  vec2 at = (vec2(dot(point, sunRight), dot(point, sunUp)) - sunFrame.xy) * sunFrame.zw * 0.5 + 0.5;
  float depth = -dot(point, sun) / ${DEEP.toFixed(1)} * 0.5 + 0.5, total = 0.0;
  for (int i = 0; i < 4; i++) {
    vec2 off = (vec2(i % 2, i / 2) - 0.5) / ${SHADOW_SIZE.toFixed(1)};
    total += depth - texture(shadows, at + off).r > 6.0 / ${DEEP.toFixed(1)} * 0.5 ? 0.25 : 0.0;
  }
  return total;
}
void main() {
  vec2 p = vec2(gl_FragCoord.x, page.y * dots - gl_FragCoord.y) / dots, at = gl_FragCoord.xy / (page * dots);
  vec4 colour = texture(colours, at), surface = texture(surfaces, at), place = texture(places, at);
  vec3 picture = colour.rgb;
  if (place.w > 0.5 && mod(floor(surface.w / 2.0), 2.0) < 0.5) {
    float shade = min(0.55 * (1.0 - max(dot(surface.xyz, sun), 0.0)) + 0.75 * inShadow(place.xyz, surface.xyz), 1.0);
    if (mod(surface.w, 2.0) > 0.5) {
      // Coloured pencil skips over the roughness of the paper.
      float tooth = 1.0 - clamp(0.17 + 0.13 * noise(p, 1.6, 3.0), 0.0, 1.0);
      picture = mix(WHITE, picture * (1.0 - colour.a * vec3(0.26, 0.32, 0.38)), tooth);
    }
    picture = mix(picture, HATCHING, hatch(p, 0.9) * max(shade - 0.3, 0.0) * 0.6);
    picture = mix(picture, HATCHING, hatch(p, 2.3) * max(shade - 0.72, 0.0));
  }
  // Go over every line twice, as people do. The first pass is exactly on the edge.
  vec2 wobble = vec2(noise(p, 38.0, 5.0), noise(p, 38.0, 6.0)) * 0.6 / page;
  vec2 first = texture(lines, at).rg, second = texture(lines, at + wobble).rg;
  vec2 strength = 0.62 * first + 0.5 * second * (1.0 - 0.62 * first);
  float pressure = clamp(0.92 + 0.16 * noise(p, 2.5, 4.0), 0.0, 1.0);
  picture = mix(picture, GRAPHITE, strength.r * pressure);
  picture = mix(picture, RED, min(strength.g * 1.3, 1.0));
  result = vec4(picture, 1.0);
}`;

const NO_CHANGE = { linear: [1, 0, 0, 0, 1, 0, 0, 0, 1], normal: [1, 0, 0, 0, 1, 0, 0, 0, 1], shift: [0, 0, 0] };
const QUADS = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [3, 7, 6, 2], [0, 4, 7, 3], [1, 2, 6, 5]];

export class Sketch {
  /** Throws an Error, in plain English, if this browser can't draw. */
  constructor(canvas) {
    const gl = canvas.getContext("webgl2", { antialias: false, alpha: false, preserveDrawingBuffer: true });
    if (!gl || !gl.getExtension("EXT_color_buffer_float"))
      throw new Error("This browser can't draw in 3D. Try an up-to-date Chrome, Edge or Firefox.");
    this.canvas = canvas;
    this.gl = gl;
    this.items = [];
    this.given = [];
    this.models = new Map(); // Meshes that have been fetched, by their look. null while on its way.
    this.changed = () => {}; // Called when something more has arrived to draw.
    this.fadeWood = false; // While a rough idea is sketched over it.
    this.programs = {
      scene: this._program(SCENE_VERTEX, SCENE_FRAGMENT), shadow: this._program(SHADOW_VERTEX, SHADOW_FRAGMENT),
      lines: this._program(PAGE_VERTEX, LINES_FRAGMENT), pencil: this._program(PAGE_VERTEX, PENCIL_FRAGMENT),
    };
    this.empty = gl.createVertexArray();
    this.shadowMap = this._texture(gl.DEPTH_COMPONENT24, SHADOW_SIZE, SHADOW_SIZE);
    this.shadowBuffer = this._buffer([], this.shadowMap);
    this.size = "";
  }

  _program(vertex, fragment) {
    const { gl } = this, program = gl.createProgram();
    for (const [kind, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
      const shader = gl.createShader(kind);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
    }
    ["position", "normal", "colour", "owner"].forEach((name, i) => gl.bindAttribLocation(program, i, name));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    const places = {}, count = gl.getProgramParameter(program, gl.ACTIVE_UNIFORMS);
    for (let i = 0; i < count; i++) {
      const { name } = gl.getActiveUniform(program, i);
      places[name] = gl.getUniformLocation(program, name);
    }
    return { program, places };
  }

  _texture(format, width, height, smooth = false) {
    const { gl } = this, texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, format, width, height);
    for (const side of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER])
      gl.texParameteri(gl.TEXTURE_2D, side, smooth ? gl.LINEAR : gl.NEAREST);
    for (const way of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, way, gl.CLAMP_TO_EDGE);
    return texture;
  }

  _buffer(textures, depth) {
    const { gl } = this, buffer = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, buffer);
    textures.forEach((t, i) => gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0));
    if (depth) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, depth, 0);
    gl.drawBuffers(textures.length ? textures.map((_, i) => gl.COLOR_ATTACHMENT0 + i) : [gl.NONE]);
    return buffer;
  }

  _resize(width, height) {
    const { gl } = this, dots = window.devicePixelRatio || 1;
    if (this.size === `${width} ${height} ${dots}`) return;
    this.size = `${width} ${height} ${dots}`;
    this.canvas.width = Math.round(width * dots);
    this.canvas.height = Math.round(height * dots);
    // Lines are drawn larger, then shrunk, to smooth them.
    this.zoom = Math.max(1, Math.min(Math.max(2, dots), Math.sqrt(9e6 / (width * height))));
    const [w, h] = [Math.round(width * this.zoom), Math.round(height * this.zoom)];
    for (const texture of Object.values(this.layers || {})) gl.deleteTexture(texture);
    for (const buffer of [this.sceneBuffer, this.lineBuffer]) if (buffer) gl.deleteFramebuffer(buffer);
    this.layers = {
      colours: this._texture(gl.RGBA8, w, h, true), surfaces: this._texture(gl.RGBA32F, w, h),
      places: this._texture(gl.RGBA32F, w, h), lines: this._texture(gl.RGBA8, w, h, true),
      depth: this._texture(gl.DEPTH_COMPONENT24, w, h),
    };
    const { colours, surfaces, places, lines, depth } = this.layers;
    this.sceneBuffer = this._buffer([colours, surfaces, places], depth);
    this.lineBuffer = this._buffer([lines]);
    this.layerSize = [w, h];
  }

  /** Replace everything in the scene with items from the Studio's view. */
  setItems(items) {
    const { gl } = this;
    for (const item of this.items) {
      if (item.shared) continue;
      gl.deleteVertexArray(item.shape);
      item.data.forEach((b) => gl.deleteBuffer(b));
    }
    this.given = items;
    this.items = items.flatMap((item, index) => this._items(item, index + 1));
  }

  /** What to draw for one thing. A bundle of boards is several, which share a number. */
  _items(item, number) {
    if (item.group !== "kept") return [this._item(item, number)];
    const more = { place: placed(...item.spot), toBuy: item.to_buy };
    if (!item.mesh) return item.boards.map((corners, i) => Object.assign(this._item({ ...item, corners }, number, i + 1), more));
    const model = this.models.get(item.mesh);
    if (model) return [{ name: item.name, group: item.group, number, shared: true, board: null, change: null, clash: false, ...model, ...more }];
    if (model === undefined) this._fetch(item.mesh);
    return [];
  }

  /** Fetch a mesh once. The server sends 11 numbers for each triangle: see scene/mesh_bytes.py. */
  async _fetch(look) {
    this.models.set(look, null);
    try {
      const response = await fetch(`/api/mesh?look=${encodeURIComponent(look)}`);
      if (!response.ok) throw new Error(response.statusText);
      const rows = new Float32Array(await response.arrayBuffer()), count = rows.length / 11;
      const points = new Float32Array(count * 9), colours = new Float32Array(count * 9), owners = new Float32Array(count * 3);
      const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
      for (let i = 0; i < count; i++) {
        for (let k = 0; k < 9; k++) {
          const v = rows[i * 11 + k], axis = k % 3;
          points[i * 9 + k] = v;
          colours[i * 9 + k] = WHITE[axis] * rows[i * 11 + 9];
          low[axis] = Math.min(low[axis], v);
          high[axis] = Math.max(high[axis], v);
        }
        owners.fill(rows[i * 11 + 10], i * 3, i * 3 + 3);
      }
      const ends = [low, high], corners = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => [ends[i & 1][0], ends[(i >> 1) & 1][1], ends[i >> 2][2]]);
      this.models.set(look, { ...this._shape(points, colours, owners), corners });
      this.setItems(this.given);
      this.changed();
    } catch { this.models.delete(look); } // It will be asked for again after the next change.
  }

  _item(item, number, body = 0) {
    const wood = Boolean(item.corners);
    let points = [], owners = [], colours = [], board = null;
    if (wood) {
      const c = item.corners;
      // Wood with a notch is several solids, which look like one.
      for (const solid of item.solids || [c]) QUADS.forEach((quad, face) => {
        for (const i of [0, 1, 2, 0, 2, 3]) {
          points.push(...solid[quad[i]]);
          owners.push(body);
          colours.push(...(face > 3 ? WOOD_END : WOOD));
        }
      });
      const along = unit(add(c[1], c[0], -1)), up = unit(add(c[5], c[1], -1)), across = cross(up, along);
      const local = c.map((p) => [along, across, up].map((axis) => dot(add(p, c[0], -1), axis)));
      board = { corner: c[0], axes: [...along, ...across, ...up], size: [0, 1, 2].map((i) => Math.max(...local.map((p) => p[i]))) };
    } else {
      points = item.triangles;
      item.owners.forEach((owner) => { for (let i = 0; i < 3; i++) owners.push(owner === "" ? 0 : Number(owner) + 1); });
      const tone = TONES[item.group];
      for (let i = 0; i < points.length / 3; i++) colours.push(...WHITE.map((v, k) => v * tone[k]));
    }
    const corners = [];
    for (let i = 0; i < points.length; i += 3) corners.push(points.slice(i, i + 3));
    return { name: item.name, group: item.group, number, ...this._shape(points, colours, owners), corners, board, place: null, change: null, clash: false };
  }

  /** Put triangles on the graphics card. */
  _shape(points, colours, owners) {
    const { gl } = this, normals = new Float32Array(points.length);
    for (let i = 0; i < points.length; i += 9) {
      const [a, b, c] = [0, 3, 6].map((o) => [points[i + o], points[i + o + 1], points[i + o + 2]]);
      const normal = unit(cross(add(b, a, -1), add(c, a, -1)));
      for (let k = 0; k < 9; k++) normals[i + k] = normal[k % 3];
    }
    const shape = gl.createVertexArray(), data = [];
    gl.bindVertexArray(shape);
    [[points, 3], [normals, 3], [colours, 3], [owners, 1]].forEach(([values, size], i) => {
      data.push(gl.createBuffer());
      gl.bindBuffer(gl.ARRAY_BUFFER, data[i]);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(values), gl.STATIC_DRAW);
      gl.enableVertexAttribArray(i);
      gl.vertexAttribPointer(i, size, gl.FLOAT, false, 0, 0);
    });
    return { shape, data, count: points.length / 3 };
  }

  find(name, group) { return this.items.find((item) => item.name === name && item.group === group); }

  /** Walls are left out when looking at them from behind. */
  _visible(item, towards) {
    if (item.name === "back wall" && item.group === "wall") return towards[1] < 0.02;
    if (item.name === "right wall" && item.group === "wall") return towards[0] < 0.02;
    return true;
  }

  _set(program, values) {
    const { gl } = this, { places } = this.programs[program];
    let unitNumber = 0;
    for (const [name, value] of Object.entries(values)) {
      const place = places[name];
      if (place === undefined) continue;
      if (value instanceof WebGLTexture) {
        gl.activeTexture(gl.TEXTURE0 + unitNumber);
        gl.bindTexture(gl.TEXTURE_2D, value);
        gl.uniform1i(place, unitNumber++);
      } else if (typeof value === "number") gl.uniform1f(place, value);
      else if (typeof value === "boolean") gl.uniform1i(place, value ? 1 : 0);
      else if (value.length === 9) gl.uniformMatrix3fv(place, false, value);
      else gl[`uniform${value.length}f`](place, ...value);
    }
  }

  /** ``chosen`` is what to outline in red: an item's name and group, or ``part`` of a wall. */
  draw(camera, chosen) {
    const { gl } = this;
    this._resize(camera.width, camera.height);
    if (!this.items.length) return;
    const { towards, right, up, scale } = camera, { layers } = this;
    const seen = this.items.filter((item) => this._visible(item, towards));

    // Frame the sun's view on everything that is in the scene.
    const sun = unit(LIGHT), sunRight = unit(cross([0, 0, 1], sun)), sunUp = cross(sun, sunRight);
    let [x0, x1, y0, y1] = [Infinity, -Infinity, Infinity, -Infinity];
    for (const item of this.items) {
      const change = item.change || item.place;
      for (const corner of item.corners) {
        const p = change ? moved(change, corner) : corner;
        const [x, y] = [dot(p, sunRight), dot(p, sunUp)];
        x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
      }
    }
    const light = { sun, sunRight, sunUp, sunFrame: [(x0 + x1) / 2, (y0 + y1) / 2, 1.98 / (x1 - x0), 1.98 / (y1 - y0)] };

    gl.enable(gl.DEPTH_TEST);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.shadowBuffer);
    gl.viewport(0, 0, SHADOW_SIZE, SHADOW_SIZE);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.programs.shadow.program);
    this._set("shadow", light);
    for (const item of seen) {
      if (item.toBuy) continue; // It isn't there yet.
      const change = item.change || item.place || NO_CHANGE;
      this._set("shadow", { change: change.linear, shift: change.shift });
      gl.bindVertexArray(item.shape);
      gl.drawArrays(gl.TRIANGLES, 0, item.count);
    }

    const [w, h] = this.layerSize;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneBuffer);
    gl.viewport(0, 0, w, h);
    gl.clearBufferfv(gl.COLOR, 0, [...PAPER, 0]);
    gl.clearBufferfv(gl.COLOR, 1, [0, 0, 0, 0]);
    gl.clearBufferfv(gl.COLOR, 2, [0, 0, 0, 0]);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.programs.scene.program);
    this._set("scene", { right, up, towards, target: camera.target, stretch: [2 * scale / camera.width, 2 * scale / camera.height] });
    for (const item of seen) {
      const change = item.change || item.place || NO_CHANGE, { board } = item;
      this._set("scene", {
        change: change.linear, changeNormal: change.normal, shift: change.shift, item: item.number,
        wood: Boolean(board), toBuy: Boolean(item.toBuy), clash: item.clash ? 0.55 : 0, fade: board && this.fadeWood ? 0.72 : 0,
        corner: board ? board.corner : [0, 0, 0], board: board ? board.axes : NO_CHANGE.linear, size: board ? board.size : [1, 1, 1],
      });
      gl.bindVertexArray(item.shape);
      gl.drawArrays(gl.TRIANGLES, 0, item.count);
    }

    gl.disable(gl.DEPTH_TEST);
    gl.bindVertexArray(this.empty);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.lineBuffer);
    gl.useProgram(this.programs.lines.program);
    const target = chosen && this.find(chosen.name, chosen.group);
    this._set("lines", {
      surfaces: layers.surfaces, places: layers.places, pixel: 1 / (scale * this.zoom), dash: 9 / scale, towards,
      chosen: target ? target.number : 0, chosenPick: chosen && chosen.part !== undefined ? chosen.part + 1 : 0,
    });
    const { places } = this.programs.lines;
    gl.uniform1i(places.thin, Math.max(1, Math.round(this.zoom * 0.4)));
    gl.uniform1i(places.thick, Math.max(1, Math.round(this.zoom * 0.7)));
    gl.drawArrays(gl.TRIANGLES, 0, 3);

    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.useProgram(this.programs.pencil.program);
    this._set("pencil", {
      ...light, colours: layers.colours, surfaces: layers.surfaces, places: layers.places, lines: layers.lines,
      shadows: this.shadowMap, page: [camera.width, camera.height], dots: this.canvas.width / camera.width,
    });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  /** What is drawn at a place on the page: its item, and which space in the wall, if any. */
  pick(x, y) {
    if (!this.layers) return null;
    const { gl } = this, [w, h] = this.layerSize;
    const at = [Math.floor(x * this.zoom), h - 1 - Math.floor(y * this.zoom)];
    if (at[0] < 0 || at[1] < 0 || at[0] >= w || at[1] >= h) return null;
    const read = (layer) => {
      const values = new Float32Array(4);
      gl.readBuffer(gl.COLOR_ATTACHMENT0 + layer);
      gl.readPixels(...at, 1, 1, gl.RGBA, gl.FLOAT, values);
      return values[3];
    };
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.sceneBuffer);
    const number = Math.round(read(2)), owner = Math.floor(read(1) / 4);
    gl.readBuffer(gl.COLOR_ATTACHMENT0);
    const item = this.items.find((one) => one.number === number);
    return item ? { name: item.name, group: item.group, part: item.group === "wall" && owner > 0 ? owner - 1 : undefined } : null;
  }
}

/** A change that stretches a turned shape along its own sides, about a fixed centre. */
export function stretched(turn, by, from, to) {
  const [c, s] = [Math.cos(turn), Math.sin(turn)];
  const both = (sx, sy, sz) => [ // Columns of R S R'.
    c * c * sx + s * s * sy, c * s * (sx - sy), 0, c * s * (sx - sy), s * s * sx + c * c * sy, 0, 0, 0, sz,
  ];
  const linear = both(...by), moved = [0, 1, 2].map((i) => linear[i] * from[0] + linear[3 + i] * from[1] + linear[6 + i] * from[2]);
  return { linear, normal: both(1 / by[0], 1 / by[1], 1 / by[2]), shift: add(to, moved, -1) };
}
export const shifted = (shift) => ({ ...NO_CHANGE, shift });
/** A change that turns something about z, in degrees, and then moves it. */
export function placed(x, y, z, turn) {
  const angle = (turn * Math.PI) / 180, [c, s] = [Math.cos(angle), Math.sin(angle)], linear = [c, s, 0, -s, c, 0, 0, 0, 1];
  return { linear, normal: linear, shift: [x, y, z] };
}
/** Where a change puts a point. */
export const moved = ({ linear, shift }, p) => [0, 1, 2].map((i) => linear[i] * p[0] + linear[3 + i] * p[1] + linear[6 + i] * p[2] + shift[i]);
