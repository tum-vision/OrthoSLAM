const vertexSource = `#version 300 es
in vec3 position;
in vec3 vertexColor;
uniform mat4 camera;
uniform vec4 mapBounds;
uniform float pointSize;
out vec3 shade;
out vec2 uv;
void main() {
  gl_Position = camera * vec4(position, 1.0);
  gl_PointSize = pointSize;
  shade = vertexColor;
  uv = vec2((position.x - mapBounds.x) / mapBounds.z, (mapBounds.y - position.y) / mapBounds.w);
}`;

const fragmentSource = `#version 300 es
precision mediump float;
in vec3 shade;
in vec2 uv;
uniform vec4 color;
uniform sampler2D orthophoto;
uniform int material;
out vec4 pixel;
void main() {
  if (material == 1 || material == 3) {
    vec3 source = texture(orthophoto, uv).rgb;
    vec3 photo = mix(vec3(dot(source, vec3(.2126, .7152, .0722))), source, .5);
    pixel = material == 1 ? vec4(photo, color.a) : vec4(mix(shade, photo, color.a), 1.);
  } else if (material == 2) pixel = vec4(shade, 1.);
  else if (material >= 4) {
    float r = length(gl_PointCoord - vec2(.5));
    if (r > .5) discard;
    float opacity = 1. - smoothstep(.36, .5, r);
    vec3 tint = material == 5 && r > .29 ? vec3(.97) : color.rgb;
    if (material == 6 && all(greaterThanEqual(uv, vec2(0.))) && all(lessThanEqual(uv, vec2(1.))))
      tint = texture(orthophoto, uv).rgb;
    pixel = vec4(tint, color.a * opacity);
  } else pixel = color;
}`;

// Match the chronological palette in the paper video.
const palette = [
  [144, 106, 215], [75, 132, 215], [56, 179, 185], [104, 192, 124],
  [229, 197, 94], [237, 121, 79], [216, 69, 82],
];
export const rainbowTrack = "without_dsm";
const frustumHistorySeconds = 8;
const followMinSpanFraction = .07;

export function rainbowColor(progress) {
  const stop = Math.min(1, Math.max(0, progress)) * (palette.length - 1);
  const index = Math.min(palette.length - 2, Math.floor(stop));
  return palette[index].map((value, channel) =>
    (value + (palette[index + 1][channel] - value) * (stop - index)) / 255);
}

// Expand each segment in screen space. WebGL line primitives only guarantee 1 px.
const trailVertex = `#version 300 es
in vec3 segmentStart;
in vec3 segmentEnd;
in vec2 segmentTimes;
uniform mat4 camera;
uniform vec2 viewport;
uniform float width;
uniform float time;
uniform bool frustums;
out float pathTime;
void main() {
  float start = segmentTimes.x;
  float end = min(segmentTimes.y, time);
  if (frustums ? end < start : end <= start) {
    gl_Position = vec4(0., 0., 2., 1.);
    pathTime = 0.;
    return;
  }
  vec3 endpoint = segmentEnd;
  if (!frustums) endpoint = mix(segmentStart, segmentEnd, (end - start) / (segmentTimes.y - start));
  vec4 a = camera * vec4(segmentStart, 1.);
  vec4 b = camera * vec4(endpoint, 1.);
  float nearA = a.z + a.w, nearB = b.z + b.w;
  if (nearA < 0. && nearB < 0.) {
    gl_Position = vec4(0., 0., 2., 1.);
    pathTime = 0.;
    return;
  }
  if (nearA < 0.) {
    float ratio = nearA / (nearA - nearB);
    a = mix(a, b, ratio);
    start = mix(start, end, ratio);
  } else if (nearB < 0.) {
    float ratio = nearB / (nearB - nearA);
    b = mix(b, a, ratio);
    end = mix(end, start, ratio);
  }
  vec2 delta = (b.xy / b.w - a.xy / a.w) * viewport;
  vec2 normal = vec2(-delta.y, delta.x) / max(length(delta), .001);
  bool atStart = gl_VertexID < 2;
  vec4 p = atStart ? a : b;
  pathTime = atStart ? start : end;
  float edge = gl_VertexID % 2 == 0 ? -1. : 1.;
  gl_Position = vec4(p.xy + edge * width * normal * p.w / viewport, p.zw);
}`;

const trailFragment = `#version 300 es
precision highp float;
uniform vec4 color;
uniform bool rainbow;
uniform bool frustums;
uniform float time;
uniform vec2 pathRange;
uniform float historyWindow;
in float pathTime;
out vec4 pixel;
const vec3 palette[7] = vec3[7](${palette.map(rgb => `vec3(${rgb.map(v => (v / 255).toFixed(5)).join(",")})`).join(",")});
void main() {
  float progress = clamp((pathTime - pathRange.x) / pathRange.y, 0., 1.);
  float freshness = clamp(1. - (time - pathTime) / ${frustumHistorySeconds.toFixed(1)}, 0., 1.);
  bool flowing = frustums && historyWindow > 0.;
  if (flowing) progress = freshness;
  float stop = progress * 6.;
  int index = min(5, int(stop));
  vec3 rgb = rainbow ? mix(palette[index], palette[index + 1], stop - float(index)) : color.rgb;
  float opacity = flowing ? .86 * freshness * freshness :
    frustums ? mix(.24, .86, smoothstep(0., 1., freshness)) : 1.;
  pixel = vec4(rgb, color.a * opacity);
}`;

const norm = a => {
  const size = Math.hypot(...a);
  return a.map(v => v / size);
};
const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const dot = (a, b) => a.reduce((sum, x, i) => sum + x * b[i], 0);

function rotate(vector, quaternion) {
  const [x, y, z, w] = quaternion;
  const [u, v, t] = vector;
  const [a, b, c] = cross([x, y, z], vector).map(value => 2 * value);
  return [u + w*a + y*c - z*b, v + w*b + z*a - x*c, t + w*c + x*b - y*a];
}

function relativeRotation(current, reference) {
  const left = current.slice(0, 3), right = reference.slice(0, 3).map(value => -value);
  const product = cross(left, right);
  return [...left.map((value, axis) => value * reference[3] + right[axis] * current[3] + product[axis]),
    current[3] * reference[3] - dot(left, right)];
}

function cameraMatrix(target, distance, azimuth, elevation, aspect, rotation) {
  let back = [Math.cos(elevation) * Math.sin(azimuth), -Math.cos(elevation) * Math.cos(azimuth), Math.sin(elevation)];
  let right = norm(cross([0, 0, 1], back));
  let up = cross(back, right);
  if (rotation) [back, right, up] = [back, right, up].map(axis => rotate(axis, rotation));
  const eye = target.map((v, i) => v + distance * back[i]);
  const near = distance / 150, far = distance * 15;
  const fx = 2.76 / aspect, fy = 2.76, d = -(far + near) / (far - near);
  return new Float32Array([
    fx * right[0], fy * up[0], d * back[0], -back[0],
    fx * right[1], fy * up[1], d * back[1], -back[1],
    fx * right[2], fy * up[2], d * back[2], -back[2],
    -fx * dot(right, eye), -fy * dot(up, eye), -d * dot(back, eye) - 2 * far * near / (far - near), dot(back, eye),
  ]);
}

function program(gl, vertex, fragment) {
  const result = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
    gl.attachShader(result, shader);
    gl.deleteShader(shader);
  }
  gl.linkProgram(result);
  if (!gl.getProgramParameter(result, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(result));
  return result;
}

export function sampleIndex(times, seconds) {
  let left = 0, right = times?.length ?? 0;
  while (left < right) {
    const mid = (left + right) >> 1;
    if (times[mid] <= seconds + 1e-5) left = mid + 1;
    else right = mid;
  }
  return left - 1;
}

export function positionAt(trajectory, time) {
  if (!trajectory?.times.length) return null;
  const {times, points} = trajectory;
  const index = sampleIndex(times, time);
  if (index < 0 || time > times[times.length - 1] + 1e-5) return null;
  const offset = index * 3;
  if (!points.subarray(offset, offset + 3).every(Number.isFinite)) return null;
  const next = offset + 3;
  if (index + 1 === times.length || !points.subarray(next, next + 3).every(Number.isFinite)) {
    return points.subarray(offset, next);
  }
  const alpha = Math.min(1, Math.max(0, (time - times[index]) / (times[index + 1] - times[index])));
  return points.subarray(offset, next).map((value, axis) => value + alpha * (points[next + axis] - value));
}

export function orientationAt({times, quaternions}, time) {
  if (!quaternions) return null;
  const index = sampleIndex(times, time);
  const current = quaternions[index], next = quaternions[index + 1];
  if (!current) return null;
  if (!next) return norm(current);
  const fraction = Math.min(1, Math.max(0, (time - times[index]) / (times[index + 1] - times[index])));
  const direction = dot(current, next) < 0 ? -1 : 1;
  return norm(current.map((value, axis) => value + fraction * (direction * next[axis] - value)));
}

const cameraEdges = [0, 1, 1, 2, 2, 3, 3, 0];

export function comparisonCamera(track, time, groundHeight, showFootprint) {
  if (!track.rays) return {};
  const center = positionAt(track.trajectory, time);
  const quaternion = orientationAt(track.trajectory, time);
  if (!center || !quaternion) return {};
  const rays = track.rays.map(ray => rotate(ray, quaternion));
  const depth = Math.min(35, Math.max(5, (center[2] - groundHeight) * .12));
  const along = (ray, distance) => ray.map((value, axis) => center[axis] + value * distance);
  const corners = rays.map(ray => along(ray, depth));
  const frustum = new Float32Array([
    ...cameraEdges.flatMap(i => corners[i]), ...corners.flatMap(corner => [...center, ...corner]),
  ]);
  if (!showFootprint) return {frustum};
  const ground = rays.map(ray => {
    const length = (groundHeight - center[2]) / ray[2];
    return ray[2] < -1e-4 && length > 0 ? along(ray, length) : null;
  });
  const rim = [];
  for (let i = 0; i < cameraEdges.length; i += 2) {
    const a = ground[cameraEdges[i]], b = ground[cameraEdges[i + 1]];
    if (a && b) rim.push(a[0], a[1], groundHeight + .35, b[0], b[1], groundHeight + .35);
  }
  return {frustum, footprint: new Float32Array(rim)};
}

export function pickTrajectory(tracks, time, layers, pointer, project, geometry) {
  let picked, depth = Infinity;
  let best = Math.max(6, layers.trailWidth / 2 + 4);
  const test = (track, a, b = a) => {
    if (!a || !b) return;
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const s = Math.max(0, Math.min(1, ((pointer[0] - a[0]) * dx + (pointer[1] - a[1]) * dy) /
      Math.max(1e-8, dx*dx + dy*dy)));
    const distance = Math.hypot(pointer[0] - a[0] - s*dx, pointer[1] - a[1] - s*dy);
    const z = (a[2] ?? 0) + s * ((b[2] ?? 0) - (a[2] ?? 0));
    if (distance < best || (picked && distance === best && z < depth)) {
      picked = track;
      best = distance;
      depth = z;
    }
  };
  for (const [key, track] of Object.entries(tracks)) {
    if (!layers[key]) continue;
    const {times, points} = track.trajectory;
    const methodTime = layers.methodTimes?.[key] ?? time;
    const index = sampleIndex(times, methodTime);
    if (index < 0) continue;
    const camera = positionAt(track.trajectory, methodTime);
    const current = camera && project(camera, 0);
    test(track, current);
    if (!geometry || layers.trailMode !== "frustums" || !track.history) {
      let previous;
      for (let i = 0; i <= index; i++) {
        const point = project(points, i * 3);
        test(track, previous, point);
        previous = point;
      }
      test(track, previous, current);
    }
    if (geometry) {
      const frustum = geometry[key];
      for (let i = 0; i < (frustum?.length ?? 0); i += 6) {
        test(track, project(frustum, i), project(frustum, i + 3));
      }
      if (layers.trailMode !== "line" && track.history) {
        const {vertices} = track.history;
        const [start, end] = historyRange(track.history, methodTime);
        for (let i = start * 8; i < end * 8; i += 8) {
          test(track, project(vertices, i), project(vertices, i + 3));
        }
      }
    }
  }
  return picked;
}

export function sizeCanvas(canvas) {
  const scale = Math.min(2, window.devicePixelRatio || 1);
  const width = Math.round(canvas.clientWidth * scale), height = Math.round(canvas.clientHeight * scale);
  if (width !== canvas.width || height !== canvas.height) {
    canvas.width = width;
    canvas.height = height;
  }
  return scale;
}

function trail({points, times}) {
  const vertices = [];
  const ends = [];
  for (let i = 0; i < points.length; i += 3) {
    if (i && Number.isFinite(points[i - 3]) && Number.isFinite(points[i])) {
      const index = i / 3;
      vertices.push(...points.subarray(i - 3, i + 3), times[index - 1], times[index]);
    }
    ends.push(vertices.length / 8);
  }
  return {vertices: new Float32Array(vertices), ends};
}

function frustumTrail(track, groundHeight, flowing) {
  const stream = track.frustum;
  const sourceTimes = stream?.times ?? (flowing && track.rays ? track.trajectory.times : null);
  if (!sourceTimes?.length) return null;
  const positions = [], times = [], ends = [];
  const interval = flowing ? .42 : Math.max(.42, (sourceTimes.at(-1) - sourceTimes[0]) / 48);
  let next = sourceTimes[0];
  for (const [index, time] of sourceTimes.entries()) {
    if (time < next) continue;
    const frame = stream ? stream.frames[index] : comparisonCamera(track, time, groundHeight, false).frustum;
    if (!frame || frame.length < 30 || !frame.every(Number.isFinite)) continue;
    next = time + interval;
    // Recorded segments list the four image-plane edges before the first ray from the apex.
    const apex = frame.subarray(24, 27);
    for (let i = 0; i < frame.length; i += 6) {
      for (let j = 0; j < 6; j++) positions.push(apex[j % 3] + (frame[i + j] - apex[j % 3]) * .38);
      positions.push(time, time);
    }
    times.push(time);
    ends.push(positions.length / 8);
  }
  return positions.length ? {vertices: new Float32Array(positions), times, ends, flowing} : null;
}

function historyRange({times, ends, flowing}, time) {
  const start = flowing ? ends[sampleIndex(times, time - frustumHistorySeconds)] ?? 0 : 0;
  return [start, ends[sampleIndex(times, time - .2)] ?? 0];
}

export class FlightScene {
  constructor(canvas, requestDraw) {
    this.canvas = canvas;
    const gl = this.gl = canvas.getContext("webgl2", {antialias: true, alpha: false});
    if (!gl) throw new Error("WebGL 2 is unavailable.");
    const id = this.program = program(gl, vertexSource, fragmentSource);
    gl.useProgram(id);
    this.position = gl.getAttribLocation(id, "position");
    this.vertexColor = gl.getAttribLocation(id, "vertexColor");
    this.uniform = Object.fromEntries(["camera", "mapBounds", "color", "pointSize", "material", "orthophoto"]
      .map(name => [name, gl.getUniformLocation(id, name)]));
    this.trailProgram = program(gl, trailVertex, trailFragment);
    this.trailStart = gl.getAttribLocation(this.trailProgram, "segmentStart");
    this.trailEnd = gl.getAttribLocation(this.trailProgram, "segmentEnd");
    this.trailTimes = gl.getAttribLocation(this.trailProgram, "segmentTimes");
    this.trailUniform = Object.fromEntries(["camera", "viewport", "width", "color", "time", "pathRange", "rainbow", "frustums", "historyWindow"]
      .map(name => [name, gl.getUniformLocation(this.trailProgram, name)]));
    this.trailVAO = gl.createVertexArray();
    this.buffers = [];
    this.scratch = this.buffer(new Float32Array(), gl.ARRAY_BUFFER, gl.DYNAMIC_DRAW);
    this.texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.clearColor(0, 0, 0, 1);
    this.requestDraw = requestDraw;

    let pointer;
    canvas.addEventListener("pointerdown", event => {
      if (!this.data) return;
      canvas.setPointerCapture(event.pointerId);
      pointer = [event.clientX, event.clientY];
    });
    canvas.addEventListener("pointermove", event => {
      if (!pointer || !this.data) return;
      const dx = event.clientX - pointer[0], dy = event.clientY - pointer[1];
      pointer = [event.clientX, event.clientY];
      if (event.shiftKey || event.buttons === 2) this.pan(dx, dy);
      else {
        this.azimuth -= dx * .008;
        this.elevation = Math.max(.1, Math.min(1.56, this.elevation + dy * .008));
      }
      requestDraw();
    });
    canvas.addEventListener("lostpointercapture", () => { pointer = null; });
    canvas.addEventListener("contextmenu", event => event.preventDefault());
    canvas.addEventListener("wheel", event => {
      if (document.activeElement !== canvas || !this.data) return;
      event.preventDefault();
      this.zoom(Math.exp(event.deltaY * .0013));
    }, {passive: false});
    canvas.addEventListener("keydown", event => {
      if (!this.data) return;
      if (event.key === "+" || event.key === "=") this.zoom(.86);
      else if (event.key === "-") this.zoom(1.16);
      else if (event.key === "Home") this.reset(false, this.followKey);
      else if (event.key.startsWith("Arrow")) {
        const directions = {ArrowLeft: [-24, 0], ArrowRight: [24, 0], ArrowUp: [0, -24], ArrowDown: [0, 24]};
        this.pan(...directions[event.key]);
        requestDraw();
      } else return;
      event.preventDefault();
    });
    new ResizeObserver(requestDraw).observe(canvas);
  }

  buffer(values, target = this.gl.ARRAY_BUFFER, usage = this.gl.STATIC_DRAW) {
    const gl = this.gl, buffer = gl.createBuffer();
    gl.bindBuffer(target, buffer);
    gl.bufferData(target, values, usage);
    this.buffers.push(buffer);
    return buffer;
  }

  set(data, image) {
    const gl = this.gl;
    for (const buffer of this.buffers.splice(1)) gl.deleteBuffer(buffer);
    this.data = data;
    this.clouds = new Map();
    gl.bindTexture(gl.TEXTURE_2D, this.texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    const [a, b, c, d] = data.corners;
    this.mapBounds = [a[0], a[1], c[0] - a[0], a[1] - b[1]];
    this.plane = this.buffer(new Float32Array([...a, ...b, ...c, ...a, ...c, ...d]));
    this.terrain = data.terrain && {
      vertices: this.buffer(data.terrain.points),
      colors: this.buffer(data.terrain.colors),
      faces: this.buffer(data.terrain.indices, gl.ELEMENT_ARRAY_BUFFER),
      count: data.terrain.indices.length,
    };
    this.tracks = Object.fromEntries(Object.entries(data.tracks).map(([key, data]) => {
      const {vertices, ends} = trail(data.trajectory);
      const history = frustumTrail(data, a[2], key === rainbowTrack);
      let final = data.final, revealTimes;
      if (data.reveal) {
        const times = data.reveal.map(time => time ?? Infinity);
        const order = times.map((_, index) => index).sort((i, j) => times[i] - times[j]);
        revealTimes = order.map(i => times[i]);
        final = new Float32Array(data.final.length);
        order.forEach((index, i) => final.set(data.final.subarray(index * 3, index * 3 + 3), i * 3));
      }
      return [key, {
        ...data,
        trail: this.buffer(vertices),
        ends,
        history: history && {...history, buffer: this.buffer(history.vertices)},
        finalBuffer: final ? this.buffer(final) : null,
        revealTimes,
      }];
    }));
    this.reset(false, this.followKey);
  }

  setCloud(id, points) {
    this.clouds.set(id, {buffer: this.buffer(points), count: points.length / 3});
  }

  reset(top = false, follow = "") {
    this.followKey = follow;
    this.followCenter = null;
    this.followOffset = [0, 0, 0];
    this.followRotation = null;
    const reference = this.tracks?.[follow]?.trajectory.quaternions?.find(Boolean);
    this.followReference = reference ? norm(reference) : null;
    if (!this.data) return;
    const [x, y, w, h] = this.mapBounds;
    const points = this.data.tracks.without_dsm.trajectory.points;
    const xValues = [], yValues = [];
    for (let i = 0; i < points.length; i += 3) {
      if (Number.isFinite(points[i])) { xValues.push(points[i]); yValues.push(points[i + 1]); }
    }
    const extent = values => values.reduce(([lo, hi], value) =>
      [Math.min(lo, value), Math.max(hi, value)], values.length ? [Infinity, -Infinity] : [0, 0]);
    const [x0, x1] = extent(xValues), [y0, y1] = extent(yValues);
    this.target = top ? [x + w/2, y - h/2, 0] : [(x0+x1)/2, (y0+y1)/2, 0];
    this.span = Math.max(w, h);
    this.distance = top ? this.span * 1.8 : Math.max(this.span * .8, Math.hypot(x1-x0, y1-y0) * 1.9);
    if (follow) {
      const heights = this.tracks[follow]?.trajectory.points;
      const planeHeight = this.data.corners[0][2];
      let altitude = 0;
      for (let i = 2; i < (heights?.length ?? 0); i += 3) {
        if (!Number.isFinite(heights[i])) continue;
        altitude = Math.abs(heights[i] - planeHeight);
        break;
      }
      this.distance = Math.max(this.span * followMinSpanFraction, altitude * 3);
    }
    this.azimuth = top ? 0 : -.44;
    this.elevation = top ? 1.56 : .74;
    this.requestDraw();
  }

  pan(dx, dy) {
    const scale = this.distance / Math.max(this.canvas.clientHeight, 1) / 2.4;
    const [c, s] = [Math.cos(this.azimuth), Math.sin(this.azimuth)];
    const target = this.followKey ? this.followOffset : this.target;
    target[0] += (-dx * c + dy * s) * scale;
    target[1] += (-dx * s - dy * c) * scale;
  }

  zoom(factor) {
    if (!this.data) return;
    const minimum = this.span * (this.followKey ? followMinSpanFraction : .09);
    this.distance = Math.min(this.span * 15, Math.max(minimum, this.distance * factor));
    this.requestDraw();
  }

  material(kind, color, size = 1) {
    const gl = this.gl, u = this.uniform;
    gl.uniform1i(u.material, kind);
    gl.uniform1f(u.pointSize, size * this.scale);
    gl.uniform4fv(u.color, color);
  }

  drawBuffer(buffer, count, mode) {
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.enableVertexAttribArray(this.position);
    gl.vertexAttribPointer(this.position, 3, gl.FLOAT, false, 0, 0);
    if (mode != null) gl.drawArrays(mode, 0, count);
  }

  dynamic(points, mode, color, size = 1, material = 0) {
    if (!points?.length) return;
    const gl = this.gl;
    this.material(material, color, size);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.scratch);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
    this.drawBuffer(this.scratch, points.length / 3, mode);
  }

  drawTrail(buffer, count, width, frustums, start = 0) {
    if (!(count > 0)) return;
    const gl = this.gl;
    gl.uniform1f(this.trailUniform.width, width * this.scale);
    gl.uniform1i(this.trailUniform.frustums, Number(frustums));
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    for (const [attribute, size, offset] of [
      [this.trailStart, 3, 0], [this.trailEnd, 3, 12], [this.trailTimes, 2, 24],
    ]) {
      gl.enableVertexAttribArray(attribute);
      gl.vertexAttribPointer(attribute, size, gl.FLOAT, false, 32, start * 32 + offset);
      gl.vertexAttribDivisor(attribute, 1);
    }
    gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, count);
  }

  drawTrajectories(time, layers, matrix) {
    const gl = this.gl, uniforms = this.trailUniform;
    gl.useProgram(this.trailProgram);
    gl.bindVertexArray(this.trailVAO);
    gl.uniformMatrix4fv(uniforms.camera, false, matrix);
    gl.uniform2f(uniforms.viewport, this.canvas.width, this.canvas.height);
    for (const [key, track] of Object.entries(this.tracks)) {
      if (!layers[key]) continue;
      const {times} = track.trajectory;
      const methodTime = layers.methodTimes?.[key] ?? time;
      const index = sampleIndex(times, methodTime);
      if (index < 0) continue;
      gl.uniform1f(uniforms.time, methodTime);
      gl.uniform2f(uniforms.pathRange, times[0], Math.max(1e-5, times.at(-1) - times[0]));
      gl.uniform1i(uniforms.rainbow, Number(key === rainbowTrack && layers.rainbowTrail));
      gl.uniform1f(uniforms.historyWindow, track.history?.flowing ? frustumHistorySeconds : 0);
      gl.uniform4fv(uniforms.color, [...track.color.map(value => value / 255), .9]);
      if (layers.trailMode !== "frustums" || !track.history) {
        this.drawTrail(track.trail, track.ends[Math.min(index + 1, times.length - 1)], layers.trailWidth, false);
      }
      if (layers.trailMode !== "line" && track.history) {
        const [start, end] = historyRange(track.history, methodTime);
        this.drawTrail(track.history.buffer, end - start, Math.min(2, layers.trailWidth * .6), true, start);
      }
    }
    gl.bindVertexArray(null);
    gl.useProgram(this.program);
  }

  render(time, layers, pointer) {
    const gl = this.gl;
    this.scale = sizeCanvas(this.canvas);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.data || !this.canvas.height) return;
    const trajectory = this.tracks[this.followKey]?.trajectory;
    const followTime = layers.methodTimes?.[this.followKey] ?? time;
    const followed = positionAt(trajectory, followTime);
    if (followed) {
      this.followCenter = followed;
      const rotation = orientationAt(trajectory, followTime);
      if (rotation) this.followRotation = relativeRotation(rotation, this.followReference);
    }
    const offset = this.followRotation ? rotate(this.followOffset, this.followRotation) : this.followOffset;
    const target = this.followCenter ? this.followCenter.map((value, axis) => value + offset[axis]) : this.target;
    const matrix = cameraMatrix(target, this.distance, this.azimuth, this.elevation,
      this.canvas.width / this.canvas.height, this.followRotation);
    gl.uniformMatrix4fv(this.uniform.camera, false, matrix);
    gl.uniform4fv(this.uniform.mapBounds, this.mapBounds);
    if (layers.dsm && this.terrain) {
      const terrain = this.terrain;
      this.material(layers.ortho ? 3 : 2, [1, 1, 1, layers.mapOpacity]);
      this.drawBuffer(terrain.vertices, 0, null);
      gl.enableVertexAttribArray(this.vertexColor);
      gl.bindBuffer(gl.ARRAY_BUFFER, terrain.colors);
      gl.vertexAttribPointer(this.vertexColor, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, terrain.faces);
      gl.drawElements(gl.TRIANGLES, terrain.count, gl.UNSIGNED_INT, 0);
      gl.disableVertexAttribArray(this.vertexColor);
    } else if (layers.ortho && layers.mapOpacity > 0) {
      this.material(1, [1, 1, 1, layers.mapOpacity]);
      this.drawBuffer(this.plane, 6, gl.TRIANGLES);
    }
    gl.depthMask(false);
    if (layers.points) {
      const kind = layers.photoColors ? 6 : 4;
      const pointSize = layers.pointSize * (this.followKey ? 1.3 : 1);
      const key = layers.pointCloud;
      const track = this.tracks[key];
      const cloud = this.clouds.get(key);
      if (track) {
        const color = [...track.color.map(v => v / 255), 1];
        const stream = track.points;
        const methodTime = layers.methodTimes?.[key] ?? time;
        const points = track.liveMap ? track.liveMap.at(methodTime) : stream?.frames[sampleIndex(stream.times, methodTime)];
        this.dynamic(points, gl.POINTS, color, pointSize, kind);
        if (track.finalBuffer) {
          this.material(kind, color, pointSize);
          const count = layers.reveal && track.revealTimes ? sampleIndex(track.revealTimes, methodTime) + 1 : track.final.length / 3;
          this.drawBuffer(track.finalBuffer, count, gl.POINTS);
        }
      } else if (cloud) {
        const source = key === "colmap" ? Object.values(this.tracks).find(track => track.name === "COLMAP") : this.tracks.without_dsm;
        const color = source?.color ?? [200, 200, 200];
        this.material(kind, [...color.map(v => v / 255), 1], pointSize);
        this.drawBuffer(cloud.buffer, cloud.count, gl.POINTS);
      }
    }
    // Keep flight paths legible over dense landmark clouds.
    this.drawTrajectories(time, layers, matrix);
    const currentFrustums = {};
    for (const [key, track] of Object.entries(this.tracks)) {
      if (!layers[key]) continue;
      const color = track.color.map(v => v / 255);
      const methodTime = layers.methodTimes?.[key] ?? time;
      const frame = stream => stream?.frames[sampleIndex(stream.times, methodTime)];
      const camera = (layers.frustum || layers.footprint) ?
        comparisonCamera(track, methodTime, this.data.corners[0][2], layers.footprint) : {};
      if (layers.footprint) this.dynamic(frame(track.footprint) ?? camera.footprint, gl.LINES, [...color, .85]);
      if (layers.frustum) {
        const frustum = frame(track.frustum) ?? camera.frustum;
        this.dynamic(frustum, gl.LINES, [...color, 1]);
        if (pointer) currentFrustums[key] = frustum;
      }
      const position = positionAt(track.trajectory, methodTime);
      if (position) {
        this.dynamic(position, gl.POINTS, [...color, 1], 11, 5);
        if (track.prior?.length && methodTime < 2) {
          this.dynamic(track.prior, gl.POINTS, [1, 1, 1, 1], 8, 4);
          this.dynamic(new Float32Array([...track.prior, ...position]), gl.LINES, [1, 1, 1, .85]);
        }
      }
    }
    gl.depthMask(true);
    if (!pointer) return;
    const halfWidth = this.canvas.clientWidth / 2, halfHeight = this.canvas.clientHeight / 2;
    const project = (points, i) => {
      const x = points[i], y = points[i + 1], z = points[i + 2];
      const w = matrix[3]*x + matrix[7]*y + matrix[11]*z + matrix[15];
      const d = matrix[2]*x + matrix[6]*y + matrix[10]*z + matrix[14];
      if (!(w > 0 && d >= -w && d <= w)) return null;
      return [
        (1 + (matrix[0]*x + matrix[4]*y + matrix[8]*z + matrix[12]) / w) * halfWidth,
        (1 - (matrix[1]*x + matrix[5]*y + matrix[9]*z + matrix[13]) / w) * halfHeight,
        d / w,
      ];
    };
    return pickTrajectory(this.tracks, time, layers, pointer, project, currentFrustums);
  }
}
