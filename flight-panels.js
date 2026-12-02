import {comparisonCamera, orientationAt, pickTrajectory, positionAt, rainbowColor, rainbowTrack, sampleIndex, sizeCanvas} from "./flight-scene.js";

export function readPack(info, buffer) {
  const array = (range, Type = Float32Array) => range ? new Type(buffer, range[0], range[1] / Type.BYTES_PER_ELEMENT) : null;
  function frames(stream) {
    return stream && {times: array(stream.times), frames: stream.frames.map(range => array(range))};
  }
  for (const track of Object.values(info.tracks)) {
    track.trajectory = {times: array(track.trajectory.times), points: array(track.trajectory.points)};
    for (const field of ["points", "frustum", "footprint"]) track[field] = frames(track[field]);
    for (const field of ["final", "prior"]) track[field] = array(track[field]);
  }
  if (info.terrain) {
    info.terrain = {points: array(info.terrain.points), indices: array(info.terrain.indices, Uint32Array),
      colors: array(info.terrain.colors, Uint8Array)};
  }
  for (const metric of Object.values(info.metrics)) {
    for (const line of metric.series) {
      line.times = array(line.times);
      line.values = array(line.values);
    }
  }
  return info;
}

const cssColor = track => `rgb(${track.color.join(",")})`;

const mutedOrthophotos = new WeakMap();

function mutedOrthophoto(image) {
  if (mutedOrthophotos.has(image)) return mutedOrthophotos.get(image);
  const surface = document.createElement("canvas");
  surface.width = image.width;
  surface.height = image.height;
  const context = surface.getContext("2d");
  context.drawImage(image, 0, 0);
  const pixels = context.getImageData(0, 0, image.width, image.height);
  const rgb = pixels.data;
  for (let i = 0; i < rgb.length; i += 4) {
    const luminance = .2126 * rgb[i] + .7152 * rgb[i + 1] + .0722 * rgb[i + 2];
    for (let channel = 0; channel < 3; channel++) rgb[i + channel] = (rgb[i + channel] + luminance) * .5;
  }
  context.putImageData(pixels, 0, 0);
  mutedOrthophotos.set(image, surface);
  return surface;
}

export function renderMap(canvas, image, data, time, layers, view, pointer) {
  const pixelRatio = sizeCanvas(canvas);
  const ctx = canvas.getContext("2d");
  const {width, height} = canvas;
  ctx.fillStyle = "black";
  ctx.fillRect(0, 0, width, height);
  if (!data || !image || !width || !height) return;
  const scale = Math.min(width / image.width, height / image.height) * view.zoom;
  const w = image.width * scale, h = image.height * scale;
  const x = (width - w) / 2 + view.x * width, y = (height - h) / 2 + view.y * height;
  const [a, b, c] = data.corners;
  const toX = u => x + w * (u - a[0]) / (c[0] - a[0]);
  const toY = v => y + h * (a[1] - v) / (a[1] - b[1]);
  ctx.save();
  ctx.beginPath();
  ctx.rect(x, y, w, h);
  ctx.clip();
  if (layers.ortho && layers.mapOpacity > 0) {
    ctx.globalAlpha = layers.mapOpacity;
    ctx.drawImage(mutedOrthophoto(image), x, y, w, h);
    ctx.globalAlpha = 1;
  }
  for (const [method, track] of Object.entries(data.tracks)) {
    if (!layers[method]) continue;
    const {points, times} = track.trajectory;
    const methodTime = layers.methodTimes?.[method] ?? time;
    const i = sampleIndex(times, methodTime);
    if (i < 0) continue;
    ctx.lineWidth = layers.trailWidth * pixelRatio;
    ctx.strokeStyle = cssColor(track);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    const camera = positionAt(track.trajectory, methodTime);
    if (method === rainbowTrack && layers.rainbowTrail) {
      const span = Math.max(1e-5, times[times.length - 1] - times[0]);
      const bins = 72;
      let bucket = -1;
      let connected = false;
      ctx.beginPath();
      for (let j = 0; j <= i; j++) {
        const point = j * 3;
        const next = j === i ? camera : points.subarray(point + 3, point + 6);
        if (!Number.isFinite(points[point]) || !Number.isFinite(next?.[0])) {
          connected = false;
          continue;
        }
        const split = Math.min(bins - 1, Math.floor((times[j] - times[0]) / span * bins));
        if (split !== bucket) {
          ctx.stroke();
          ctx.beginPath();
          const color = rainbowColor((split + .5) / bins).map(channel => Math.round(channel * 255));
          ctx.strokeStyle = `rgb(${color.join(",")})`;
          bucket = split;
          connected = false;
        }
        if (!connected) ctx.moveTo(toX(points[point]), toY(points[point + 1]));
        ctx.lineTo(toX(next[0]), toY(next[1]));
        connected = true;
      }
      ctx.stroke();
    } else {
      ctx.beginPath();
      let started = false;
      for (let j = 0; j <= i * 3; j += 3) {
        if (!Number.isFinite(points[j])) { started = false; continue; }
        const u = toX(points[j]), v = toY(points[j + 1]);
        if (started) ctx.lineTo(u, v);
        else ctx.moveTo(u, v);
        started = true;
      }
      if (started && camera) ctx.lineTo(toX(camera[0]), toY(camera[1]));
      ctx.stroke();
    }
    ctx.strokeStyle = cssColor(track);
    if (layers.footprint) {
      ctx.lineWidth = pixelRatio;
      const stream = track.footprint;
      const frame = stream?.frames[sampleIndex(stream.times, methodTime)]
        ?? comparisonCamera(track, methodTime, a[2], true).footprint;
      ctx.beginPath();
      for (let j = 0; j < (frame?.length ?? 0); j += 6) {
        ctx.moveTo(toX(frame[j]), toY(frame[j + 1]));
        ctx.lineTo(toX(frame[j + 3]), toY(frame[j + 4]));
      }
      ctx.stroke();
    }
    if (camera) {
      ctx.fillStyle = cssColor(track);
      ctx.beginPath();
      ctx.arc(toX(camera[0]), toY(camera[1]), 3.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "white";
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }
  ctx.restore();
  if (pointer && pointer[0] * pixelRatio >= x && pointer[0] * pixelRatio <= x + w &&
      pointer[1] * pixelRatio >= y && pointer[1] * pixelRatio <= y + h) {
    const project = (points, index) => Number.isFinite(points[index]) ?
      [toX(points[index]) / pixelRatio, toY(points[index + 1]) / pixelRatio] : null;
    return pickTrajectory(data.tracks, time, layers, pointer, project);
  }
}

export class CameraFrames {
  constructor(canvas, requestDraw) {
    this.canvas = canvas;
    this.requestDraw = requestDraw;
  }

  set(media, data) {
    this.image?.close();
    this.image = null;
    this.frame = -1;
    this.media = media;
    this.data = data;
    this.generation = (this.generation ?? 0) + 1;
  }

  draw(time) {
    sizeCanvas(this.canvas);
    const {width, height} = this.canvas;
    const ctx = this.canvas.getContext("2d");
    ctx.fillStyle = "black";
    ctx.fillRect(0, 0, width, height);
    if (this.image && width && height) {
      const ratio = Math.min(width / this.image.width, height / this.image.height);
      const w = this.image.width * ratio, h = this.image.height * ratio;
      ctx.drawImage(this.image, (width - w) / 2, (height - h) / 2, w, h);
    }
    if (!this.data) return;
    const next = Math.max(0, sampleIndex(this.media.times, time));
    if (next === this.frame) return;
    this.frame = next;
    const generation = this.generation;
    const [offset, length] = this.media.frames[next];
    const file = new Blob([new Uint8Array(this.data, offset, length)], {type: "image/jpeg"});
    createImageBitmap(file).then(image => {
      if (generation !== this.generation || next !== this.frame) { image.close(); return; }
      this.image?.close();
      this.image = image;
      this.requestDraw();
    }).catch(console.error);
  }
}

const errorComponents = [
  ["XY", "translation_error", "Horizontal", "m"],
  ["Z", "translation_error", "Vertical", "m"],
  ["Rot", "rotation_error", "Rotation", "°"],
];

function errorSeries(metrics, reference, key, track) {
  const recorded = errorComponents.map(([, metric, suffix]) =>
    metrics[metric]?.series.find(line => line.method === key && line.label.endsWith(suffix)));
  if (!reference || recorded.every(Boolean)) return recorded;

  const {times, points} = track.trajectory;
  const values = recorded.map(line => line ? null : new Float32Array(times.length).fill(NaN));
  const [horizontal, vertical, rotation] = values;
  for (let i = 0; i < times.length; i++) {
    const offset = i * 3;
    if (!points.subarray(offset, offset + 3).every(Number.isFinite)) continue;
    const truth = positionAt(reference, times[i]);
    if (!truth) continue;
    if (horizontal) horizontal[i] = Math.hypot(points[offset] - truth[0], points[offset + 1] - truth[1]);
    if (vertical) vertical[i] = Math.abs(points[offset + 2] - truth[2]);
    if (!rotation || !track.trajectory.quaternions?.[i]) continue;
    const orientation = orientationAt(track.trajectory, times[i]);
    const truthOrientation = orientationAt(reference, times[i]);
    if (orientation && truthOrientation) {
      const dot = orientation.reduce((sum, value, j) => sum + value * truthOrientation[j], 0);
      rotation[i] = Math.acos(Math.min(1, Math.abs(dot))) * 360 / Math.PI;
    }
  }
  return errorComponents.map(([, metric, component, unit], i) => {
    if (!values[i]?.some(Number.isFinite)) return recorded[i];
    const title = metric === "rotation_error" ? "Rotation error" : "Position error";
    const line = {method: key, label: `${track.name} ${component}`, color: cssColor(track), times, values: values[i]};
    (metrics[metric] ??= {title, unit, series: []}).series.push(line);
    return line;
  });
}

export class FlightErrors {
  constructor(container) {
    this.container = container;
  }

  set(data) {
    const reference = data.tracks.reference?.trajectory;
    this.rows = [];
    for (const [key, track] of Object.entries(data.tracks)) {
      if (key === "reference") continue;
      const series = errorSeries(data.metrics, reference, key, track);
      if (!series.some(line => line?.values.some(Number.isFinite))) continue;
      const chip = document.createElement("div");
      chip.className = "error-chip";
      chip.style.setProperty("--track-color", cssColor(track));
      const name = document.createElement("span");
      const value = document.createElement("output");
      name.textContent = track.name;
      value.setAttribute("aria-live", "off");
      chip.append(name, value);
      this.rows.push({key, chip, value, track, series});
    }
    this.empty = document.createElement("span");
    this.empty.textContent = "Select a trajectory to show its errors.";
    this.container.replaceChildren(...this.rows.map(row => row.chip), this.empty);
    return this.rows.length > 0;
  }

  updateColors() {
    for (const {chip, track} of this.rows ?? []) chip.style.setProperty("--track-color", cssColor(track));
  }

  draw(time, layers) {
    let visible = false;
    for (const {key, chip, value, track, series} of this.rows ?? []) {
      chip.hidden = !layers[key];
      if (chip.hidden) continue;
      visible = true;
      const {times, points} = track.trajectory;
      const methodTime = layers.methodTimes?.[key] ?? time;
      const index = sampleIndex(times, methodTime);
      const hasPose = index >= 0 && methodTime <= times[times.length - 1] + 1e-5 &&
        Number.isFinite(points[index * 3]);
      const readout = series.map((line, component) => {
        const i = hasPose ? sampleIndex(line?.times, methodTime) : -1;
        const error = line?.values[i];
        const [label, , , unit] = errorComponents[component];
        return `${label} ${Number.isFinite(error) ? Math.abs(error).toFixed(2) + (unit === "m" ? " m" : unit) : "—"}`;
      }).join(" · ");
      if (value.textContent !== readout) value.textContent = readout;
    }
    if (this.empty) this.empty.hidden = visible;
  }
}

const metricsFor = {
  sensors: ["acceleration", "gyroscope", "altitude"],
  pose: ["position", "orientation"],
};
const infinity = Infinity;

export class FlightPlots {
  constructor(container, seek) {
    this.container = container;
    this.seek = seek;
  }

  set(data, tab) {
    this.data = data;
    this.plots = [];
    const metrics = tab === "errors" ? errorComponents.map(([label, key, component, unit]) => ({
      title: `${label === "Rot" ? component : label} error`, unit,
      series: data.metrics[key]?.series.filter(line => line.label.endsWith(component)),
    })) : (metricsFor[tab] ?? []).map(key => data.metrics[key]);
    for (const metric of metrics) {
      if (!metric?.series?.length) continue;
      const block = document.createElement("section");
      const title = document.createElement("h4");
      title.textContent = `${metric.title} · ${metric.unit}`;
      const canvas = document.createElement("canvas");
      canvas.setAttribute("aria-label", `${metric.title} over flight time`);
      canvas.addEventListener("pointerdown", event => {
        const x = event.clientX - canvas.getBoundingClientRect().left;
        const fraction = (x - 36) / Math.max(1, canvas.clientWidth - 44);
        this.seek(fraction * this.data.seconds);
      });
      const legend = document.createElement("div");
      legend.className = "plot-legend";
      const series = metric.series.map(line => {
        const track = tab === "errors" ? data.tracks[line.method] : null;
        const color = track ? cssColor(track) : line.color;
        const tag = document.createElement("span");
        tag.textContent = track?.name ?? line.label;
        const value = document.createElement("output");
        value.setAttribute("aria-live", "off");
        tag.append(value);
        tag.style.setProperty("--line-color", color);
        legend.append(tag);
        let lo = infinity, hi = -infinity;
        const points = [];
        const stride = Math.max(1, Math.floor(line.values.length / 480));
        line.values.forEach((val, i) => {
          const previous = Number.isFinite(line.values[i - 1]);
          if (!Number.isFinite(val)) {
            if (previous) points.push(i);
            return;
          }
          if (!previous || i % stride === 0 || !Number.isFinite(line.values[i + 1])) points.push(i);
          lo = Math.min(lo, val);
          hi = Math.max(hi, val);
        });
        return {...line, color, tag, value, points, lo, hi};
      });
      block.append(title, legend, canvas);
      this.plots.push({block, canvas, series});
    }
    this.container.replaceChildren(...this.plots.map(plot => plot.block));
  }

  draw(time, layers) {
    for (const {canvas, series} of this.plots ?? []) {
      const pr = sizeCanvas(canvas);
      const ctx = canvas.getContext("2d"), W = canvas.width / pr, H = canvas.height / pr;
      if (W < 48 || H < 32) continue;
      ctx.setTransform(pr, 0, 0, pr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const visible = series.filter(line => {
        line.tag.hidden = !Number.isFinite(line.lo) || Boolean(line.method && !layers[line.method]);
        return !line.tag.hidden;
      });
      if (!visible.length) continue;
      const lo = Math.min(...visible.map(line => line.lo)), hi = Math.max(...visible.map(line => line.hi));
      const pad = Math.max((hi - lo) * .07, .015);
      const low = lo - pad, high = hi + pad;
      const X = t => 36 + t * (W - 44) / this.data.seconds;
      const Y = v => 5 + (high - v) * (H - 12) / (high - low);
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#272727";
      ctx.fillStyle = "#b1b1b1";
      ctx.font = "9px system-ui";
      const format = value => Math.abs(value) >= 10 ? value.toFixed(0) : value.toFixed(1);
      for (let y = 0; y < 3; y++) {
        const v = low + y * (high - low) / 2, p = Y(v);
        ctx.fillText(format(v), 3, p + 3);
        ctx.beginPath();
        ctx.moveTo(36, p); ctx.lineTo(W - 8, p);
        ctx.stroke();
      }
      for (const line of visible) {
        const methodTime = layers.methodTimes?.[line.method] ?? time;
        const sample = sampleIndex(line.times, methodTime);
        const current = methodTime <= line.times[line.times.length - 1] + 1e-5 ? line.values[sample] : undefined;
        const formatted = Number.isFinite(current) ? current.toFixed(2) : "—";
        if (line.value.textContent !== formatted) line.value.textContent = formatted;
        ctx.strokeStyle = line.color;
        ctx.lineWidth = 1.15;
        ctx.beginPath();
        let started = false;
        let last = -1;
        for (const i of line.points) {
          if (i > sample) break;
          last = i;
          if (!Number.isFinite(line.values[i])) { started = false; continue; }
          const x = X(line.times[i]), y = Y(line.values[i]);
          if (started) ctx.lineTo(x, y);
          else ctx.moveTo(x, y);
          started = true;
        }
        if (last < sample && started && Number.isFinite(line.values[sample])) {
          ctx.lineTo(X(line.times[sample]), Y(line.values[sample]));
        }
        ctx.stroke();
        if (Number.isFinite(current)) {
          ctx.fillStyle = line.color;
          ctx.beginPath();
          ctx.arc(X(line.times[sample]), Y(current), 2.5, 0, 2 * Math.PI);
          ctx.fill();
        }
      }
      const cursor = X(time);
      ctx.lineWidth = 1;
      ctx.strokeStyle = "#fff";
      ctx.beginPath();
      ctx.moveTo(cursor, 3);
      ctx.lineTo(cursor, H - 4);
      ctx.stroke();
    }
  }
}
