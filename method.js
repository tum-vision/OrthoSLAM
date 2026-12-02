const get = id => document.getElementById(id);
const overview = get("pipeline-diagram");
const figure = get("method-figure");
const tabs = [...get("method-tabs").querySelectorAll("button")];
const frame = get("method-frame");
const match = get("match-number");
const update = get("ba-update");
const orbit = get("map-orbit");
const factor = get("ba-factor");
const timeline = get("method-progress");
const play = get("pipeline-play");
const pipeline = get("pipeline");
const fullscreen = get("pipeline-fullscreen");
const dialog = get("method-dialog");

const stages = [
  {
    title: "Track features across video frames",
    text: "Patch tracks link the incoming frame to the reference keyframe. Map-anchored tracks help estimate its pose.",
    input: "UAV image and reference keyframe",
    output: "Feature tracks and frame pose",
    length: 26,
    interval: 340,
    color: "--tracked",
  },
  {
    title: "Decide when to add a keyframe",
    text: "Low map support or a long gap triggers a new keyframe.",
    input: "Map tracks and keyframe age",
    output: "Keyframe decision",
    length: 26,
    interval: 340,
    color: "--selected",
  },
  {
    title: "Match a keyframe to the orthophoto",
    text: "Verified image-to-map matches give each landmark a horizontal anchor.",
    input: "Selected keyframe and orthophoto crop",
    output: "Horizontal map anchors (x, y)",
    length: 12,
    interval: 420,
    color: "--matched",
  },
  {
    title: "Refine poses and landmark heights",
    text: "Image rays constrain landmark height. Map matches and onboard sensors constrain the joint update.",
    input: "Image rays, map matches, IMU, relative altitude",
    output: "Refined poses and 3D landmarks",
    length: 8,
    interval: 650,
    color: "--optimized",
  },
  {
    title: "Read out the trajectory and sparse map",
    text: "Landmark heights are relative to the first camera.",
    input: "Refined camera poses and landmark positions",
    output: "Georeferenced trajectory and sparse map",
    length: 11,
    interval: 440,
    color: "--matched",
  },
];
const explanations = {
  views: "Each keyframe contributes a reprojection residual for the same 3D landmark.",
  height: "View changes constrain one shared height above the horizontal anchor.",
  map: "OrthoBA can shift the landmark horizontally to account for map uncertainty.",
  imu: "IMU preintegration links consecutive poses, velocities, and biases.",
  altitude: "Relative altitude constrains vertical camera motion.",
};

const colors = ["#8178cf", "#4196ca", "#54a98d", "#e2ad4c", "#d27665"];
const stageStart = stages.map((_, i) => stages.slice(0, i).reduce((n, stage) => n + stage.length, 0));
const lastTick = stageStart.at(-1) + stages.at(-1).length - 1;
const arrowId = color => `method-arrow${color}`;
const media = name => `media/method-${name}.webp`;
const label = (x, y, text, kind = "", align = "start") =>
  `<text x="${x}" y="${y}" class="${kind}" text-anchor="${align}">${text}</text>`;
const line = (a, b, stroke = "var(--border)", width = 1, extra = "") =>
  `<line x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${stroke}" stroke-width="${width}" ${extra}/>`;
const dot = ([x, y], r, fill, extra = "") =>
  `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}" ${extra}/>`;
const polyline = (points, color, width = 1) =>
  `<polyline points="${points.map(point => point.join(",")).join(" ")}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
const photo = (name, [x, y, width, height], kind = "") =>
  `<image class="${kind}" x="${x}" y="${y}" width="${width}" height="${height}" preserveAspectRatio="none" href="${media(name)}"/>`;
const imagePoint = ([x, y, width, height], [u, v]) => [x + width * u, y + height * v];
const planeSurface = "var(--page)";
let data, pairs, step = 0, timer, drag;

function tile(name, index, [x, y, width, height]) {
  const rows = Math.ceil((name === "flight" ? data.records.length : data.views.length) / 4);
  const tileX = index % 4 * 260, tileY = Math.floor(index / 4) * 195;
  return `<svg x="${x}" y="${y}" width="${width}" height="${height}" viewBox="${tileX} ${tileY} 260 195" preserveAspectRatio="none" overflow="hidden">
    <image width="1040" height="${195 * rows}" href="${media(name)}"/></svg>`;
}

function stageNode(index, x, y, width, height, content) {
  return `<g class="stage-node" data-step="${index}" style="--stage-color:var(${stages[index].color})">
    <rect x="${x}" y="${y}" width="${width}" height="${height}" rx="7"/>${content}</g>`;
}

function buildOverview() {
  const arrowColors = new Set(["--border", ...stages.map(stage => stage.color)]);
  const arrows = [...arrowColors].map(color =>
    `<marker id="${arrowId(color)}" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto">
      <path d="M1 1l5 2-5 2" fill="none" stroke="var(${color})"/>
    </marker>`).join("");
  const route = (path, index, extra = "") =>
    `<path d="${path}" class="flow ${extra}" data-route="${index}"/>`;
  const thumbnails = [0, 3, 6].map((view, i) => tile("views", view, [436 + i * 92, 91 + (i === 1 ? 8 : 0), 68, 51])).join("");
  const rays = [0, 3, 6].map((view, i) =>
    line(imagePoint([436 + i * 92, 91 + (i === 1 ? 8 : 0), 68, 51], data.observations[view]),
      [560, 201], colors[i], 1.5)).join("");
  const grid = `<g transform="matrix(258 5 -37 49 455 209)">${photo("scene", [0, 0, 1, 1], "ground")}</g>`;
  const cameras = data.cameras.at(-1);
  const east = cameras.map(point => point[0]);
  const north = cameras.map(point => point[1]);
  const left = Math.min(...east), right = Math.max(...east);
  const bottom = Math.min(...north), top = Math.max(...north);
  const path = cameras.map(([x, y]) => [
    842 + (right - x) / (right - left || 1) * 220,
    105 + (top - y) / (top - bottom || 1) * 42,
  ]);
  const pathPictures = path.map((p, i) => frustum(p, colors[i % colors.length], 6)).join("");
  overview.innerHTML = `
    <defs>${arrows}</defs>
    <rect class="diagram-panel" x="14" y="14" width="377" height="302" rx="10"/>
    <rect class="diagram-panel" x="407" y="14" width="356" height="302" rx="10"/>
    <rect class="diagram-panel" x="779" y="14" width="327" height="302" rx="10"/>
    ${label(32, 43, "Front end", "heading")}
    ${label(425, 43, "OrthoBA back end", "heading")}
    ${label(798, 43, "Outputs", "heading")}
    ${tile("flight", 1, [32, 76, 94, 71])}
    ${label(79, 164, "UAV video", "small", "middle")}
    ${photo("map-match", [32, 197, 94, 78], "ground")}
    ${label(79, 291, "Orthophoto", "small", "middle")}
    ${route("M126 115H141", 0)}
    ${stageNode(0, 142, 81, 109, 68, label(196, 109, "Track", "heading", "middle") + label(196, 131, "features", "", "middle"))}
    ${route("M252 115H265", 1)}
    ${stageNode(1, 266, 81, 109, 68, label(320, 109, "Select", "heading", "middle") + label(320, 131, "keyframes", "", "middle"))}
    ${route("M320 150V194", 2)}
    ${route("M126 235H265", 2)}
    ${stageNode(2, 266, 195, 109, 68, label(320, 224, "Match to", "heading", "middle") + label(320, 246, "orthophoto", "", "middle"))}
    ${route("M376 235H416", 2)}
    ${route("M376 115H416", 1)}
    ${route("M415 182H196V151", 3, "feedback")}
    ${label(202, 177, "Refined geometry", "small")}
    ${label(184, 289, "IMU + relative altitude", "small")}
    ${route("M325 285H418", 3)}
    ${stageNode(3, 418, 56, 334, 247, `
      ${label(438, 78, "Sliding window", "small")}
      ${thumbnails}
      ${grid}
      ${rays}
      ${line([560, 230], [560, 201], "var(--matched)", 2)}
      ${dot([560, 230], 3, "var(--matched)")}
      ${dot([560, 201], 4, "var(--optimized)")}
      ${label(432, 202, "XY anchor", "small")}
      ${label(592, 200, "Shared height", "small")}
      ${label(585, 287, "Joint pose + landmark refinement", "heading", "middle")}
    `)}
    ${route("M752 165H792", 4)}
    ${stageNode(4, 793, 56, 300, 247, `
      ${label(814, 82, "Georeferenced poses", "heading")}
      ${polyline(path, "var(--matched)", 2)}
      ${pathPictures}
      ${label(814, 183, "Sparse 3D landmarks", "heading")}
      ${reconstruction(7, -29, [835, 188, 226, 105], false)}
    `)}
    <circle id="pipeline-flow-marker" r="3.4" aria-hidden="true" pointer-events="none"/>`;
}

function drawTracking(index, choosingKeyframe) {
  const record = data.records[index];
  const anchorIndex = data.records.findIndex(item => item.frame === record.anchor);
  const reference = data.records[anchorIndex];
  const currentBox = choosingKeyframe ? [20, 55, 265, 199] : [328, 55, 226, 170];
  const referenceBox = [46, 55, 226, 170];
  const activeColor = record.selected ? "var(--selected)" : "var(--matched)";
  if (choosingKeyframe) {
    const x = i => 335 + i * 9.25;
    const y = value => 222 - (value - 194) * 7;
    const samples = data.records.slice(1);
    const graph = samples.map((item, i) => [x(i), y(item.support)]);
    const cursor = graph[index - 1];
    const decisions = samples.flatMap((item, i) => item.selected
      ? [line([x(i), 88], [x(i), 230], "var(--selected)", 1, 'stroke-dasharray="3 4"'), dot(graph[i], 4, "var(--selected)")]
      : []);
    const reason = record.selected ? (record.support < data.threshold ? "Support fell below threshold" : "Maximum interval reached") : "Keep tracking";
    return label(20, 33, "Incoming UAV frame", "heading") + tile("flight", index, currentBox) +
      record.tracks.map(([, u, v]) => dot(imagePoint(currentBox, [u, v]), 1.6, activeColor)).join("") +
      label(326, 33, "Map-track support", "heading") +
      label(326, 61, `${record.support} tracks · ${record.frame - record.anchor} / ${data.maxInterval} frames`) +
      line([330, y(data.threshold)], [573, y(data.threshold)], "var(--border)", 1.5, 'stroke-dasharray="5 4"') +
      label(572, y(data.threshold) + 20, `${data.threshold}-track threshold`, "small", "end") +
      polyline(graph, "var(--pipeline-edge)", 2) + polyline(graph.slice(0, index), "var(--matched)", 2.5) +
      decisions.join("") + dot(cursor, 5, activeColor) +
      label(335, 248, samples[0].frame, "small") + label(568, 248, samples.at(-1).frame, "small", "end") +
      label(20, 282, reason, "heading") +
      label(573, 282, record.selected ? "New keyframe" : `Reference frame ${record.anchor}`, "small", "end");
  }
  const referenceTracks = new Map(reference.tracks.map(([id, u, v]) => [id, [u, v]]));
  const shared = record.tracks.filter(([id]) => referenceTracks.has(id));
  const spacing = Math.max(1, Math.ceil(shared.length / 24));
  const traces = shared.filter((_, i) => i % spacing === 0).map(([id, u, v], i) => {
    const a = imagePoint(referenceBox, referenceTracks.get(id));
    const b = imagePoint(currentBox, [u, v]);
    const color = colors[i % colors.length];
    return line(a, b, color, 1, 'opacity=".68"') + dot(a, 2.5, color) + dot(b, 2.5, color);
  }).join("");
  const strip = Array.from({length: 8}, (_, i) => {
    const k = Math.max(0, index - 7 + i);
    return tile("flight", k, [46 + i * 66, 246, 46, 35]);
  }).join("");
  return label(46, 30, `Reference keyframe ${record.anchor}`, "heading") +
    label(328, 30, `Current frame ${record.frame}`, "heading") +
    tile("flight", anchorIndex, referenceBox) + tile("flight", index, currentBox) + traces + strip;
}

function drawMatches(index) {
  const keyframe = [25, 55, 275, 206], map = [347, 55, 206, 206];
  const points = pairs.map(([a, b]) => [imagePoint(keyframe, a), imagePoint(map, b)]);
  const traces = points.map(([a, b], i) => {
    const selected = index === i;
    const color = selected ? "var(--selected)" : colors[i % colors.length];
    const alpha = selected ? 1 : .46;
    return `<g opacity="${alpha}">${line(a, b, color, selected ? 3 : 1)}${dot(a, selected ? 5 : 3, color)}${dot(b, selected ? 5 : 3, color)}</g>`;
  }).join("");
  const hits = points.flatMap(([a, b], i) => [a, b].map(point => dot(point, 9, "transparent", `data-match="${i + 1}"`))).join("");
  return label(25, 30, "UAV keyframe", "heading") + label(347, 30, "Orthophoto crop", "heading") +
    photo("keyframe", keyframe) + photo("map-match", map, "ground") + traces + hits +
    label(347, 285, "Matched map coordinates (x, y)", "small");
}

function geometryProjection(angle, box, sceneHeight) {
  const [left, bottom, right, top] = data.bounds;
  const corners = [[left, top], [right, top], [right, bottom], [left, bottom]]
    .map(point => [...point, data.ground]);
  const yaw = angle * Math.PI / 180;
  const c = Math.cos(yaw), s = Math.sin(yaw);
  const project = ([x, y, z]) => [c * x - s * y, .43 * (s * x + c * y) - sceneHeight * (z - data.ground)];
  const bounds = [...corners, ...data.cameras[0]].map(project);
  const xs = bounds.map(p => p[0]), ys = bounds.map(p => p[1]);
  const x1 = Math.min(...xs), x2 = Math.max(...xs), y1 = Math.min(...ys), y2 = Math.max(...ys);
  const [leftPx, topPx, width, height] = box;
  const scale = Math.min(width / (x2 - x1), height / (y2 - y1));
  return {
    corners,
    locate(point) {
      const [x, y] = project(point);
      return [leftPx + width / 2 + (x - (x1 + x2) / 2) * scale,
              topPx + height / 2 + (y - (y1 + y2) / 2) * scale];
    },
  };
}

function orthophotoPlane(projection) {
  const [a, b, c, d] = projection.corners.map(projection.locate);
  const matrix = [b[0] - a[0], b[1] - a[1], d[0] - a[0], d[1] - a[1], ...a];
  return `<g transform="matrix(${matrix.join(" ")})">${photo("scene", [0, 0, 1, 1], "ground")}</g>
    <polygon class="map-tint" points="${[a, b, c, d].map(point => point.join(",")).join(" ")}"/>`;
}

function frustum([x, y], color, size) {
  return `<path d="M${x} ${y}l${-size} ${size * 1.2}h${2 * size}Z" stroke="${color}" fill="${planeSurface}" stroke-width="1.3"/>`;
}

function reconstruction(index, angle, box, showPath = true) {
  const projection = geometryProjection(angle, box, showPath ? .8 : .22);
  let content = orthophotoPlane(projection);
  const points = data.points[index];
  content += points.flatMap((point, i) => point
    ? [dot(projection.locate(point), showPath ? 2.3 : 1.3, `rgb(${data.colors[i].join(",")})`,
      'stroke="var(--page)" stroke-width=".5"')]
    : []).join("");
  if (showPath) {
    const poses = data.cameras[index].map(projection.locate);
    content += polyline(poses, "var(--matched)", 2);
    poses.forEach((point, i) => { content += frustum(point, colors[i % colors.length], 6); });
  }
  return content;
}

function drawBundle(index) {
  const now = data.steps[index];
  const projection = geometryProjection(-27, [40, 122, 490, 151], 0);
  const currentPoint = data.points[index][data.landmark];
  const ground = projection.locate([...currentPoint.slice(0, 2), data.ground]);
  const anchor = projection.locate([...data.anchor, data.ground]);
  const height = p => Math.max(1, p[2] - data.ground) * 13;
  const point = [ground[0], ground[1] - height(currentPoint)];
  const tracks = [...data.initial, ...data.views.flatMap((view, i) =>
    view > data.views[data.initial.at(-1)] && view <= now ? [i] : [])];
  const cards = tracks.map((view, i) => {
    const box = [38 + i * 106, 42 + 8 * Math.sin(i), 80, 60];
    return {box, view, observation: imagePoint(box, data.observations[view]), color: colors[i % colors.length]};
  });
  let content = orthophotoPlane(projection);
  const show = (...keys) => factor.value === "all" || keys.includes(factor.value);
  if (show("height", "views")) {
    content += cards.map(({observation, color}) => line(observation, point, color, 1.6, 'opacity=".76"')).join("");
  }
  if (show("height", "map")) {
    content += line(ground, point, "var(--matched)", 2) + dot(ground, 3, "var(--matched)");
    content += line(anchor, ground, "var(--selected)", 2) + dot(anchor, 4, "var(--selected)");
    content += label(anchor[0] + 11, anchor[1] + 18, "Orthophoto anchor", "small");
  }
  content += cards.map(({box, view, observation, color}) =>
    tile("views", view, box) + dot(observation, 3.5, color) +
    label(box[0] + box[2] / 2, 30, `Frame ${data.views[view]}`, "small", "middle")).join("");
  if (show("imu") && factor.value !== "all") {
    const links = cards.map(({box, color}) => [box[0] + box[2] / 2, box[1] + box[3] + 12, color]);
    content += polyline(links.map(([x, y]) => [x, y]), "var(--optimized)", 2);
    content += links.map(([x, y, color]) => dot([x, y], 4, color)).join("");
    content += label(38, 151, "Preintegrated IMU between keyframes", "heading");
  }
  if (factor.value === "altitude") {
    const altitude = tracks.map((view, i) => [78 + i * 106, 171 - (data.cameras[index][view][2] - data.cameras[index][tracks[0]][2]) * 20]);
    content += polyline(altitude, "var(--optimized)", 2) + altitude.map(p => dot(p, 4, "var(--optimized)")).join("");
    content += label(38, 145, "Relative camera heights", "heading");
  }
  const delta = currentPoint[2] - data.points[0][data.landmark][2];
  const shift = 100 * Math.hypot(currentPoint[0] - data.anchor[0], currentPoint[1] - data.anchor[1]);
  const detail = factor.value === "map" ? `Map correction ${shift.toFixed(1)} cm` : `Landmark height change ${delta.toFixed(2)} m`;
  return content + dot(point, 5, "var(--optimized)") + label(22, 285, detail, "heading") +
    label(578, 285, `Update at frame ${now}`, "small", "end");
}

function revealOverviewStage() {
  const scroller = overview.parentElement;
  const node = overview.querySelector(".stage-node[data-active]");
  if (!node || scroller.scrollWidth <= scroller.clientWidth) return;
  const {left, right} = node.getBoundingClientRect();
  const viewport = scroller.getBoundingClientRect();
  if (left < viewport.left || right > viewport.right) {
    scroller.scrollLeft += (left + right - viewport.left - viewport.right) / 2;
  }
}

function render() {
  const selected = stages[step];
  const i = Number(frame.value) - data.records[1].frame + 1;
  const matchIndex = Number(match.value) - 1;
  const updateIndex = Number(update.value);
  const angle = Number(orbit.value);
  tabs.forEach((button, index) => button.setAttribute("aria-pressed", String(index === step)));
  const changedStage = Number(overview.querySelector(".stage-node[data-active]")?.dataset.step) !== step;
  for (const node of overview.querySelectorAll(".stage-node")) node.toggleAttribute("data-active", Number(node.dataset.step) === step);
  if (changedStage) revealOverviewStage();
  for (const node of overview.querySelectorAll("[data-route]")) {
    const active = Number(node.dataset.route) === step;
    node.classList.toggle("highlight", active);
    node.style.setProperty("--stage-color", `var(${selected.color})`);
    const stroke = active ? selected.color : node.classList.contains("feedback") ? "--matched" : "--border";
    node.setAttribute("marker-end", `url(#${arrowId(stroke)})`);
  }
  const route = overview.querySelector("[data-route].highlight");
  const marker = get("pipeline-flow-marker");
  const fraction = (Number(timeline.value) - stageStart[step]) / (selected.length - 1);
  const location = route.getPointAtLength(route.getTotalLength() * fraction);
  marker.setAttribute("cx", location.x);
  marker.setAttribute("cy", location.y);
  marker.setAttribute("fill", `var(${selected.color})`);
  get("pipeline-title").textContent = selected.title;
  get("pipeline-text").textContent = step === 3 && factor.value !== "all" ? explanations[factor.value] : selected.text;
  get("pipeline-input").textContent = selected.input;
  get("pipeline-output").textContent = selected.output;
  get("method-frame-value").value = frame.value;
  get("match-value").value = `${matchIndex + 1} / ${pairs.length}`;
  get("ba-frame").value = "Frame " + data.steps[updateIndex];
  get("orbit-value").value = `${angle}°`;
  get("track-control").hidden = step > 1;
  get("match-control").hidden = step !== 2;
  get("window-control").hidden = get("factor-control").hidden = step !== 3;
  get("orbit-control").hidden = step !== 4;
  figure.dataset.step = step;
  figure.setAttribute("aria-label", selected.title);
  if (step < 2) figure.innerHTML = drawTracking(i, step === 1);
  if (step === 2) figure.innerHTML = drawMatches(matchIndex);
  if (step === 3) figure.innerHTML = drawBundle(updateIndex);
  if (step === 4) figure.innerHTML = label(24, 28, "Georeferenced poses and sparse landmarks", "heading") +
    reconstruction(data.steps.length - 1, angle, [40, 48, 520, 220]);
}

function seek(tick) {
  timeline.value = tick;
  step = stageStart.findLastIndex(start => tick >= start);
  const index = tick - stageStart[step];
  if (step < 2) frame.value = data.records[index + 1].frame;
  if (step === 2) match.value = index + 1;
  if (step === 3) update.value = index;
  if (step === 4) orbit.value = -29 + index * 12;
  render();
}

function setIcon(control, icon, label) {
  control.querySelector("use").setAttribute("href", `#viewer-${icon}`);
  control.setAttribute("aria-label", label);
}

function pause() {
  clearTimeout(timer);
  timer = null;
  setIcon(play, "play", "Play walkthrough");
}

function scheduleAdvance() {
  clearTimeout(timer);
  timer = setTimeout(() => {
    const next = Math.min(Number(timeline.value) + 1, lastTick);
    seek(next);
    if (next === lastTick) pause();
    else scheduleAdvance();
  }, stages[step].interval);
}

function start() {
  if (Number(timeline.value) === lastTick) seek(0);
  setIcon(play, "pause", "Pause walkthrough");
  scheduleAdvance();
}

function selectStep(index) {
  pause();
  seek(stageStart[index]);
}

function updateFullscreen() {
  const active = document.fullscreenElement === pipeline || dialog.open;
  setIcon(fullscreen, active ? "exit" : "full", active ? "Exit full screen" : "Full screen");
  fullscreen.setAttribute("aria-pressed", String(active));
  if (active) revealOverviewStage();
}

fullscreen.addEventListener("click", async () => {
  if (dialog.open) {
    dialog.close();
    return;
  }
  if (document.fullscreenElement === pipeline) {
    await document.exitFullscreen();
    return;
  }
  if (document.fullscreenEnabled && pipeline.requestFullscreen) {
    try {
      await pipeline.requestFullscreen();
      return;
    } catch {}
  }
  dialog.append(pipeline);
  dialog.showModal();
  updateFullscreen();
  fullscreen.focus({preventScroll: true});
});
document.addEventListener("fullscreenchange", updateFullscreen);
dialog.addEventListener("close", () => {
  dialog.before(pipeline);
  updateFullscreen();
  fullscreen.focus({preventScroll: true});
});

function connectControls() {
  timeline.max = lastTick;
  match.max = pairs.length;
  update.max = data.steps.length - 1;
  frame.min = data.records[1].frame;
  frame.max = data.records.at(-1).frame;
  tabs.forEach((button, i) => button.addEventListener("click", () => selectStep(i)));
  overview.addEventListener("click", event => {
    const node = event.target.closest(".stage-node");
    if (node) selectStep(Number(node.dataset.step));
  });
  play.addEventListener("click", () => timer ? pause() : start());
  timeline.addEventListener("input", () => {
    seek(Number(timeline.value));
    if (timer) scheduleAdvance();
  });
  for (const [control, tick] of [
    [frame, () => Number(frame.value) - data.records[1].frame],
    [match, () => Number(match.value) - 1],
    [update, () => Number(update.value)],
    [orbit, () => Math.min(stages[4].length - 1, Math.max(0, Math.round((Number(orbit.value) + 29) / 12)))],
  ]) control.addEventListener("input", () => { pause(); timeline.value = stageStart[step] + tick(); render(); });
  factor.addEventListener("change", () => { pause(); render(); });
  figure.addEventListener("click", event => {
    if (!event.target.dataset.match) return;
    match.value = event.target.dataset.match;
    match.dispatchEvent(new Event("input"));
  });
  figure.addEventListener("pointerdown", event => {
    if (step !== 4) return;
    drag = event.clientX;
    figure.setPointerCapture(event.pointerId);
  });
  figure.addEventListener("pointermove", event => {
    if (step !== 4 || drag === undefined) return;
    orbit.value = ((Number(orbit.value) + event.clientX - drag + 540) % 360) - 180;
    drag = event.clientX;
    orbit.dispatchEvent(new Event("input"));
  });
  figure.addEventListener("lostpointercapture", () => { drag = undefined; });
}

try {
  const responses = await Promise.all(["media/method-pipeline.json", "media/method-data.json"].map(path => fetch(path)));
  if (responses.some(response => !response.ok)) throw new Error("Pipeline assets could not be loaded.");
  const [pipelineData, matches] = await Promise.all(responses.map(response => response.json()));
  data = pipelineData;
  pairs = matches.matches;
  buildOverview();
  connectControls();
  seek(0);
  const visibleFraction = 0.2;
  const autoplay = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.intersectionRatio >= visibleFraction)) return;
    autoplay.disconnect();
    start();
  }, {threshold: visibleFraction});
  pipeline.addEventListener("pointerdown", () => autoplay.disconnect(), {once: true});
  pipeline.addEventListener("keydown", () => autoplay.disconnect(), {once: true});
  autoplay.observe(figure);
} catch (error) {
  for (const control of pipeline.querySelectorAll("button, input, select")) control.disabled = control !== fullscreen;
  get("pipeline-text").textContent = "The interactive example could not be loaded.";
  const fallback = new Image();
  fallback.src = "media/method.webp";
  fallback.alt = "OrthoSLAM paper pipeline figure";
  get("pipeline-overview").replaceChildren(fallback);
  console.error(error);
}
