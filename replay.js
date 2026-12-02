import {SourceFrames, KeyframeMap, seekableVideoURL} from "./flight-camera.js";
import {FlightScene, rainbowColor, rainbowTrack, sampleIndex} from "./flight-scene.js";
import {CameraFrames, FlightErrors, FlightPlots, readPack, renderMap} from "./flight-panels.js";

const root = document.documentElement;
const theme = document.querySelector("#theme");
const systemTheme = window.matchMedia("(prefers-color-scheme: dark)");

function updateThemeButton() {
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : systemTheme.matches;
  theme.dataset.dark = String(dark);
  const label = dark ? "Use light theme" : "Use dark theme";
  theme.setAttribute("aria-label", label);
  theme.title = label;
}

try {
  const stored = localStorage.getItem("orthoslam-theme");
  if (stored === "light" || stored === "dark") root.dataset.theme = stored;
} catch {}
theme.addEventListener("click", () => {
  root.dataset.theme = theme.dataset.dark === "true" ? "light" : "dark";
  try { localStorage.setItem("orthoslam-theme", root.dataset.theme); } catch {}
  updateThemeButton();
});
systemTheme.addEventListener("change", updateThemeButton);
updateThemeButton();

const header = document.querySelector(".site-header");
const headerContent = document.querySelector("#header-content");
const headerToggle = document.querySelector("#header-toggle");
headerToggle.addEventListener("click", () => {
  const expanded = headerContent.hidden;
  headerContent.hidden = !expanded;
  const label = expanded ? "Hide header" : "Show header";
  headerToggle.setAttribute("aria-expanded", String(expanded));
  headerToggle.setAttribute("aria-label", label);
  headerToggle.title = label;
});
headerToggle.hidden = false;
function updateHeader() {
  header.toggleAttribute("data-scrolled", window.scrollY > 24);
}
window.addEventListener("scroll", updateHeader, {passive: true});
new ResizeObserver(() => {
  root.style.setProperty("--header-height", `${header.offsetHeight}px`);
}).observe(header);
updateHeader();

const get = id => document.getElementById(id);
const paperVideo = get("paper-video");

async function loadPaperMP4() {
  const source = "media/presentation.mp4";
  const time = paperVideo.currentTime;
  const resume = !paperVideo.paused;
  const url = await seekableVideoURL(source).catch(() => source);
  paperVideo.addEventListener("loadedmetadata", () => {
    if (time > 0) paperVideo.currentTime = Math.min(time, paperVideo.duration);
    if (resume) paperVideo.play().catch(() => {});
  }, {once: true});
  paperVideo.src = url;
}

async function loadPaperVideo() {
  const stream = paperVideo.dataset.stream;
  if (stream && paperVideo.canPlayType("application/vnd.apple.mpegurl")) {
    paperVideo.addEventListener("error", loadPaperMP4, {once: true});
    paperVideo.src = stream;
    return;
  }
  if (stream) {
    try {
      const {default: Hls} = await import("./vendor/hls-1.7.4.min.mjs");
      if (Hls.isSupported()) {
        const player = new Hls({maxBufferLength: 24});
        player.on(Hls.Events.ERROR, (_, error) => {
          if (!error.fatal) return;
          loadPaperMP4();
          player.destroy();
        });
        player.loadSource(stream);
        player.attachMedia(paperVideo);
        return;
      }
    } catch (error) {
      console.warn(error);
    }
  }
  loadPaperMP4();
}

const paperVideoObserver = new IntersectionObserver(entries => {
  if (!entries.some(entry => entry.isIntersecting)) return;
  paperVideoObserver.disconnect();
  loadPaperVideo();
}, {rootMargin: "200px"});
paperVideoObserver.observe(paperVideo);

const player = get("flight-player");
const metadata = get("flight-metadata");
const filters = get("dataset-filters");
const sequences = get("sequences");
const flightCatalog = get("flight-catalog");
const catalogHome = get("flight-catalog-home");
const fullscreenCatalog = get("fullscreen-catalog");
const sequenceDrawer = get("sequence-drawer");
const sequenceToggle = get("sequence-toggle");
const count = get("catalog-size");
const position = get("flight-time");
const clock = get("flight-clock");
const cameraClock = get("camera-time");
const speed = get("flight-speed");
const play = get("flight-play");
const startup = get("startup");
const fullscreen = get("full-viewer");
const status = get("flight-status");
const geometry = get("geometry-status");
const metricsButton = get("show-metrics");
const metrics = get("camera-metrics");
const menus = [...player.querySelectorAll(".viewer-menu")];
const tabs = [...get("player-tabs").querySelectorAll("button")];
const checkboxes = [...player.querySelectorAll("input[data-layer]")];
const sceneCanvas = get("flight-scene");
const map = get("flight-map");
const mapTools = get("map-tools");
const mapView = {zoom: 1, x: 0, y: 0};
const legend = get("track-legend");
const errors = new FlightErrors(get("current-errors"));
const plots = new FlightPlots(get("flight-plots"), seek);
const camera = new CameraFrames(get("flight-camera"), redraw);
const datasetOrder = new Map(["UAVScenes", "MovingDrone", "MultiFly"].map((name, index) => [name, index]));
const defaultFlight = "UAVScenes_AMvalley01";

let catalog = [], selected, filter = "All";
let tab = "map", data, image, scene;
let frame = 0, t = 0, lastTick = null, playing = false, pending;
const video = get("flight-video");
const processingReplay = get("processing-replay");
const methodClocks = new Map();
const fullFrames = new SourceFrames(get("flight-camera"), redraw);
const pointCloud = get("point-cloud");
const pointColor = get("point-color");
const baselineLayers = get("baseline-layers");
const baselineSelection = new Set();
const colorOverrides = new Map();
const trailMode = get("trail-mode");
const colorSwatch = get("orthoslam-color");
const colorPalette = get("orthoslam-palette");
const chooseRainbow = get("choose-rainbow");
const chooseSolid = get("choose-solid");
const solidColor = colorPalette.querySelector("input");
const follow = get("scene-follow");
let followName = "Ground truth";
const display = {};
for (const [id, key, unit, denominator] of [
  ["point-size", "pointSize", " px", 1],
  ["map-opacity", "mapOpacity", "%", 100],
  ["trail-width", "trailWidth", " px", 1],
]) {
  const control = get(id);
  const update = () => {
    display[key] = Number(control.value) / denominator;
    get(id + "-value").value = control.value + unit;
    redraw();
  };
  control.addEventListener("input", update);
  display[key] = Number(control.value) / denominator;
}
let cameraSource, liveCaptures = {}, previousMedia;
try {
  scene = new FlightScene(sceneCanvas, redraw);
} catch (error) {
  console.warn(error.message);
}
new ResizeObserver(redraw).observe(get("stage"));

let hover;
for (const canvas of [sceneCanvas, map]) {
  canvas.addEventListener("pointermove", event => {
    hover = !event.buttons && event.pointerType === "mouse" ?
      {canvas, x: event.clientX, y: event.clientY} : null;
    redraw();
  });
  for (const event of ["pointerleave", "pointerdown"]) canvas.addEventListener(event, () => {
    hover = null;
    redraw();
  });
}

function pointerAt(canvas) {
  if (hover?.canvas !== canvas) return;
  const bounds = canvas.getBoundingClientRect();
  const x = hover.x - bounds.left, y = hover.y - bounds.top;
  if (x >= 0 && y >= 0 && x < bounds.width && y < bounds.height) return [x, y];
}

function fitMap() {
  Object.assign(mapView, {zoom: 1, x: 0, y: 0});
  redraw();
}

function zoomMap(factor, x = 0, y = 0) {
  const next = Math.min(12, Math.max(1, mapView.zoom * factor));
  const ratio = next / mapView.zoom;
  mapView.x = x + (mapView.x - x) * ratio;
  mapView.y = y + (mapView.y - y) * ratio;
  mapView.zoom = next;
  redraw();
}

function panMap(x, y) {
  mapView.x += x / map.clientWidth;
  mapView.y += y / map.clientHeight;
  redraw();
}

let mapDrag;
map.addEventListener("pointerdown", event => {
  if (!event.isPrimary || event.button !== 0) return;
  mapDrag = {id: event.pointerId, x: event.clientX, y: event.clientY};
  map.setPointerCapture(event.pointerId);
});
map.addEventListener("pointermove", event => {
  if (mapDrag?.id !== event.pointerId) return;
  panMap(event.clientX - mapDrag.x, event.clientY - mapDrag.y);
  Object.assign(mapDrag, {x: event.clientX, y: event.clientY});
});
map.addEventListener("lostpointercapture", event => {
  if (mapDrag?.id === event.pointerId) mapDrag = undefined;
});
map.addEventListener("wheel", event => {
  event.preventDefault();
  const {left, top, width, height} = map.getBoundingClientRect();
  const delta = event.deltaY * ([1, 16, height][event.deltaMode] ?? 1);
  zoomMap(Math.exp(-delta * .002), (event.clientX - left) / width - .5, (event.clientY - top) / height - .5);
}, {passive: false});
map.addEventListener("keydown", event => {
  switch (event.key) {
    case "+": case "=": zoomMap(1.25); break;
    case "-": zoomMap(.8); break;
    case "ArrowLeft": panMap(-36, 0); break;
    case "ArrowRight": panMap(36, 0); break;
    case "ArrowUp": panMap(0, -36); break;
    case "ArrowDown": panMap(0, 36); break;
    case "Home": fitMap(); break;
    default: return;
  }
  event.preventDefault();
});
get("map-fit").addEventListener("click", fitMap);
get("map-in").addEventListener("click", () => zoomMap(1.25));
get("map-out").addEventListener("click", () => zoomMap(.8));

function showTrackTooltip(id, canvas, pointer, track) {
  const tooltip = get(id);
  tooltip.hidden = !track;
  if (!track) return;
  if (tooltip.textContent !== track.name) tooltip.textContent = track.name;
  tooltip.style.left = Math.max(4, Math.min(pointer[0] + 12, canvas.clientWidth - tooltip.offsetWidth - 4)) + "px";
  tooltip.style.top = canvas.offsetTop + Math.max(4, Math.min(pointer[1] + 12, canvas.clientHeight - tooltip.offsetHeight - 4)) + "px";
}

function draw() {
  frame = 0;
  const layers = Object.fromEntries(checkboxes.map(box => [box.dataset.layer, box.checked && !box.disabled]));
  for (const box of baselineLayers.querySelectorAll("input:checked")) layers[box.value] = true;
  layers.pointCloud = pointCloud.value;
  layers.photoColors = pointColor.value === "photo";
  Object.assign(layers, display);
  layers.trailMode = trailMode.value;
  layers.rainbowTrail = usesRainbow();
  const cameraTime = Math.min(t, data?.seconds ?? 0);
  layers.methodTimes = {};
  if (processingReplay.checked && data) {
    for (const [key, timing] of methodClocks) {
      if (layers[key] || (layers.points && key === layers.pointCloud)) {
        layers.methodTimes[key] = cameraSource.times[sampleIndex(timing.elapsed, t)];
      }
    }
    for (const item of legend.querySelectorAll("[data-timing]")) {
      const key = item.dataset.timing;
      const timing = methodClocks.get(key);
      if (timing) {
        const text = `${timing.fps} fps · frame ${cameraSource.first + sampleIndex(timing.elapsed, t)}`;
        if (item.textContent !== text) item.textContent = text;
      }
    }
  }
  const scenePointer = pointerAt(sceneCanvas);
  const hoveredSceneTrack = data && scene?.render(cameraTime, layers, scenePointer);
  showTrackTooltip("scene-track-tooltip", sceneCanvas, scenePointer, hoveredSceneTrack);
  if (cameraSource?.ext && !cameraSource.video) fullFrames.draw(cameraTime);
  else if (!cameraSource) camera.draw(cameraTime);
  const mapPointer = tab === "map" ? pointerAt(map) : undefined;
  const hoveredMapTrack = tab === "map" ? renderMap(map, image, data, cameraTime, layers, mapView, mapPointer) : undefined;
  if (tab !== "map") plots.draw(cameraTime, layers);
  showTrackTooltip("map-track-tooltip", map, mapPointer, hoveredMapTrack);
  if (!data) return;
  if (!metrics.hidden) errors.draw(cameraTime, layers);
  position.value = t;
  clock.value = `${formatTime(t)} / ${formatTime(Number(position.max))}`;
  position.setAttribute("aria-valuetext", `${t.toFixed(2)} seconds`);
  const cameraFrame = cameraSource && Math.max(0,sampleIndex(cameraSource.times,cameraTime)) + cameraSource.first;
  cameraClock.textContent = (cameraSource ? "Frame "+cameraFrame+" · " : "") + cameraTime.toFixed(1)+" s" +
    (t > data.seconds ? " · End" : "");
  if (cameraSource?.ext && !cameraSource.video) {
    const state=fullFrames.status(cameraTime);
    if (state) cameraClock.textContent=state;
  }
  const key = layers.pointCloud;
  const cloud = data.clouds.find(cloud => cloud.id === key);
  const track = data.tracks[key];
  const times = track?.liveMap?.info.times ?? track?.points?.times;
  let cloudStatus = pointCloud.selectedOptions[0]?.text ?? "";
  if (cloud?.state === "loading") cloudStatus = "Loading cloud…";
  else if (cloud?.state === "error") cloudStatus = "Cloud unavailable";
  else if (times) cloudStatus += ` ${sampleIndex(times, layers.methodTimes[key] ?? cameraTime) + 1}/${times.length}`;
  else if (track?.final) cloudStatus += layers.reveal && track.reveal ? " · Coverage reveal" : " · Final map";
  geometry.textContent = layers.points ? cloudStatus : "";
}

function redraw() {
  if (!frame) frame = requestAnimationFrame(draw);
}

function formatTime(seconds) {
  const whole = Math.floor(seconds + .00001);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function seek(time) {
  if (!data) return;
  t = Math.max(0, Math.min(time, Number(position.max)));
  if (cameraSource?.video) {
    video.currentTime = Math.min(t, data.seconds);
    if (playing && t < data.seconds && video.paused) playVideo();
    if (t >= data.seconds) video.pause();
  }
  lastTick=null;
  redraw();
}

function tick(now) {
  if (!playing || !data) return;
  const elapsed = lastTick === null ? 0 : (now-lastTick)/1000 * Number(speed.value);
  lastTick=now;
  if (cameraSource?.video && t < data.seconds) {
    if (video.readyState && !video.seeking) t = video.ended ? data.seconds : Math.min(video.currentTime, data.seconds);
    if (t === data.seconds) video.pause();
  } else {
    const buffering=t < data.seconds && cameraSource?.ext && !cameraSource.video && fullFrames.status(t)==="Buffering camera";
    if (buffering) {redraw();playback=requestAnimationFrame(tick);return;}
    t+=elapsed;
  }
  const end = Number(position.max);
  t=Math.min(t,end);
  redraw();
  if(t>=end-.00001) setPlaying(false);
  else playback=requestAnimationFrame(tick);
}

let playback=0;
function playVideo() {
  video.playbackRate = Number(speed.value);
  video.play().catch(error => { if (error.name !== "AbortError") setPlaying(false); });
}

function setPlaying(value) {
  if (playing===value) return;
  playing=value;
  play.toggleAttribute("data-alternate", playing);
  setControlLabel(play, playing ? "Pause flight" : "Play flight");
  lastTick=null;
  if (playing) {
    if (cameraSource?.video && t < data.seconds) playVideo();
    playback=requestAnimationFrame(tick);
  } else {
    video.pause(); cancelAnimationFrame(playback);
  }
}
video.addEventListener("seeked",redraw);
speed.onchange=()=>{video.playbackRate=Number(speed.value); lastTick=null;};
processingReplay.addEventListener("change", () => {
  const active = activeTrajectories();
  updateReplayRange(active);
  updateTrackLegend(active);
  redraw();
});
pointColor.onchange=redraw;
baselineLayers.addEventListener("change", event => {
  const box = event.target;
  if (box.type !== "checkbox") return;
  if (box.checked) baselineSelection.add(box.dataset.name);
  else baselineSelection.delete(box.dataset.name);
  updateTrajectoryControls();
  redraw();
});

function setControlLabel(control, label) {
  control.setAttribute("aria-label", label);
  control.dataset.tooltip = label;
}

metricsButton.addEventListener("click", () => {
  metrics.hidden = !metrics.hidden;
  metricsButton.setAttribute("aria-pressed", String(!metrics.hidden));
  setControlLabel(metricsButton, metrics.hidden ? "Show metrics" : "Hide metrics");
  redraw();
});

document.addEventListener("pointerdown", event => {
  for (const menu of menus) {
    if (menu.open && !menu.contains(event.target)) menu.open = false;
  }
});
for (const menu of menus) {
  menu.addEventListener("toggle", () => {
    if (!menu.open) return;
    for (const other of menus) if (other !== menu) other.open = false;
  });
}

function chooseTab(name) {
  tab = name;
  for (const button of tabs) button.setAttribute("aria-pressed", String(button.dataset.tab === tab));
  map.hidden = tab !== "map";
  mapTools.hidden = map.hidden;
  get("flight-plots").hidden = tab === "map";
  if (tab !== "map" && data) plots.set(data, tab);
  redraw();
}

function updateLayers() {
  const terrain = checkboxes.find(box => box.dataset.layer === "dsm");
  const el = get("elevation-legend");
  el.hidden = !data?.elevations || !terrain.checked;
  if (!el.hidden) {
    get("elevation-min").textContent = `${data.elevations[0]} m`;
    get("elevation-max").textContent = `${data.elevations[1]} m`;
  }
  redraw();
}

function activeTrajectories() {
  return Object.entries(data?.tracks ?? {}).filter(([key]) => {
    const box = trajectoryBox(key);
    return box?.checked && !box.disabled;
  });
}

function updateReplayRange(active) {
  if (!data) return;
  let end = data.seconds;
  if (processingReplay.checked) {
    for (const [key] of active) end = Math.max(end, methodClocks.get(key)?.elapsed.at(-1) ?? 0);
  }
  position.max = end;
  if (t > end) {
    setPlaying(false);
    seek(end);
  }
}

function addMethodClock(key, elapsed, device) {
  if (!data.tracks[key] || !cameraSource || !Array.isArray(elapsed) || elapsed.length < 2 ||
      elapsed.length !== cameraSource.times.length || elapsed[0] !== 0 ||
      !elapsed.every((time, i) => Number.isFinite(time) && (!i || time > elapsed[i - 1]))) return;
  const fps = ((elapsed.length - 1) / elapsed.at(-1)).toFixed(1);
  methodClocks.set(key, {elapsed, device, fps});
}

const rainbowLegend = "linear-gradient(to right, " + Array.from({length: 7}, (_, i) =>
  `rgb(${rainbowColor(i / 6).map(value => Math.round(value * 255)).join(",")})`).join(",") + ")";
player.style.setProperty("--trajectory-rainbow", rainbowLegend);
const usesRainbow = () => !colorOverrides.has(data?.tracks[rainbowTrack]?.name);

function updateTrackLegend(active = activeTrajectories()) {
  legend.replaceChildren(...active.map(([key, track]) => {
    const item = document.createElement("li");
    item.style.setProperty("--track-marker",
      key === rainbowTrack && usesRainbow() ? rainbowLegend : `rgb(${track.color.join(",")})`);
    item.textContent = track.name;
    if (processingReplay.checked && methodClocks.size) {
      const note = document.createElement("span");
      const timing = methodClocks.get(key);
      note.className = "track-timing";
      note.dataset.timing = key;
      if (!timing) {
        note.textContent = "Camera sync";
        note.title = key === "reference" ? "Ground truth follows the video" : "Frame timings unavailable";
      } else {
        note.title = ["Recorded processing rate after initialization", timing.device].filter(Boolean).join(" · ");
      }
      item.append(note);
    }
    return item;
  }));
  legend.hidden = !active.length;
}

function updateTrajectoryControls() {
  const selected = baselineLayers.querySelectorAll("input:checked").length;
  get("baseline-count").value = selected ? `${selected} selected` : "";
  const previous = follow.value;
  const active = activeTrajectories();
  follow.replaceChildren(new Option("Off", ""), ...active.map(([key, track]) => new Option(track.name, key)));
  follow.value = active.find(([, track]) => track.name === followName)?.[0] ?? "";
  follow.disabled = !scene || !active.length;
  if (previous !== follow.value) scene?.reset(false, follow.value);
  get("follow-menu").querySelector("summary").toggleAttribute("data-active", Boolean(follow.value));
  updateReplayRange(active);
  updateTrackLegend(active);
}

function trajectoryBox(key) {
  return checkboxes.find(box => box.dataset.layer === key)
    ?? [...baselineLayers.querySelectorAll("input[type=checkbox]")].find(box => box.value === key);
}

function updateControls() {
  const clouds = [...Object.entries(data.tracks)
    .filter(([, track]) => track.liveMap || track.points || track.final)
    .map(([key, track]) => new Option(`${track.name} sparse`, key)),
    ...data.clouds.map(cloud => new Option(cloud.label, cloud.id))];
  const previousCloud = pointCloud.value;
  pointCloud.replaceChildren(...clouds);
  pointCloud.value = clouds.some(option => option.value === previousCloud) ? previousCloud : (clouds[0]?.value ?? "");
  pointCloud.disabled = !scene || clouds.length < 2;
  pointCloud.closest("label").hidden = pointCloud.disabled;
  const reveal = scene && data.tracks.without_dsm?.reveal;
  get("reveal-help").hidden = !reveal;
  for (const box of checkboxes) {
    const key = box.dataset.layer;
    const tracks = Object.values(data.tracks);
    const available = {
      ...data.tracks, ortho: true, dsm: data.terrain, points: scene && clouds.length, reveal,
      frustum: tracks.some(track => track.frustum || track.rays), footprint: tracks.some(track => track.footprint || track.rays),
    };
    box.disabled = !available[key];
    (box.closest(".track-choice") ?? box.closest("label")).hidden = box.disabled;
  }
  const hasErrors = errors.set(data);
  const byTab = {
    map: true, sensors: data.metrics.acceleration || data.metrics.gyroscope || data.metrics.altitude,
    pose: data.metrics.position, errors: hasErrors,
  };
  for (const button of tabs) button.hidden = !byTab[button.dataset.tab];
  startup.hidden = !Object.values(data.tracks).some(track => track.prior?.length);
  chooseTab(byTab[tab] ? tab : "map");
  position.disabled = play.disabled = false;
  processingReplay.disabled = !methodClocks.size;
  processingReplay.closest("label").hidden = processingReplay.disabled;
  get("processing-help").hidden = processingReplay.disabled;
  metricsButton.hidden = !hasErrors;
  get("metrics-help").hidden = metricsButton.hidden;
  if (metricsButton.hidden) {
    metrics.hidden = true;
    metricsButton.setAttribute("aria-pressed", "false");
    setControlLabel(metricsButton, "Show metrics");
  }
  updateTrajectoryControls();
  scene?.reset(false, follow.value);
  updateLayers();
  loadCloud();
}

async function file(path, signal, kind) {
  const response = await fetch(path, {signal});
  if (!response.ok) throw new Error(`Could not open ${path} (HTTP ${response.status}).`);
  return response[kind]();
}

async function loadCloud() {
  const cloud = data?.clouds.find(cloud => cloud.id === pointCloud.value);
  if (!scene || !cloud || cloud.state === "loading" || cloud.state === "ready") {
    redraw();
    return;
  }
  const {signal} = pending;
  cloud.state = "loading";
  redraw();
  try {
    const buffer = await file(cloud.file, signal, "arrayBuffer");
    if (signal.aborted) return;
    if (!cloud.count || buffer.byteLength !== cloud.count * 12) throw new Error(`Invalid point count for ${cloud.file}`);
    scene.setCloud(cloud.id, new Float32Array(buffer));
    cloud.state = "ready";
  } catch (error) {
    if (signal.aborted) return;
    cloud.state = "error";
    console.warn(error);
  }
  redraw();
}
pointCloud.addEventListener("change", loadCloud);

const trackColors = [[155,191,110],[185,149,225],[93,193,174],[225,131,113],[150,174,242],[222,203,113],[196,148,117],[126,197,218],[185,185,185],[210,151,180],[150,184,153],[202,167,98]];
function setComparisonPose(track, row, rays) {
  const points = [], times = [], quaternions = [], gaps = new Set(row.breaks);
  const sourceTimes = row.times ?? (row.cameraIndices
    ? row.cameraIndices.map(index => cameraSource.times[index])
    : cameraSource.times.slice(row.firstCameraIndex, row.firstCameraIndex + row.xyz.length));
  sourceTimes.forEach((time, i) => {
    if (gaps.has(i)) {
      times.push(sourceTimes[i - 1] + .0001);
      points.push(NaN, NaN, NaN);
      quaternions.push(null);
    }
    times.push(time);
    points.push(...row.xyz[i]);
    quaternions.push(row.quaternions?.[i] ?? null);
  });
  track.trajectory = {times, points: new Float32Array(points), quaternions};
  if (quaternions.some(Boolean)) track.rays = rays;
}

function addComparisons(comparisons) {
  const rows = Array.isArray(comparisons) ? comparisons : comparisons?.tracks ?? [];
  const reference = data.tracks.reference;
  if (reference) {
    reference.name = "Ground truth";
    if (comparisons?.reference?.xyz.length) setComparisonPose(reference, comparisons.reference, comparisons.rays);
  }
  for (const [key, row] of Object.entries(comparisons?.estimates ?? {})) {
    const track = data.tracks[key];
    if (track && !track.liveMap && row.xyz.length) setComparisonPose(track, row, comparisons.rays);
  }
  const sparse = data.tracks.without_dsm;
  if (sparse?.final && comparisons?.sparseReveal?.length === sparse.final.length / 3) {
    sparse.reveal = comparisons.sparseReveal;
  }
  baselineLayers.replaceChildren();
  rows.forEach((row,index)=>{
    if (!row.xyz?.length) return;
    const key="baseline"+index;
    const choice = document.createElement("div"), label = document.createElement("label");
    const box = document.createElement("input"), picker = document.createElement("input");
    choice.className = "track-choice";
    box.type = "checkbox";
    box.value = key;
    box.dataset.name = row.name;
    box.checked = baselineSelection.has(row.name);
    picker.type = "color";
    picker.dataset.trackColor = key;
    picker.setAttribute("aria-label", row.name + " color");
    label.append(box);
    choice.append(label, picker);
    const track = {name: row.name, color: [...trackColors[index % trackColors.length]]};
    setComparisonPose(track, row, comparisons?.rays);
    data.tracks[key] = track;
    addMethodClock(key, row.processing?.elapsed, row.processing?.device);
    label.append(document.createTextNode(row.name));
    baselineLayers.append(choice);
  });
  get("baseline-menu").hidden = !baselineLayers.childElementCount;
}

function applyTrackColors() {
  if (!data) return;
  for (const picker of player.querySelectorAll("[data-track-color]")) {
    const track = data.tracks[picker.dataset.trackColor];
    picker.disabled = !track;
    if (!track) continue;
    track.defaultColor ??= [...track.color];
    const color = colorOverrides.get(track.name) ?? track.defaultColor;
    track.color.splice(0, track.color.length, ...color);
    picker.value = "#" + color.map(channel => channel.toString(16).padStart(2, "0")).join("");
  }
  const rainbow = usesRainbow();
  colorSwatch.disabled = solidColor.disabled;
  colorSwatch.style.setProperty("--track-swatch", rainbow ? rainbowLegend : solidColor.value);
  colorSwatch.setAttribute("aria-label", `OrthoSLAM color, ${rainbow ? "Rainbow" : "Solid"}`);
  chooseRainbow.setAttribute("aria-pressed", String(rainbow));
  chooseSolid.setAttribute("aria-pressed", String(!rainbow));
  for (const metric of Object.values(data.metrics)) {
    for (const line of metric.series) {
      line.defaultColor ??= line.color;
      const track = data.tracks[line.method];
      line.color = track && colorOverrides.has(track.name) ? `rgb(${track.color.join(",")})` : line.defaultColor;
    }
  }
  errors.updateColors();
  updateTrackLegend();
  if (tab !== "map") plots.set(data, tab);
  redraw();
}

trailMode.addEventListener("change", redraw);

function setPaletteOpen(open) {
  colorPalette.hidden = !open;
  colorSwatch.setAttribute("aria-expanded", String(open));
}
colorSwatch.addEventListener("click", () => setPaletteOpen(colorPalette.hidden));
get("trajectory-menu").addEventListener("toggle", event => {
  if (!event.target.open) setPaletteOpen(false);
});
chooseRainbow.addEventListener("click", () => {
  colorOverrides.delete(data?.tracks[rainbowTrack]?.name);
  applyTrackColors();
});
chooseSolid.addEventListener("click", () => setTrackColor(solidColor));

function setTrackColor(picker) {
  const track = data?.tracks[picker.dataset.trackColor];
  if (!track) return;
  const color = picker.value.slice(1);
  if (!/^[0-9a-f]{6}$/i.test(color)) return;
  colorOverrides.set(track.name, color.match(/../g).map(channel => parseInt(channel, 16)));
  applyTrackColors();
}
player.addEventListener("input", event => {
  if (event.target.matches("[data-track-color]")) setTrackColor(event.target);
});
get("reset-track-colors").addEventListener("click", () => {
  colorOverrides.clear();
  applyTrackColors();
});

async function loadFlight(preserveTime = false) {
  if (!selected) return;
  pending?.abort();
  const controller = new AbortController();
  pending = controller;
  const signal = controller.signal;
  const nextTime = preserveTime ? t : 0;
  if (!preserveTime) fitMap();
  setPlaying(false);
  data = null;
  methodClocks.clear();
  processingReplay.disabled = true;
  cameraSource=null;
  if (video.src.startsWith("blob:")) URL.revokeObjectURL(video.src);
  video.pause(); video.removeAttribute("src"); video.load(); video.hidden=true;
  get("flight-camera").hidden=false;
  fullFrames.set(null,null); camera.set(null, null);
  redraw();
  play.disabled = position.disabled = follow.disabled = pointCloud.disabled = colorSwatch.disabled = true;
  get("current-errors").textContent = "";
  status.hidden = false;
  status.textContent = "Loading flight…";
  geometry.textContent = "";
  baselineLayers.replaceChildren();
  legend.hidden = true;
  metadata.textContent = `${selected.dataset} · ${selected.scene}`;
  try {
    const key = selected.key;
    const variant = selected.inspection ? `${key}-live` : key;
    let info;
    try {
      info = await file(`catalog/player/${variant}.json`, signal, "json");
    } catch (error) {
      if (variant === key || signal.aborted) throw error;
      info = await file(`catalog/player/${key}.json`, signal, "json");
    }
    const base="catalog/camera/"+key+"/";
    const optional = async (path, packed = false) => {
      const response=await fetch(path,{signal});
      if(response.status===404) return null;
      if(!response.ok) throw Error("Could not open "+path);
      if (packed) return new Response(response.body.pipeThrough(new DecompressionStream("gzip"))).json();
      return response.json();
    };
    const [bytes,bitmap,source,baselines,updates,clouds,sensors]=await Promise.all([
      file(info.file,signal,"arrayBuffer"),
      file(info.orthophoto,signal,"blob").then(blob=>createImageBitmap(blob)),
      optional(base+"index.json"),optional(selected.comparisons ?? base+"comparisons.json", Boolean(selected.comparisons)),
      Promise.all(Object.entries(info.online ? liveCaptures[key] ?? {} : {}).map(async ([arm,path])=>{
        const url=new URL("catalog/camera/"+path,document.baseURI);
        return [arm,url,await file(url,signal,"json")];
      })),
      selected.clouds ? optional(selected.clouds).catch(error => {
        if (!signal.aborted) console.warn(error);
        return null;
      }) : null,
      info.online ? null : optional(base+"sensors.bin", true).catch(error => {
        if (!signal.aborted) console.warn(error);
        return null;
      }),
    ]);
    const cameraURL = source?.video ? await seekableVideoURL(base + source.video, signal) : null;
    let sampled;
    if(!source) sampled=previousMedia?.file===info.media.file ? previousMedia.bytes : await file(info.media.file,signal,"arrayBuffer");
    if(signal.aborted){
      bitmap.close();
      if (cameraURL?.startsWith("blob:")) URL.revokeObjectURL(cameraURL);
      return;
    }
    data=readPack(info,bytes);
    if (sensors) Object.assign(data.metrics, sensors);
    data.clouds = clouds ?? [];
    if (data.tracks.without_dsm) data.tracks.without_dsm.name = "OrthoSLAM";
    if (data.tracks.with_dsm) data.tracks.with_dsm.name = "OrthoSLAM + DSM";
    cameraSource=source;
    const sampledCamera = !source || source.preview;
    get("camera-title").textContent = sampledCamera ? "Camera preview" : "UAV camera";
    video.setAttribute("aria-label", sampledCamera ? "UAV camera preview" : "Full-rate UAV video");
    if(source) {
      data.seconds=source.times.at(-1);
      if(cameraURL){
        video.src=cameraURL; video.hidden=false; get("flight-camera").hidden=true;
      } else fullFrames.set(source,base);
    } else {
      previousMedia={file:info.media.file,bytes:sampled};camera.set(info.media,sampled);
    }
    image?.close();image=bitmap;
    for (const [arm, timing] of Object.entries(data.processing ?? {})) {
      addMethodClock(arm, timing.elapsed, timing.device);
    }
    if(updates.length){
      for(const arm of ["without_dsm","with_dsm"]) data.tracks[arm].final=null;
      for(const [arm,url,record] of updates){
        const track=data.tracks[arm];
        track.liveMap=new KeyframeMap(record,url,signal,redraw);
        if(source){
          track.trajectory={times:source.times,points:new Float32Array(record.poses.flat())};
          methodClocks.delete(arm);
          addMethodClock(arm, record.processing, record.device);
        }
      }
      data.online=true;
    }
    addComparisons(baselines);
    scene?.set(data, image);
    status.hidden = Boolean(scene);
    if (!scene) status.textContent = "3D rendering requires WebGL 2. The camera, map, and plots are available.";
    t = nextTime;
    updateControls();
    applyTrackColors();
    seek(t);
    redraw();
  } catch (error) {
    if (signal.aborted) return;
    status.hidden = false;
    status.textContent = "This flight could not be loaded.";
    const retry = document.createElement("button");
    retry.textContent = "Retry";
    retry.addEventListener("click", () => loadFlight());
    status.append(document.createTextNode(" "), retry);
    console.error(error);
  }
}

function selectFlight(entry) {
  if (!entry || selected?.key === entry.key) return;
  selected = entry;
  renderFlights();
  loadFlight();
}

function renderFlights() {
  const rows = catalog.filter(row => filter === "All" || row.dataset === filter);
  const scroll = sequences.scrollLeft;
  sequences.replaceChildren(...rows.map(row => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sequence";
    button.dataset.sequence = row.key;
    button.setAttribute("aria-pressed", String(row.key === selected?.key));
    const image = document.createElement("img");
    image.src = row.thumbnail;
    image.alt = "";
    image.loading = "lazy";
    const title = document.createElement("span");
    title.textContent = row.scene;
    if (filter === "All" && !filters.hidden) {
      const hint = document.createElement("small");
      hint.textContent = row.dataset;
      title.append(hint);
    }
    button.append(image, title);
    button.addEventListener("click", () => {
      selectFlight(row);
      if (!sequenceDrawer.hidden) {
        setSequenceDrawer(false);
        sequenceToggle.focus({preventScroll: true});
      }
    });
    return button;
  }));
  sequences.scrollLeft = scroll;
  count.value = rows.length > 6 ? `${rows.length} flights` : "";
  count.parentElement.hidden = filters.hidden && !count.value;
}

function renderFilters() {
  const datasets = [...new Set(catalog.map(row => row.dataset))];
  filters.hidden = datasets.length < 2;
  filters.replaceChildren(...["All", ...datasets].map(name => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = name;
    button.setAttribute("aria-pressed", String(name === filter));
    button.addEventListener("click", () => {
      filter = name;
      renderFilters();
      renderFlights();
      if (name !== "All" && selected?.dataset !== name) selectFlight(catalog.find(row => row.dataset === name));
    });
    return button;
  }));
}

let catalogVersion;
async function refreshCatalog() {
  try {
    const response = await fetch("catalog/index.json", {cache: "no-cache"});
    if (!response.ok) throw new Error(`Catalog returned HTTP ${response.status}.`);
    const entries=await response.text();
    const entriesData = JSON.parse(entries);
    const captures = entriesData.some(row => row.inspection) ?
      await fetch("catalog/camera/captures.json", {cache:"no-cache"}) : null;
    const maps=captures?.ok ? await captures.text() : "{}";
    const version=entries+maps;
    const previousUpdates=JSON.stringify(liveCaptures[selected?.key]);
    if (catalogVersion === version) return;
    catalogVersion = version;
    liveCaptures=JSON.parse(maps);
    const rank = row => row.key === defaultFlight ? -1 : (datasetOrder.get(row.dataset) ?? datasetOrder.size);
    catalog = entriesData.sort((a, b) => rank(a) - rank(b));
    if (selected) {
      const updated = catalog.find(row => row.key === selected.key);
      if (updated) {
        const inspectionChanged = selected.inspection !== updated.inspection;
        selected = updated;
        if (!playing && (inspectionChanged || previousUpdates !== JSON.stringify(liveCaptures[selected.key]))) loadFlight(true);
      }
    }
    renderFilters();
    renderFlights();
    if (!selected) selectFlight(catalog[0]);
  } catch (error) {
    if (!selected) status.textContent = "The flight catalog could not be loaded.";
    console.error(error);
  }
}

player.addEventListener("change", event => {
  if (!event.target.matches("input[data-layer]")) return;
  if (data?.tracks[event.target.dataset.layer]) updateTrajectoryControls();
  updateLayers();
});
position.addEventListener("input", () => seek(Number(position.value)));
play.addEventListener("click", () => {
  if (!data) return;
  if (t >= Number(position.max) - .001) seek(0);
  setPlaying(!playing);
});
startup.addEventListener("click", () => { setPlaying(false); seek(0); });
tabs.forEach(button => button.addEventListener("click", () => chooseTab(button.dataset.tab)));
follow.addEventListener("change", () => {
  followName = follow.value ? follow.selectedOptions[0].text : "";
  scene?.reset(false, follow.value);
  get("follow-menu").querySelector("summary").toggleAttribute("data-active", Boolean(follow.value));
  get("follow-menu").open = false;
  get("follow-menu").querySelector("summary").focus({preventScroll: true});
});
get("scene-reset").addEventListener("click", () => {
  followName = "";
  follow.value = "";
  scene?.reset();
  updateTrajectoryControls();
});
get("scene-top").addEventListener("click", () => {
  followName = "";
  follow.value = "";
  scene?.reset(true);
  updateTrajectoryControls();
});
get("scene-in").addEventListener("click", () => scene?.zoom(.8));
get("scene-out").addEventListener("click", () => scene?.zoom(1.25));

let backdrop = [];
function setExpanded(expanded) {
  player.toggleAttribute("data-expanded", expanded);
  if (expanded) {
    player.setAttribute("role", "dialog");
    player.setAttribute("aria-modal", "true");
    player.setAttribute("aria-label", "Flight explorer");
    // Keep the player in place so video playback and the WebGL context stay alive.
    for (let branch = player; branch !== document.body; branch = branch.parentElement) {
      for (const sibling of branch.parentElement.children) {
        if (sibling === branch || sibling.inert) continue;
        sibling.inert = true;
        backdrop.push(sibling);
      }
    }
    fullscreen.focus({preventScroll: true});
  } else {
    player.removeAttribute("role");
    player.removeAttribute("aria-modal");
    player.removeAttribute("aria-label");
    for (const sibling of backdrop) sibling.inert = false;
    backdrop = [];
    fullscreen.focus({preventScroll: true});
  }
  updateFullscreen();
}

function updateFullscreen() {
  const expanded = document.fullscreenElement === player || player.hasAttribute("data-expanded");
  setControlLabel(fullscreen, expanded ? "Exit full screen" : "Full screen");
  fullscreen.toggleAttribute("data-alternate", expanded);
  fullscreen.setAttribute("aria-pressed", String(expanded));
  const host = expanded ? sequenceDrawer : catalogHome;
  if (flightCatalog.parentElement !== host) host.append(flightCatalog);
  fullscreenCatalog.hidden = !expanded;
  if (!expanded) setSequenceDrawer(false);
  redraw();
}

function setSequenceDrawer(open) {
  sequenceDrawer.hidden = !open;
  sequenceToggle.setAttribute("aria-expanded", String(open));
  sequenceToggle.toggleAttribute("data-alternate", open);
  setControlLabel(sequenceToggle, open ? "Hide sequences" : "Show sequences");
}

sequenceToggle.addEventListener("click", () => setSequenceDrawer(sequenceDrawer.hidden));

fullscreen.addEventListener("click", async () => {
  if (player.hasAttribute("data-expanded")) {
    setExpanded(false);
    return;
  }
  if (document.fullscreenElement === player) {
    await document.exitFullscreen();
    return;
  }
  if (document.fullscreenEnabled && player.requestFullscreen) {
    try {
      await player.requestFullscreen();
      return;
    } catch {}
  }
  setExpanded(true);
});
document.addEventListener("fullscreenchange", updateFullscreen);
document.addEventListener("keydown", event => {
  if (event.key !== "Escape") return;
  const menu = menus.find(item => item.open);
  if (menu) {
    menu.open = false;
    menu.querySelector("summary").focus({preventScroll: true});
    event.preventDefault();
  } else if (!sequenceDrawer.hidden) {
    setSequenceDrawer(false);
    sequenceToggle.focus({preventScroll: true});
    event.preventDefault();
  } else if (player.hasAttribute("data-expanded")) {
    event.preventDefault();
    setExpanded(false);
  }
});
updateFullscreen();

const observer = new IntersectionObserver(entries => {
  if (!entries.some(entry => entry.isIntersecting)) return;
  observer.disconnect();
  refreshCatalog();
  setInterval(() => { if (!document.hidden) refreshCatalog(); }, 45_000);
}, {rootMargin: "160px"});
observer.observe(player);
