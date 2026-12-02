const target = document.querySelector("#results-body");
const resultCaption = document.querySelector("#results-caption");
const reset = document.querySelector("#result-reset");
const headers = [...document.querySelectorAll("[data-metric]")];
const selector = document.querySelector("#result-datasets");
const siteHeader = document.querySelector(".site-header");
const resultTooltip = document.createElement("div");
resultTooltip.className = "result-tooltip";
resultTooltip.setAttribute("aria-hidden", "true");
resultTooltip.hidden = true;
document.body.append(resultTooltip);
let activeTrigger, closeTimer;

function closeTooltip() {
  clearTimeout(closeTimer);
  activeTrigger = null;
  resultTooltip.hidden = true;
}

function positionTooltip() {
  if (!activeTrigger) return;
  const anchor = activeTrigger.getBoundingClientRect();
  const bounds = activeTrigger.closest(".results-scroll").getBoundingClientRect();
  const topEdge = Math.max(8, (siteHeader?.getBoundingClientRect().bottom ?? 0) + 8);
  const {offsetWidth: width, offsetHeight: height} = resultTooltip;
  const viewportWidth = document.documentElement.clientWidth;
  if (anchor.bottom <= topEdge || anchor.top >= window.innerHeight ||
      anchor.right <= bounds.left || anchor.left >= bounds.right) {
    closeTooltip();
    return;
  }
  const left = Math.min(Math.max(8, anchor.left, bounds.left), viewportWidth - width - 8);
  const below = anchor.bottom + 6;
  const top = below + height + 8 <= window.innerHeight ? below : Math.max(topEdge, anchor.top - height - 6);
  resultTooltip.style.left = `${left}px`;
  resultTooltip.style.top = `${top}px`;
}

function queueTooltipClose() {
  clearTimeout(closeTimer);
  closeTimer = setTimeout(() => {
    if (!activeTrigger?.matches(":hover, :focus-visible") && !resultTooltip.matches(":hover")) closeTooltip();
  }, 160);
}

resultTooltip.addEventListener("pointerenter", () => clearTimeout(closeTimer));
resultTooltip.addEventListener("pointerleave", queueTooltipClose);
window.addEventListener("scroll", positionTooltip, {capture: true, passive: true});
window.addEventListener("resize", positionTooltip);
document.addEventListener("pointerdown", event => {
  if (activeTrigger && !activeTrigger.contains(event.target) && !resultTooltip.contains(event.target)) closeTooltip();
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && activeTrigger) closeTooltip();
});

function cell(tag, value) {
  const element = document.createElement(tag);
  element.textContent = value;
  return element;
}

function bindTooltip(trigger, id, notes) {
  const description = cell("span", notes.map(([heading, detail]) => `${heading}. ${detail}`).join(" "));
  description.id = id;
  description.hidden = true;
  trigger.setAttribute("aria-describedby", id);
  trigger.after(description);

  function showTooltip() {
    clearTimeout(closeTimer);
    activeTrigger = trigger;
    resultTooltip.replaceChildren(...notes.map(([heading, detail]) => {
      const paragraph = cell("p", detail);
      paragraph.prepend(cell("strong", heading));
      return paragraph;
    }));
    resultTooltip.hidden = false;
    positionTooltip();
  }

  trigger.addEventListener("pointermove", event => {
    if (event.pointerType !== "touch" && activeTrigger !== trigger) showTooltip();
  });
  trigger.addEventListener("pointerleave", queueTooltipClose);
  trigger.addEventListener("focus", () => requestAnimationFrame(() => {
    if (trigger.matches(":focus-visible")) showTooltip();
  }));
  trigger.addEventListener("blur", queueTooltipClose);
  trigger.addEventListener("click", showTooltip);
}

const metricDefinitions = {
  sr: ["Sequence success rate", "Percentage of flights with at least 80% pose coverage and at most 100 m absolute trajectory error."],
  recall: ["Joint pose recall at 5 m and 5°", "Percentage of frames with 3D position error below 5 m and rotation error below 5°. Missing poses count as failures."],
  auc: ["Area under the translation recall curve", "Normalized area under the recall curve for 3D position error thresholds up to 10 m, in percent. Missing poses count as failures."],
  xy: ["Horizontal position error", "Median horizontal position error per flight, in meters."],
  ate: ["Absolute trajectory error", "Root-mean-square 3D position error in map coordinates per flight, in meters."],
  height: ["Height error", "Median absolute difference from the reference height per flight where reconstruction is present, in meters."],
  coverage: ["Coverage within 1 m", "Percentage of evaluated grid locations reconstructed within 1 m of the reference height. Missing predictions count as failures."],
};
document.querySelectorAll("[data-definition]").forEach((trigger, index) => {
  bindTooltip(trigger, `metric-note-${index}`, [metricDefinitions[trigger.dataset.definition]]);
});

try {
  const response = await fetch("media/pose-results.json");
  if (!response.ok) throw new Error(`Results returned HTTP ${response.status}`);
  const {datasets, rows, geometry} = await response.json();
  let dataset = 0, sort = null;

  function methodCell(row, id, datasetName) {
    const label = document.createElement("th");
    label.scope = "row";
    const {protocol} = row;
    if (protocol) {
      const alignment = protocol.alignmentByDataset?.[datasetName] ?? protocol.alignment;
      const notes = [["Alignment", alignment], ["Setup", protocol.setup]];
      const trigger = cell("button", row.name);
      trigger.type = "button";
      trigger.className = "result-method";
      label.append(trigger);
      bindTooltip(trigger, `method-note-${id}`, notes);
    } else {
      label.textContent = row.name;
    }
    if (row.qualification) label.append(cell("small", row.qualification));
    return label;
  }

  function metricCell(value, rank) {
    const element = cell("td", value);
    if (rank) {
      element.dataset.rank = rank;
      element.title = ["", "First", "Second", "Third"][rank] + " place";
    }
    return element;
  }

  function render() {
    if (activeTrigger && target.contains(activeTrigger)) closeTooltip();
    resultCaption.textContent = `${datasets[dataset][0]} · ${datasets[dataset][1]} flights`;
    [...selector.children].forEach((button, index) => button.setAttribute("aria-pressed", String(index === dataset)));
    headers.forEach((button, index) => button.closest("th").setAttribute("aria-sort",
      sort?.metric === index ? (sort.direction === 1 ? "ascending" : "descending") : "none"));
    reset.disabled = !sort;
    const groups = [...new Set(rows.map(row => row.group))];
    const start = dataset * 5;
    const fragment = document.createDocumentFragment();
    for (const group of groups) {
      const groupRows = rows.filter(row => row.group === group);
      const heading = document.createElement("tr");
      const name = cell("th", group);
      name.colSpan = 8;
      name.scope = "rowgroup";
      heading.className = "result-group";
      heading.append(name);
      fragment.append(heading);
      if (sort) {
        const {metric, direction} = sort;
        groupRows.sort((a, b) => {
          const x = a.metrics[start + metric], y = b.metrics[start + metric];
          if (x === null || y === null) return Number(x === null) - Number(y === null);
          return direction * (Number(x) - Number(y));
        });
      }
      for (const row of groupRows) {
        const tr = document.createElement("tr");
        if (row.name.startsWith("OrthoSLAM")) tr.className = "own-result";
        const label = methodCell(row, `pose-${rows.indexOf(row)}`, datasets[dataset][0]);
        tr.append(label, cell("td", row.postHoc ? "Yes" : "—"), cell("td", row.inertial ? "Yes" : "—"));
        tr.append(...row.metrics.slice(start, start + 5).map((value, i) =>
          metricCell(value ?? "—", row.ranks?.[start + i])));
        fragment.append(tr);
      }
    }
    target.replaceChildren(fragment);
  }

  datasets.forEach(([name], index) => {
    const button = cell("button", name);
    button.type = "button";
    button.addEventListener("click", () => { dataset = index; render(); });
    selector.append(button);
  });
  headers.forEach((button, metric) => button.addEventListener("click", () => {
    const direction = sort?.metric === metric ? -sort.direction : metric < 3 ? -1 : 1;
    sort = {metric, direction};
    render();
  }));
  reset.addEventListener("click", () => { sort = null; render(); });
  render();

  document.querySelector("#reconstruction-body").replaceChildren(...geometry.map((row, index) => {
    const tr = document.createElement("tr");
    const label = methodCell(row, `height-${index}`);
    tr.append(label, ...row.metrics.map((value, i) =>
      metricCell(i % 2 ? `${value}%` : `${value} m`, row.ranks?.[i])));
    if (row.name.startsWith("OrthoSLAM")) tr.className = "own-result";
    return tr;
  }));
} catch (error) {
  resultCaption.textContent = "The results could not be loaded.";
  console.error(error);
}

const copyCitation = document.getElementById("copy-citation");
let copyReset;
copyCitation.addEventListener("click", async () => {
  const code = document.getElementById("bibtex");
  try {
    await navigator.clipboard.writeText(code.textContent);
    copyCitation.textContent = "Copied";
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(code);
    selection.removeAllRanges();
    selection.addRange(range);
    copyCitation.textContent = document.execCommand("copy") ? "Copied" : "Citation selected";
  }
  clearTimeout(copyReset);
  copyReset = setTimeout(() => { copyCitation.textContent = "Copy BibTeX"; }, 2200);
});
