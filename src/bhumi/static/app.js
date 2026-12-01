/* Bhumi frontend — fetches JSON from API endpoints and renders Plotly charts. */

const PLOTLY_BG = "#1a1d27";
const PLOTLY_GRID = "#2a2d3a";
const PLOTLY_TEXT = "#e0e0e8";
const PLOTLY_DIM = "#8888a0";
const PLOTLY_ACCENT = "#6ea8fe";
const PLOTLY_HIGHLIGHT = "#ffd866";

/** Shared Plotly layout defaults for dark theme. */
function baseLayout(title, xLabel, yLabel, extra = {}) {
  return {
    title: { text: title, font: { color: PLOTLY_TEXT, size: 14 } },
    paper_bgcolor: PLOTLY_BG,
    plot_bgcolor: PLOTLY_BG,
    font: { color: PLOTLY_TEXT, size: 11 },
    margin: { t: 40, r: 20, b: 50, l: 60 },
    xaxis: {
      title: xLabel,
      gridcolor: PLOTLY_GRID,
      zerolinecolor: PLOTLY_GRID,
      color: PLOTLY_DIM,
    },
    yaxis: {
      title: yLabel,
      gridcolor: PLOTLY_GRID,
      zerolinecolor: PLOTLY_GRID,
      color: PLOTLY_DIM,
    },
    ...extra,
  };
}

/** Fetch JSON from an API endpoint, return null on error. */
async function apiFetch(path) {
  try {
    const resp = await fetch(path);
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const body = await resp.json();
        if (body.detail) detail += `: ${body.detail}`;
      } catch (_) {}
      console.error("API error:", path, detail);
      return null;
    }
    return await resp.json();
  } catch (e) {
    console.error("API error:", path, e);
    return null;
  }
}

/** Build an HTML table body from key-value pairs. */
function buildTableHTML(rows) {
  return (
    "<tbody>" +
    rows
      .map(
        ([label, value]) =>
          `<tr><td class="label">${label}</td><td>${value}</td></tr>`,
      )
      .join("") +
    "</tbody>"
  );
}

// ---------------------------------------------------------------------------
// CMD Plot
// ---------------------------------------------------------------------------

async function loadCMD() {
  const container = document.getElementById("cmd-plot");

  // Fetch API data and precomputed density in parallel
  const [data, cmdDen] = await Promise.all([
    apiFetch(`${API_BASE}/cmd/${SOURCE_ID}`),
    fetchDensity(`/static/${RELEASE}/cmd_density.json`),
  ]);

  if (!data) {
    container.innerHTML = '<p class="loading">CMD data not available.</p>';
    return;
  }

  // Precomputed all-sky density as heatmap background
  const traces = [];
  if (cmdDen) {
    traces.push({
      x: cmdDen.x,
      y: cmdDen.y,
      z: cmdDen.z,
      type: "heatmap",
      colorscale: [
        [0.0, "rgba(10,10,30,0)"],
        [0.2, "rgba(30,50,90,0.5)"],
        [0.4, "rgba(50,100,140,0.6)"],
        [0.6, "rgba(80,160,180,0.7)"],
        [0.8, "rgba(150,210,200,0.8)"],
        [1.0, "rgba(240,250,240,0.9)"],
      ],
      showscale: false,
      hoverinfo: "skip",
      zsmooth: "best",
      connectgaps: false,
      name: "All Gaia (S/N>8)",
    });
  }

  // Chunk neighbors as scatter with low opacity
  const neighbors = {
    x: data.bp_rp,
    y: data.abs_g,
    mode: "markers",
    type: "scatter",
    marker: {
      color: PLOTLY_ACCENT,
      size: 2,
      opacity: 0.3,
    },
    name: `Chunk (${data.n_stars})`,
    hoverinfo: "skip",
  };
  traces.push(neighbors);

  const target = {
    x: [data.target_bp_rp],
    y: [data.target_abs_g],
    mode: "markers",
    type: "scatter",
    marker: {
      color: PLOTLY_HIGHLIGHT,
      size: 10,
      symbol: "star",
      line: { color: "#fff", width: 1 },
    },
    name: "This source",
  };

  traces.push(target);

  container.innerHTML = "";

  const layout = baseLayout(
    "Color\u2013Magnitude Diagram",
    "BP \u2212 RP (mag)",
    "M<sub>G</sub> (mag)",
    {
      xaxis: {
        title: "BP \u2212 RP (mag)",
        range: [-1, 6],
        gridcolor: PLOTLY_GRID,
        zerolinecolor: PLOTLY_GRID,
        color: PLOTLY_DIM,
      },
      yaxis: {
        title: "M<sub>G</sub> (mag)",
        range: [16, -6],
        gridcolor: PLOTLY_GRID,
        zerolinecolor: PLOTLY_GRID,
        color: PLOTLY_DIM,
      },
      width: 500,
      height: 500,
      showlegend: true,
      legend: { x: 0.02, y: 0.02, bgcolor: "rgba(0,0,0,0)" },
    },
  );

  Plotly.newPlot(container, traces, layout, { responsive: true });
}

// ---------------------------------------------------------------------------
// Spectra (RVS, XP) — shared renderer
// ---------------------------------------------------------------------------

/**
 * Fetch a spectrum ({wavelength, flux, flux_error}) and plot it with a ±1σ
 * band. Hides the whole section if the source has no such spectrum.
 */
async function loadSpectrum({ sectionId, plotId, endpoint, title, yLabel }) {
  const section = document.getElementById(sectionId);
  const container = document.getElementById(plotId);
  if (!section || !container) return;

  const data = await apiFetch(endpoint);
  if (!data) {
    section.style.display = "none";
    return;
  }
  container.innerHTML = "";

  const spectrum = {
    x: data.wavelength,
    y: data.flux,
    mode: "lines",
    type: "scatter",
    line: { color: PLOTLY_ACCENT, width: 1.2 },
    name: "Flux",
  };
  const upper = data.flux.map((f, i) => f + data.flux_error[i]);
  const lower = data.flux.map((f, i) => f - data.flux_error[i]);
  const errorBand = {
    x: data.wavelength.concat([...data.wavelength].reverse()),
    y: upper.concat([...lower].reverse()),
    fill: "toself",
    fillcolor: "rgba(110, 168, 254, 0.15)",
    line: { color: "transparent" },
    type: "scatter",
    name: "±1σ",
    hoverinfo: "skip",
  };

  const layout = baseLayout(title, "Wavelength (nm)", yLabel, {
    showlegend: true,
    legend: { x: 0.02, y: 0.98, bgcolor: "rgba(0,0,0,0)" },
  });
  Plotly.newPlot(container, [errorBand, spectrum], layout, { responsive: true });
}

function loadRVS() {
  return loadSpectrum({
    sectionId: "rvs-section",
    plotId: "rvs-plot",
    endpoint: `${API_BASE}/rvs/${SOURCE_ID}`,
    title: "RVS Mean Spectrum",
    yLabel: "Normalized flux",
  });
}

function loadXP() {
  return loadSpectrum({
    sectionId: "xp-section",
    plotId: "xp-plot",
    endpoint: `${API_BASE}/xp/${SOURCE_ID}`,
    title: "XP Sampled Spectrum (BP/RP)",
    yLabel: "Flux",
  });
}

// ---------------------------------------------------------------------------
// Time series — generic renderer for the payload described in
// releases/base.py (Release.get_timeseries): {kind, n_points, panels: [...]}
// ---------------------------------------------------------------------------

const SERIES_COLORS = {
  G: "#6ea8fe",
  BP: "#6fd3a0",
  RP: "#f08c7a",
};
const SERIES_FALLBACK = ["#6ea8fe", "#f08c7a", "#6fd3a0", "#c9a0ff", "#ffd866"];

function seriesTraces(series, si) {
  const color = SERIES_COLORS[series.name] || SERIES_FALLBACK[si % SERIES_FALLBACK.length];
  const flagged = series.flagged || null;
  const pick = (arr, keep) => (arr ? arr.filter((_, i) => keep(i)) : undefined);
  const isGood = (i) => !flagged || !flagged[i];
  const isBad = (i) => flagged && flagged[i];

  const good = {
    x: pick(series.x, isGood),
    y: pick(series.y, isGood),
    mode: "markers",
    type: "scattergl",
    name: series.name,
    marker: { color, size: 5 },
  };
  if (series.y_err) {
    good.error_y = {
      type: "data",
      array: pick(series.y_err, isGood),
      color,
      thickness: 1,
      width: 0,
    };
  }
  const traces = [good];

  // Flagged points: hidden by default, toggle via the legend
  if (flagged && flagged.some(Boolean)) {
    traces.push({
      x: pick(series.x, isBad),
      y: pick(series.y, isBad),
      mode: "markers",
      type: "scattergl",
      name: `${series.name} (flagged)`,
      marker: { color, size: 5, symbol: "x", opacity: 0.6 },
      visible: "legendonly",
    });
  }
  return traces;
}

/** Phase in [0, 1) of each time for a given period and reference epoch. */
function foldPhase(times, period, t0) {
  return times.map((t) => (t === null ? null : ((((t - t0) / period) % 1) + 1) % 1));
}

const MODEL_COLORS = ["#ffd866", "#f0a0d0", "#a0e0ff"];

/** Plotly traces for one panel, in time or folded on `fold` ({id, period, t0}). */
function panelTraces(panel, fold) {
  const folded = fold && panel.time_axis;
  const traces = [];
  let nModel = 0;
  panel.series.forEach((s, si) => {
    if (s.mode === "lines") {
      // Model curve: in phase mode, only the one for the selected period
      if (folded && s.period_id !== fold.id) return;
      const k = nModel++;
      traces.push({
        x: folded ? s.phase_x : s.x,
        y: folded ? s.phase_y : s.y,
        mode: "lines",
        type: "scattergl",
        name: s.name,
        line: {
          color: MODEL_COLORS[k % MODEL_COLORS.length],
          width: 1.5,
          dash: s.name.includes("(secondary)") ? "dash" : "solid",
        },
        hoverinfo: "skip",
        // In time mode, show the first model; others can be toggled on
        visible: folded || k === 0 ? true : "legendonly",
      });
      return;
    }
    const x = folded ? foldPhase(s.x, fold.period, fold.t0) : s.x;
    traces.push(...seriesTraces({ ...s, x }, si));
  });
  return traces;
}

function panelLayout(panel, fold, nTraces) {
  const folded = fold && panel.time_axis;
  const xLabel = folded ? `Phase (P = ${fold.period.toPrecision(6)} d, ${fold.label})` : panel.x_label;
  const layout = baseLayout(panel.title || "", xLabel, panel.y_label, {
    showlegend: nTraces > 1,
    legend: { orientation: "h", x: 0, y: 1.12, bgcolor: "rgba(0,0,0,0)" },
  });
  if (folded) layout.xaxis.range = [0, 1];
  if (panel.invert_y) layout.yaxis.autorange = "reversed";
  return layout;
}

function renderTimeseries(block, payload) {
  const panelsEl = block.querySelector(".timeseries-panels");
  panelsEl.innerHTML = "";

  // Period selector, if any period is known and a panel has a time axis
  const periods = payload.periods || [];
  let fold = null;
  if (periods.length && payload.panels.some((p) => p.time_axis)) {
    const label = document.createElement("label");
    label.className = "fold-control";
    label.textContent = "View: ";
    const select = document.createElement("select");
    select.appendChild(new Option("Time", ""));
    periods.forEach((p) => {
      select.appendChild(new Option(`Phase — ${p.label} (P = ${p.period.toPrecision(6)} d)`, p.id));
    });
    select.addEventListener("change", () => {
      fold = periods.find((p) => p.id === select.value) || null;
      draw();
    });
    label.appendChild(select);
    panelsEl.appendChild(label);
  }

  const divs = payload.panels.map(() => {
    const div = document.createElement("div");
    div.className = "plot-container";
    panelsEl.appendChild(div);
    return div;
  });

  function draw() {
    payload.panels.forEach((panel, i) => {
      const traces = panelTraces(panel, fold);
      Plotly.react(divs[i], traces, panelLayout(panel, fold, traces.length), { responsive: true });
    });
  }
  draw();

  if (payload.note) {
    const p = document.createElement("p");
    p.className = "note";
    p.textContent = payload.note;
    panelsEl.appendChild(p);
  }
}

async function loadTimeseries() {
  const card = document.getElementById("section-timeseries");
  if (!card) return;

  const blocks = [...card.querySelectorAll(".timeseries-block")];
  const results = await Promise.all(
    blocks.map(async (block) => {
      const payload = await apiFetch(`${API_BASE}/timeseries/${block.dataset.kind}/${SOURCE_ID}`);
      const hasPanels = payload && payload.panels && payload.panels.length;
      if (!hasPanels && !(payload && payload.note)) {
        block.style.display = "none";
        return false;
      }
      // A payload with only a note (e.g. transits without valid RVs) is
      // still shown, so the absence of data is explained.
      renderTimeseries(block, payload);
      return true;
    }),
  );
  // Hide the whole card if the source has no time series of any kind
  if (!results.some(Boolean)) card.style.display = "none";
}

// ---------------------------------------------------------------------------
// Chemical abundance pattern (GSP-Spec), embedded in the page as JSON
// ---------------------------------------------------------------------------

function renderAbundances() {
  const dataEl = document.getElementById("abundance-data");
  const container = document.getElementById("abundance-plot");
  if (!dataEl || !container) return;
  const rows = JSON.parse(dataEl.textContent);
  if (!rows.length) return;

  const measured = rows.filter((r) => r.value !== null);
  const limits = rows.filter((r) => r.value === null && r.upper_limit !== null);
  const errPlus = measured.map((r) => (r.upper !== null ? r.upper - r.value : 0));
  const errMinus = measured.map((r) => (r.lower !== null ? r.value - r.lower : 0));

  const traces = [
    {
      x: measured.map((r) => r.label),
      y: measured.map((r) => r.value),
      error_y: { type: "data", symmetric: false, array: errPlus, arrayminus: errMinus, color: PLOTLY_ACCENT, width: 0 },
      mode: "markers",
      type: "scatter",
      marker: { color: PLOTLY_ACCENT, size: 8 },
      name: "Measured",
      hovertemplate: "%{x} = %{y:.2f}<extra></extra>",
    },
  ];
  if (limits.length) {
    traces.push({
      x: limits.map((r) => r.label),
      y: limits.map((r) => r.upper_limit),
      mode: "markers",
      type: "scatter",
      marker: { color: PLOTLY_DIM, size: 9, symbol: "triangle-down-open" },
      name: "Upper limit",
      hovertemplate: "%{x} < %{y:.2f}<extra></extra>",
    });
  }

  // No plot title: the "Chemical abundances" heading labels it, and a title
  // collides with the Plotly mode bar
  const layout = baseLayout("", "", "Abundance (dex)", {
    height: 300,
    margin: { t: 30, r: 20, b: 50, l: 60 },
    showlegend: limits.length > 0,
    legend: { orientation: "h", x: 0, y: 1.12, bgcolor: "rgba(0,0,0,0)" },
    shapes: [
      { type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { color: PLOTLY_DIM, width: 1, dash: "dot" } },
    ],
  });
  layout.xaxis.categoryorder = "array";
  layout.xaxis.categoryarray = rows.map((r) => r.label);
  container.innerHTML = "";
  Plotly.newPlot(container, traces, layout, { responsive: true });
}

// ---------------------------------------------------------------------------
// Epoch spectra viewer: 2D image or "Joy Division" ridges, loaded on demand.
// Payload format: Release.get_epoch_spectra (releases/base.py).
// ---------------------------------------------------------------------------

const C_KMS = 299792.458;

/** Linear interpolation of (xs, ys) at increasing points xq (null outside/gaps). */
function interpLinear(xq, xs, ys) {
  const out = new Array(xq.length);
  let j = 0;
  for (let i = 0; i < xq.length; i++) {
    const x = xq[i];
    if (x < xs[0] || x > xs[xs.length - 1]) {
      out[i] = null;
      continue;
    }
    while (j < xs.length - 2 && xs[j + 1] < x) j++;
    const y0 = ys[j];
    const y1 = ys[j + 1];
    if (y0 === null || y1 === null) {
      out[i] = null;
      continue;
    }
    out[i] = y0 + ((x - xs[j]) / (xs[j + 1] - xs[j])) * (y1 - y0);
  }
  return out;
}

/** q-th percentile (0-100) of the finite values, for robust scaling. */
function percentile(values, q) {
  const v = values.filter((x) => x !== null && Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return 0;
  return v[Math.min(v.length - 1, Math.max(0, Math.round((q / 100) * (v.length - 1))))];
}

/** Rows for the current state: rest-frame shift and/or residual vs mean. */
function epochRows(payload, state) {
  const wl = payload.wavelength;
  const rows = [];
  const epochs = [];
  let omitted = 0;
  payload.flux.forEach((flux, i) => {
    const ep = payload.epochs[i];
    let f = flux;
    if (state.frame === "rest") {
      if (ep.rv === null) {
        omitted++;
        return;
      }
      // Pixel at observed λ is at λ / (1 + v/c) in the star's rest frame
      const factor = 1 + ep.rv / C_KMS;
      f = interpLinear(wl, wl.map((w) => w / factor), flux);
    }
    if (state.show === "residual") {
      const mean = payload.mean_flux;
      f = f.map((y, k) => (y === null || mean[k] === null ? null : y - mean[k]));
    }
    rows.push(f);
    epochs.push(ep);
  });
  return { rows, epochs, omitted };
}

function epochHover(ep) {
  const rv = ep.rv === null ? "—" : `${ep.rv.toFixed(2)} km/s`;
  return `t = ${ep.time.toFixed(3)} d<br>RV = ${rv}${ep.contaminated ? "<br>contaminated" : ""}`;
}

/** Tick positions for every k-th epoch so labels don't overlap. */
function epochTicks(n, positions, epochs) {
  const every = Math.max(1, Math.ceil(n / 15));
  const vals = [];
  const text = [];
  for (let i = 0; i < n; i += every) {
    vals.push(positions[i]);
    text.push(epochs[i].time.toFixed(1));
  }
  return { tickvals: vals, ticktext: text };
}

function epochImage(div, wl, data, state) {
  const flat = data.rows.flat();
  const n = data.rows.length;
  let zrange;
  let colorscale;
  if (state.show === "residual") {
    const a = Math.max(Math.abs(percentile(flat, 1)), Math.abs(percentile(flat, 99))) || 0.1;
    zrange = [-a, a];
    colorscale = "RdBu";
  } else {
    zrange = [percentile(flat, 1), percentile(flat, 99)];
    colorscale = "Viridis";
  }
  // Categorical rows labelled with time and RV: the hover shows the row
  // label, so no per-pixel hover arrays are needed
  const y = data.epochs.map((ep) => {
    const rv = ep.rv === null ? "—" : `${ep.rv.toFixed(1)} km/s`;
    return `t = ${ep.time.toFixed(3)} d, RV = ${rv}${ep.contaminated ? " (contaminated)" : ""}`;
  });
  const trace = {
    type: "heatmap",
    x: wl,
    y,
    z: data.rows,
    zmin: zrange[0],
    zmax: zrange[1],
    colorscale,
    colorbar: { title: { text: state.show === "residual" ? "Δ flux" : "Flux", side: "right" }, thickness: 12 },
    hovertemplate: "λ = %{x:.3f} nm<br>%{y}<br>value = %{z:.3f}<extra></extra>",
  };
  const layout = baseLayout("", "Wavelength (nm)", "Epoch time (d)", {
    height: Math.max(320, 14 * n + 140),
    margin: { t: 20, r: 20, b: 50, l: 70 },
  });
  Object.assign(layout.yaxis, {
    type: "category",
    autorange: "reversed",
    ...epochTicks(n, y, data.epochs),
  });
  Plotly.react(div, [trace], layout, { responsive: true });
}

// Ridges are averaged over this many pixels: 3 × 0.025 nm ≈ one RVS
// resolution element (R ≈ 11 500), so little detail is lost while per-epoch
// noise drops by √3 — otherwise noisy curves tangle into each other.
const RIDGE_BIN = 3;

/** Average consecutive groups of `size` points (nulls ignored). */
function binRow(xs, ys, size) {
  const bx = [];
  const by = [];
  for (let k = 0; k < xs.length; k += size) {
    let sx = 0;
    let sy = 0;
    let ny = 0;
    const end = Math.min(k + size, xs.length);
    for (let j = k; j < end; j++) {
      sx += xs[j];
      if (ys[j] !== null) {
        sy += ys[j];
        ny++;
      }
    }
    bx.push(sx / (end - k));
    by.push(ny ? sy / ny : null);
  }
  return [bx, by];
}

function epochRidges(div, wl, data, state) {
  const n = data.rows.length;
  const binned = data.rows.map((row) => binRow(wl, row, RIDGE_BIN));
  const flat = binned.flatMap(([, ys]) => ys);
  const lo = percentile(flat, 1);
  const hi = percentile(flat, 99);
  // Spacing of half the robust range: deep lines still overlap the curve
  // above (the Joy Division look) while noise stays within its own band
  const dy = 0.5 * (hi - lo) || 0.05;
  const traces = [];
  const offsets = [];
  // Earliest epoch at the top and drawn first (back); later epochs are
  // drawn on top, and their background-coloured fill hides what's behind.
  binned.forEach(([xs, vals], i) => {
    const off = (n - 1 - i) * dy;
    offsets.push(off);
    const ys = vals.map((v) => (v === null ? null : v + off));
    const floor = off + lo;
    // Occluding fill: the curve (gaps at the floor) closed below the floor
    const fillY = ys.map((y) => (y === null ? floor : y));
    traces.push({
      type: "scatter",
      x: xs.concat([...xs].reverse()),
      y: fillY.concat(xs.map(() => floor - dy)),
      fill: "toself",
      fillcolor: PLOTLY_BG,
      line: { width: 0 },
      hoverinfo: "skip",
      showlegend: false,
    });
    const ep = data.epochs[i];
    traces.push({
      type: "scatter",
      mode: "lines",
      x: xs,
      y: ys,
      line: { color: ep.contaminated ? PLOTLY_DIM : PLOTLY_ACCENT, width: 1 },
      hovertemplate: `λ = %{x:.3f} nm<br>${epochHover(ep)}<extra></extra>`,
      showlegend: false,
    });
  });
  const layout = baseLayout("", "Wavelength (nm)", "Epoch time (d)", {
    height: Math.max(360, 12 * n + 200),
    margin: { t: 20, r: 20, b: 50, l: 70 },
  });
  Object.assign(layout.yaxis, { showgrid: false, zeroline: false, ...epochTicks(n, offsets, data.epochs) });
  layout.xaxis.showgrid = false;
  Plotly.react(div, traces, layout, { responsive: true });
}

/** A row of toggle buttons; returns the element. */
function segmented(label, options, current, onChange, disabled = {}) {
  const wrap = document.createElement("div");
  wrap.className = "segmented";
  const lab = document.createElement("span");
  lab.className = "segmented-label";
  lab.textContent = label;
  wrap.appendChild(lab);
  options.forEach(([value, text]) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.className = "segmented-btn" + (value === current ? " active" : "");
    if (disabled[value]) {
      b.disabled = true;
      b.title = disabled[value];
    }
    b.addEventListener("click", () => onChange(value));
    wrap.appendChild(b);
  });
  return wrap;
}

const EPOCH_HASH = "#epoch-spectra";

function parseEpochHash() {
  if (!location.hash.startsWith(EPOCH_HASH)) return null;
  const params = new URLSearchParams(location.hash.slice(EPOCH_HASH.length + 1));
  return {
    view: params.get("view") === "ridge" ? "ridge" : "image",
    frame: params.get("frame") === "rest" ? "rest" : "barycentric",
    show: params.get("show") === "residual" ? "residual" : "flux",
  };
}

function renderEpochSpectra(body, payload, initial) {
  const state = { view: "image", frame: "barycentric", show: "flux", ...initial };
  const hasMean = Array.isArray(payload.mean_flux);
  if (!hasMean) state.show = "flux";
  if (state.show === "residual") state.frame = "rest"; // mean is rest-frame

  body.innerHTML = "";
  const controls = document.createElement("div");
  controls.className = "epoch-controls";
  const note = document.createElement("p");
  note.className = "note";
  const plot = document.createElement("div");
  plot.className = "plot-container epoch-plot";
  body.append(controls, plot, note);

  function set(key, value) {
    state[key] = value;
    if (key === "show" && value === "residual") state.frame = "rest";
    if (key === "frame" && value === "barycentric") state.show = "flux";
    draw();
  }

  function draw() {
    controls.innerHTML = "";
    controls.append(
      segmented("View", [["image", "Image"], ["ridge", "Ridges"]], state.view, (v) => set("view", v)),
      segmented("Frame", [["barycentric", "Barycentric"], ["rest", "Rest frame"]], state.frame, (v) => set("frame", v)),
      segmented("Show", [["flux", "Flux"], ["residual", "Residual"]], state.show, (v) => set("show", v),
        hasMean ? {} : { residual: "No mean spectrum for this source" }),
    );
    const data = epochRows(payload, state);
    const n = payload.epochs.length;
    const parts = [`${n} epoch spectra, in time order (earliest at top).`];
    parts.push(state.frame === "rest"
      ? "Rest frame: each epoch shifted by its own epoch RV."
      : "Barycentric frame, as stored: lines move with the star's radial velocity.");
    if (data.omitted) parts.push(`${data.omitted} epoch(s) without a valid RV omitted.`);
    if (state.show === "residual") parts.push("Residual = epoch − mean RVS spectrum.");
    if (state.view === "ridge") parts.push(`Ridges are averaged in ${RIDGE_BIN}-pixel bins (≈ one resolution element).`);
    note.textContent = parts.join(" ");
    // Clear the previous plot with Plotly.purge, not innerHTML = "": wiping
    // the DOM leaves Plotly's internal state on the div, and the next
    // Plotly.react then patches a plot whose DOM is gone (renders nothing).
    Plotly.purge(plot);
    plot.innerHTML = "";
    if (!data.rows.length) {
      plot.innerHTML = '<p class="loading">No epochs to show in this frame.</p>';
      return;
    }
    if (state.view === "ridge") epochRidges(plot, payload.wavelength, data, state);
    else epochImage(plot, payload.wavelength, data, state);
    // Shareable state in the URL hash
    const hash = `${EPOCH_HASH}:view=${state.view}&frame=${state.frame}&show=${state.show}`;
    history.replaceState(null, "", hash);
  }
  draw();
}

async function toggleEpochSpectra(block, initial = {}) {
  const btn = block.querySelector(".epoch-spectra-btn");
  const body = block.querySelector(".epoch-spectra-body");
  if (block.dataset.loaded) {
    const hidden = body.style.display === "none";
    body.style.display = hidden ? "" : "none";
    btn.textContent = hidden ? "Hide epoch spectra" : "Show epoch spectra";
    return;
  }
  btn.disabled = true;
  body.innerHTML = '<p class="loading">Loading epoch spectra…</p>';
  const payload = await apiFetch(`${API_BASE}/epoch_spectra/${block.dataset.kind}/${SOURCE_ID}`);
  btn.disabled = false;
  if (!payload) {
    body.innerHTML = '<p class="note">No epoch spectra available for this source.</p>';
    btn.style.display = "none";
    return;
  }
  block.dataset.loaded = "1";
  btn.textContent = "Hide epoch spectra";
  renderEpochSpectra(body, payload, initial);
}

function initEpochSpectra() {
  const blocks = document.querySelectorAll(".epoch-spectra");
  blocks.forEach((block) => {
    block.querySelector(".epoch-spectra-btn").addEventListener("click", () => toggleEpochSpectra(block));
  });
  // A shared link with #epoch-spectra:... opens the viewer in that state
  const fromHash = parseEpochHash();
  if (fromHash && blocks.length) toggleEpochSpectra(blocks[0], fromHash);
}

// ---------------------------------------------------------------------------
// Galactic Kinematics
// ---------------------------------------------------------------------------

async function fetchDensity(url) {
  try {
    const resp = await fetch(url);
    if (!resp.ok) return null;
    return await resp.json();
  } catch {
    return null;
  }
}

function makeDensityHeatmap(density) {
  if (!density) return null;
  return {
    x: density.x,
    y: density.y,
    z: density.z,
    type: "heatmap",
    colorscale: [
      [0.0, "rgba(10,10,30,0)"],
      [0.2, "rgba(30,50,90,0.5)"],
      [0.4, "rgba(50,100,140,0.6)"],
      [0.6, "rgba(80,160,180,0.7)"],
      [0.8, "rgba(150,210,200,0.8)"],
      [1.0, "rgba(240,250,240,0.9)"],
    ],
    showscale: false,
    hoverinfo: "skip",
    zsmooth: "best",
    connectgaps: false,
  };
}

/** "value unit (lo … hi)" with the 68% range, when there is one. */
function withRange(value, range, unit = "") {
  if (value === null || value === undefined) return "\u2014";
  const main = `${value}${unit}`;
  if (!range || range[0] === null || range[1] === null) return main;
  return `${main} <span class="note">(${range[0]} \u2026 ${range[1]})</span>`;
}

/** Monte Carlo draws of the star's position on a velocity diagram. */
function sampleCloud(x, y) {
  return {
    x,
    y,
    mode: "markers",
    type: "scatter",
    marker: { color: PLOTLY_HIGHLIGHT, size: 3, opacity: 0.3 },
    hoverinfo: "skip",
    showlegend: false,
  };
}

async function loadKinematics() {
  if (!HAS_6D) return;

  const loadingEl = document.getElementById("kinematics-loading");
  const contentEl = document.getElementById("kinematics-content");

  // Fetch kinematics + density data in parallel
  const [gc, toomreDen, sausageDen] = await Promise.all([
    apiFetch(`${API_BASE}/kinematics/${SOURCE_ID}`),
    fetchDensity(`/static/${RELEASE}/toomre_density.json`),
    fetchDensity(`/static/${RELEASE}/sausage_density.json`),
  ]);

  if (!gc) {
    loadingEl.textContent = "Kinematics data not available.";
    return;
  }

  loadingEl.style.display = "none";
  contentEl.style.display = "block";

  // Velocity tables: value plus the 68% range from the Monte Carlo draws
  const unc = gc.uncertainty || {};
  const row = (group, key, label, unit) => [
    label,
    withRange(gc[group][key], (unc[group] || {})[key], unit),
  ];
  document.getElementById("vel-cartesian").innerHTML = buildTableHTML([
    row("cartesian", "x_kpc", "x", " kpc"),
    row("cartesian", "y_kpc", "y", " kpc"),
    row("cartesian", "z_kpc", "z", " kpc"),
    row("cartesian", "v_x_km_s", "v<sub>x</sub>", " km/s"),
    row("cartesian", "v_y_km_s", "v<sub>y</sub>", " km/s"),
    row("cartesian", "v_z_km_s", "v<sub>z</sub>", " km/s"),
  ]);

  document.getElementById("vel-cylindrical").innerHTML = buildTableHTML([
    row("cylindrical", "R_kpc", "R", " kpc"),
    row("cylindrical", "phi_deg", "\u03C6", "\u00B0"),
    row("cylindrical", "z_kpc", "z", " kpc"),
    row("cylindrical", "v_R_km_s", "v<sub>R</sub>", " km/s"),
    row("cylindrical", "v_phi_km_s", "v<sub>\u03C6</sub>", " km/s"),
    row("cylindrical", "v_z_km_s", "v<sub>z</sub>", " km/s"),
  ]);
  const samples = gc.samples || null;

  // Toomre diagram: -v_phi vs sqrt(v_R^2 + v_z^2)
  const vR = gc.cylindrical.v_R_km_s;
  const vPhi = gc.cylindrical.v_phi_km_s;
  const negVPhi = -vPhi;
  const vZ = gc.cylindrical.v_z_km_s;
  const vPerp = Math.sqrt(vR * vR + vZ * vZ);

  // Reference circles of constant |v - v_LSR|
  // LSR: solar v_y (251.8 km/s, see science.GALCEN_V_SUN_KMS) minus the
  // Sun's peculiar V (~12 km/s) → -v_phi ≈ 240 km/s
  const negVPhiLSR = 240;
  const circleAngles = [];
  for (let a = 0; a <= 360; a += 2) circleAngles.push((a * Math.PI) / 180);
  const refCircles = [50, 100, 150].map((radius) => ({
    x: circleAngles.map((a) => negVPhiLSR + radius * Math.cos(a)),
    y: circleAngles.map((a) => Math.abs(radius * Math.sin(a))),
    mode: "lines",
    type: "scatter",
    line: { color: "#a3d9b9", width: 1, dash: "dot" },
    hoverinfo: "skip",
    showlegend: false,
  }));

  const toomreStar = {
    x: [negVPhi],
    y: [vPerp],
    mode: "markers",
    type: "scatter",
    marker: {
      color: PLOTLY_HIGHLIGHT,
      size: 10,
      symbol: "star",
      line: { color: "#fff", width: 1 },
    },
    name: "This source",
    showlegend: false,
  };

  const toomreTraces = [];
  const toomreHeatmap = makeDensityHeatmap(toomreDen);
  if (toomreHeatmap) toomreTraces.push(toomreHeatmap);
  toomreTraces.push(...refCircles);
  if (samples) toomreTraces.push(sampleCloud(samples.neg_v_phi_km_s, samples.v_perp_km_s));
  toomreTraces.push(toomreStar);

  Plotly.newPlot(
    "toomre-plot",
    toomreTraces,
    baseLayout(
      "Toomre Diagram",
      "\u2212v<sub>\u03C6</sub> (km/s)",
      "\u221A(v<sub>R</sub>\u00B2 + v<sub>z</sub>\u00B2) (km/s)",
      {
        xaxis: {
          title: "\u2212v<sub>\u03C6</sub> (km/s)",
          range: [-150, 450],
          gridcolor: PLOTLY_GRID,
          zerolinecolor: PLOTLY_DIM,
          color: PLOTLY_DIM,
        },
        yaxis: {
          title: "\u221A(v<sub>R</sub>\u00B2 + v<sub>z</sub>\u00B2) (km/s)",
          range: [0, 400],
          gridcolor: PLOTLY_GRID,
          zerolinecolor: PLOTLY_DIM,
          color: PLOTLY_DIM,
        },
        height: 400,
      },
    ),
    { responsive: true },
  );

  // Sausage diagram: v_r (spherical) vs -v_phi
  const vRsph = gc.spherical.v_r_km_s;

  const sausageStar = {
    x: [vRsph],
    y: [negVPhi],
    mode: "markers",
    type: "scatter",
    marker: {
      color: PLOTLY_HIGHLIGHT,
      size: 10,
      symbol: "star",
      line: { color: "#fff", width: 1 },
    },
    name: "This source",
    showlegend: false,
  };

  const sausageTraces = [];
  const sausageHeatmap = makeDensityHeatmap(sausageDen);
  if (sausageHeatmap) sausageTraces.push(sausageHeatmap);
  if (samples) sausageTraces.push(sampleCloud(samples.v_r_km_s, samples.neg_v_phi_km_s));
  sausageTraces.push(sausageStar);

  Plotly.newPlot(
    "sausage-plot",
    sausageTraces,
    baseLayout(
      "v<sub>r</sub>\u2013v<sub>\u03C6</sub> Diagram",
      "v<sub>r</sub> (spherical, km/s)",
      "\u2212v<sub>\u03C6</sub> (km/s)",
      {
        xaxis: {
          title: "v<sub>r</sub> (spherical, km/s)",
          range: [-400, 400],
          gridcolor: PLOTLY_GRID,
          zerolinecolor: PLOTLY_DIM,
          color: PLOTLY_DIM,
        },
        yaxis: {
          title: "\u2212v<sub>\u03C6</sub> (km/s)",
          range: [-400, 400],
          gridcolor: PLOTLY_GRID,
          zerolinecolor: PLOTLY_DIM,
          color: PLOTLY_DIM,
        },
        height: 400,
      },
    ),
    { responsive: true },
  );
}

// ---------------------------------------------------------------------------
// Orbit
// ---------------------------------------------------------------------------

/** Table rows for orbital actions ({flag, flag_text, rows, unit} from the API), or []. */
function actionRows(actions) {
  if (!actions) return [];
  if (!actions.rows || !actions.rows.length) {
    const why = actions.flag_text || `catalog flag ${actions.flag}`;
    const esc = why.replace(/[&<>"]/g, (c) => `&#${c.charCodeAt(0)};`);
    return [["Actions", `not computed (${esc})`]];
  }
  return actions.rows.map((r) => {
    const fmt = (v) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(3));
    const err = r.error !== null && r.error !== undefined ? ` ± ${fmt(r.error)}` : "";
    return [r.label, `${fmt(r.value)}${err} ${actions.unit}`];
  });
}

async function loadOrbit() {
  if (!HAS_6D) return;

  const loadingEl = document.getElementById("orbit-loading");
  const plotsEl = document.getElementById("orbit-plots");
  const paramsEl = document.getElementById("orbit-params-section");

  let data;
  try {
    const resp = await fetch(`${API_BASE}/orbit/${SOURCE_ID}`);
    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const body = await resp.json();
        if (body.detail) detail = body.detail;
      } catch (_) {}
      console.error("Orbit API error:", detail);
      loadingEl.textContent = `Orbit failed: ${detail}`;
      return;
    }
    data = await resp.json();
  } catch (e) {
    console.error("Orbit fetch error:", e);
    loadingEl.textContent = `Orbit request failed: ${e.message}`;
    return;
  }

  loadingEl.style.display = "none";
  plotsEl.style.display = "grid";
  paramsEl.style.display = "block";

  const proj = data.orbit.projections;
  const orbitTrace = (x, y) => ({
    x,
    y,
    mode: "lines",
    type: "scattergl",
    line: { color: PLOTLY_ACCENT, width: 0.8 },
    hoverinfo: "skip",
    showlegend: false,
  });

  // Starting point marker
  const startMarker = (x, y) => ({
    x: [x],
    y: [y],
    mode: "markers",
    type: "scatter",
    marker: {
      color: PLOTLY_HIGHLIGHT,
      size: 8,
      symbol: "star",
      line: { color: "#fff", width: 1 },
    },
    name: "Current position",
    showlegend: false,
  });

  // x-y projection
  Plotly.newPlot(
    "orbit-xy",
    [orbitTrace(proj.x, proj.y), startMarker(proj.x[0], proj.y[0])],
    baseLayout("x\u2013y", "x (kpc)", "y (kpc)", {
      yaxis: {
        scaleanchor: "x",
        gridcolor: PLOTLY_GRID,
        zerolinecolor: PLOTLY_GRID,
        color: PLOTLY_DIM,
        title: "y (kpc)",
      },
    }),
    { responsive: true },
  );

  // x-z projection
  Plotly.newPlot(
    "orbit-xz",
    [orbitTrace(proj.x, proj.z), startMarker(proj.x[0], proj.z[0])],
    baseLayout("x\u2013z", "x (kpc)", "z (kpc)", {
      yaxis: {
        scaleanchor: "x",
        gridcolor: PLOTLY_GRID,
        zerolinecolor: PLOTLY_GRID,
        color: PLOTLY_DIM,
        title: "z (kpc)",
      },
    }),
    { responsive: true },
  );

  // R-z projection
  Plotly.newPlot(
    "orbit-Rz",
    [orbitTrace(proj.R, proj.z), startMarker(proj.R[0], proj.z[0])],
    baseLayout("R\u2013z", "R (kpc)", "z (kpc)", {
      yaxis: {
        scaleanchor: "x",
        gridcolor: PLOTLY_GRID,
        zerolinecolor: PLOTLY_GRID,
        color: PLOTLY_DIM,
        title: "z (kpc)",
      },
    }),
    { responsive: true },
  );

  // Orbital parameters: from the DR4 actions catalog when it has the star
  // (op.source === "catalog"), else from the integrated orbit
  const op = data.orbit.params;
  renderOrbitParams(op, data.actions, null);
  renderBindingWarning(data.orbit.binding, op.source);

  const note = document.getElementById("orbit-params-note");
  if (note) {
    note.textContent =
      op.source === "catalog"
        ? "Orbital parameters and actions from the DR4 actions catalog (Stäckel fudge, gala)."
        : "Orbital parameters from the integrated orbit above.";
  }
  initOrbitUncertainty(op, data.actions);
  if (data.actions && data.actions.diamond) {
    renderActionDiamond(data.actions.diamond);
  }
}

/**
 * Orbital-parameter table. `spread` (percentiles [p16, p50, p84] per key, from
 * /orbit_uncertainty) adds +(p84-p50) / -(p50-p16) to the displayed value,
 * which may come from the catalog rather than Bhumi's integration.
 */
function renderOrbitParams(op, actions, spread) {
  const fmt = (key, unit = "") => {
    const value = op[key];
    if (value === null || value === undefined) return "\u2014";
    const p = spread && spread[key];
    if (!p || p.some((v) => v === null)) return `${value}${unit}`;
    const digits = key === "eccentricity" ? 4 : 3;
    const up = (p[2] - p[1]).toFixed(digits);
    const down = (p[1] - p[0]).toFixed(digits);
    return `${value} <span class="pm"><sup>+${up}</sup><sub>\u2212${down}</sub></span>${unit}`;
  };
  const rows = [
    ["Pericenter", fmt("pericenter_kpc", " kpc")],
    ["Apocenter", fmt("apocenter_kpc", " kpc")],
    ["Eccentricity", fmt("eccentricity")],
    ["z<sub>max</sub>", fmt("zmax_kpc", " kpc")],
  ];
  if (op.rguide_kpc !== undefined && op.rguide_kpc !== null) {
    rows.push(["Guiding radius R<sub>g</sub>", `${op.rguide_kpc} kpc`]);
  }
  rows.push(...actionRows(actions));
  document.getElementById("orbit-params").innerHTML = buildTableHTML(rows);
}

/** Warning above the orbit table when the orbit is unbound or barely bound. */
function renderBindingWarning(binding, source) {
  const box = document.getElementById("orbit-binding-warning");
  if (!box || !binding || binding.status === "bound") return;
  const speeds =
    `its total Galactocentric speed (${binding.v_tot_km_s} km/s) ` +
    `${binding.status === "unbound" ? "exceeds" : "is close to"} the local ` +
    `escape speed (${binding.v_esc_km_s} km/s) in MilkyWayPotential v2`;
  let text;
  if (binding.status === "unbound") {
    text = `<strong>Unbound orbit:</strong> ${speeds}, so the star would leave the Galaxy. ` +
      "Pericenter, apocenter and eccentricity are not defined.";
  } else {
    text = `<strong>Barely bound orbit:</strong> ${speeds}. The integrated orbit does ` +
      "not turn around within 8 Gyr, so its pericenter, apocenter and eccentricity are not defined" +
      (source === "catalog" ? "; treat the catalog values below with caution." : ".");
  }
  text += " A speed this large can also come from a spurious radial velocity or parallax.";
  box.innerHTML = text;
  box.style.display = "";
}

/** "Estimate uncertainties" button: Monte Carlo orbits, on request only. */
function initOrbitUncertainty(op, actions) {
  const btn = document.getElementById("orbit-uncertainty-btn");
  const note = document.getElementById("orbit-uncertainty-note");
  if (!btn || btn.dataset.bound) return;
  btn.dataset.bound = "1";
  btn.addEventListener("click", async () => {
    btn.disabled = true;
    btn.textContent = "Integrating orbits\u2026";
    const res = await apiFetch(`${API_BASE}/orbit_uncertainty/${SOURCE_ID}`);
    if (!res) {
      btn.disabled = false;
      btn.textContent = "Estimate uncertainties";
      note.textContent = "Uncertainty estimate failed.";
      note.style.display = "";
      return;
    }
    btn.style.display = "none";
    const hasRanges = Object.values(res.params).some((v) => v);
    renderOrbitParams(op, actions, res.params);
    const pct = (f) => `${Math.round(f * 100)}%`;
    const parts = [
      hasRanges
        ? `Uncertainties: 16th\u201384th percentile spread over ${res.n_samples} orbits ` +
          "integrated from Monte Carlo draws of the Gaia parallax, proper motions (with " +
          "their correlations) and radial velocity."
        : `Over ${res.n_samples} orbits drawn from the Gaia uncertainties, too few have ` +
          "well-defined orbital parameters to give ranges.",
    ];
    if (res.unbound_fraction > 0) parts.push(`${pct(res.unbound_fraction)} of the draws are unbound.`);
    if (res.no_turnaround_fraction > 0) {
      parts.push(`${pct(res.no_turnaround_fraction)} do not turn around within 8 Gyr.`);
    }
    if (hasRanges && op.source === "catalog") {
      parts.push("The catalog gives no uncertainties; the spread comes from Bhumi's own orbit integrations.");
    }
    parts.push("Uncertainties in the potential and the solar position and velocity are not included.");
    note.textContent = parts.join(" ");
    note.style.display = "";
  });
}

/** Action diamond: J_phi/J_tot (prograde > 0) vs (J_z - J_R)/J_tot. */
async function renderActionDiamond(point) {
  const wrapper = document.getElementById("action-diamond-wrapper");
  if (!wrapper) return;
  wrapper.style.display = "block";
  const density = await fetchDensity(`/static/${RELEASE}/actions_density.json`);

  const traces = [];
  const heatmap = makeDensityHeatmap(density);
  if (heatmap) traces.push(heatmap);
  traces.push({
    x: [1, 0, -1, 0, 1],
    y: [0, 1, 0, -1, 0],
    mode: "lines",
    type: "scatter",
    line: { color: PLOTLY_DIM, width: 1 },
    hoverinfo: "skip",
    showlegend: false,
  });
  traces.push({
    x: [point.x],
    y: [point.y],
    mode: "markers",
    type: "scatter",
    marker: {
      color: PLOTLY_HIGHLIGHT,
      size: 10,
      symbol: "star",
      line: { color: "#fff", width: 1 },
    },
    name: "This source",
    hovertemplate: "J<sub>φ</sub>/J<sub>tot</sub> = %{x:.3f}<br>(J<sub>z</sub> − J<sub>R</sub>)/J<sub>tot</sub> = %{y:.3f}<extra></extra>",
    showlegend: false,
  });

  const xLabel = "J<sub>\u03C6</sub>/J<sub>tot</sub>  (prograde \u2192)";
  const yLabel = "(J<sub>z</sub> \u2212 J<sub>R</sub>)/J<sub>tot</sub>";
  Plotly.newPlot(
    "action-diamond-plot",
    traces,
    baseLayout("Action Diamond", xLabel, yLabel, {
      xaxis: {
        title: xLabel,
        range: [-1.05, 1.05],
        gridcolor: PLOTLY_GRID,
        zerolinecolor: PLOTLY_DIM,
        color: PLOTLY_DIM,
      },
      yaxis: {
        title: yLabel,
        range: [-1.05, 1.05],
        scaleanchor: "x",
        gridcolor: PLOTLY_GRID,
        zerolinecolor: PLOTLY_DIM,
        color: PLOTLY_DIM,
      },
      height: 400,
    }),
    { responsive: true },
  );
}

// ---------------------------------------------------------------------------
// SIMBAD alternate names (fetched after page load; SIMBAD can be slow/down)
// ---------------------------------------------------------------------------

async function loadSimbadNames() {
  const el = document.getElementById("alt-names");
  if (!el) return;

  const data = await apiFetch(`${API_BASE}/simbad/${SOURCE_ID}`);
  el.textContent = "";

  if (!data || data.error) {
    const em = document.createElement("em");
    em.textContent = "Unable to look up alternate names via SIMBAD.";
    el.appendChild(em);
    return;
  }

  if (data.names && data.names.length) {
    const strong = document.createElement("strong");
    strong.textContent = "Also known as:";
    el.appendChild(strong);
    el.appendChild(document.createTextNode(" " + data.names.join(" · ")));
  } else {
    const em = document.createElement("em");
    em.textContent = "No other names known in SIMBAD.";
    el.appendChild(em);
  }

  // Point the SIMBAD button at the identifier SIMBAD knows (DR4 pages: the
  // DR3 counterpart), and turn the header source ID into a link
  const button = document.getElementById("simbad-link");
  if (data.url && button) button.href = data.url;
  const header = document.getElementById("source-id-header");
  if (data.url && header) {
    const a = document.createElement("a");
    a.href = data.url;
    a.target = "_blank";
    a.rel = "noopener";
    a.className = "source-id-header source-id-link";
    a.id = header.id;
    a.textContent = header.textContent;
    header.replaceWith(a);
  }
}

// ---------------------------------------------------------------------------
// Aladin Lite Sky Viewer
// ---------------------------------------------------------------------------

function initAladin() {
  const container = document.getElementById("aladin-lite-div");
  if (!container) return;

  // Load jQuery + Aladin Lite async, then initialize
  function loadScript(src) {
    return new Promise((resolve, reject) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = resolve;
      s.onerror = reject;
      document.head.appendChild(s);
    });
  }

  loadScript("https://code.jquery.com/jquery-3.7.1.min.js")
    .then(() => loadScript("https://aladin.u-strasbg.fr/AladinLite/api/v2/latest/aladin.min.js"))
    .then(() => {
      const aladin = A.aladin("#aladin-lite-div", {
        target: `${SOURCE_RA} ${SOURCE_DEC}`,
        fov: 0.05,
        survey: "P/2MASS/color",
        showReticle: false,
      });

      // Mark the current source
      var marker = A.catalog({ name: "This source", sourceSize: 18, color: "#ffd866" });
      aladin.addCatalog(marker);
      marker.addSources([A.marker(SOURCE_RA, SOURCE_DEC, { popupTitle: `Gaia DR3 ${SOURCE_ID}` })]);

      // Overlay Gaia DR3 sources from VizieR
      var gaiaCat = A.catalogFromVizieR("I/355/gaiadr3", `${SOURCE_RA} ${SOURCE_DEC}`, 0.05, {
        onClick: "showPopup",
        color: "#6ea8fe",
        sourceSize: 10,
        name: "Gaia DR3",
      });
      aladin.addCatalog(gaiaCat);

      // Click on a Gaia source → navigate to its Bhumi page
      aladin.on("objectClicked", function (object) {
        if (!object || !object.data) return;
        var sid = object.data.Source || object.data.source_id;
        // The overlay is the DR3 catalog, so clicks open the DR3 page
        if (sid && DR3_URL_BASE && !(RELEASE === "dr3" && String(sid) === SOURCE_ID)) {
          window.open(`${DR3_URL_BASE}/?source_id=${sid}`, "_blank");
        }
      });
    })
    .catch(() => {
      container.innerHTML = '<p style="color: var(--text-dim); text-align: center; padding: 2rem;">Sky viewer unavailable.</p>';
    });
}

// ---------------------------------------------------------------------------
// Initialize on page load
// ---------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  const has = (cap) => CAPABILITIES.includes(cap);
  loadCMD();
  if (has("rvs")) loadRVS();
  if (has("xp")) loadXP();
  loadTimeseries();
  renderAbundances();
  initEpochSpectra();
  loadKinematics();
  loadOrbit();
  loadSimbadNames();
  initAladin();

  // Collapsible cards
  document.querySelectorAll(".card h2").forEach((h2) => {
    h2.addEventListener("click", () => {
      h2.closest(".card").classList.toggle("collapsed");
    });
  });

  // Nav menu (kebab)
  const navBtn = document.getElementById("nav-menu-btn");
  const navMenu = document.getElementById("nav-menu");
  if (navBtn && navMenu) {
    document.querySelectorAll("main .card[id]").forEach((section) => {
      const h2 = section.querySelector("h2");
      if (!h2) return;
      const a = document.createElement("a");
      a.href = "#" + section.id;
      a.textContent = h2.textContent;
      a.addEventListener("click", () => navMenu.classList.remove("open"));
      navMenu.appendChild(a);
    });

    navBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      navMenu.classList.toggle("open");
    });

    document.addEventListener("click", () => {
      navMenu.classList.remove("open");
    });
  }
});
