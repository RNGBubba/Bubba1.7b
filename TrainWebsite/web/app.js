'use strict';

/* ============================================================
   BUBBA/TRAIN — local dashboard
   No frameworks, no CDN. API contract: TrainWebsite/CONTRACT.md
   ============================================================ */

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const PALETTE = {
  blue: '#4cc2ff',
  teal: '#22d3a6',
  amber: '#e3b341',
  purple: '#bc8cff',
  red: '#f85149',
  pink: '#ff7b9c',
  gray: '#8b97a6',
};

const VIEWS = ['overview', 'new', 'datasets', 'runs', 'export', 'doctor', 'server', 'chat', 'code', 'snapshots'];
const TITLES = {
  overview: 'Overview',
  new: 'New run',
  datasets: 'Datasets',
  runs: 'Runs',
  export: 'Export',
  doctor: 'Doctor',
  server: 'Server',
  chat: 'Chat',
  code: 'Code',
  snapshots: 'Snapshots',
};
const ACTIVE_STATES = new Set(['queued', 'starting', 'running', 'stopping']);
const RUN_STATE_CLASS = {
  queued: 'warn',
  starting: 'warn',
  running: 'ok',
  stopping: 'warn',
  stopped: 'warn',
  completed: 'done',
  failed: 'bad',
};

const S = {
  view: 'overview',
  health: null,
  gpu: null,
  gpuHistory: [],
  models: [],
  datasets: [],
  datasetJobs: [],
  searchResults: [],
  modelsError: null,
  datasetsError: null,
  datasetInfo: null,
  selectedDataset: null,
  importScan: null,
  paths: null,
  runs: [],
  runId: null,
  run: null,
  metrics: [],
  logText: '',
  logOffset: 0,
  metricsOffset: 0,
  logFilter: '',
  sse: null,
  sort: { key: 'created_at', dir: 'desc' },
  compareIds: [],
  exportRunId: null,
  runForm: null,
  exportPoll: null,
  doctorPoll: null,
  server: null,
  serverModels: null,
  serverTimer: null,
  chat: {
    settings: null,
    server: null,
    conversations: [],
    conversation: null,
    streaming: null,
    live: null,
    // Local models with their token line, for the header picker.
    models: [],
    pickedModel: null,
  },
  snapshots: null,
  loading: new Set(),
};

/* ---------------- tiny DOM helpers ---------------- */

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null) continue;
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'dataset') Object.assign(node.dataset, value);
    else if (key === 'attrs') {
      for (const [name, v] of Object.entries(value)) {
        if (v !== undefined && v !== null) node.setAttribute(name, String(v));
      }
    } else if (key.startsWith('on') && typeof value === 'function') {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else {
      node[key] = value;
    }
  }
  for (const child of children.flat(4)) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function setText(sel, text) {
  const node = typeof sel === 'string' ? $(sel) : sel;
  if (node) node.textContent = text === undefined || text === null ? '—' : String(text);
}

function clear(node) {
  if (node) node.replaceChildren();
}

function debounce(fn, ms) {
  let t = 0;
  return (...args) => {
    clearTimeout(t);
    t = setTimeout(() => fn(...args), ms);
  };
}

/* ---------------- formatting ---------------- */

const intFmt = new Intl.NumberFormat('en-US');
const compactFmt = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 2 });

function isNum(v) {
  return typeof v === 'number' && Number.isFinite(v);
}
function fmtNum(v, digits = 2) {
  return isNum(v) ? v.toFixed(digits) : '—';
}
function fmtInt(v) {
  return isNum(v) ? intFmt.format(Math.round(v)) : '—';
}
function fmtCompact(v) {
  return isNum(v) ? compactFmt.format(v) : '—';
}
function fmtParams(v) {
  if (!isNum(v)) return '—';
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(v);
}
function fmtBytes(v) {
  if (!isNum(v) || v < 0) return '—';
  if (v >= 1024 ** 4) return `${(v / 1024 ** 4).toFixed(2)} TB`;
  if (v >= 1024 ** 3) return `${(v / 1024 ** 3).toFixed(2)} GB`;
  if (v >= 1024 ** 2) return `${(v / 1024 ** 2).toFixed(1)} MB`;
  if (v >= 1024) return `${(v / 1024).toFixed(1)} KB`;
  return `${v} B`;
}
function fmtDur(seconds) {
  if (!isNum(seconds) || seconds < 0) return '—';
  const s = Math.round(seconds);
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m}m ${String(s % 60).padStart(2, '0')}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${String(m % 60).padStart(2, '0')}m`;
}
function fmtPct(v, digits = 1) {
  return isNum(v) ? `${(v * 100).toFixed(digits)}%` : '—';
}
function fmtSci(v) {
  if (!isNum(v) || v < 0) return '—';
  return v === 0 ? '0' : v.toExponential(1);
}
function fmtAxis(v) {
  const abs = Math.abs(v);
  if (abs >= 1e9) return `${(v / 1e9).toFixed(1)}B`;
  if (abs >= 1e6) return `${(v / 1e6).toFixed(1)}M`;
  if (abs >= 1e4) return `${(v / 1e3).toFixed(0)}k`;
  if (abs >= 100) return v.toFixed(0);
  if (abs >= 10) return v.toFixed(1);
  if (abs >= 1) return v.toFixed(2);
  if (abs >= 0.01) return v.toFixed(3);
  return v.toPrecision(2);
}

/* nvidia-smi reports MiB; some backends report GiB. Normalize to GiB. */
function gpuTotalGb(gpu) {
  if (!gpu || !isNum(gpu.mem_total)) return null;
  return gpu.mem_total > 1000 ? gpu.mem_total / 1024 : gpu.mem_total;
}
function gpuUsedGb(gpu) {
  if (!gpu || !isNum(gpu.mem_used)) return null;
  // Use the total's unit for both values. nvidia-smi reports MiB even when a
  // small used value (for example 460 MiB) looks like it is already in GiB.
  return isNum(gpu.mem_total) && gpu.mem_total > 1000 ? gpu.mem_used / 1024 : gpu.mem_used;
}
function timeAgo(value) {
  if (!value) return '—';
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return String(value);
  const diff = (Date.now() - d.getTime()) / 1000;
  if (diff < 60) return 'just now';
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}
function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

/* ---------------- API ---------------- */

async function api(path, options = {}) {
  const opts = { method: 'GET', ...options };
  const headers = { 'X-TrainWebsite': '1', ...(opts.headers || {}) };
  if (opts.body !== undefined && !(opts.body instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(opts.body);
  }
  const res = await fetch(`/api${path}`, { ...opts, headers, cache: 'no-store' });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && body.detail) {
        // A 422 detail is a list of field errors. A raw JSON dump in a toast
        // tells the owner nothing, so the first message is used.
        if (typeof body.detail === 'string') detail = body.detail;
        else if (Array.isArray(body.detail) && body.detail[0]?.msg) detail = String(body.detail[0].msg);
        else detail = 'the request was rejected';
      }
    } catch {
      /* plain text error */
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  if (res.status === 204) return {};
  const text = await res.text();
  return text ? JSON.parse(text) : {};
}

/* ---------------- toasts & modal ---------------- */

// A background poll can fail every second; warn once per run and channel so a
// transient error is visible without flooding the toast area (TW-32).
const warnedOnce = new Set();
function warnOnce(key, message) {
  if (warnedOnce.has(key)) return;
  warnedOnce.add(key);
  toast(message, 'warn', 6000);
}

function toast(message, type = 'ok', ms = 4200) {
  const node = el('div', { class: `toast ${type}`, text: message });
  $('#toasts').append(node);
  setTimeout(() => {
    node.style.opacity = '0';
    node.style.transform = 'translateY(4px)';
    node.style.transition = 'opacity .2s, transform .2s';
    setTimeout(() => node.remove(), 220);
  }, ms);
}

let modalResolve = null;
let modalRestoreFocus = null;

function openModal({ title, body, confirmLabel = 'Confirm', danger = true }) {
  const modal = $('#modal');
  $('#modal-title').textContent = title;
  const bodyNode = $('#modal-body');
  if (body instanceof Node) bodyNode.replaceChildren(body);
  else bodyNode.textContent = body || '';
  const confirm = $('#modal-confirm');
  confirm.textContent = confirmLabel;
  confirm.className = `btn ${danger ? 'danger' : 'primary'}`;
  modalRestoreFocus = document.activeElement;
  modal.hidden = false;
  $('#modal-cancel').focus();
  return new Promise((resolve) => {
    modalResolve = resolve;
  });
}

function closeModal(result) {
  const modal = $('#modal');
  if (modal.hidden) return;
  modal.hidden = true;
  if (modalRestoreFocus && typeof modalRestoreFocus.focus === 'function') modalRestoreFocus.focus();
  modalRestoreFocus = null;
  const resolve = modalResolve;
  modalResolve = null;
  if (resolve) resolve(result);
}

function confirmDialog(opts) {
  return openModal({ danger: true, ...opts });
}

function bindModal() {
  $('#modal-cancel').addEventListener('click', () => closeModal(false));
  $('#modal-confirm').addEventListener('click', () => closeModal(true));
  $('#modal').addEventListener('click', (event) => {
    if (event.target instanceof HTMLElement && event.target.dataset.close) closeModal(false);
  });
  document.addEventListener('keydown', (event) => {
    const modal = $('#modal');
    if (modal.hidden) return;
    if (event.key === 'Escape') {
      closeModal(false);
      return;
    }
    // Tab stays inside the question, so a keyboard user cannot land on a button
    // behind it and act on a page they cannot see.
    if (event.key === 'Tab') {
      const stop = [$('#modal-cancel'), $('#modal-confirm')].filter(Boolean);
      if (!stop.length) return;
      const index = stop.indexOf(document.activeElement);
      const next = event.shiftKey ? index - 1 : index + 1;
      const wrapped = (next + stop.length) % stop.length;
      event.preventDefault();
      stop[index === -1 ? 0 : wrapped].focus();
    }
  });
}

/* ---------------- charts ---------------- */

const chartConfigs = new WeakMap();

function withAlpha(hex, alpha) {
  const h = hex.replace('#', '');
  const n = parseInt(h, 16);
  const r = (n >> 16) & 255;
  const g = (n >> 8) & 255;
  const b = n & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function makeScale(values, log = false, count = 5, format = null) {
  let vals = values.filter(isNum);
  if (log) vals = vals.filter((v) => v > 0);
  if (!vals.length) return null;
  let min = Math.min(...vals);
  let max = Math.max(...vals);
  if (log) {
    min = Math.log10(min);
    max = Math.log10(max);
  }
  if (min === max) {
    const d = Math.abs(min) || 1;
    min -= d * 0.1;
    max += d * 0.1;
  }
  const pad = (max - min) * 0.07;
  min -= pad;
  max += pad;
  let ticks = [];
  if (log) {
    const a = Math.ceil(min);
    const b = Math.floor(max);
    for (let e = a; e <= b; e += 1) ticks.push(e);
    if (ticks.length < 2) {
      const mid = (min + max) / 2;
      ticks = [Math.floor(mid), Math.ceil(mid)];
    }
  } else {
    const span = max - min;
    const step0 = span / Math.max(2, count);
    const mag = 10 ** Math.floor(Math.log10(step0 || 1));
    const norm = step0 / mag;
    let step = mag;
    if (norm > 1 && norm <= 2) step = 2 * mag;
    else if (norm > 2 && norm <= 5) step = 5 * mag;
    else if (norm > 5) step = 10 * mag;
    min = Math.floor(min / step) * step;
    max = Math.ceil(max / step) * step;
    for (let v = min; v <= max + step * 0.5; v += step) ticks.push(+v.toFixed(10));
  }
  return {
    min,
    max,
    ticks,
    log,
    pos(v) {
      const x = log ? Math.log10(Math.max(v, 1e-12)) : v;
      return (x - min) / (max - min || 1);
    },
    label(v) {
      if (format) return format(v);
      return log ? fmtAxis(10 ** v) : fmtAxis(v);
    },
  };
}

function setChart(canvas, series, opts = {}) {
  if (!canvas) return;
  chartConfigs.set(canvas, { series, opts });
  drawChart(canvas);
}

function drawChart(canvas, hoverX = null) {
  const cfg = chartConfigs.get(canvas);
  if (!cfg) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 8 || rect.height < 8) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const W = Math.floor(rect.width);
  const H = Math.floor(rect.height);
  canvas.width = Math.round(W * dpr);
  canvas.height = Math.round(H * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const style = getComputedStyle(document.documentElement);
  const muted = style.getPropertyValue('--muted').trim() || '#8b97a6';
  const dim = style.getPropertyValue('--dim').trim() || '#5d6875';
  const border = 'rgba(255,255,255,0.055)';

  const pad = { l: 50, r: cfg.series.some((s) => s.axis === 'right') ? 48 : 14, t: 12, b: 24 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;
  if (pw < 20 || ph < 20) return;

  const points = cfg.series.flatMap((s) => s.points || []).filter((p) => isNum(p[0]) && isNum(p[1]));
  if (!points.length) {
    ctx.fillStyle = dim;
    ctx.font = '11px ui-monospace, Consolas, monospace';
    ctx.textAlign = 'center';
    ctx.fillText('No data yet', W / 2, H / 2);
    return;
  }

  const xVals = points.map((p) => p[0]);
  let xMin = Math.min(...xVals);
  let xMax = Math.max(...xVals);
  if (xMin === xMax) {
    xMin -= 1;
    xMax += 1;
  }
  const leftVals = [];
  const rightVals = [];
  for (const s of cfg.series) {
    for (const p of s.points || []) {
      if (!isNum(p[1])) continue;
      (s.axis === 'right' ? rightVals : leftVals).push(p[1]);
    }
  }
  const yFormat = cfg.opts.yFormat === 'percent' ? (v) => `${(v * 100).toFixed(0)}%` : null;
  const left = makeScale(leftVals, Boolean(cfg.opts.logY), 5, yFormat);
  const right = makeScale(rightVals, false);
  if (!left) return;

  const xPos = (v) => pad.l + ((v - xMin) / (xMax - xMin || 1)) * pw;
  const yPos = (scale, v) => pad.t + (1 - clamp(scale.pos(v), 0, 1)) * ph;

  ctx.lineWidth = 1;
  ctx.font = '10px ui-monospace, Consolas, monospace';
  ctx.textBaseline = 'middle';

  left.ticks.forEach((tick) => {
    if (tick < left.min || tick > left.max) return;
    const y = yPos(left, left.log ? 10 ** tick : tick);
    if (y < pad.t - 1 || y > pad.t + ph + 1) return;
    ctx.strokeStyle = border;
    ctx.beginPath();
    ctx.moveTo(pad.l, y + 0.5);
    ctx.lineTo(pad.l + pw, y + 0.5);
    ctx.stroke();
    ctx.fillStyle = dim;
    ctx.textAlign = 'right';
    ctx.fillText(left.label(tick), pad.l - 7, y);
  });

  if (right) {
    ctx.textAlign = 'left';
    right.ticks.forEach((tick) => {
      if (tick < right.min || tick > right.max) return;
      const y = yPos(right, tick);
      if (y < pad.t - 1 || y > pad.t + ph + 1) return;
      ctx.fillStyle = dim;
      ctx.fillText(right.label(tick), pad.l + pw + 7, y);
    });
  }

  const xTicks = 5;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  for (let i = 0; i <= xTicks; i += 1) {
    const v = xMin + ((xMax - xMin) * i) / xTicks;
    const x = xPos(v);
    ctx.fillStyle = dim;
    const xLabel = xMax > 1e11 ? new Date(v).toLocaleTimeString([], { hour12: false, minute: '2-digit', second: '2-digit' }) : fmtAxis(v);
    ctx.fillText(xLabel, x, pad.t + ph + 7);
    ctx.strokeStyle = 'rgba(255,255,255,0.035)';
    ctx.beginPath();
    ctx.moveTo(x + 0.5, pad.t);
    ctx.lineTo(x + 0.5, pad.t + ph);
    ctx.stroke();
  }

  for (const s of cfg.series) {
    const pts = (s.points || []).filter((p) => isNum(p[0]) && isNum(p[1]));
    if (!pts.length) continue;
    const scale = s.axis === 'right' ? right : left;
    if (!scale) continue;
    if (s.fill && pts.length > 1) {
      ctx.beginPath();
      pts.forEach((p, i) => {
        const x = xPos(p[0]);
        const y = yPos(scale, p[1]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.lineTo(xPos(pts[pts.length - 1][0]), pad.t + ph);
      ctx.lineTo(xPos(pts[0][0]), pad.t + ph);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
      grad.addColorStop(0, withAlpha(s.color, 0.16));
      grad.addColorStop(1, withAlpha(s.color, 0));
      ctx.fillStyle = grad;
      ctx.fill();
    }
    ctx.beginPath();
    ctx.strokeStyle = s.color;
    ctx.lineWidth = s.width || 1.7;
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    if (s.dash) ctx.setLineDash([4, 3]);
    else ctx.setLineDash([]);
    pts.forEach((p, i) => {
      const x = xPos(p[0]);
      const y = yPos(scale, p[1]);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    if (s.dots && pts.length <= 80) {
      ctx.fillStyle = s.color;
      for (const p of pts) {
        ctx.beginPath();
        ctx.arc(xPos(p[0]), yPos(scale, p[1]), 2.2, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  cfg._geom = { pad, pw, ph, xMin, xMax, left, right, xPos, yPos };

  if (isNum(hoverX)) {
    const x = clamp(xPos(hoverX), pad.l, pad.l + pw);
    ctx.strokeStyle = 'rgba(255,255,255,0.22)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(x + 0.5, pad.t);
    ctx.lineTo(x + 0.5, pad.t + ph);
    ctx.stroke();
    for (const s of cfg.series) {
      const pts = s.points || [];
      let best = null;
      for (const p of pts) {
        if (!isNum(p[0]) || !isNum(p[1])) continue;
        if (!best || Math.abs(p[0] - hoverX) < Math.abs(best[0] - hoverX)) best = p;
      }
      if (!best) continue;
      const scale = s.axis === 'right' ? right : left;
      if (!scale) continue;
      ctx.fillStyle = '#0a0d10';
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.arc(xPos(best[0]), yPos(scale, best[1]), 3.1, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  }
}

function renderLegend(container, series) {
  const node = typeof container === 'string' ? $(container) : container;
  if (!node) return;
  clear(node);
  for (const s of series) {
    node.append(
      el('span', { class: 'legend-item' },
        el('span', { class: `swatch${s.dash ? ' dash' : ''}`, style: `background:${s.color};border-color:${s.color}` }),
        s.label,
      ),
    );
  }
}

function showChartTip(canvas, xVal, clientX) {
  const wrap = canvas.closest('.chart-wrap');
  const tip = wrap ? $('.chart-tip', wrap) : null;
  const cfg = chartConfigs.get(canvas);
  if (!tip || !cfg || !cfg._geom) return;
  const { xPos, left, right } = cfg._geom;
  const rows = [];
  for (const s of cfg.series) {
    const pts = (s.points || []).filter((p) => isNum(p[0]) && isNum(p[1]));
    if (!pts.length) continue;
    let best = pts[0];
    for (const p of pts) if (Math.abs(p[0] - xVal) < Math.abs(best[0] - xVal)) best = p;
    rows.push({ label: s.label, color: s.color, value: best[1] });
  }
  if (!rows.length) return;
  clear(tip);
  const timeAxis = cfg._geom.xMax > 1e11;
  tip.append(el('div', { class: 'tip-k', text: timeAxis ? new Date(xVal).toLocaleTimeString([], { hour12: false }) : `step ${fmtInt(xVal)}` }));
  for (const row of rows) {
    tip.append(el('div', {},
      el('span', { style: `color:${row.color}`, text: '■ ' }),
      `${row.label}: `,
      el('b', { text: fmtNum(row.value, row.value < 10 ? 4 : 2) }),
    ));
  }
  tip.hidden = false;
  const wrapRect = wrap.getBoundingClientRect();
  const relX = clamp(clientX - wrapRect.left + 14, 6, Math.max(6, wrapRect.width - tip.offsetWidth - 6));
  tip.style.left = `${relX}px`;
  tip.style.top = '8px';
  void xPos;
}

function hideChartTip(canvas) {
  const wrap = canvas.closest('.chart-wrap');
  const tip = wrap ? $('.chart-tip', wrap) : null;
  if (tip) tip.hidden = true;
}

function initChartHover() {
  $$('canvas[data-chart]').forEach((canvas) => {
    if (canvas.dataset.hoverBound) return;
    canvas.dataset.hoverBound = '1';
    canvas.addEventListener('mousemove', (event) => {
      const cfg = chartConfigs.get(canvas);
      if (!cfg || !cfg._geom) return;
      const rect = canvas.getBoundingClientRect();
      const { pad, pw, xMin, xMax } = cfg._geom;
      const px = event.clientX - rect.left;
      if (px < pad.l || px > pad.l + pw) {
        hideChartTip(canvas);
        drawChart(canvas);
        return;
      }
      const xVal = xMin + ((px - pad.l) / pw) * (xMax - xMin);
      drawChart(canvas, xVal);
      showChartTip(canvas, xVal, event.clientX);
    });
    canvas.addEventListener('mouseleave', () => {
      hideChartTip(canvas);
      drawChart(canvas);
    });
  });
}

function redrawCharts() {
  $$('canvas[data-chart]').forEach((canvas) => drawChart(canvas));
}

function ema(points, alpha) {
  if (!alpha) return points;
  let prev = null;
  return points.map(([x, y]) => {
    prev = prev === null ? y : alpha * prev + (1 - alpha) * y;
    return [x, prev];
  });
}

function decimate(points, max = 1400) {
  if (points.length <= max) return points;
  const stride = Math.ceil(points.length / max);
  const out = [];
  for (let i = 0; i < points.length; i += stride) out.push(points[i]);
  if (out[out.length - 1] !== points[points.length - 1]) out.push(points[points.length - 1]);
  return out;
}

/* ---------------- routing ---------------- */

// A route is `#view` or `#view/<id>`. The id keeps a run or a chat in the URL,
// so a refresh, a bookmark or the back button lands on the same thing.
function routeParts() {
  const raw = (location.hash || '#overview').replace(/^#\/?/, '');
  const cut = raw.indexOf('/');
  const head = cut === -1 ? raw : raw.slice(0, cut);
  const tail = cut === -1 ? '' : raw.slice(cut + 1);
  let detail = '';
  try {
    detail = decodeURIComponent(tail);
  } catch {
    detail = tail;
  }
  return { head, detail };
}

function applyRoute() {
  const { head, detail } = routeParts();
  const view = VIEWS.includes(head) ? head : 'overview';
  S.view = view;
  // Only the visible page polls. Leaving the server page stops its timer.
  if (view !== 'server') serverPollStop();
  for (const name of VIEWS) {
    const section = $(`#view-${name}`);
    if (section) section.hidden = name !== view;
  }
  $$('.nav-item').forEach((btn) => {
    const active = btn.dataset.view === view;
    btn.classList.toggle('active', active);
    if (active) btn.setAttribute('aria-current', 'page');
    else btn.removeAttribute('aria-current');
  });
  setText('#page-title', TITLES[view]);
  if (view === 'overview') {
    // `#run/<id>` opens that run; a bare `#overview` keeps whatever is open.
    if (detail) {
      if (S.runId !== detail) void openRun(detail, { silent: true });
      else renderOverview();
    } else {
      renderOverview();
    }
    // The tile carries the score with its band, so it is read once per visit.
    void loadFixedEval();
  }
  if (view === 'new') {
    renderNewRun();
    void loadModels();
  }
  if (view === 'datasets') {
    loadInstalledDatasets();
    loadDatasetJobs();
    loadPaths();
    maybeSeedDatasetSearch();
  }
  if (view === 'runs') loadRuns();
  if (view === 'export') loadExportRuns();
  if (view === 'doctor') loadDoctor();
  if (view === 'server') {
    if (!S.serverModels) void loadServerModels();
    void loadServerStatus();
    void loadServerLog();
    void loadBenchmarks();
    void loadFixedEval();
    serverPollStart();
  }
  if (view === 'chat') void routeChat(detail);
  if (view === 'snapshots') void loadSnapshots();
  document.dispatchEvent(new CustomEvent('bubba:view', { detail: view }));
  requestAnimationFrame(redrawCharts);
}

function go(view) {
  if (location.hash === `#${view}`) return;
  location.hash = view;
}

// The run page is the overview view, so its route carries the id.
function goRun(id) {
  const hash = `#run/${encodeURIComponent(id)}`;
  if (location.hash === hash) return;
  location.hash = hash;
}

async function routeChat(detail) {
  await loadChatState();
  if (!detail) return;
  const open = S.chat.conversation && S.chat.conversation.id;
  if (open === detail) return;
  await openChat(detail, { fromRoute: true });
}

/* ---------------- global state ---------------- */

function activeRun() {
  return S.runs.find((r) => ACTIVE_STATES.has(r.state)) || null;
}

function isRunActive() {
  return Boolean(activeRun());
}

function currentSummary() {
  if (!S.run) return null;
  return S.run.summary || null;
}

function latestMetric(type) {
  for (let i = S.metrics.length - 1; i >= 0; i -= 1) {
    if (S.metrics[i].type === type) return S.metrics[i];
  }
  return null;
}

function metricPoints(type, field, smooth = 0) {
  const pts = S.metrics
    .filter((m) => m.type === type && isNum(m[field]) && isNum(m.step))
    .map((m) => [m.step, m[field]]);
  return decimate(ema(pts, smooth));
}

function ingestMetric(metric) {
  if (!metric || !metric.type) return;
  const key = `${metric.type}:${metric.step}:${metric.eval_loss ?? ''}`;
  if (S.metrics.some((m) => `${m.type}:${m.step}:${m.eval_loss ?? ''}` === key)) return;
  S.metrics.push(metric);
  S.metrics.sort((a, b) => (a.step || 0) - (b.step || 0));
}

function updateRunSummaryFromMetrics() {
  const step = latestMetric('step');
  const evalM = latestMetric('eval');
  if (!S.run || !S.run.summary) return;
  const sum = S.run.summary;
  if (step) {
    if (isNum(step.step)) sum.step = step.step;
    if (isNum(step.loss)) sum.loss = step.loss;
    if (isNum(step.lr)) sum.lr = step.lr;
    if (isNum(step.tok_s)) sum.tok_s = step.tok_s;
    if (isNum(step.elapsed)) sum.elapsed = step.elapsed;
    if (isNum(step.eta)) sum.eta = step.eta;
    if (isNum(step.vram_alloc_gb)) sum.vram_gb = step.vram_alloc_gb;
    if (isNum(step.token_acc)) sum.token_acc = step.token_acc;
  }
  if (evalM) {
    if (isNum(evalM.eval_loss)) sum.eval_loss = evalM.eval_loss;
    if (isNum(evalM.ppl)) sum.ppl = evalM.ppl;
    if (isNum(evalM.token_acc)) sum.token_acc = evalM.token_acc;
  }
}

/* ---------------- health / gpu / runs polling ---------------- */

async function loadHealth() {
  try {
    const health = await api('/health');
    S.health = health;
    const pill = $('#pill-server');
    pill.className = `pill ${health.ok ? 'ok' : 'bad'}`;
    if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = health.cuda ? ' CUDA' : ' server';
    pill.title = health.cuda ? `CUDA ready · ${health.gpu || ''}` : 'CUDA not available';
  } catch {
    const pill = $('#pill-server');
    pill.className = 'pill bad';
    if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = ' offline';
    pill.title = 'The Trainer server is not responding.';
  }
}

async function loadGpu() {
  try {
    const gpu = await api('/gpu');
    S.gpu = gpu;
    S.gpuHistory.push({ ts: Date.now(), ...gpu });
    if (S.gpuHistory.length > 360) S.gpuHistory.splice(0, S.gpuHistory.length - 360);
    const pill = $('#pill-gpu');
    if (isNum(gpu.mem_used) && isNum(gpu.mem_total)) {
      pill.className = 'pill ok';
      if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = ` GPU ${Math.round((gpu.mem_used / gpu.mem_total) * 100)}%`;
      pill.title = `${gpu.name || 'GPU'} · ${fmtNum(gpuUsedGb(gpu), 1)} / ${fmtNum(gpuTotalGb(gpu), 1)} GB`;
    } else {
      pill.className = 'pill warn';
      if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = ' GPU n/a';
    }
    setText('#gpu-name', gpu.name || '—');
    renderGpuChart();
    updateGpuTiles();
  } catch {
    const pill = $('#pill-gpu');
    pill.className = 'pill warn';
    if (pill.lastChild && pill.lastChild.nodeType === 3) pill.lastChild.textContent = ' GPU n/a';
  }
}

function renderGpuChart() {
  const canvas = $('#chart-gpu');
  if (!canvas) return;
  const hist = S.gpuHistory;
  const util = decimate(hist.filter((g) => isNum(g.util)).map((g) => [g.ts, g.util]), 600);
  const temp = decimate(hist.filter((g) => isNum(g.temp)).map((g) => [g.ts, g.temp]), 600);
  const vram = decimate(hist.filter((g) => isNum(g.mem_used) && isNum(g.mem_total)).map((g) => [g.ts, gpuUsedGb(g)]), 600);
  const series = [
    { key: 'util', label: 'GPU util %', color: PALETTE.blue, points: util, fill: true },
    { key: 'temp', label: 'temp °C', color: PALETTE.red, points: temp },
    { key: 'vram', label: 'VRAM GB', color: PALETTE.purple, points: vram, axis: 'right' },
  ];
  renderLegend('#legend-gpu', series);
  setChart(canvas, series, {});
}

function updateGpuTiles() {
  if (!S.gpu) return;
  const step = latestMetric('step');
  if (isNum(S.gpu.util)) setText('#tile-gpu', `${Math.round(S.gpu.util)}%`);
  if (isNum(S.gpu.mem_used)) setText('#tile-vram', `${fmtNum(gpuUsedGb(S.gpu), 1)} GB`);
  if (step && isNum(step.vram_alloc_gb)) {
    setText('#tile-vram', `${step.vram_alloc_gb.toFixed(1)} GB`);
    setText('#tile-vram-s', 'allocated by torch');
  }
  if (isNum(S.gpu.temp)) setText('#tile-gpu-s', `${S.gpu.temp}°C · ${isNum(S.gpu.power) ? Math.round(S.gpu.power) + 'W' : '—'}`);
}

async function loadRuns() {
  const previouslyActive = new Set(
    S.runs.filter((r) => ACTIVE_STATES.has(r.state)).map((r) => r.id)
  );
  try {
    const data = await api('/runs');
    S.runs = Array.isArray(data.items) ? data.items : [];
    const ended = [...previouslyActive].some((id) => {
      const run = S.runs.find((r) => r.id === id);
      return !run || !ACTIVE_STATES.has(run.state);
    });
    if (ended || (S.view === 'new' && activeRun())) void loadModels();
    renderRunsTable();
    renderSidebarRun();
    updateStartAvailability();
    const doctorBtn = $('#doctor-run');
    if (doctorBtn && doctorBtn.dataset.blocked === '1' && !activeRun()) {
      doctorBtn.dataset.blocked = '';
      doctorBtn.disabled = false;
      doctorBtn.title = '';
    }
    if (S.view === 'overview') {
      if (!S.runId) {
        const candidate = activeRun() || S.runs[0];
        if (candidate) openRun(candidate.id, { silent: true });
        else renderOverview();
      } else {
        const summary = S.runs.find((r) => r.id === S.runId);
        if (summary && S.run) {
          S.run.summary = { ...S.run.summary, ...summary };
          renderOverview();
        }
      }
    }
  } catch (err) {
    if (S.view === 'runs') {
      $('#runs-body').replaceChildren(el('tr', {}, el('td', { colspan: 10 }, el('div', { class: 'empty small', text: err.message }))));
    }
  }
}

function renderSidebarRun() {
  const run = currentSummary();
  setText('#sidebar-run', run ? `${run.name || run.id} · ${run.state}` : isRunActive() ? `${activeRun().name} · ${activeRun().state}` : 'No active run');
}

/* ---------------- overview ---------------- */

async function openRun(id, { silent = false } = {}) {
  if (!id) return;
  S.runId = id;
  S.logText = '';
  S.logOffset = 0;
  warnedOnce.clear();
  try {
    const run = await api(`/runs/${encodeURIComponent(id)}`);
    S.run = run;
    S.metrics = [];
    renderOverview();
    renderSidebarRun();
    await Promise.allSettled([loadMetrics(id, 0), loadLog(id, 0)]);
    connectRunEvents(id);
    if (!silent) goRun(id);
  } catch (err) {
    S.run = null;
    S.runId = null;
    renderOverview('That run is not here. Pick one from the list.');
    if (!silent) toast(`Could not open run: ${err.message}`, 'bad');
  }
}

async function loadMetrics(id, since = 0) {
  try {
    const data = await api(`/runs/${encodeURIComponent(id)}/metrics?since=${encodeURIComponent(since)}`);
    // TW-11: the byte offset this response read up to, so the live stream does
    // not replay it and does not skip what was written in between.
    if (isNum(data.offset)) S.metricsOffset = data.offset;
    const items = Array.isArray(data.items) ? data.items : [];
    for (const metric of items) ingestMetric(metric);
    updateRunSummaryFromMetrics();
    if (S.view === 'overview') renderOverview();
  } catch (err) {
    warnOnce(`metrics:${id}`, `Metrics paused: ${err.message}`);
  }
}

async function loadLog(id, offset = 0) {
  try {
    const data = await api(`/runs/${encodeURIComponent(id)}/log?offset=${encodeURIComponent(offset)}`);
    if (data && typeof data.text === 'string' && data.text.length) {
      S.logText += data.text;
      if (S.logText.length > 600000) S.logText = S.logText.slice(-500000);
      S.logOffset = isNum(data.offset) ? data.offset : S.logOffset + data.text.length;
    } else if (isNum(data.offset)) {
      S.logOffset = data.offset;
    }
    renderLog();
  } catch (err) {
    warnOnce(`log:${id}`, `Log paused: ${err.message}`);
  }
}

// A dropped stream is retried with a backoff, and the run header says so. The
// page keeps its own byte offsets, so a reconnect resumes where it stopped and
// no event is lost.
const LIVE_BACKOFF = [1000, 2000, 4000, 8000, 15000];

function setLiveStatus(text) {
  const anchor = $('#ov-state');
  const host = anchor ? anchor.parentElement : null;
  if (!host) return;
  let node = document.getElementById('ov-live');
  if (!node) {
    node = document.createElement('span');
    node.id = 'ov-live';
    node.className = 'badge warn';
    node.hidden = true;
    host.append(node);
  }
  node.textContent = text || '';
  node.hidden = !text;
}

function connectRunEvents(id) {
  clearTimeout(S.liveTimer);
  if (S.sse) {
    S.sse.close();
    S.sse = null;
  }
  if (typeof EventSource === 'undefined') return;
  try {
    // TW-11: hand the page's own offsets to the stream. Without them the server
    // starts at the current end, and bytes written while the page was loading
    // are lost.
    const metricsOffset = isNum(S.metricsOffset) ? S.metricsOffset : 0;
    const logOffset = isNum(S.logOffset) ? S.logOffset : 0;
    const es = new EventSource(
      `/api/runs/${encodeURIComponent(id)}/events?metrics_offset=${encodeURIComponent(metricsOffset)}&log_offset=${encodeURIComponent(logOffset)}`,
    );
    S.sse = es;
    const parse = (event) => {
      try {
        return JSON.parse(event.data);
      } catch {
        return null;
      }
    };
    es.addEventListener('metrics', (event) => {
      const metric = parse(event);
      if (metric) {
        ingestMetric(metric);
        updateRunSummaryFromMetrics();
        if (S.view === 'overview') renderOverview();
      }
    });
    es.addEventListener('log', (event) => {
      const data = parse(event);
      if (data && typeof data.text === 'string') {
        S.logText += data.text;
        if (isNum(data.offset)) S.logOffset = data.offset;
        renderLog();
      }
    });
    es.addEventListener('status', (event) => {
      const data = parse(event);
      if (data && S.run) {
        if (!S.run.status) S.run.status = {};
        S.run.status.state = data.state || S.run.status.state;
        if (data.message) S.run.status.message = data.message;
        renderOverview();
      }
    });
    es.addEventListener('gpu', (event) => {
      const data = parse(event);
      if (data) {
        S.gpu = data;
        S.gpuHistory.push({ ts: Date.now(), ...data });
        renderGpuChart();
        updateGpuTiles();
      }
    });
    es.onopen = () => {
      S.liveAttempt = 0;
      setLiveStatus('');
    };
    es.onerror = () => {
      es.close();
      if (S.sse === es) S.sse = null;
      // Polling keeps running as the fallback, but the user should know the
      // live stream dropped instead of silently seeing stale numbers.
      warnOnce(`sse:${id}`, 'Live stream lost; polling continues.');
      if (S.runId !== id) return;
      setLiveStatus('live data paused — retrying');
      const attempt = isNum(S.liveAttempt) ? S.liveAttempt : 0;
      const wait = LIVE_BACKOFF[Math.min(attempt, LIVE_BACKOFF.length - 1)];
      S.liveAttempt = attempt + 1;
      clearTimeout(S.liveTimer);
      S.liveTimer = setTimeout(() => {
        if (S.runId === id) connectRunEvents(id);
      }, wait);
    };
  } catch (err) {
    S.sse = null;
    warnOnce(`sse:${id}`, `Live stream unavailable: ${err.message}`);
  }
}

// The overview numbers come from one endpoint, so the page asks once and
// renders them together. A stale read is dropped by the run id check.
const OVERVIEW_EVERY_MS = 5000;

async function loadOverviewNumbers(force = false) {
  const id = S.runId;
  if (!id) return;
  const now = Date.now();
  if (!force && S.overviewAt && now - S.overviewAt < OVERVIEW_EVERY_MS) return;
  S.overviewAt = now;
  try {
    const payload = await api(`/overview?run_id=${encodeURIComponent(id)}`);
    if (S.runId !== id) return;
    S.overview = payload;
    renderOverviewNumbers(payload);
  } catch (error) {
    setText('#tile-tokens-s', 'overview numbers could not be read');
  }
}

function renderOverviewNumbers(payload) {
  const tokens = payload.tokens || {};
  setText('#tile-tokens', tokens.label ? `${tokens.label} tokens` : '—');
  setText(
    '#tile-tokens-s',
    tokens.goal_label ? `${tokens.percent_label} of ${tokens.goal_label}` : 'goal not set',
  );
  const tokensNode = $('#tile-tokens');
  if (tokensNode) {
    tokensNode.title = isNum(tokens.total)
      ? `${fmtInt(tokens.total)} tokens seen, base training and every run together`
      : 'no token count yet';
  }

  const steps = payload.steps || {};
  setText('#tile-steps-left', isNum(steps.left) ? fmtInt(steps.left) : '—');
  setText(
    '#tile-steps-left-s',
    !isNum(steps.left) ? 'to max steps'
      : steps.left === 0 ? 'none left'
      : isNum(steps.eta_seconds) ? `about ${fmtDur(steps.eta_seconds)} left`
      : 'to max steps',
  );
  setText('#tile-steps-min', isNum(steps.per_minute) ? steps.per_minute.toFixed(1) : '—');
  setText('#tile-steps-min-s', isNum(steps.done) ? `${fmtInt(steps.done)} done` : 'measured');

  const snapshot = payload.snapshot || {};
  setText('#tile-snapshot', snapshot.created_at ? fmtWhen(snapshot.created_at) : '—');
  setText('#tile-snapshot-s', snapshot.size || 'size');

  const ram = payload.ram || {};
  setText('#tile-ram', isNum(ram.percent) ? `${ram.percent}%` : '—');
  setText('#tile-ram-s', isNum(ram.used) ? `${ram.used_label} of ${ram.total_label}, cap ${ram.cap_percent}%` : 'cap 60%');
  const ramNode = $('#tile-ram');
  if (ramNode) {
    ramNode.className = `tile-v mono${isNum(ram.percent) && ram.percent > ram.cap_percent ? ' warn' : ''}`;
  }

  const backup = payload.backup || {};
  setText('#tile-backup', backup.used_label || '—');
  setText('#tile-backup-s', isNum(backup.percent) ? `${backup.percent}% of ${backup.limit_label}` : `of ${backup.limit_label || '400 GB'}`);

  renderHealth(payload);
  renderSettings(payload.settings || {});
}

function renderHealth(payload) {
  const stability = payload.stability || {};
  const parts = [];
  if (isNum(stability.spikes)) parts.push(`loss spikes <b>${fmtInt(stability.spikes)}</b>`);
  if (isNum(stability.skipped)) parts.push(`skipped steps <b>${fmtInt(stability.skipped)}</b>`);
  if (isNum(stability.update_norm)) {
    parts.push(`weight update <b>${fmtNum(stability.update_norm, 5)}</b>`);
    if (isNum(stability.update_changed)) parts.push(`<b>${fmtInt(stability.update_changed)}</b> weights moved`);
  }
  const stabilityNode = $('#ov-stability');
  if (stabilityNode) {
    stabilityNode.innerHTML = parts.length ? parts.join(' · ') : 'Stability: no step record yet.';
  }

  const areas = stability.loss_by_area || {};
  const names = Object.keys(areas);
  const areasNode = $('#ov-areas');
  if (areasNode) {
    areasNode.textContent = names.length
      ? `Loss by area: ${names.map((name) => `${name} ${fmtNum(areas[name].loss, 4)}`).join(' · ')}`
      : `Loss by area: ${stability.loss_by_area_note || 'no area label on the rows yet'}`;
  }

  const experts = payload.experts;
  const line = $('#ov-experts-line');
  const bars = $('#ov-expert-bars');
  if (!line || !bars) return;
  if (!experts) {
    line.textContent = 'Experts: no record yet. The trainer writes one every 50 steps.';
    bars.replaceChildren();
    return;
  }
  line.innerHTML =
    `Experts: <b>${fmtInt(experts.experts)}</b> · busiest takes <b>${experts.max_percent}%</b> ` +
    `(even would be ${(experts.even_share * 100).toFixed(1)}%, so ${experts.max_ratio}× even) · ` +
    `<b>${fmtInt(experts.near_zero)}</b> close to never firing`;
  bars.replaceChildren();
  const biggest = Math.max(...experts.counts, 0.0001);
  experts.counts.forEach((share, index) => {
    const bar = el('div', { class: 'ov-bar', title: `expert ${index}: ${(share * 100).toFixed(2)}%` });
    bar.style.height = `${Math.max(2, (share / biggest) * 100)}%`;
    if (experts.counts[index] < experts.even_share * 0.02) bar.classList.add('near-zero');
    bars.append(bar);
  });
}

function renderSettings(settings) {
  const node = $('#ov-settings');
  if (!node) return;
  const keys = Object.keys(settings || {}).sort();
  if (!keys.length) {
    node.textContent = 'No config.json for this run.';
    return;
  }
  node.replaceChildren();
  for (const key of keys) {
    const value = settings[key];
    const shown = value === null || value === undefined
      ? '—'
      : typeof value === 'object' ? JSON.stringify(value) : String(value);
    node.append(
      el('div', { class: 'ov-setting' }, el('span', { text: key }), el('span', { text: shown })),
    );
  }
}

function renderOverview(errorMessage = null) {
  const content = $('#ov-content');
  const empty = $('#ov-empty');
  const summary = currentSummary();
  if (!S.runId || !S.run || !summary) {
    content.hidden = true;
    empty.hidden = false;
    if (errorMessage) {
      const p = empty.querySelector('p');
      if (p) p.textContent = errorMessage;
    }
    setText('#sidebar-run', isRunActive() ? `${activeRun().name} · ${activeRun().state}` : 'No active run');
    return;
  }
  empty.hidden = true;
  content.hidden = false;

  const status = S.run.status || {};
  const state = status.state || summary.state || 'unknown';
  const config = S.run.config || {};
  const step = latestMetric('step');
  const evalM = latestMetric('eval');

  setText('#ov-run-name', summary.name || summary.id || '—');
  setText('#ov-model', summary.model || config.model || '—');
  setText('#ov-dataset', summary.dataset_id || config.dataset_id || '—');
  const badge = $('#ov-state');
  badge.textContent = state;
  badge.className = `badge ${RUN_STATE_CLASS[state] || 'neutral'}`;

  const maxSteps = summary.max_steps || config.max_steps || 0;
  const currentStep = summary.step || step?.step || 0;
  setText('#ov-step', fmtInt(currentStep));
  setText('#ov-maxstep', fmtInt(maxSteps));
  setText('#ov-elapsed', fmtDur(summary.elapsed || step?.elapsed));
  setText('#ov-eta', summary.eta !== undefined ? fmtDur(summary.eta) : step?.eta !== undefined ? fmtDur(step.eta) : '—');
  const pct = maxSteps > 0 ? clamp((currentStep / maxSteps) * 100, 0, 100) : 0;
  $('#ov-progress-fill').style.width = `${pct}%`;
  const progress = $('#ov-progress');
  progress.setAttribute('aria-valuenow', String(Math.round(pct)));
  progress.setAttribute('aria-valuemax', '100');

  const bits = [];
  if (config.seq_len) bits.push(`${fmtInt(config.seq_len)} ctx`);
  if (config.grad_accum) bits.push(`accum ${config.grad_accum}`);
  if (config.lr) bits.push(`lr ${fmtSci(config.lr)}`);
  if (config.lora_r) bits.push(`LoRA r${config.lora_r}`);
  if (config.packing !== undefined) bits.push(config.packing ? 'packed' : 'unpacked');
  if (config.train_mode) bits.push(`${config.train_mode} graph`);
  // Tokens add up across runs; the merge line says what the run did to the weights.
  if (isNum(status.tokens_total)) bits.push(`${fmtCompact(status.tokens_total)} tokens this run`);
  if (status.merge && status.merge.message) bits.push(status.merge.message);
  if (status.message) bits.push(status.message);
  setText('#ov-sub', bits.join(' · ') || '—');
  const runUsage = S.run.usage || {};
  const modelUsage = S.run.model_usage || runUsage;
  const totalTokens = isNum(modelUsage.tokens_total)
    ? modelUsage.tokens_total
    : isNum(modelUsage.tokens) ? modelUsage.tokens : 0;
  const runTokens = isNum(runUsage.tokens) ? runUsage.tokens : 0;
  const totalRuns = isNum(modelUsage.runs) ? modelUsage.runs : 0;
  const usageText = totalTokens > 0 || runTokens > 0
    ? `Model total ${fmtCompact(totalTokens)} tokens · ${fmtInt(totalRuns)} run${totalRuns === 1 ? '' : 's'} · this run ${fmtCompact(runTokens)}`
    : 'No training tokens yet';
  setText('#ov-usage', usageText);
  const usageNode = $('#ov-usage');
  if (usageNode) {
    usageNode.title = `Exact: ${fmtInt(totalTokens)} tokens across ${fmtInt(totalRuns)} run${totalRuns === 1 ? '' : 's'} on this model; this run ${fmtInt(runTokens)}.`;
  }

  const loss = evalM && isNum(evalM.eval_loss) ? evalM.eval_loss : summary.loss ?? step?.loss;
  const trainLoss = step?.loss ?? summary.loss;
  setText('#tile-loss', fmtNum(trainLoss, 4));
  setText('#tile-loss-s', step ? `step ${fmtInt(step.step)}` : 'train');
  const bestEval = isNum(summary.best_eval) ? summary.best_eval : (evalM?.eval_loss ?? summary.eval_loss);
  const bestStep = isNum(summary.best_step) ? summary.best_step : evalM?.step;
  setText('#tile-eval', fmtNum(evalM?.eval_loss ?? summary.eval_loss, 4));
  const evalSub = evalM
    ? `last ${fmtInt(evalM.step)}${isNum(bestEval) ? ` · best ${fmtNum(bestEval, 4)} @ ${fmtInt(bestStep)}` : ''}`
    : 'held-out';
  setText('#tile-eval-s', evalSub);
  const evalSubNode = $('#tile-eval-s');
  if (evalSubNode) {
    evalSubNode.title = isNum(bestEval) && isNum(bestStep)
      ? `Best held-out loss ${fmtNum(bestEval, 5)} at step ${fmtInt(bestStep)} · lower is better`
      : '';
  }
  const ppl = evalM?.ppl ?? summary.ppl ?? (isNum(loss) && loss < 40 ? Math.exp(loss) : null);
  setText('#tile-ppl', isNum(ppl) ? (ppl > 1e9 ? ppl.toExponential(2) : fmtNum(ppl, 1)) : '—');
  const acc = evalM?.token_acc ?? summary.token_acc ?? step?.token_acc;
  setText('#tile-acc', fmtPct(acc, 2));
  setText('#tile-lr', fmtSci(step?.lr ?? summary.lr));
  setText('#tile-toks', isNum(step?.tok_s) ? fmtCompact(step.tok_s) : isNum(summary.tok_s) ? fmtCompact(summary.tok_s) : '—');
  const vram = step?.vram_alloc_gb ?? summary.vram_gb;
  setText('#tile-vram', isNum(vram) ? `${vram.toFixed(1)} GB` : '—');
  setText('#tile-vram-s', isNum(vram) ? 'allocated by torch' : 'allocated');
  updateGpuTiles();

  const stop = $('#ov-stop');
  const canStop = ACTIVE_STATES.has(state) && state !== 'stopping';
  stop.disabled = !canStop;
  stop.textContent = state === 'stopping' ? 'Stopping…' : 'Stop run';

  renderLaunch({ ...status, state });

  const smooth = parseFloat($('#loss-smooth').value) || 0;
  const logY = $('#loss-log').checked;
  const trainPts = decimate(ema(metricPoints('step', 'loss'), smooth));
  const evalPts = metricPoints('eval', 'eval_loss');
  setChart($('#chart-loss'), [
    { key: 'train', label: 'train', color: PALETTE.blue, points: trainPts, fill: true },
    { key: 'eval', label: 'eval', color: PALETTE.amber, points: evalPts, dash: true, dots: true },
  ], { logY });
  renderLegend('#legend-loss', [
    { label: smooth ? `train · EMA ${smooth}` : 'train', color: PALETTE.blue },
    { label: 'eval', color: PALETTE.amber, dash: true },
  ]);

  const accSmooth = parseFloat($('#acc-smooth').value) || 0;
  const accTrain = decimate(ema(metricPoints('step', 'token_acc'), accSmooth));
  const accEval = metricPoints('eval', 'token_acc');
  setChart($('#chart-acc'), [
    { key: 'train', label: 'train acc', color: PALETTE.teal, points: accTrain, fill: true },
    { key: 'eval', label: 'eval acc', color: PALETTE.amber, points: accEval, dash: true, dots: true },
  ], { yFormat: 'percent' });
  renderLegend('#legend-acc', [
    { label: 'train', color: PALETTE.teal },
    { label: 'eval', color: PALETTE.amber, dash: true },
  ]);

  const lrPts = metricPoints('step', 'lr');
  const gradPts = metricPoints('step', 'grad_norm');
  setChart($('#chart-lr'), [
    { key: 'lr', label: 'learning rate', color: PALETTE.purple, points: lrPts },
    { key: 'grad', label: 'grad norm', color: PALETTE.pink, points: gradPts, axis: 'right' },
  ], {});
  renderLegend('#legend-lr', [
    { label: 'learning rate', color: PALETTE.purple },
    { label: 'grad norm', color: PALETTE.pink },
  ]);

  renderGpuChart();
  renderLog();
  renderSidebarRun();
  initChartHover();
  // The extra numbers are read once here and refreshed on the same timer.
  loadOverviewNumbers();
  requestAnimationFrame(redrawCharts);
}

/* ---------------- start stages ---------------- */

// A start is not one action: the weights are copied into a snapshot, then the
// python process is spawned, then it loads the model. The run record carries a
// `launch` block for each stage, so the page can show where the time goes and
// say plainly when nothing is running.
function renderLaunch(status) {
  const box = $('#ov-launch');
  if (!box) return;
  const launch = status && status.launch;
  if (!launch || typeof launch !== 'object' || !launch.stage) {
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const stage = String(launch.stage);
  const pid = isNum(status.pid) ? status.pid : 0;
  const total = isNum(launch.total_bytes) ? launch.total_bytes : 0;
  const done = isNum(launch.done_bytes) ? launch.done_bytes : 0;
  const copyDone = total > 0 && done >= total;
  const trainerRunning = stage === 'trainer' && pid > 0;
  const ended = stage === 'failed' || stage === 'stopped';

  const snapshotState = ended
    ? (copyDone ? 'done' : 'stopped')
    : stage === 'copy' ? 'now' : stage === 'trainer' ? 'done' : 'waiting';
  const trainerState = ended
    ? (pid > 0 ? 'done' : 'stopped')
    : stage === 'trainer' ? (pid > 0 ? 'done' : 'now') : 'waiting';

  const title = $('#ov-launch-title');
  if (title) {
    title.textContent = stage === 'failed'
      ? 'The start failed'
      : stage === 'stopped'
        ? 'Nothing is running'
        : trainerRunning ? 'The trainer is running' : 'Starting the run';
    title.className = `launch-title${stage === 'failed' ? ' bad' : stage === 'stopped' ? ' warn' : ''}`;
  }
  const elapsedNode = $('#ov-launch-elapsed');
  if (elapsedNode) {
    const startedAt = Date.parse(String(launch.started_at || ''));
    elapsedNode.textContent = Number.isFinite(startedAt)
      ? `${fmtDur((Date.now() - startedAt) / 1000)} since the start`
      : '';
  }

  const rows = [
    ['Snapshot of the weights', snapshotState,
      snapshotState === 'done' ? (total ? `copied ${fmtBytes(total)}` : 'copied')
        : snapshotState === 'now' ? (launch.message || 'copying the weights')
          : snapshotState === 'stopped' ? 'not finished; the half-copied folder is removed'
            : 'starts when the run is registered'],
    ['Trainer process', trainerState,
      trainerState === 'done' && pid ? `running as pid ${pid}`
        : trainerState === 'now' ? 'starting the python process'
          : trainerState === 'stopped' ? 'never started'
            : 'starts after the snapshot'],
  ];
  const list = $('#ov-launch-stages');
  if (list) {
    list.replaceChildren(...rows.map(([label, state, detail]) => el('li', { class: `launch-stage ${state}` },
      el('span', { class: 'launch-dot' }),
      el('div', { class: 'launch-stage-body' },
        el('div', { class: 'launch-stage-name', text: label }),
        el('div', { class: 'launch-stage-detail mono', text: detail }),
      ),
    )));
  }

  const barWrap = $('#ov-launch-bar-wrap');
  const bar = $('#ov-launch-bar');
  if (barWrap && bar) {
    const showBar = total > 0 && (stage === 'copy' || (ended && !copyDone));
    barWrap.hidden = !showBar;
    bar.style.width = `${showBar ? Math.round((done / total) * 100) : 0}%`;
  }

  const note = $('#ov-launch-note');
  if (note) {
    let text;
    if (stage === 'failed') {
      text = `Nothing is running. The start failed: ${launch.error || launch.message || 'no reason was recorded'}`;
    } else if (stage === 'stopped' && !trainerRunning) {
      text = launch.message || 'Nothing is running. The trainer never started.';
      if (!/^nothing is running/i.test(text)) text = `Nothing is running. ${text}`;
    } else if (trainerRunning) {
      text = `The trainer process is running as pid ${pid}. Its own lines appear in the log below.`;
    } else {
      text = launch.message || 'No trainer is running yet.';
    }
    note.textContent = text;
    note.className = `launch-note${stage === 'failed' ? ' bad' : stage === 'stopped' ? ' warn' : ''}`;
  }
}

/* ---------------- log ---------------- */

function renderLog() {
  const pre = $('#log-view');
  if (!pre) return;
  const filter = ($('#log-filter').value || '').trim().toLowerCase();
  S.logFilter = filter;
  const lines = S.logText.split(/\r?\n/);
  const shown = [];
  for (const line of lines) {
    if (filter && !line.toLowerCase().includes(filter)) continue;
    shown.push(line);
  }
  const slice = shown.slice(-1800);
  const auto = $('#log-autoscroll').checked;
  const atBottom = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 30;
  const frag = document.createDocumentFragment();
  for (const line of slice) {
    const cls = /error|traceback|exception|nan|out of memory|oom/i.test(line)
      ? 'log-line err'
      : /warn|cannot|fallback|skipp/i.test(line)
        ? 'log-line warn'
        : /^step\s|loss=|eval/i.test(line)
          ? 'log-line step'
          : '';
    frag.append(el('span', { class: cls, text: line }), document.createTextNode('\n'));
  }
  pre.replaceChildren(frag);
  setText('#log-sub', `${shown.length} lines${filter ? ` · filter "${filter}"` : ''} · ${fmtBytes(S.logText.length)}`);
  if (auto || atBottom) pre.scrollTop = pre.scrollHeight;
}

/* ---------------- new run ---------------- */

let modelsLoading = false;

async function loadModels() {
  if (modelsLoading) return;
  modelsLoading = true;
  try {
    const data = await api('/models');
    S.models = Array.isArray(data.items) ? data.items : [];
    S.modelsError = null;
    renderModelCards();
    updateStartAvailability();
  } catch (err) {
    S.models = [];
    S.modelsError = err.message;
    renderModelCards();
    updateStartAvailability();
  } finally {
    modelsLoading = false;
  }
}

function renderModelCards() {
  const box = $('#model-cards');
  if (!box) return;
  clear(box);
  if (!S.models.length) {
    box.append(el('div', {
      class: 'empty small',
      text: S.modelsError ? `Trainer API unreachable while loading models: ${S.modelsError}` : 'No exports found under ../exports.',
    }));
    return;
  }
  const current = $('input[name="model"]:checked')?.value;
  // A model whose parameter count the export does not record must stay
  // visible: hiding it is how the v2 export went missing from this picker.
  const large = S.models.filter((m) => !isNum(m.params) || m.params >= 1e9);
  const models = large.length ? large : S.models;
  const preferred = current || models.find((m) => m.id === 'non-moe')?.id || models[0].id;
  for (const model of models) {
    const id = model.id || model.label;
    const stage = model.untrained
      ? (model.training_stage === 'untrained_random_init' ? 'random init' : 'untrained')
      : model.fine_tuned ? 'fine-tuned' : 'trained';
    // The same carried-forward totals the Server and Chat cards show: one
    // helper builds the line, so the three places cannot disagree.
    const facts = model.training || {};
    const tokens = isNum(facts.tokens_total) ? facts.tokens_total : 0;
    const steps = isNum(facts.steps_total) ? facts.steps_total : 0;
    const trained = facts.token_line || `${fmtCompact(tokens)} tokens, ${fmtInt(steps)} steps`;
    const usageTitle = `Exact: ${fmtInt(tokens)} tokens and ${fmtInt(steps)} steps on these weights. Percent of the ${facts.goal_label || 'token'} goal: ${facts.percent_label || 'not set'}.`;
    const card = el('label', { class: `model-card${id === preferred ? ' selected' : ''}` },
      el('input', { type: 'radio', name: 'model', value: id, checked: id === preferred }),
      el('div', {},
        el('div', { class: 'model-name', text: model.label || id }),
        // A run merges into this same folder, so picking a model here always
        // means "continue from the weights it holds now".
        el('div', { class: 'model-meta', text: `${model.sidecars ?? '—'} sidecars · ${fmtInt(model.context)} ctx · ${stage} · continues from its current weights` }),
        el('div', { class: 'model-usage', text: trained, title: usageTitle }),
        // The note is built on the server from the ledger and the export
        // record, so a model with no training says so instead of looking fine.
        el('div', { class: 'model-note', text: model.note || '' }),
      ),
      el('div', { class: 'model-params', text: fmtParams(model.params) }),
    );
    card.addEventListener('change', () => {
      $$('.model-card').forEach((c) => c.classList.remove('selected'));
      card.classList.add('selected');
      updateModelWarning();
      updateEpochEstimate();
      updateStartAvailability();
      updateVramEstimate();
    });
    box.append(card);
  }
  updateModelWarning();
}

function updateModelWarning() {
  const selected = $('input[name="model"]:checked')?.value;
  const model = S.models.find((m) => m.id === selected);
  const warning = $('#model-warning');
  if (!warning) return;
  // Always shown, from the server's generated sentence. A hand-written warning
  // on one model and silence on the rest made silence look like approval.
  if (model) {
    warning.hidden = false;
    warning.textContent = model.note || 'No note: the server sent no facts for this model.';
  } else {
    warning.hidden = true;
    warning.textContent = '';
  }
}

function setSelectOptions(select, items, { valueKey = 'value', labelKey = 'label', placeholder = null } = {}) {
  if (!select) return;
  clear(select);
  if (placeholder) select.append(el('option', { value: '', text: placeholder }));
  for (const item of items) {
    select.append(el('option', { value: item[valueKey], text: item[labelKey] }));
  }
}

async function loadDatasetsForRun() {
  try {
    const data = await api('/datasets');
    S.datasets = Array.isArray(data.items) ? data.items : [];
    S.datasetsError = null;
    renderInstalledDatasets();
    renderDatasetSelect();
  } catch (err) {
    S.datasetsError = err.message;
    S.datasets = [];
    renderInstalledDatasets();
    renderDatasetSelect();
  }
}

function renderDatasetSelect() {
  const select = $('#dataset-select');
  const hint = $('#dataset-hint');
  if (!select) return;
  const previous = select.value;
  setSelectOptions(select, S.datasets.map((d) => ({
    value: d.id,
    label: `${d.name || d.repo} · ${fmtCompact(d.rows)} rows · ${fmtBytes(d.bytes)}`,
  })), { placeholder: S.datasets.length ? null : 'No local datasets' });
  if (previous && S.datasets.some((d) => d.id === previous)) select.value = previous;
  select.disabled = S.datasets.length === 0;
  if (hint) {
    hint.replaceChildren();
    if (S.datasets.length) {
      hint.append(`Training reads ${S.datasets.length} local dataset${S.datasets.length === 1 ? '' : 's'}, downloaded or imported in place. `, el('a', { href: '#datasets', text: 'Manage →' }));
    } else if (S.datasetsError) {
      hint.append(`Trainer API unreachable while loading datasets: ${S.datasetsError}`);
    } else {
      hint.append('No datasets yet. ', el('a', { href: '#datasets', text: 'Search Hugging Face →' }));
    }
  }
  updateStartAvailability();
  updateEpochEstimate();
}

const PRESETS = {
  smoke: { max_steps: 100, seq_len: 4096, eval_steps: 25, save_steps: 25, lr: 0.0002, train_mode: 'fast' },
  standard: { max_steps: 1000, seq_len: 4096, eval_steps: 50, save_steps: 50, lr: 0.0002, train_mode: 'fast' },
  custom: {},
};

function applyPreset(name) {
  $$('#preset-buttons .preset').forEach((b) => b.classList.toggle('active', b.dataset.preset === name));
  const preset = PRESETS[name];
  if (!preset) return;
  for (const [key, value] of Object.entries(preset)) {
    const input = $(`#${key}`);
    if (input) input.value = value;
  }
  updateVramEstimate();
  updateContextWarning();
  updateEpochEstimate();
}

function evalRowsFor(total) {
  if (!(total > 0)) return 0;
  const raw = total > 500
    ? Math.max(8, Math.min(2048, Math.floor(total / 50)))
    : Math.max(1, Math.floor(total / 5));
  return Math.min(raw, Math.max(1, total - 1));
}

function budgetFromForm() {
  const datasetId = $('#dataset-select')?.value;
  const dataset = S.datasets.find((d) => d.id === datasetId);
  if (!dataset || !isNum(dataset.estimated_tokens) || !isNum(dataset.rows) || dataset.rows < 2) return null;
  const rows = dataset.rows;
  const evalRows = isNum(dataset.eval_rows) ? dataset.eval_rows : evalRowsFor(rows);
  const trainRows = isNum(dataset.train_rows) ? dataset.train_rows : Math.max(1, rows - evalRows);
  const trainTokens = isNum(dataset.train_tokens)
    ? dataset.train_tokens
    : dataset.estimated_tokens * (trainRows / rows);
  if (!(trainTokens > 0)) return null;
  const seq = Number($('#seq_len')?.value) || 4096;
  const steps = Number($('#max_steps')?.value) || 0;
  const accum = Number($('#grad_accum')?.value) || 8;
  const chat = dataset.format === 'chat';
  const packing = !chat && Boolean($('#packing')?.checked);
  const averageRow = dataset.estimated_tokens / rows;
  // Packing fills each sample to seq_len; unpacked samples are one row each
  // and therefore average less than seq_len.
  const perSample = packing ? seq : Math.min(seq, averageRow);
  const tokensPerStep = Math.max(1, accum) * perSample;
  const tokensSeen = Math.max(0, steps) * tokensPerStep;
  return {
    dataset,
    rows,
    evalRows,
    trainRows,
    trainTokens,
    seq,
    steps,
    accum,
    packing,
    averageRow,
    tokensPerStep,
    tokensSeen,
    epochs: tokensSeen / trainTokens,
  };
}

function updateEpochEstimate() {
  const hint = $('#budget-hint');
  const warning = $('#epoch-warning');
  const budget = budgetFromForm();
  if (!hint) return;
  if (!budget) {
    hint.textContent = 'Choose a dataset with a completed download to estimate how many passes these steps make.';
    if (warning) warning.hidden = true;
    return;
  }
  hint.textContent = `${fmtCompact(budget.tokensSeen)} planned tokens · ≈${fmtNum(budget.epochs, 1)} epochs over ${fmtInt(budget.trainRows)} train rows (${fmtCompact(budget.trainTokens)} est. tokens)`;
  if (!warning) return;
  const high = isNum(budget.epochs) && budget.epochs > 10;
  warning.hidden = !high;
  warning.textContent = high
    ? `That is about ${fmtNum(budget.epochs, 1)} passes over this ${fmtInt(budget.rows)}-row dataset. Expect memorization, not generalization; lower max steps or download a larger slice.`
    : '';
}

function updateContextWarning() {
  const seq = Number($('#seq_len')?.value || 0);
  const warn = $('#ctx-warning');
  if (warn) warn.hidden = seq <= 2048;
}

function contextNote(seq, total, mode) {
  if (seq === 4096) {
    return '4096 fits this card in fast mode (~5.6 GB measured, about 4.3 s per optimizer step). Full mode is launch-bound by the token-by-token sidecars and can take minutes per step; use 512 for a full-graph pass.';
  }
  const tail = seq > 4096
    ? 'That is above the measured 4096 fit; drop to 4096 or lower if it OOMs.'
    : 'Full mode is launch-bound by the token-by-token sidecars and can take minutes per step.';
  return `${seq} context · estimated ~${total.toFixed(1)} GB in ${mode} mode. ${tail}`;
}

function updateVramEstimate() {
  const seq = Number($('#seq_len')?.value || 4096);
  const rank = Number($('#lora_r')?.value || 16);
  const base = 1.1;
  const overhead = 1.0;
  const activations = (seq / 1024) * 0.95;
  const lora = (rank / 16) * 0.28;
  const mode = $('#train_mode')?.value || 'fast';
  const modePenalty = mode === 'full' ? 0.6 : 0;
  const total = base + overhead + activations + lora + modePenalty;
  const free = S.gpu && isNum(S.gpu.mem_total) && isNum(S.gpu.mem_used)
    ? Math.max(0, (gpuTotalGb(S.gpu) || 0) - (gpuUsedGb(S.gpu) || 0))
    : null;
  const badge = $('#vram-badge');
  if (badge) {
    badge.textContent = `~${total.toFixed(1)} GB`;
    badge.className = `badge ${free !== null && total > free * 0.95 ? 'warn' : 'neutral'}`;
    badge.title = free !== null ? `${free.toFixed(1)} GB free on the GPU` : 'Rough estimate';
  }
  setText('#est-detail', `4-bit base ~${base.toFixed(1)} GB · activations ~${activations.toFixed(1)} GB · LoRA/optim ~${lora.toFixed(1)} GB · ${mode} graph${free !== null ? ` · ${free.toFixed(1)} GB free` : ''}`);
  const warning = $('#ctx-warning');
  if (warning) {
    warning.textContent = !warning.hidden && free !== null && total > free
      ? `Estimated ~${total.toFixed(1)} GB exceeds the ${free.toFixed(1)} GB free on the GPU. ${seq} may OOM; drop to a smaller context if it does.`
      : contextNote(seq, total, mode);
  }
}

function collectRunConfig() {
  const model = $('input[name="model"]:checked')?.value;
  const datasetId = $('#dataset-select')?.value;
  const name = ($('#run-name')?.value || '').trim();
  if (!model) throw new Error('Choose a model.');
  if (!datasetId) throw new Error('Choose an installed dataset. Download one in Datasets first.');
  if (!name) throw new Error('Give the run a name.');
  const num = (id, fallback) => {
    const v = Number($(id)?.value);
    return Number.isFinite(v) ? v : fallback;
  };
  return {
    name,
    model,
    dataset_id: datasetId,
    seq_len: num('#seq_len', 4096),
    batch_size: Math.max(1, Math.min(8, num('#batch_size', 1))),
    grad_accum: Math.max(1, num('#grad_accum', 1)),
    ram_percent: Math.max(0, Math.min(60, num('#ram_percent', 60))),
    max_steps: num('#max_steps', 100),
    epochs: 1,
    lr: num('#lr', 0.0002),
    weight_decay: num('#weight_decay', 0.01),
    warmup_steps: num('#warmup_steps', 5),
    lr_scheduler: $('#lr_scheduler')?.value || 'linear',
    lora_r: num('#lora_r', 16),
    lora_alpha: num('#lora_alpha', 32),
    lora_dropout: num('#lora_dropout', 0.05),
    max_grad_norm: num('#max_grad_norm', 1),
    eval_steps: num('#eval_steps', 25),
    save_steps: num('#save_steps', 25),
    seed: num('#seed', 3407),
    load_in_4bit: Boolean($('#load_in_4bit')?.checked),
    gradient_checkpointing: Boolean($('#gradient_checkpointing')?.checked),
    allow_tf32: Boolean($('#allow_tf32')?.checked),
    token_cache: Boolean($('#token_cache')?.checked),
    data_workers: Math.max(0, Math.min(8, num('#data_workers', 2))),
    pin_memory: Boolean($('#pin_memory')?.checked),
    expert_kernel: Boolean($('#expert_kernel')?.checked),
    packing: Boolean($('#packing')?.checked),
    train_mode: $('#train_mode')?.value || 'fast',
    resume_from: ($('#resume_from')?.value || '').trim() || null,
  };
}

function updateStartAvailability() {
  const btn = $('#start-run');
  if (!btn) return;
  const missing = !S.models.length || !S.datasets.length;
  const active = isRunActive();
  btn.disabled = missing || active;
  btn.textContent = active ? 'A run is active' : 'Start run';
  btn.title = active ? `Run ${activeRun().id} is ${activeRun().state}` : missing ? 'Choose a model and an installed dataset' : '';
}

async function startRun(event) {
  event.preventDefault();
  const errorBox = $('#form-error');
  if (errorBox) errorBox.hidden = true;
  const btn = $('#start-run');
  if (btn.disabled) return;
  let body;
  try {
    body = collectRunConfig();
  } catch (err) {
    if (errorBox) {
      errorBox.textContent = err.message;
      errorBox.hidden = false;
    }
    return;
  }
  const budget = budgetFromForm();
  if (budget && isNum(budget.epochs) && budget.epochs > 10) {
    const ok = await confirmDialog({
      title: `This run will make ~${fmtNum(budget.epochs, 1)} passes`,
      body: `${fmtCompact(budget.tokensSeen)} planned token positions over about ${fmtCompact(budget.trainTokens)} training tokens (${fmtInt(budget.trainRows)} rows). This is a memorization run, not language training. Continue anyway?`,
      confirmLabel: 'Start anyway',
    });
    if (!ok) return;
  }
  btn.disabled = true;
  btn.textContent = 'Starting…';
  try {
    const result = await api('/runs', { method: 'POST', body });
    toast(`Run ${result.id} started`, 'ok');
    await loadRuns();
    await openRun(result.id);
  } catch (err) {
    if (errorBox) {
      errorBox.textContent = err.message;
      errorBox.hidden = false;
    }
    toast(err.message, 'bad');
    btn.disabled = false;
    btn.textContent = 'Start run';
  }
}

function renderNewRun() {
  renderModelCards();
  renderDatasetSelect();
  updateVramEstimate();
  updateContextWarning();
  updateModelWarning();
  updateEpochEstimate();
  updateStartAvailability();
}

/* ---------------- datasets ---------------- */

async function searchDatasets(query) {
  const q = String(query || '').trim();
  const box = $('#ds-results');
  if (!box) return;
  if (!q) {
    box.replaceChildren(el('div', { class: 'empty small', text: 'Type a dataset name or pick a shortcut.' }));
    return;
  }
  box.replaceChildren(el('div', { class: 'empty small', text: 'Searching the Hub…' }));
  try {
    const data = await api(`/datasets/search?q=${encodeURIComponent(q)}&limit=25`);
    S.searchResults = Array.isArray(data.items) ? data.items : [];
    renderSearchResults();
  } catch (err) {
    box.replaceChildren(el('div', { class: 'empty small', text: `Search failed: ${err.message}` }));
  }
}

function renderSearchResults() {
  const box = $('#ds-results');
  if (!box) return;
  clear(box);
  if (!S.searchResults.length) {
    box.append(el('div', { class: 'empty small', text: 'No datasets matched.' }));
    return;
  }
  for (const item of S.searchResults) {
    const id = item.id || item.repo || item.name;
    const btn = el('button', { type: 'button', class: `result-item${S.selectedDataset === id ? ' selected' : ''}`, dataset: { repo: id } },
      el('div', { class: 'result-id', text: id }),
      el('div', { class: 'result-meta' },
        el('span', { text: `${fmtCompact(item.downloads)} downloads` }),
        el('span', { text: `${fmtCompact(item.likes)} likes` }),
        item.license ? el('span', { class: 'chip', text: item.license }) : null,
        item.gated ? el('span', { class: 'chip', text: 'gated' }) : null,
      ),
    );
    btn.addEventListener('click', () => {
      S.selectedDataset = id;
      $$('#ds-results .result-item').forEach((n) => n.classList.toggle('selected', n.dataset.repo === id));
      loadDatasetInfo(id);
    });
    box.append(btn);
  }
}

async function maybeSeedDatasetSearch() {
  if (S.searchResults.length || S.selectedDataset) return;
  const input = $('#ds-search');
  if (input && input.value.trim()) {
    searchDatasets(input.value);
  }
}

async function loadDatasetInfo(repo) {
  const panel = $('#ds-detail');
  if (!panel) return;
  panel.replaceChildren(el('div', { class: 'empty small', text: 'Loading dataset info…' }));
  try {
    const info = await api(`/datasets/info?repo=${encodeURIComponent(repo)}`);
    S.datasetInfo = info;
    renderDatasetDetail(info);
  } catch (err) {
    panel.replaceChildren(el('div', { class: 'empty small', text: `Could not load info: ${err.message}` }));
  }
}

function renderDatasetDetail(info) {
  const panel = $('#ds-detail');
  if (!panel) return;
  clear(panel);
  const configs = Array.isArray(info.configs) ? info.configs : [];
  panel.append(
    el('div', { class: 'ds-title' },
      el('div', {},
        el('div', { class: 'eyebrow', text: 'HUGGING FACE DATASET' }),
        el('div', { class: 'ds-repo', text: info.id || '—' }),
      ),
      el('div', {},
        info.gated ? el('span', { class: 'chip', text: 'gated' }) : null,
        info.license ? el('span', { class: 'chip', text: info.license }) : null,
      ),
    ),
    el('p', { class: 'ds-desc', text: info.description || 'No description provided.' }),
  );

  if (!configs.length) {
    panel.append(el('div', { class: 'empty small', text: 'No configs or splits reported for this dataset.' }));
    return;
  }

  const configSelect = el('select', { class: 'input', id: 'ds-config' },
    ...configs.map((c) => el('option', { value: c.name || 'default', text: c.name || '(default)' })),
  );
  const splitSelect = el('select', { class: 'input', id: 'ds-split' });
  const splitInfo = el('div', { class: 'splits' });

  const fillSplits = () => {
    const cfg = configs.find((c) => (c.name || 'default') === configSelect.value) || configs[0];
    const splits = Array.isArray(cfg?.splits) ? cfg.splits : [];
    setSelectOptions(splitSelect, splits.map((s) => ({
      value: s.name,
      label: `${s.name} · ${fmtInt(s.rows)} rows · ${fmtBytes(s.bytes)}`,
    })));
    clear(splitInfo);
    if (!splits.length) {
      splitInfo.append(el('div', { class: 'empty small', text: 'No splits reported.' }));
      return;
    }
    const table = el('table', { class: 'split-table' },
      el('thead', {}, el('tr', {}, el('th', { text: 'Split' }), el('th', { class: 'num', text: 'Rows' }), el('th', { class: 'num', text: 'Size' }))),
      el('tbody', {}, ...splits.map((s) => el('tr', {},
        el('td', {}, el('span', { class: 'mono', text: s.name })),
        el('td', { class: 'num', text: fmtInt(s.rows) }),
        el('td', { class: 'num', text: fmtBytes(s.bytes) }),
      ))),
    );
    splitInfo.append(table);
  };
  configSelect.addEventListener('change', fillSplits);
  splitSelect.addEventListener('change', () => {});
  fillSplits();

  const previewWrap = el('div', { class: 'preview-wrap', hidden: true });
  const previewBtn = el('button', { type: 'button', class: 'btn ghost small', text: 'Preview rows' });
  previewBtn.addEventListener('click', async () => {
    previewBtn.disabled = true;
    previewBtn.textContent = 'Loading…';
    try {
      const data = await api('/datasets/preview', {
        method: 'POST',
        body: {
          repo: info.id,
          config: configSelect.value,
          split: splitSelect.value,
          rows: 8,
          text_field: textFieldInput.value.trim() || null,
          format: formatSelect.value,
        },
      });
      renderPreview(previewWrap, data);
      previewWrap.hidden = false;
    } catch (err) {
      toast(`Preview failed: ${err.message}`, 'bad');
    } finally {
      previewBtn.disabled = false;
      previewBtn.textContent = 'Preview rows';
    }
  });

  const nameInput = el('input', { class: 'input', id: 'ds-name', value: defaultDatasetName(info.id, configSelect.value, splitSelect.value) });
  const textFieldInput = el('input', { class: 'input', id: 'ds-text-field', placeholder: 'auto-detect' });
  const formatSelect = el('select', { class: 'input', id: 'ds-format' },
    el('option', { value: 'auto', text: 'auto-detect' }),
    el('option', { value: 'text', text: 'raw text' }),
    el('option', { value: 'chat', text: 'chat messages' }),
  );
  // min and step both start at 1000: with min 1 and step 1000 the browser calls
  // a round number such as 100,000 invalid, and then silently blocks the form.
  const rowsInput = el('input', { class: 'input mono', id: 'ds-rows', type: 'number', min: '1000', step: '1000', placeholder: 'all rows (full)' });
  const fullCheck = el('input', { type: 'checkbox', id: 'ds-full' });
  const fullLabel = el('label', { class: 'field check-field' }, fullCheck, 'Download the full split');
  const submit = el('button', { class: 'btn primary', type: 'submit', text: 'Download dataset' });
  const spaceBox = el('div', { class: 'space-line', text: 'Checking free space…' });
  // A form field the browser refuses to submit must say why, not do nothing.
  submit.addEventListener('click', (event) => {
    if (!form.checkValidity()) {
      event.preventDefault();
      form.reportValidity();
    }
  });

  const fetchSpace = async () => {
    const fullNow = fullCheck.checked;
    const rowsNow = fullNow ? 0 : Number(rowsInput.value) || 100000;
    try {
      const check = await api(`/datasets/space?repo=${encodeURIComponent(info.id)}`
        + `&config=${encodeURIComponent(configSelect.value)}`
        + `&split=${encodeURIComponent(splitSelect.value)}`
        + `&rows=${rowsNow}&full=${fullNow}`);
      S.spaceCheck = check;
      renderSpaceLine(spaceBox, check);
      return check;
    } catch (err) {
      S.spaceCheck = null;
      spaceBox.className = 'space-line';
      spaceBox.textContent = `Free space unknown: ${err.message}`;
      return null;
    }
  };
  let spaceTimer = null;
  const laterSpace = () => {
    clearTimeout(spaceTimer);
    spaceTimer = setTimeout(fetchSpace, 400);
  };

  const form = el('form', { class: 'ds-form' },
    el('div', { class: 'field-grid' },
      el('label', { class: 'field span-2' }, 'Local name', nameInput),
      el('label', { class: 'field' }, 'Config', configSelect),
      el('label', { class: 'field' }, 'Split', splitSelect),
      el('label', { class: 'field' }, 'Text field', textFieldInput),
      el('label', { class: 'field' }, 'Format', formatSelect),
      el('label', { class: 'field' }, 'Rows (slice cap)', rowsInput),
      el('div', { class: 'field' }, fullLabel),
    ),
    el('p', { class: 'hint', text: 'Streaming download writes parquet shards to the dataset folder on the Folders list. A row cap is strongly recommended for experiments; full C4 is 305 GB.' }),
    spaceBox,
    el('div', { class: 'form-foot' }, el('div', { class: 'estimate mono', text: '' }), submit),
  );
  rowsInput.addEventListener('input', laterSpace);
  fullCheck.addEventListener('change', laterSpace);
  configSelect.addEventListener('change', laterSpace);
  splitSelect.addEventListener('change', laterSpace);
  fetchSpace();

  fullCheck.addEventListener('change', () => {
    rowsInput.disabled = fullCheck.checked;
    if (fullCheck.checked) rowsInput.value = '';
  });
  configSelect.addEventListener('change', () => {
    nameInput.value = defaultDatasetName(info.id, configSelect.value, splitSelect.value);
  });
  splitSelect.addEventListener('change', () => {
    nameInput.value = defaultDatasetName(info.id, configSelect.value, splitSelect.value);
  });

  form.addEventListener('submit', async (event) => {
    event.preventDefault();
    // The check runs before anything is queued, so a full disk is a sentence,
    // not a failed job halfway through a 300 GB download.
    const check = await fetchSpace();
    if (check && (!check.fits || check.error)) {
      // The red line above the button already holds the numbers, so it is
      // scrolled into view: a toast alone is gone in four seconds.
      spaceBox.scrollIntoView({ block: 'center' });
      toast(check.error || `Not enough space on ${String(check.drive).replace(/:$/, '')}: needs about ${fmtBytes(check.need)}, ${fmtBytes(check.free)} free, ${fmtBytes(check.need - check.free)} more needed`, 'bad');
      return;
    }
    let spaceConfirmed = false;
    if (check && check.tight) {
      const go = await confirmDialog({
        title: 'Less than 10 GB would be left',
        body: `About ${fmtBytes(check.need)} will be written on ${check.drive} and only ${fmtBytes(check.leftover)} would be left free. Free space is needed for training checkpoints and exports. Download anyway?`,
        confirmLabel: 'Download anyway',
      });
      if (!go) return;
      spaceConfirmed = true;
    }
    const wantsFull = fullCheck.checked;
    const rows = wantsFull ? null : Number(rowsInput.value) || null;
    let full = wantsFull;
    if (!full && !rows) {
      const ok = await confirmDialog({
        title: 'No row cap',
        body: 'The row field is empty, so this download will stream the entire split. This can be hundreds of gigabytes for C4. Tick “Download the full split” or enter a row cap if that is not what you want.',
        confirmLabel: 'Stream full split',
      });
      if (!ok) return;
      full = true;
    }
    if (full) {
      const ok = await confirmDialog({
        title: 'Download the full split?',
        body: `${info.id} / ${configSelect.value} / ${splitSelect.value} will stream until the split is exhausted. This can be hundreds of gigabytes and take a long time. You can stop the download from this panel.`,
        confirmLabel: 'Download full split',
      });
      if (!ok) return;
    }
    submit.disabled = true;
    submit.textContent = 'Starting…';
    try {
      const result = await api('/datasets/download', {
        method: 'POST',
        body: {
          repo: info.id,
          config: configSelect.value,
          split: splitSelect.value,
          rows,
          text_field: textFieldInput.value.trim() || null,
          format: formatSelect.value,
          name: nameInput.value.trim() || null,
          full,
          space_confirmed: spaceConfirmed,
        },
      });
      toast(`Download queued: ${result.job_id || 'ok'}`, 'ok');
      await loadDatasetJobs();
    } catch (err) {
      toast(`Download failed: ${err.message}`, 'bad');
    } finally {
      submit.disabled = false;
      submit.textContent = 'Download dataset';
    }
  });

  panel.append(
    splitInfo,
    el('div', { style: 'margin-top:10px' }, previewBtn),
    previewWrap,
    form,
  );
}

function defaultDatasetName(repo, config, split) {
  const clean = String(repo || 'dataset').replace(/[^a-zA-Z0-9._-]+/g, '-');
  const cfg = config && config !== 'default' ? `-${config}` : '';
  return `${clean}${cfg}-${split || 'train'}`.slice(0, 90);
}

function renderPreview(wrap, data) {
  clear(wrap);
  const columns = Array.isArray(data.columns) ? data.columns : [];
  const rows = Array.isArray(data.rows) ? data.rows : [];
  if (!columns.length || !rows.length) {
    wrap.append(el('div', { class: 'empty small', text: 'Preview returned no rows.' }));
    return;
  }
  const table = el('table', { class: 'preview-table' },
    el('thead', {}, el('tr', {}, ...columns.map((c) => el('th', { text: c })))),
    el('tbody', {}, ...rows.map((row) => el('tr', {}, ...columns.map((c) => {
      let value;
      if (Array.isArray(row)) value = row[columns.indexOf(c)];
      else if (row && typeof row === 'object') value = row[c];
      else value = row;
      if (value === null || value === undefined) value = '';
      if (typeof value === 'object') value = JSON.stringify(value);
      const text = String(value).replace(/\s+/g, ' ').trim();
      return el('td', { text: text.length > 180 ? `${text.slice(0, 180)}…` : text, title: text });
    })))),
  );
  wrap.append(table);
}

/* ------------------------------------------------ a folder the owner already has */
function fillDriveSelect() {
  const select = $('#ds-import-drive');
  if (!select) return;
  const drives = Array.isArray(S.paths?.drives) ? S.paths.drives : [];
  setSelectOptions(select, drives.map((drive) => ({ value: drive, label: drive })), {
    placeholder: drives.length ? 'Drive…' : null,
  });
}

async function scanImportFolder() {
  const box = $('#ds-import-result');
  const submit = $('#ds-import-submit');
  const path = ($('#ds-import-path')?.value || '').trim();
  if (!box) return;
  if (!path) {
    toast('Type or paste a folder path first', 'warn');
    return;
  }
  S.importScan = null;
  if (submit) submit.disabled = true;
  box.replaceChildren(el('div', { class: 'empty small', text: 'Scanning… a big folder is read once; this can take a minute.' }));
  try {
    const found = await api(`/datasets/scan?path=${encodeURIComponent(path)}`);
    S.importScan = found;
    renderImportResult(found);
    if (submit) submit.disabled = !found.ok;
  } catch (err) {
    box.replaceChildren(el('div', { class: 'empty small', text: `Could not scan this folder: ${err.message}` }));
  }
}

function renderImportResult(found) {
  const box = $('#ds-import-result');
  if (!box) return;
  clear(box);
  if (!found.ok) {
    box.append(el('div', { class: 'empty small import-bad', text: found.error || 'This folder cannot be used.' }));
    return;
  }
  const preview = Array.isArray(found.preview) ? found.preview : [];
  box.append(el('div', { class: 'installed-row' },
    el('div', { class: 'installed-top' },
      el('span', { class: 'installed-name', text: found.name || found.path, title: found.path }),
      el('span', { class: 'chip', text: found.format }),
    ),
    el('div', { class: 'installed-meta' },
      el('span', { text: `${fmtInt(found.files)} file${found.files === 1 ? '' : 's'}` }),
      el('span', { text: `${fmtCompact(found.rows)} rows${found.rows_exact ? '' : ' (estimated from the bytes read)'}` }),
      el('span', { text: fmtBytes(found.bytes) }),
    ),
    el('div', { class: 'import-path mono', text: found.path }),
    el('div', { class: 'import-preview' }, ...preview.map((line, index) => el('div', { class: 'preview-line' },
      el('span', { class: 'preview-index', text: String(index + 1) }),
      el('span', { class: 'preview-text', text: line }),
    ))),
  ));
}

async function importFolder(event) {
  if (event) event.preventDefault();
  const submit = $('#ds-import-submit');
  const path = ($('#ds-import-path')?.value || '').trim();
  if (!path) {
    toast('Type or paste a folder path first', 'warn');
    return;
  }
  if (submit) {
    submit.disabled = true;
    submit.textContent = 'Importing…';
  }
  try {
    const item = await api('/datasets/import', { method: 'POST', body: { path } });
    toast(item.refreshed
      ? `${item.name} was already imported; its counts are refreshed`
      : `Imported ${item.name} · ${fmtCompact(item.rows)} rows · ${fmtBytes(item.bytes)}`, 'ok');
    await loadInstalledDatasets();
    await loadPaths();
  } catch (err) {
    toast(`Import failed: ${err.message}`, 'bad');
  } finally {
    if (submit) {
      submit.textContent = 'Import';
      submit.disabled = !(S.importScan && S.importScan.ok);
    }
  }
}

/* --------------------------------------------------------------- big folders */
async function loadPaths() {
  const box = $('#ds-folders');
  try {
    const data = await api('/paths');
    S.paths = data;
    renderPaths();
    fillDriveSelect();
  } catch (err) {
    if (box) box.replaceChildren(el('div', { class: 'empty small', text: `Could not read the folders: ${err.message}` }));
  }
}

function renderPaths() {
  const box = $('#ds-folders');
  if (!box) return;
  clear(box);
  const data = S.paths;
  if (!data || !Array.isArray(data.items)) {
    box.append(el('div', { class: 'empty small', text: 'Folders unknown.' }));
    return;
  }
  for (const item of data.items) {
    const input = el('input', { class: 'input mono', value: item.path || '', 'aria-label': `${item.label} folder`, spellcheck: 'false' });
    const save = el('button', { class: 'btn ghost small', type: 'button', text: 'Use this folder' });
    save.addEventListener('click', async () => {
      save.disabled = true;
      try {
        await api('/paths', { method: 'POST', body: { key: item.key, path: input.value.trim() } });
        toast(`${item.label} is now ${input.value.trim()}`, 'ok');
        await loadPaths();
        await loadInstalledDatasets();
        await loadModels();
      } catch (err) {
        toast(`Could not change ${item.label}: ${err.message}`, 'bad');
        save.disabled = false;
      }
    });
    const where = item.exists
      ? `${fmtInt(item.files)} files · ${fmtBytes(item.bytes)} there · ${fmtBytes(item.free)} free on ${item.drive}`
      : (item.error || 'This folder is missing.');
    box.append(el('div', { class: 'installed-row' },
      el('div', { class: 'installed-top' },
        el('span', { class: 'installed-name', text: item.label }),
        el('span', { class: `chip ${item.exists && item.readable ? 'blue' : 'chip-bad'}`, text: !item.exists ? 'missing' : (item.readable ? 'ready' : 'cannot read') }),
      ),
      el('div', { class: 'path-row' }, input, save),
      el('div', { class: 'installed-meta' },
        el('span', { text: item.note || '' }),
        el('span', { text: where }),
      ),
      Array.isArray(item.extra_roots) && item.extra_roots.length
        ? el('div', { class: 'installed-meta' }, el('span', { text: `also searched for models: ${item.extra_roots.join(', ')}` }))
        : null,
    ));
  }
  if (Array.isArray(data.drives) && data.drives.length) {
    box.append(el('p', { class: 'hint', text: `Drives on this machine: ${data.drives.join(' ')}. A full path is typed or pasted: the browser cannot open a folder dialog for the server.` }));
  }
}

/* --------------------------------------------------------- free space before a download */
function renderSpaceLine(box, check) {
  if (!box) return;
  box.className = `space-line ${check.fits ? (check.tight ? 'space-tight' : 'space-ok') : 'space-bad'}`;
  const text = check.fits
    ? `Needs about ${fmtBytes(check.need)} on ${check.drive} · ${fmtBytes(check.free)} free now · ${fmtBytes(Math.max(0, check.leftover))} left after${check.tight ? ' (less than 10 GB)' : ''}`
    : `Does not fit on ${check.drive}: needs about ${fmtBytes(check.need)}, ${fmtBytes(check.free)} free, ${fmtBytes(check.need - check.free)} more needed`;
  box.replaceChildren(
    el('span', { text }),
    el('span', { class: 'space-source', text: ` · ${check.source}` }),
  );
}

async function loadInstalledDatasets() {
  try {
    const data = await api('/datasets');
    S.datasets = Array.isArray(data.items) ? data.items : [];
    S.datasetsError = null;
    renderInstalledDatasets();
    renderDatasetSelect();
  } catch (err) {
    S.datasetsError = err.message;
    const box = $('#ds-installed');
    if (box) box.replaceChildren(el('div', { class: 'empty small', text: `Could not load datasets: ${err.message}` }));
  }
}

function renderInstalledDatasets() {
  const box = $('#ds-installed');
  if (!box) return;
  clear(box);
  if (!S.datasets.length) {
    box.append(el('div', { class: 'empty small', text: 'No local datasets yet.' }));
    return;
  }
  for (const ds of S.datasets) {
    const useBtn = el('button', { class: 'btn ghost small', type: 'button', text: 'Use' });
    useBtn.addEventListener('click', () => {
      go('new');
      setTimeout(() => {
        const select = $('#dataset-select');
        if (select) {
          select.value = ds.id;
          updateStartAvailability();
        }
      }, 30);
    });
    const delBtn = el('button', { class: 'btn danger small', type: 'button', text: 'Delete' });
    delBtn.addEventListener('click', async () => {
      const where = ds.path || (ds.imported ? 'its folder' : 'the dataset folder');
      const ok = await confirmDialog({
        title: ds.imported ? 'Delete your own folder?' : 'Delete local dataset?',
        body: ds.imported
          ? `This is a folder you already had, used in place. Delete ${where} and remove its record? It holds ${fmtBytes(ds.bytes)} and every file in it is removed from the disk. This cannot be undone.`
          : `${ds.name} (${fmtBytes(ds.bytes)}) in ${where} will be removed. Runs that reference it keep their logs and adapters.`,
        confirmLabel: 'Delete folder',
      });
      if (!ok) return;
      try {
        const result = await api(`/datasets/${encodeURIComponent(ds.id)}`, { method: 'DELETE' });
        toast(`Deleted ${ds.name} · ${fmtBytes(result.freed || ds.bytes)} freed`, 'ok');
        await loadInstalledDatasets();
        await loadPaths();
      } catch (err) {
        toast(`Delete failed: ${err.message}`, 'bad');
      }
    });
    box.append(el('div', { class: 'installed-row' },
      el('div', { class: 'installed-top' },
        el('span', { class: 'installed-name', text: ds.name || ds.id, title: ds.repo || ds.id }),
        el('div', { class: 'row-actions' }, useBtn, delBtn),
      ),
      el('div', { class: 'installed-meta' },
        el('span', { text: ds.repo || (ds.imported ? 'local folder' : '—') }),
        el('span', { text: `${fmtCompact(ds.rows)} rows${ds.rows_exact === false ? ' (estimated)' : ''}` }),
        el('span', { text: fmtBytes(ds.bytes) }),
        el('span', { text: ds.format || 'auto' }),
        ds.imported ? el('span', { class: 'chip blue', text: 'from your disk' }) : null,
        !ds.imported && ds.full ? el('span', { class: 'chip', text: 'full split' }) : null,
        Number(ds.skipped_rows) > 0
          ? el('span', { text: `skipped ${fmtInt(ds.skipped_rows)} blank` })
          : null,
        el('span', { text: ds.created_at ? timeAgo(ds.created_at) : '—' }),
      ),
      ds.path ? el('div', { class: 'installed-meta' }, el('span', { class: 'mono', text: ds.path })) : null,
      ds.missing
        ? el('div', { class: 'installed-meta import-bad' }, el('span', { text: `The folder is missing: ${ds.note || ds.path}. Delete removes the record only.` }))
        : null,
    ));
  }
}

async function loadDatasetJobs() {
  try {
    const data = await api('/datasets/jobs');
    S.datasetJobs = Array.isArray(data.items) ? data.items : [];
    renderDatasetJobs();
    const active = S.datasetJobs.some((j) => ['queued', 'running', 'cancelling'].includes(j.state));
    if (active && S.view === 'datasets') setTimeout(() => { if (S.view === 'datasets') loadDatasetJobs(); }, 2000);
  } catch {
    /* ignore */
  }
}

function renderDatasetJobs() {
  const box = $('#ds-jobs');
  if (!box) return;
  clear(box);
  if (!S.datasetJobs.length) {
    box.append(el('div', { class: 'empty small', text: 'No active downloads.' }));
    return;
  }
  for (const job of S.datasetJobs) {
    const total = Number(job.rows_target) || Number(job.rows_total) || 0;
    const done = Number(job.rows_done) || 0;
    const pct = job.state === 'completed' ? 100 : (total > 0 ? clamp((done / total) * 100, 0, 100) : 0);
    const indeterminate = total <= 0 && ['queued', 'running'].includes(job.state);
    const canCancel = ['queued', 'running', 'cancelling'].includes(job.state);
    const stopBtn = el('button', {
      class: 'btn danger small',
      type: 'button',
      text: job.state === 'cancelling' ? 'Cancelling…' : 'Stop',
    });
    stopBtn.disabled = job.state === 'cancelling';
    stopBtn.addEventListener('click', async () => {
      stopBtn.disabled = true;
      try {
        await api(`/datasets/jobs/${encodeURIComponent(job.id)}/cancel`, { method: 'POST' });
        toast('Download cancel requested', 'warn');
        await loadDatasetJobs();
      } catch (err) {
        toast(`Could not cancel download: ${err.message}`, 'bad');
        stopBtn.disabled = false;
      }
    });
    const badgeClass = job.state === 'completed'
      ? 'done'
      : (job.state === 'failed' || job.state === 'cancelled') ? 'bad' : 'warn';
    box.append(el('div', { class: 'job-row' },
      el('div', { class: 'job-top' },
        el('span', { class: 'installed-name', text: job.name || job.repo || job.id }),
        el('div', { class: 'row-actions' },
          el('span', { class: `badge ${badgeClass}`, text: job.state || '—' }),
          canCancel ? stopBtn : null,
        ),
      ),
      el('div', { class: `bar${indeterminate ? ' indeterminate' : ''}`, attrs: { role: 'progressbar', 'aria-valuemin': 0, 'aria-valuemax': 100, 'aria-valuenow': Math.round(pct) } },
        el('div', { class: 'bar-fill', style: `width:${indeterminate ? 35 : pct}%` }),
      ),
      el('div', { class: 'job-meta' },
        el('span', { text: `${fmtCompact(done)}${total ? ` / ${fmtCompact(total)}` : ''} rows` }),
        el('span', { text: fmtBytes(job.bytes_done || 0) }),
        job.message ? el('span', { text: job.message }) : null,
      ),
      job.record_error
        ? el('div', { class: 'job-meta', attrs: { style: 'color:var(--bad, #d9534f)' } },
            el('span', { text: job.record_error }))
        : null,
    ));
  }
}

async function downloadAll(mode) {
  const full = mode === 'full';
  if (full) {
    const ok = await confirmDialog({
      title: 'Download all five datasets in full?',
      body: 'This is about 347 GB: TinyStories 7.6 GB, FineWeb-Edu 10BT 28.5 GB, SmolTalk 4.2 GB, UltraChat 200k 1.6 GB and C4 en 305 GB. C4 alone can take days. Training experiments should use a 100k-row slice instead.',
      confirmLabel: 'Download ~347 GB',
    });
    if (!ok) return;
  }
  try {
    const result = await api('/datasets/download-all', { method: 'POST', body: { mode, rows: full ? null : 100000 } });
    const count = Array.isArray(result.jobs) ? result.jobs.length : 0;
    toast(`${count} download job${count === 1 ? '' : 's'} queued`, 'ok');
    await loadDatasetJobs();
  } catch (err) {
    toast(`Download all failed: ${err.message}`, 'bad');
  }
}

/* ---------------- runs table / compare ---------------- */

function runIsActive(run) {
  return Boolean(run) && ACTIVE_STATES.has(run.state);
}

async function deleteRun(run) {
  if (runIsActive(run)) {
    toast('That run is active. Stop it before deleting.', 'warn');
    return;
  }
  const label = run.name || run.id;
  if (!window.confirm(`Delete ${label}? This removes its folder and cannot be undone.`)) return;
  try {
    await api(`/runs/${encodeURIComponent(run.id)}`, { method: 'DELETE' });
    S.runs = S.runs.filter((item) => item.id !== run.id);
    if (S.runId === run.id) {
      S.runId = null;
      S.run = null;
    }
    renderRunsTable();
    toast(`Deleted ${label}`, 'ok');
  } catch (err) {
    toast(`Delete failed: ${err.message}`, 'bad');
  }
}

function deleteRunButton(run) {
  const active = runIsActive(run);
  const unreadable = run.status === 'unreadable' || run.state === 'unreadable';
  const button = el('button', {
    class: 'btn small ghost',
    type: 'button',
    text: 'Delete',
    title: active
      ? 'This run is active. Stop it first.'
      : unreadable
        ? 'This folder cannot be read. Check it by hand before deleting.'
        : `Delete ${run.name || run.id}`,
  });
  button.disabled = active || unreadable;
  button.addEventListener('click', (event) => {
    event.stopPropagation();
    void deleteRun(run);
  });
  return button;
}

function renderRunsTable() {
  const body = $('#runs-body');
  if (!body) return;
  const filter = ($('#runs-filter')?.value || '').trim().toLowerCase();
  let rows = S.runs.filter((r) => {
    if (!filter) return true;
    return [r.id, r.name, r.model, r.dataset_id, r.state].some((v) => String(v || '').toLowerCase().includes(filter));
  });
  const dir = S.sort.dir === 'asc' ? 1 : -1;
  rows = rows.slice().sort((a, b) => {
    const av = a[S.sort.key];
    const bv = b[S.sort.key];
    if (isNum(av) && isNum(bv)) return (av - bv) * dir;
    return String(av ?? '').localeCompare(String(bv ?? '')) * dir;
  });

  clear(body);
  if (!rows.length) {
    body.append(el('tr', {}, el('td', { colspan: 10 }, el('div', { class: 'empty small', text: 'No runs match.' }))));
    return;
  }
  for (const run of rows) {
    // A folder the server cannot read is shown, not hidden: it is the only way
    // to see the 44 GB that would otherwise be invisible.
    if (run.status === 'unreadable' || run.state === 'unreadable') {
      body.append(
        el('tr', { class: 'row-warn' },
          el('td', {}),
          el('td', {},
            el('div', { class: 'row-name', text: run.name || run.id }),
            el('div', { class: 'row-sub', text: run.id }),
          ),
          el('td', { attrs: { colspan: 8 } },
            el('div', { class: 'hint', text: `Unreadable: ${run.error || 'no reason given'}` }),
          ),
        ),
      );
      continue;
    }
    const checked = S.compareIds.includes(run.id);
    const checkbox = el('input', { type: 'checkbox', class: 'cmp-check', checked, 'aria-label': `Compare ${run.name || run.id}` });
    checkbox.disabled = !checked && S.compareIds.length >= 2;
    checkbox.addEventListener('click', (event) => event.stopPropagation());
    checkbox.addEventListener('change', () => {
      if (checkbox.checked) {
        if (S.compareIds.length >= 2) {
          checkbox.checked = false;
          return;
        }
        S.compareIds.push(run.id);
      } else {
        S.compareIds = S.compareIds.filter((id) => id !== run.id);
      }
      updateCompareButton();
      renderRunsTable();
    });
    const tr = el('tr', { class: run.id === S.runId ? 'active' : '' },
      el('td', {}, checkbox),
      el('td', {},
        el('div', { class: 'row-name', text: run.name || run.id }),
        el('div', { class: 'row-sub', text: run.id }),
      ),
      el('td', {}, el('span', { class: 'chip', text: run.model || '—' })),
      el('td', { class: 'mono small', text: run.dataset_id || '—', title: run.dataset_id || '' }),
      el('td', {}, el('span', { class: `badge ${RUN_STATE_CLASS[run.state] || 'neutral'}`, text: run.state || '—' })),
      el('td', { class: 'num', text: `${fmtInt(run.step)}/${fmtInt(run.max_steps)}` }),
      el('td', { class: 'num', text: fmtNum(run.loss, 3) }),
      el('td', { class: 'num', text: fmtNum(run.eval_loss, 3) }),
      el('td', { class: 'num', text: fmtPct(run.token_acc, 1) }),
      el('td', {},
        el('div', { text: run.created_at ? timeAgo(run.created_at) : '—' }),
        deleteRunButton(run),
      ),
    );
    tr.addEventListener('click', () => openRun(run.id));
    body.append(tr);
  }
  updateCompareButton();
}

function updateCompareButton() {
  const btn = $('#runs-compare');
  if (!btn) return;
  btn.textContent = `Compare selected (${S.compareIds.length})`;
  btn.disabled = S.compareIds.length < 2;
}

async function renderCompare() {
  if (S.compareIds.length < 2) return;
  const panel = $('#compare-panel');
  panel.hidden = false;
  const ids = S.compareIds.slice(0, 2);
  const colors = [PALETTE.blue, PALETTE.teal];
  const series = [];
  const rows = [];
  try {
    for (let i = 0; i < ids.length; i += 1) {
      const id = ids[i];
      const meta = await api(`/runs/${encodeURIComponent(id)}`);
      const data = await api(`/runs/${encodeURIComponent(id)}/metrics?since=0`);
      const metrics = Array.isArray(data.items) ? data.items : [];
      const pts = decimate(metrics.filter((m) => m.type === 'step' && isNum(m.loss)).map((m) => [m.step, m.loss]));
      const summary = meta.summary || {};
      const label = summary.name || id;
      series.push({ key: id, label, color: colors[i], points: pts });
      rows.push({ id, label, model: summary.model, step: summary.step, max: summary.max_steps, loss: summary.loss, eval: summary.eval_loss, acc: summary.token_acc });
    }
  } catch (err) {
    toast(`Compare failed: ${err.message}`, 'bad');
    return;
  }
  setChart($('#chart-compare'), series, {});
  renderLegend('#legend-compare', series);
  const table = el('table', { class: 'table', style: 'margin-top:12px' },
    el('thead', {}, el('tr', {}, el('th', { text: 'Run' }), el('th', { text: 'Model' }), el('th', { class: 'num', text: 'Step' }), el('th', { class: 'num', text: 'Loss' }), el('th', { class: 'num', text: 'Eval' }), el('th', { class: 'num', text: 'Acc' }))),
    el('tbody', {}, ...rows.map((r) => el('tr', {},
      el('td', { text: r.label }),
      el('td', {}, el('span', { class: 'chip', text: r.model || '—' })),
      el('td', { class: 'num', text: `${fmtInt(r.step)}/${fmtInt(r.max)}` }),
      el('td', { class: 'num', text: fmtNum(r.loss, 3) }),
      el('td', { class: 'num', text: fmtNum(r.eval, 3) }),
      el('td', { class: 'num', text: fmtPct(r.acc, 1) }),
    ))),
  );
  $('#compare-table').replaceChildren(table);
  requestAnimationFrame(() => drawChart($('#chart-compare')));
}

/* ---------------- export ---------------- */

async function loadExportRuns() {
  try {
    if (!S.runs.length) await loadRuns();
    const select = $('#export-run');
    if (!select) return;
    const previous = select.value || S.exportRunId;
    setSelectOptions(select, S.runs.map((r) => ({
      value: r.id,
      label: `${r.name || r.id} · ${r.state} · step ${fmtInt(r.step)}`,
    })), { placeholder: S.runs.length ? null : 'No runs yet' });
    if (previous && S.runs.some((r) => r.id === previous)) select.value = previous;
    if (select.value) await loadExportCheckpoints(select.value);
    else {
      $('#export-start').disabled = true;
      $('#export-checkpoint').replaceChildren(el('option', { value: '', text: 'No checkpoint' }));
      $('#export-hint').textContent = 'Start a run first.';
    }
  } catch (err) {
    $('#export-hint').textContent = `Could not load runs: ${err.message}`;
  }
}

async function loadExportCheckpoints(runId) {
  S.exportRunId = runId;
  const select = $('#export-checkpoint');
  const start = $('#export-start');
  if (!select) return;
  select.replaceChildren(el('option', { value: '', text: 'Loading…' }));
  try {
    const data = await api(`/runs/${encodeURIComponent(runId)}`);
    const checkpoints = Array.isArray(data.checkpoints) ? data.checkpoints : [];
    if (!checkpoints.length) {
      select.replaceChildren(el('option', { value: '', text: 'No checkpoints yet' }));
      start.disabled = true;
      setText('#export-hint', 'No adapter checkpoints for this run yet. Save steps default to every 25.');
      return;
    }
    const sorted = checkpoints.slice().sort((a, b) => (b.step || 0) - (a.step || 0));
    setSelectOptions(select, sorted.map((c) => ({
      value: c.path || c.adapter || String(c.step),
      label: `step ${fmtInt(c.step)} · ${fmtBytes(c.size)}`,
    })));
    start.disabled = false;
    setText('#export-hint', `${sorted.length} checkpoint${sorted.length === 1 ? '' : 's'} available · the selected checkpoint is exported.`);
    await refreshExportStatus(runId);
  } catch (err) {
    select.replaceChildren(el('option', { value: '', text: 'Error' }));
    start.disabled = true;
    setText('#export-hint', `Could not load checkpoints: ${err.message}`);
  }
}

function updateExportKind() {
  const kind = $('#export-kind')?.value;
  const quantField = $('#quant-field');
  const notice = $('#gguf-notice');
  if (quantField) quantField.hidden = kind !== 'gguf';
  if (notice) notice.hidden = kind !== 'gguf';
}

async function startExport(event) {
  event.preventDefault();
  const runId = $('#export-run')?.value;
  const checkpoint = $('#export-checkpoint')?.value;
  const kind = $('#export-kind')?.value || 'merged';
  const quant = $('#export-quant')?.value || 'q4_k_m';
  if (!runId) return;
  if (!checkpoint) {
    toast('Choose a checkpoint first.', 'warn');
    return;
  }
  const btn = $('#export-start');
  btn.disabled = true;
  btn.textContent = 'Starting…';
  const body = { kind, quant, checkpoint };
  try {
    const result = await api(`/runs/${encodeURIComponent(runId)}/export`, { method: 'POST', body });
    toast(`Export started: ${result.job_id || 'ok'}`, 'ok');
    pollExport(runId);
  } catch (err) {
    toast(`Export failed: ${err.message}`, 'bad');
    btn.disabled = false;
    btn.textContent = 'Start export';
  }
}

function pollExport(runId) {
  if (S.exportPoll) clearInterval(S.exportPoll);
  const tick = async () => {
    try {
      await refreshExportStatus(runId);
    } catch {
      /* keep polling */
    }
  };
  tick();
  S.exportPoll = setInterval(tick, 2000);
  setTimeout(() => {
    if (S.exportPoll) {
      clearInterval(S.exportPoll);
      S.exportPoll = null;
    }
  }, 1000 * 60 * 60);
}

async function refreshExportStatus(runId) {
  try {
    const data = await api(`/runs/${encodeURIComponent(runId)}/export`);
    renderExportStatus(data);
  } catch (err) {
    if (err.status === 404) {
      setText('#export-state', 'no export yet');
      return;
    }
    setText('#export-state', `error: ${err.message}`);
  }
}

function renderExportStatus(data) {
  if (!data) return;
  const state = data.state || 'idle';
  setText('#export-state', state);
  const files = Array.isArray(data.files) ? data.files : [];
  const box = $('#export-files');
  clear(box);
  if (!files.length) {
    box.append(el('div', { class: 'empty small', text: state === 'running' ? 'Writing files…' : 'No export files yet.' }));
  } else {
    for (const file of files) {
      const copy = el('button', { class: 'btn ghost small', type: 'button', text: 'Copy path' });
      copy.addEventListener('click', async () => {
        try {
          await navigator.clipboard.writeText(file.path || file.name || '');
          toast('Path copied', 'ok');
        } catch {
          toast(file.path || file.name || '', 'warn', 7000);
        }
      });
      box.append(el('div', { class: 'file-row' },
        el('div', {},
          el('div', { class: 'file-name', text: file.name || file.path || 'file' }),
          el('div', { class: 'file-path', text: `${file.path || ''}${file.size ? ` · ${fmtBytes(file.size)}` : ''}` }),
        ),
        file.url ? el('a', { class: 'btn ghost small', href: file.url, text: 'Open' }) : copy,
      ));
    }
  }
  if (typeof data.message === 'string' && data.message) {
    setText('#export-state', `${state} · ${data.message}`);
  }
  // Show what was actually written, not only what was asked for (TW-38).
  const quantLine = $('#export-quant-line');
  if (quantLine) {
    if (data.effective_quant) {
      quantLine.hidden = false;
      quantLine.textContent = data.quant_fallback
        ? `Effective quant: ${data.effective_quant} (requested ${data.requested_quant}; the quantizer was not available)`
        : `Effective quant: ${data.effective_quant}`;
    } else {
      quantLine.hidden = true;
    }
  }
  const done = ['completed', 'failed', 'stopped'].includes(state);
  if (done) loadServeCommand($('#export-run')?.value);
  const log = $('#export-log');
  if (log) log.textContent = data.log || '—';
  const start = $('#export-start');
  start.disabled = ['queued', 'starting', 'running'].includes(state);
  start.textContent = start.disabled ? 'Exporting…' : 'Start export';
  if (done && S.exportPoll) {
    clearInterval(S.exportPoll);
    S.exportPoll = null;
  }
}

async function loadServeCommand(runId) {
  const block = $('#serve-block');
  if (!block || !runId) return;
  try {
    const data = await api(`/exports/${encodeURIComponent(runId)}/serve-command`);
    block.hidden = false;
    setText('#serve-command', data.command || '—');
    setText('#serve-hint', data.verified
      ? 'Weights match the manifest hash.'
      : 'No manifest hash recorded for this export; the loader will warn.');
    const copy = $('#serve-copy');
    if (copy) {
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(data.command || '');
          toast('Command copied', 'ok');
        } catch {
          toast(data.command || '', 'warn', 7000);
        }
      };
    }
  } catch {
    block.hidden = true;
  }
}

/* ---------------- doctor ---------------- */

async function loadDoctor() {
  try {
    const report = await api('/doctor');
    renderDoctor(report);
  } catch (err) {
    const box = $('#doctor-report');
    if (box) box.replaceChildren(el('div', { class: 'empty small', text: `Could not load report: ${err.message}` }));
  }
}

function renderDoctor(report) {
  const box = $('#doctor-report');
  if (!box) return;
  const doctorBtn = $('#doctor-run');
  if (doctorBtn) {
    const busy = Boolean(activeRun());
    doctorBtn.disabled = busy;
    doctorBtn.dataset.blocked = busy ? '1' : '';
    doctorBtn.title = busy ? 'Stop the active training run first' : '';
  }
  clear(box);
  if (!report || report.available === false) {
    box.append(el('div', { class: 'empty small', text: 'No report yet. Run the doctor to load the export, attach LoRA and measure checkpointed forward/backward at each context.' }));
    return;
  }
  setText('#doctor-time', report.generated_at || report.updated_at || report.timestamp || 'report loaded');
  const contexts = Array.isArray(report.contexts) ? report.contexts : Array.isArray(report.results) ? report.results : [];
  const cards = [
    ['CUDA', report.cuda === false ? 'no' : 'yes'],
    ['GPU', report.gpu || report.gpu_name || '—'],
    ['torch', report.torch || report.torch_version || '—'],
    ['bitsandbytes', report.bnb || report.bitsandbytes || '—'],
  ];
  box.append(el('div', { class: 'doctor-grid' }, ...cards.map(([k, v]) => el('div', { class: 'doctor-card' },
    el('div', { class: 'doctor-k', text: k.toUpperCase() }),
    el('div', { class: 'doctor-v', text: String(v) }),
  ))));

  if (contexts.length) {
    box.append(el('h4', { class: 'mini-head', text: 'Context checks' }));
    const list = el('div', { class: 'report-list' });
    for (const ctx of contexts) {
      const seq = ctx.seq_len ?? ctx.context ?? ctx.seq ?? '—';
      const ok = ctx.ok ?? ctx.passed ?? ctx.success;
      list.append(el('div', { class: 'doctor-row' },
        el('div', {},
          el('div', { text: `${fmtInt(seq)} tokens` }),
          el('div', { class: 'muted small', text: ctx.error || (ctx.peak_vram_gb ? `peak ${fmtNum(ctx.peak_vram_gb, 2)} GB · ${fmtNum(ctx.seconds, 2)}s` : '') }),
        ),
        el('span', { class: `badge ${ok ? 'ok' : 'bad'}`, text: ok ? 'pass' : 'fail' }),
      ));
    }
    box.append(list);
  }

  if (report.recommendation || report.summary) {
    box.append(el('p', { class: 'hint', text: report.recommendation || report.summary }));
  }
  const raw = el('details', { class: 'raw-json' },
    el('summary', { class: 'small muted', text: 'Raw report' }),
    el('pre', { text: JSON.stringify(report, null, 2) }),
  );
  box.append(raw);
}

async function runDoctor() {
  const btn = $('#doctor-run');
  btn.disabled = true;
  btn.textContent = 'Running…';
  setText('#doctor-time', 'starting…');
  try {
    await api('/doctor', { method: 'POST' });
    toast('Doctor started. Loading the export takes a minute.', 'ok');
    if (S.doctorPoll) clearInterval(S.doctorPoll);
    let ticks = 0;
    S.doctorPoll = setInterval(async () => {
      ticks += 1;
      try {
        const report = await api('/doctor');
        if (report && report.available !== false) {
          renderDoctor(report);
          clearInterval(S.doctorPoll);
          S.doctorPoll = null;
          btn.disabled = false;
          btn.textContent = 'Run doctor';
          toast('Doctor report updated', 'ok');
        }
      } catch {
        /* keep waiting */
      }
      if (ticks > 150) {
        clearInterval(S.doctorPoll);
        S.doctorPoll = null;
        btn.disabled = false;
        btn.textContent = 'Run doctor';
      }
    }, 2000);
  } catch (err) {
    toast(`Doctor failed to start: ${err.message}`, 'bad');
    btn.disabled = false;
    btn.textContent = 'Run doctor';
  }
}

/* ---------------- stop run ---------------- */

async function stopRun() {
  const summary = currentSummary();
  if (!summary) return;
  const ok = await confirmDialog({
    title: 'Stop this run?',
    body: `${summary.name || summary.id} will write a final checkpoint when it reaches a safe point, then exit. Completed steps are kept.`,
    confirmLabel: 'Stop run',
  });
  if (!ok) return;
  try {
    await api(`/runs/${encodeURIComponent(summary.id)}/stop`, { method: 'POST' });
    toast('Stop requested', 'warn');
    await loadRuns();
    await loadMetrics(summary.id, 0);
  } catch (err) {
    toast(`Stop failed: ${err.message}`, 'bad');
  }
}

/* ---------------- polling loops ---------------- */

function startPolling() {
  setInterval(loadGpu, 3000);
  setInterval(loadHealth, 12000);
  setInterval(loadRuns, 6000);
  setInterval(async () => {
    if (!S.runId || S.view !== 'overview') return;
    const id = S.runId;
    const summary = S.runs.find((r) => r.id === id);
    if (summary && !ACTIVE_STATES.has(summary.state) && S.metrics.length) return;
    const lastStep = latestMetric('step')?.step || 0;
    await loadMetrics(id, Math.max(0, lastStep - 1));
    await loadLog(id, S.logOffset);
    try {
      const run = await api(`/runs/${encodeURIComponent(id)}`);
      S.run = run;
      renderOverview();
    } catch {
      /* ignore */
    }
  }, 2500);
}

/* ---------------- bindings ---------------- */

function bindNav() {
  $$('.nav-item').forEach((btn) => {
    // The Internals entry is a link to another page, not a section of this one.
    if (btn.tagName === 'A') return;
    btn.addEventListener('click', () => go(btn.dataset.view));
  });
  $('#global-refresh').addEventListener('click', async () => {
    await Promise.allSettled([loadHealth(), loadModels(), loadDatasetsForRun(), loadRuns(), loadGpu()]);
    if (S.view === 'datasets') {
      await loadInstalledDatasets();
      await loadDatasetJobs();
    }
    if (S.view === 'doctor') await loadDoctor();
    if (S.view === 'export') await loadExportRuns();
    toast('Refreshed', 'ok', 1600);
  });
}

function bindOverview() {
  $('#ov-stop').addEventListener('click', stopRun);
  $('#loss-smooth').addEventListener('change', renderOverview);
  $('#loss-log').addEventListener('change', renderOverview);
  $('#acc-smooth').addEventListener('change', renderOverview);
  $('#log-filter').addEventListener('input', debounce(renderLog, 120));
  $('#log-autoscroll').addEventListener('change', () => {
    if ($('#log-autoscroll').checked) {
      const pre = $('#log-view');
      pre.scrollTop = pre.scrollHeight;
    }
  });
  $('#log-clear').addEventListener('click', () => {
    S.logText = '';
    renderLog();
  });
  $('#log-download').addEventListener('click', () => {
    const blob = new Blob([S.logText], { type: 'text/plain' });
    const a = el('a', { href: URL.createObjectURL(blob), download: `${S.runId || 'train'}.log` });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
}

/* ---------------- New Run form settings ---------------- */

// The form remembers itself, the same way the chat settings do: the start panel
// promises "the last settings you used are filled in", so something must hold them.
const RUN_FORM_KEY = 'bubba.run.form';
const RUN_FORM_FIELDS = [
  'run-name', 'max_steps', 'seq_len', 'train_mode', 'batch_size', 'grad_accum', 'ram_percent',
  'data_workers',
  'lr', 'lora_r', 'lora_alpha', 'lora_dropout', 'resume_from', 'warmup_steps', 'eval_steps',
  'save_steps', 'seed', 'lr_scheduler', 'weight_decay', 'max_grad_norm',
];
const RUN_FORM_CHECKS = [
  'packing',
  'load_in_4bit',
  'gradient_checkpointing',
  'allow_tf32',
  'token_cache',
  'pin_memory',
  'expert_kernel',
];

function runFormSettings() {
  const saved = {};
  for (const id of RUN_FORM_FIELDS) {
    const node = $(`#${id}`);
    if (node) saved[id] = node.value;
  }
  for (const id of RUN_FORM_CHECKS) {
    const node = $(`#${id}`);
    if (node) saved[id] = Boolean(node.checked);
  }
  return saved;
}

function runFormSave() {
  try {
    window.localStorage.setItem(RUN_FORM_KEY, JSON.stringify(runFormSettings()));
  } catch {
    /* private mode: the settings last for this page only */
  }
}

function runFormRestore() {
  let saved = null;
  try {
    const raw = window.localStorage.getItem(RUN_FORM_KEY);
    saved = raw ? JSON.parse(raw) : null;
  } catch {
    saved = null;
  }
  if (!saved || typeof saved !== 'object') return false;
  for (const id of RUN_FORM_FIELDS) {
    const node = $(`#${id}`);
    if (node && saved[id] !== undefined && saved[id] !== null) {
      node.value = String(saved[id]);
      // A restored value is the user's choice, so the last-run defaults
      // must not overwrite it.
      node.dataset.touched = '1';
    }
  }
  for (const id of RUN_FORM_CHECKS) {
    const node = $(`#${id}`);
    if (node && saved[id] !== undefined) node.checked = Boolean(saved[id]);
  }
  return true;
}

function updateRamLabel() {
  const slider = $('#ram_percent');
  const label = $('#ram-label');
  if (!slider || !label) return;
  const pct = Math.max(0, Math.min(60, Number(slider.value) || 0));
  const total = Number(S.runForm?.ram_total_gb) || 0;
  const gb = (total * pct) / 100;
  const totalText = total ? `${total.toFixed(1)} GB` : 'this machine';
  label.textContent = pct === 0
    ? `0% - no limit (of ${totalText})`
    : `${pct}% of ${totalText} = ${gb.toFixed(1)} GB`;
}

function updateEffectiveBatch() {
  const batch = Math.max(1, Number($('#batch_size')?.value) || 1);
  const accum = Math.max(1, Number($('#grad_accum')?.value) || 1);
  const seq = Number($('#seq_len')?.value) || 4096;
  const samples = batch * accum;
  setText(
    '#effective-batch',
    `effective batch = ${batch} x ${accum} = ${fmtInt(samples)} samples per step (${fmtInt(samples * seq)} tokens at ${fmtInt(seq)} ctx)`,
  );
}

async function loadRunFormDefaults() {
  try {
    const data = await api('/run-form/defaults');
    S.runForm = data;
    const slider = $('#ram_percent');
    if (slider && !slider.dataset.touched) slider.value = String(data.ram_percent_default ?? 60);
    const batch = $('#batch_size');
    if (batch && !batch.dataset.touched) batch.value = String(data.batch_size ?? 1);
    const accum = $('#grad_accum');
    if (accum && !accum.dataset.touched) accum.value = String(data.grad_accum ?? 1);
    const hint = $('#batch-vram');
    if (hint) {
      const gb = data.last_peak_vram_gb;
      hint.hidden = !isNum(gb);
      hint.textContent = isNum(gb) ? `last run: ${Number(gb).toFixed(1)} GB peak on this card` : '';
    }
    updateRamLabel();
    updateEffectiveBatch();
  } catch {
    /* the form keeps its own defaults; the label still shows the slider value */
    updateRamLabel();
    updateEffectiveBatch();
  }
}

function bindNewRun() {
  $('#run-form').addEventListener('submit', startRun);
  runFormRestore();
  void loadRunFormDefaults();
  $('#run-form').addEventListener('input', runFormSave);
  $('#run-form').addEventListener('change', runFormSave);
  ['#batch_size', '#grad_accum', '#seq_len'].forEach((selector) => {
    $(selector)?.addEventListener('input', updateEffectiveBatch);
    $(selector)?.addEventListener('change', updateEffectiveBatch);
  });
  $('#ram_percent')?.addEventListener('input', updateRamLabel);
  $('#seq_len').addEventListener('change', () => {
    updateVramEstimate();
    updateContextWarning();
    updateEpochEstimate();
  });
  $('#lora_r').addEventListener('input', updateVramEstimate);
  $('#train_mode')?.addEventListener('change', updateVramEstimate);
  $('#dataset-select')?.addEventListener('change', () => {
    updateEpochEstimate();
    updateStartAvailability();
  });
  ['#max_steps', '#grad_accum'].forEach((selector) => {
    $(selector)?.addEventListener('input', updateEpochEstimate);
  });
  $('#packing')?.addEventListener('change', updateEpochEstimate);
  $$('#preset-buttons .preset').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset(btn.dataset.preset));
  });
}

function bindDatasets() {
  $('#ds-search-form').addEventListener('submit', (event) => {
    event.preventDefault();
    searchDatasets($('#ds-search').value);
  });
  $$('.chip-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('#ds-search').value = btn.dataset.q;
      searchDatasets(btn.dataset.q);
    });
  });
  $('#ds-refresh-installed').addEventListener('click', () => {
    loadInstalledDatasets();
    loadDatasetJobs();
  });
  $('#ds-import-form')?.addEventListener('submit', importFolder);
  $('#ds-import-scan')?.addEventListener('click', scanImportFolder);
  $('#ds-import-drive')?.addEventListener('change', (event) => {
    const drive = event.target.value;
    const input = $('#ds-import-path');
    if (!input) return;
    if (drive && !input.value.trim()) input.value = drive;
    else if (drive && /^[A-Za-z]:[\\/]?$/.test(input.value.trim())) input.value = drive;
    input.focus();
  });
  $('#ds-folders-refresh')?.addEventListener('click', () => loadPaths());
  $('#download-all-slice').addEventListener('click', () => downloadAll('slice'));
  $('#download-all-full').addEventListener('click', () => downloadAll('full'));
}

function bindRuns() {
  $('#runs-refresh').addEventListener('click', loadRuns);
  $('#runs-filter').addEventListener('input', debounce(renderRunsTable, 120));
  $$('#runs-table thead th[data-sort]').forEach((th) => {
    th.addEventListener('click', () => {
      const key = th.dataset.sort;
      if (S.sort.key === key) S.sort.dir = S.sort.dir === 'asc' ? 'desc' : 'asc';
      else S.sort = { key, dir: key === 'created_at' ? 'desc' : 'asc' };
      renderRunsTable();
    });
  });
  $('#runs-compare').addEventListener('click', renderCompare);
  $('#compare-close').addEventListener('click', () => {
    $('#compare-panel').hidden = true;
  });
}

function bindExport() {
  $('#export-form').addEventListener('submit', startExport);
  $('#export-kind').addEventListener('change', updateExportKind);
  $('#export-run').addEventListener('change', () => {
    const id = $('#export-run').value;
    if (id) loadExportCheckpoints(id);
  });
  updateExportKind();
}

function bindDoctor() {
  $('#doctor-run').addEventListener('click', runDoctor);
}

async function loadBenchmarks() {
  const box = $('#srv-bench-list');
  if (!box) return;
  try {
    const data = await api('/evalscope/reports');
    if (!data.exists || !data.items.length) {
      box.replaceChildren(el('div', { class: 'empty small', text: `No benchmark reports yet in ${data.root}.` }));
      return;
    }
    box.replaceChildren(...data.items.map((item) => {
      const scores = Object.values(item.scores || {});
      const text = scores.length
        ? scores.map((s) => `${s.pretty} ${typeof s.score === 'number' ? `${(s.score * 100).toFixed(1)}%` : '-'}`).join(' · ')
        : 'no scores file';
      return el('div', { class: 'bench-row' },
        el('div', { class: 'mono', text: item.name }),
        el('div', { class: 'hint', text }),
      );
    }));
  } catch (err) {
    box.replaceChildren(el('div', { class: 'empty small', text: `Benchmark reports could not be read: ${err.message}` }));
  }
}

async function loadFixedEval() {
  const box = $('#srv-fixed-list');
  try {
    const data = await api('/fixed-eval/reports');
    const items = data.items || [];
    const latest = items[0];
    if (latest) {
      const pct = latest.percent == null ? '—' : `${latest.percent.toFixed(1)}%`;
      const band = latest.has_band ? ` ± ${Number(latest.band_points).toFixed(1)}` : ' ± ?';
      setText('#tile-fixed', `${pct}${band}`);
      setText('#tile-fixed-s', `${latest.total} items · seeds ${(latest.seeds || []).join(',') || '?'}`);
    }
    if (!box) return;
    if (!items.length) {
      box.replaceChildren(el('div', { class: 'empty small', text: `No fixed-eval reports yet in ${data.root}.` }));
      return;
    }
    box.replaceChildren(...items.map((item) => {
      const pct = item.percent == null ? '—' : `${item.percent.toFixed(1)}%`;
      const band = item.has_band ? ` ± ${Number(item.band_points).toFixed(1)}` : ' ± ?';
      const seeds = (item.seeds || []).join(',') || '?';
      const areas = Object.entries(item.per_area || {})
        .map(([name, bucket]) => `${name} ${bucket.pass}/${bucket.total}`)
        .join(' · ');
      return el('div', { class: 'bench-row' },
        el('div', { class: 'mono', text: `${item.model} · ${item.score}/${item.total} (${pct}${band})` }),
        el('div', { class: 'hint', text: `${item.total} items · seeds ${seeds} · ${item.date || ''}${item.raw_prompt ? ' · raw prompt (old harness)' : ''}` }),
        el('div', { class: 'hint', text: areas || 'no per-area counts' }),
      );
    }));
  } catch (err) {
    if (box) box.replaceChildren(el('div', { class: 'empty small', text: `Fixed-eval reports could not be read: ${err.message}` }));
  }
}

function bindServer() {
  $('#srv-form').addEventListener('submit', startServer);
  $('#srv-stop').addEventListener('click', stopServer);
  $('#srv-bench-refresh')?.addEventListener('click', loadBenchmarks);
  $('#srv-fixed-refresh')?.addEventListener('click', loadFixedEval);
  if ($('#srv-restart')) $('#srv-restart').addEventListener('click', restartServer);
  $('#srv-limit').addEventListener('input', () => {
    const limits = (S.estimate && S.estimate.limits) || LIMIT_STEPS;
    const index = Number($('#srv-limit').value);
    const value = limits[index] || LIMIT_STEPS[index] || DEFAULT_LIMIT;
    const num = $('#srv-limit-num');
    if (num) num.value = String(value);
    serverError('');
    scheduleEstimate();
  });
  $('#srv-limit-num').addEventListener('input', () => {
    serverError('');
    // 256k is offered on purpose, so the field holds what he typed. Only a
    // number past the top of the box is clamped, and then both numbers are said.
    const top = Number($('#srv-limit-num').max || 0);
    const asked = srvLimitValue();
    if (top && asked > top) {
      $('#srv-limit-num').value = String(top);
      toast(`You asked for ${fmtInt(asked)} tokens; the largest offered is ${fmtInt(top)}.`, 'warn');
    }
    srvSyncRange(srvLimitValue());
    scheduleEstimate();
  });
  $('#srv-goal-save').addEventListener('click', saveGoal);
  if ($('#srv-engine')) $('#srv-engine').addEventListener('change', changeEngine);
  if ($('#srv-gguf-use')) $('#srv-gguf-use').addEventListener('click', useGguf);
  if ($('#srv-gguf-export')) $('#srv-gguf-export').addEventListener('click', exportGguf);
  if ($('#srv-gguf')) {
    $('#srv-gguf').addEventListener('input', (event) => {
      event.target.dataset.touched = '1';
      ggufError('');
    });
  }
  $$('input[name="srv-cache"]').forEach((box) => {
    box.addEventListener('change', () => {
      // A choice the owner made: a reload of the model list must not undo it.
      S.cacheTouched = true;
      serverError('');
      scheduleEstimate();
    });
  });
  $('#srv-refresh').addEventListener('click', async () => {
    await loadServerStatus();
    await loadServerLog();
  });
  $('#srv-log-refresh').addEventListener('click', loadServerLog);
  $('#srv-model').addEventListener('change', () => {
    serverError('');
    const chosen = selectedServerModel();
    // The limit is his choice and is not clamped on a model change: the
    // estimate states what it costs, and 256k stays allowed.
    srvSyncRange(srvLimitValue());
    updateServerModelHint(chosen);
    void loadEstimate();
  });
  $('#srv-port').addEventListener('input', (event) => {
    event.target.dataset.touched = '1';
    serverError('');
  });
  $$('[data-copy]').forEach((btn) => {
    btn.addEventListener('click', () => copyFrom(btn.dataset.copy));
  });
}

/* ---------------- server (piece 3) ---------------- */

const SERVER_POLL_MS = 3000;
// The steps the page offers before the server answers with the model's own list.
const LIMIT_STEPS = [4096, 8192, 16384, 32768, 65536, 100000, 131072, 176128, 262144];
const DEFAULT_LIMIT = 4096;
const DEFAULT_CACHE = 'bf16';

function srvCacheValue() {
  const picked = document.querySelector('input[name="srv-cache"]:checked');
  return picked ? picked.value : DEFAULT_CACHE;
}

function srvSetCache(value) {
  const wanted = value === 'fp8' ? 'fp8' : 'bf16';
  const boxes = $$('input[name="srv-cache"]');
  for (const box of boxes) box.checked = box.value === wanted;
}

function srvLimitValue() {
  const num = $('#srv-limit-num');
  const value = Number(num ? num.value : NaN);
  return Number.isFinite(value) && value > 0 ? Math.round(value) : DEFAULT_LIMIT;
}

function srvSyncRange(limit) {
  const range = $('#srv-limit');
  if (!range) return;
  const limits = (S.estimate && S.estimate.limits) || LIMIT_STEPS;
  range.max = String(Math.max(0, limits.length - 1));
  const index = limits.indexOf(limit);
  if (index >= 0) range.value = String(index);
}

/* ---- engines: the same page, one engine at a time (piece: llama.cpp) ---- */

// PyTorch is the existing engine and stays the default. The engine only ever
// changes when the owner picks it here, never on its own.
const ENGINES = ['pytorch', 'llamacpp'];

function srvEngineValue() {
  const select = $('#srv-engine');
  const value = select ? String(select.value || '') : '';
  return ENGINES.includes(value) ? value : 'pytorch';
}

function engineError(message) {
  const box = $('#srv-engine-error');
  if (!box) return;
  box.hidden = !message;
  box.textContent = message || '';
}

function ggufError(message) {
  const box = $('#srv-gguf-error');
  if (!box) return;
  box.hidden = !message;
  box.textContent = message || '';
}

function srvEngineLabel(st) {
  const engine = String((st && st.engine) || 'pytorch');
  if (st && st.engine_label) return String(st.engine_label);
  return engine === 'llamacpp' ? 'llama.cpp' : 'PyTorch';
}

function srvRenderEngine(st) {
  const select = $('#srv-engine');
  const engine = String((st && st.engine) || 'pytorch');
  if (select) {
    if (document.activeElement !== select) select.value = ENGINES.includes(engine) ? engine : 'pytorch';
    // The choice stays open while a server runs: the server refuses the change
    // with its own words, and the page shows them. It is never changed for him.
    select.disabled = false;
  }
  setText('#srv-engine-live', srvEngineLabel(st));
  const line = $('#srv-engine-live');
  if (line) {
    line.title =
      String((st && st.engine) || 'pytorch') === 'llamacpp'
        ? 'llama.cpp with a converted GGUF. The HuggingFace folder still names the model.'
        : 'The engine this page has always used: bubba.serving in Python on the card.';
  }
  srvRenderGguf(st);
}

function srvRenderGguf(st) {
  const engine = String((st && st.engine) || srvEngineValue());
  const field = $('#srv-gguf-field');
  if (field) field.hidden = engine !== 'llamacpp';
  if (engine !== 'llamacpp') return;

  const input = $('#srv-gguf');
  if (input) {
    const shown = st && st.gguf ? String(st.gguf) : '';
    const typing = input.dataset.touched === '1' && document.activeElement === input;
    if (!typing && shown) input.value = shown;
  }

  let line = 'No GGUF chosen yet. Convert the folder and quantise it first.';
  if (st && st.gguf) {
    const size = st.gguf_size_label ? ` · ${st.gguf_size_label}` : '';
    line = st.gguf_exists
      ? `${st.gguf}${size}`
      : `missing: ${st.gguf}. Convert the folder to a GGUF, then quantise it.`;
  }
  setText('#srv-gguf-state', line);
  const stateNode = $('#srv-gguf-state');
  if (stateNode) stateNode.title = st && st.gguf ? String(st.gguf) : '';

  const stale = $('#srv-gguf-stale');
  if (stale) stale.hidden = !(st && st.gguf_stale);
  if (st && st.gguf_stale) {
    setText('#srv-gguf-stale-text', st.gguf_stale_line || 'The GGUF is older than the weights folder.');
  }

  const job = (st && st.gguf_export) || null;
  const jobState = job && job.state ? String(job.state) : '';
  const button = $('#srv-gguf-export');
  if (button) {
    button.disabled = jobState === 'running';
    button.textContent = jobState === 'running' ? 'Exporting…' : 'Export GGUF now';
  }
  let exportLine = '';
  if (jobState === 'running') {
    exportLine = `Export: running. ${job && job.log_tail ? String(job.log_tail).split('\n').filter(Boolean).slice(-1)[0] : ''}`;
  } else if (jobState === 'done') {
    exportLine = 'Export: done. The new file is the one above; it was not started on its own.';
  } else if (jobState === 'failed') {
    exportLine = `Export: failed. ${job && job.log_tail ? String(job.log_tail).split('\n').filter(Boolean).slice(-1)[0] : 'Read the server log.'}`;
  }
  setText('#srv-gguf-export-state', exportLine);
}

async function changeEngine() {
  const engine = srvEngineValue();
  engineError('');
  const select = $('#srv-engine');
  if (select) select.disabled = true;
  try {
    const data = await api('/serving/engine', { method: 'POST', body: { engine } });
    renderServerStatus(data.status || data);
    toast(engine === 'llamacpp' ? 'Engine set to llama.cpp.' : 'Engine set to PyTorch.', 'ok');
  } catch (err) {
    engineError(err.message);
    toast(err.message, 'bad', 7000);
    await loadServerStatus();
  } finally {
    if (select) select.disabled = false;
  }
}

async function useGguf() {
  const input = $('#srv-gguf');
  const path = input ? input.value.trim() : '';
  ggufError('');
  const button = $('#srv-gguf-use');
  if (button) button.disabled = true;
  try {
    const data = await api('/serving/gguf', { method: 'POST', body: { path } });
    if (input) delete input.dataset.touched;
    renderServerStatus(data.status || data);
    toast('GGUF file set.', 'ok');
  } catch (err) {
    ggufError(err.message);
    toast(err.message, 'bad', 7000);
  } finally {
    if (button) button.disabled = false;
  }
}

async function exportGguf() {
  const button = $('#srv-gguf-export');
  if (button) button.disabled = true;
  ggufError('');
  try {
    const data = await api('/serving/gguf/export', { method: 'POST', body: {} });
    renderServerStatus(data.status || data);
    toast('Export started. It runs in the background; this page only watches it.', 'ok');
    await loadServerStatus();
  } catch (err) {
    ggufError(err.message);
    toast(err.message, 'bad', 7000);
  } finally {
    if (button) button.disabled = false;
  }
}

let estimateTimer = null;
function scheduleEstimate() {
  if (estimateTimer) window.clearTimeout(estimateTimer);
  estimateTimer = window.setTimeout(() => {
    estimateTimer = null;
    void loadEstimate();
  }, 180);
}

// Only the newest answer may paint: a slow reply for an older choice must not
// overwrite the estimate for the model and limit on screen now.
let estimateSeq = 0;

async function loadEstimate() {
  const model = selectedServerModel();
  const folder = model ? model.id || model.path || model.folder : '';
  if (!folder) {
    setText('#srv-verdict-text', 'Choose a model to see the estimate.');
    return;
  }
  const seq = ++estimateSeq;
  const limit = srvLimitValue();
  try {
    const data = await api(
      `/serving/estimate?folder=${encodeURIComponent(folder)}&limit=${limit}&cache=${srvCacheValue()}`,
    );
    if (seq !== estimateSeq) return;
    S.estimate = data;
    renderEstimate(data);
  } catch (err) {
    if (seq !== estimateSeq) return;
    // Never leave the last good numbers beside an error: they would be read as
    // the cost of the limit that is on screen now.
    for (const id of ['#srv-cost-weights', '#srv-cost-cache', '#srv-cost-attn', '#srv-cost-actv', '#srv-cost-logits', '#srv-cost-total', '#srv-cost-headroom']) {
      setText(id, '—');
    }
    setText('#srv-verdict', 'no estimate');
    const pill = $('#srv-verdict-pill');
    if (pill) pill.className = 'pill warn';
    setText('#srv-verdict-text', `Cannot estimate this limit: ${err.message}`);
  }
}

function renderEstimate(e) {
  if (!e) return;
  const geometry = e.geometry || {};
  setText('#srv-cost-sub', `at ${fmtInt(e.limit)} tokens`);
  setText(
    '#srv-cost-weights',
    e.weights.measured
      ? `${e.weights.label}${e.mode === '4bit' ? ' (4-bit)' : ''}`
      : `${e.weights.label} (not measured)`,
  );
  const weightsNode = $('#srv-cost-weights');
  if (weightsNode) {
    weightsNode.title = e.weights.note || '';
  }
  setText('#srv-cost-cache', e.cache.label);
  const cacheNode = $('#srv-cost-cache');
  if (cacheNode) {
    cacheNode.title = `${e.cache.per_token_label} for every token, ${e.cache.store} store`;
  }
  setText('#srv-cache-hint', e.cache.note || '');
  setText('#srv-cost-attn', e.attention.label);
  setText('#srv-cost-actv', e.activations.label);
  const actvNode = $('#srv-cost-actv');
  if (actvNode) {
    actvNode.title = `MLP ${e.activations.mlp_label} + hidden states ${e.activations.hidden_label}`;
  }
  setText('#srv-cost-logits', e.logits.label);
  const logitsNode = $('#srv-cost-logits');
  if (logitsNode) {
    logitsNode.title = `${fmtInt(e.logits.vocab)} tokens of vocabulary for the last position only`;
  }
  setText('#srv-cost-reserve', e.overhead ? e.overhead.label : '—');
  const reserveNode = $('#srv-cost-reserve');
  if (reserveNode && e.overhead) reserveNode.title = e.overhead.note || '';
  setText('#srv-cost-total', e.total.label);
  setText(
    '#srv-cost-headroom',
    e.card.bytes ? (e.headroom.over ? `${e.headroom.label} over` : `${e.headroom.label} free`) : 'unknown',
  );
  setText('#srv-verdict', e.verdict);
  const pill = $('#srv-verdict-pill');
  if (pill) {
    const tone = { 'fits easily': 'ok', fits: 'ok', tight: 'warn', 'will not fit': 'bad' }[e.verdict] || '';
    pill.className = ['pill', tone].filter(Boolean).join(' ');
  }
  setText('#srv-verdict-text', e.verdict_text);
  setText('#srv-cost-covers', e.covers ? `This total covers ${e.covers}` : '');
  setText('#srv-cost-grows', e.grows);
  setText('#srv-cost-caveat', e.caveat || '');
  setText('#srv-cost-logits-note', e.logits && e.logits.note ? e.logits.note : '');
  setText('#srv-cost-formula', e.formula);
  setText(
    '#srv-cost-how',
    `Weights are the size of model.safetensors on disk, so the sidecars are inside that number. ` +
      `The cache is 2 x ${geometry.layers} layers x ${geometry.kv_dim} (${geometry.kv_heads} KV heads x ${geometry.head_dim}) ` +
      `x ${geometry.bytes_per_value} bytes for every token. Attention is 4 blocks (query, key, value, output) of ` +
      `${geometry.heads} heads x ${geometry.head_dim} x ${geometry.bytes_per_value} bytes for every token; the model ` +
      `calls scaled_dot_product_attention, so the full score matrix is never held. Activations are the MLP's ` +
      `gate and up tensors (2 x ${fmtInt(e.limit)} x ${fmtInt(geometry.intermediate)} x ${geometry.bytes_per_value} ` +
      `bytes) plus the hidden states. Logits are ${fmtInt(e.logits.vocab)} vocabulary x ` +
      `${geometry.bytes_per_value} bytes: the server asks for the last position only. ` +
      `The card memory is read from this machine.`,
  );
  setText('#srv-limit-hint', e.note);
  const num = $('#srv-limit-num');
  if (num && (e.max_limit || e.window)) num.max = String(e.max_limit || e.window);
  srvSyncRange(e.limit);
}

function renderServerModels(data) {
  const box = $('#srv-models');
  if (!box) return;
  const models = Array.isArray(data.models) ? data.models : [];
  box.replaceChildren();
  if (!models.length) {
    box.append(el('p', { class: 'hint', text: 'No model folders found.' }));
    return;
  }
  for (const model of models) {
    const card = el('div', { class: `srv-model-card${model.selected ? ' is-selected' : ''}` });
    const head = el('div', { class: 'srv-model-head' });
    head.append(el('span', { class: 'srv-model-name', text: model.label || model.folder }));
    if (model.loaded) head.append(el('span', { class: 'pill ok', text: 'loaded' }));
    card.append(head);
    // Only a local model has training numbers; a remote one would show none.
    if (model.local && model.token_line) {
      card.append(el('div', { class: 'srv-model-line', text: model.token_line }));
    }
    card.append(
      el('div', {
        class: 'srv-model-meta mono',
        text: [model.folder, model.size_label].filter(Boolean).join(' · '),
      }),
    );
    box.append(card);
  }
}

async function saveGoal() {
  const input = $('#srv-goal');
  const value = Number(input ? input.value : 0);
  if (!Number.isFinite(value) || value < 0) {
    toast('The goal must be 0 or more tokens.', 'warn');
    return;
  }
  const button = $('#srv-goal-save');
  if (button) button.disabled = true;
  try {
    const data = await api('/target', { method: 'POST', body: { target_tokens: Math.round(value) } });
    toast(
      data.target_tokens
        ? `Token goal saved: ${fmtCompact(data.target_tokens)} tokens.`
        : 'Token goal cleared.',
      'ok',
    );
    await loadServerModels();
    if (typeof loadSnapshots === 'function' && S.view === 'snapshots') void loadSnapshots();
  } catch (err) {
    toast(err.message, 'bad', 7000);
  } finally {
    if (button) button.disabled = false;
  }
}

function srvMarkPill(state) {
  const map = {
    running: ['ok', 'running'],
    starting: ['warn', 'starting'],
    failed: ['bad', 'failed'],
    stopped: ['', 'stopped'],
  };
  const pair = map[state] || ['', state || 'unknown'];
  const pill = $('#srv-pill');
  if (pill) pill.className = ['pill', pair[0]].filter(Boolean).join(' ');
  setText('#srv-pill-text', pair[1]);
}

function serverError(message) {
  const box = $('#srv-error');
  if (!box) return;
  box.hidden = !message;
  box.textContent = message || '';
}

function selectedServerModel() {
  const models = (S.serverModels && Array.isArray(S.serverModels.models)) ? S.serverModels.models : [];
  const select = $('#srv-model');
  if (!select) return null;
  return models.find((m) => (m.id || m.path) === select.value) || null;
}

function updateServerModelHint(model) {
  const hint = $('#srv-model-hint');
  if (!hint) return;
  if (!model) {
    hint.textContent = 'Choose a model folder.';
    return;
  }
  const bits = [];
  if (model.path) bits.push(model.path);
  if (model.size_label) bits.push(model.size_label);
  // The context length comes from the model list, which reads it from the
  // folder's own config. The serving payload does not carry it, so a model the
  // list does not know shows "context unknown" instead of a guess.
  const known = (Array.isArray(S.models) ? S.models : []).find(
    (m) =>
      (m.folder && (m.folder === model.folder || String(model.path || '').endsWith(m.folder))) ||
      (m.id && m.id === model.id),
  );
  bits.push(known && isNum(known.context) ? `${fmtInt(known.context)} ctx` : 'context unknown');
  if (model.loaded) bits.push('loaded now');
  if (model.untrained) bits.push('untrained: the answers will be nonsense');
  hint.textContent = bits.join(' · ');
}

async function loadServerModels() {
  try {
    const data = await api('/serving/models');
    S.serverModels = data;
    const select = $('#srv-model');
    if (!select) return;
    const previous = select.value;
    select.replaceChildren();
    const models = Array.isArray(data.models) ? data.models : [];
    if (!models.length) {
      select.append(el('option', { value: '', text: 'No model folders found' }));
      select.disabled = true;
      setText('#srv-model-hint', 'Put an export under exports/ (it needs config.json and model.safetensors).');
      return;
    }
    select.disabled = false;
    for (const model of models) {
      const parts = [model.label || model.folder];
      if (model.size_label) parts.push(`— ${model.size_label}`);
      if (model.loaded) parts.push('· loaded');
      else if (model.untrained) parts.push('· untrained');
      const value = model.id || model.path || model.folder;
      const option = el('option', { value, text: parts.join(' ') });
      option.title = model.path || model.folder;
      select.append(option);
    }
    const wanted = previous || data.selected;
    const match = models.find((m) => (m.id || m.path) === wanted || m.folder === wanted);
    const chosen = match || models[0];
    select.value = chosen.id || chosen.path || chosen.folder;
    updateServerModelHint(chosen);
    const port = $('#srv-port');
    if (port && !port.dataset.touched && data.port) port.value = String(data.port);
    renderServerModels(data);
    const goal = $('#srv-goal');
    if (goal && !goal.dataset.touched) goal.value = String(data.target_tokens || 0);
    const limit = Number(data.context_limit || data.default_limit || DEFAULT_LIMIT);
    const num = $('#srv-limit-num');
    if (num && !num.dataset.touched) num.value = String(limit);
    srvSyncRange(limit);
    if (!S.cacheTouched) srvSetCache(data.cache_dtype);
    void loadEstimate();
  } catch (err) {
    setText('#srv-model-hint', `Could not list model folders: ${err.message}`);
  }
}

function renderServerStatus(st) {
  if (!st) return;
  S.server = st;
  const state = st.state || 'stopped';
  const busy = state === 'running' || state === 'starting';
  srvMarkPill(state);

  setText('#srv-state', state);
  const liveName = st.model_name || st.model || '—';
  setText('#srv-model-live', liveName);
  const liveNode = $('#srv-model-live');
  if (liveNode) liveNode.title = liveName;
  setText('#srv-port-live', st.port == null ? '—' : String(st.port));
  setText('#srv-uptime', busy ? (st.uptime_label || '—') : 'not running');

  const kv = st.kv_cache || null;
  const kvNode = $('#srv-kv');
  setText('#srv-kv', kv ? (kv.enabled ? 'on' : 'off') : '—');
  // What is doing the work, in the words the server reported: never inferred
  // from how fast an answer came back.
  const device = st.device ? String(st.device) : null;
  const quant = st.quantized === true ? '4-bit' : st.quantized === false ? 'bf16' : null;
  setText(
    '#srv-device',
    device
      ? `${device === 'cuda' ? 'GPU' : 'CPU'}${st.device_name && device === 'cuda' ? ` · ${st.device_name}` : ''}${quant ? ` · ${quant}` : ''}`
      : busy
        ? 'checking…'
        : '—',
  );
  // The llama.cpp engine reports the card through nvidia-smi, in whole MB, so a
  // reader can compare it with the card size. PyTorch keeps its GB line.
  const cardUsed = isNum(st.vram_used_mb) ? Math.round(st.vram_used_mb) : null;
  const cardTotal = isNum(st.vram_total_mb) ? Math.round(st.vram_total_mb) : null;
  const vram =
    cardUsed !== null && cardTotal !== null
      ? `${fmtInt(cardUsed)} of ${fmtInt(cardTotal)} MB`
      : isNum(st.vram_allocated_gb)
        ? `${st.vram_allocated_gb.toFixed(2)} GB`
        : null;
  const onCpu = isNum(st.cpu_weights_gb) && st.cpu_weights_gb > 0 ? ` · ${st.cpu_weights_gb.toFixed(2)} GB on CPU` : '';
  setText('#srv-vram-live', vram ? `${vram}${onCpu}` : busy ? 'checking…' : '—');
  srvRenderEngine(st);
  const vramNode = $('#srv-vram-live');
  if (vramNode) {
    vramNode.title = onCpu
      ? 'Part of the weights are in system memory: answers will be slow.'
      : cardUsed !== null && cardTotal !== null
        ? 'This process on the card, read from nvidia-smi, of the card\u2019s total.'
        : 'Memory torch reports as allocated on the card.';
  }
  if (kvNode) kvNode.title = kv && kv.reason ? kv.reason : 'the server did not report a cache';
  setText('#srv-kv-reason', kv && kv.reason ? `KV cache ${kv.enabled ? 'on' : 'off'}: ${kv.reason}` : '');

  const startBtn = $('#srv-start');
  const stopBtn = $('#srv-stop');
  if (startBtn) startBtn.disabled = false;
  if (stopBtn) stopBtn.disabled = !busy;
  const portInput = $('#srv-port');
  if (portInput) {
    portInput.disabled = busy;
    if (busy && st.port) portInput.value = String(st.port);
  }
  const jspaceBox = $('#srv-jspace');
  if (jspaceBox) {
    jspaceBox.disabled = busy;
    const reported = st.health && typeof st.health.jspace === 'boolean' ? st.health.jspace : null;
    if (busy && reported !== null) jspaceBox.checked = reported;
  }

  if (state === 'running') {
    setText('#srv-hint', `Serving ${st.model_name || st.model || 'the model'} on port ${st.port}.`);
  } else if (state === 'starting') {
    setText('#srv-hint', 'Starting: the model is loading into memory.');
  } else if (state === 'failed') {
    setText('#srv-hint', 'The server stopped with an error. The log below says why.');
  } else {
    setText('#srv-hint', 'No server running.');
  }

  const starting = $('#srv-starting');
  if (starting) starting.hidden = state !== 'starting';
  // A merge writes the model folder in place. A server that started before it
  // is serving the old weights, and the page says so with a way out.
  const stale = $('#srv-stale');
  if (stale) stale.hidden = !st.stale;
  if (st.stale) setText('#srv-stale-text', st.stale_line || 'The weights changed after this server started.');
  const failed = $('#srv-failed');
  if (failed) {
    failed.hidden = state !== 'failed';
    if (state === 'failed') {
      const code = st.exit_code == null ? 'unknown' : st.exit_code;
      failed.textContent = `The server process exited with code ${code}. Read the last lines of the log below.`;
    }
  }
  if (st.probe_error && busy) setText('#srv-status-sub', st.probe_error);
  else setText('#srv-status-sub', `checked ${new Date().toLocaleTimeString()}`);

  setText('#srv-base-url', st.base_url || '—');
  setText('#srv-model-name', st.model_name || st.model || '—');
  const snippets = st.snippets || {};
  setText('#srv-curl', snippets.curl || '—');
  setText('#srv-python', snippets.python || '—');
  setText('#srv-client', snippets.client || '—');
}

async function loadServerStatus() {
  try {
    const st = await api('/serving/status');
    renderServerStatus(st);
  } catch (err) {
    srvMarkPill('unknown');
    setText('#srv-status-sub', 'cannot reach the console API');
    setText('#srv-hint', `Cannot read the server status: ${err.message}`);
  }
}

async function loadServerLog() {
  try {
    const data = await api('/serving/log?lines=60');
    const pre = $('#srv-log');
    if (!pre) return;
    const rows = Array.isArray(data.lines) ? data.lines : [];
    if (rows.length) pre.textContent = rows.join('\n');
    else if (data.running) pre.textContent = 'The server has not written a line yet.';
    else pre.textContent = 'No server has run yet. Start one above and its output shows here.';
    pre.scrollTop = pre.scrollHeight;
    const shown = data.truncated ? `showing the last ${rows.length} lines` : `${rows.length} lines`;
    setText('#srv-log-sub', `${data.path || 'log'} · ${shown}`);
  } catch (err) {
    setText('#srv-log-sub', `Could not read the log: ${err.message}`);
  }
}

function serverPollStop() {
  if (S.serverTimer) {
    window.clearInterval(S.serverTimer);
    S.serverTimer = null;
  }
}

function serverPollStart() {
  serverPollStop();
  S.serverTimer = window.setInterval(async () => {
    if (S.view !== 'server') {
      serverPollStop();
      return;
    }
    await loadServerStatus();
    await loadServerLog();
  }, SERVER_POLL_MS);
}

async function startServer(event) {
  event.preventDefault();
  serverError('');
  const folder = $('#srv-model') ? $('#srv-model').value : '';
  const port = Number($('#srv-port') ? $('#srv-port').value : NaN);
  if (!folder) {
    serverError('Choose a model folder first.');
    return;
  }
  if (!Number.isInteger(port) || port < 1024 || port > 65535) {
    serverError('The port must be a whole number between 1024 and 65535.');
    return;
  }

  const chosen = selectedServerModel();
  const chosenName = chosen ? chosen.folder : folder;
  const current = S.server;
  const busy = current && (current.state === 'running' || current.state === 'starting');
  if (busy && current.model && current.model !== chosenName) {
    const ok = await confirmDialog({
      title: 'Stop the running server?',
      body: `Starting ${chosenName} stops ${current.model} on port ${current.port}. Only one model runs at a time.`,
      confirmLabel: 'Stop it and start',
    });
    if (!ok) return;
  }

  const startBtn = $('#srv-start');
  if (startBtn) startBtn.disabled = true;
  try {
    const jspaceBox = $('#srv-jspace');
    const jspace = Boolean(jspaceBox && jspaceBox.checked);
    const data = await api('/serving/start', {
      method: 'POST',
      body: {
        folder,
        port,
        jspace,
        context_limit: srvLimitValue(),
        cache: srvCacheValue(),
        // The engine the page shows is the one that starts. Nothing picks it
        // for the reader.
        engine: srvEngineValue(),
      },
    });
    renderServerStatus(data.status);
    toast(
      data.stopped_previous
        ? `Stopped the previous model. ${chosenName} is starting on port ${port}.`
        : `${chosenName} is starting on port ${port}.`,
      'ok',
    );
    await loadServerModels();
    await loadServerLog();
    serverPollStart();
  } catch (err) {
    serverError(err.message);
    toast(err.message, 'bad', 7000);
    await loadServerStatus();
  } finally {
    if (startBtn) startBtn.disabled = false;
  }
}

async function restartServer() {
  const st = S.server;
  if (!st || !st.model) return;
  const button = $('#srv-restart');
  if (button) button.disabled = true;
  serverError('');
  try {
    await api('/serving/stop', { method: 'POST', body: {} });
    const data = await api('/serving/start', {
      method: 'POST',
      body: {
        folder: st.model,
        port: st.port,
        jspace: Boolean(st.health && st.health.jspace),
        context_limit: st.context_limit,
        cache: st.cache_dtype,
        engine: st.engine || srvEngineValue(),
      },
    });
    renderServerStatus(data.status);
    toast(`Restarted ${st.model_name || st.model} with the new weights.`, 'ok');
    await loadServerModels();
    await loadServerLog();
    serverPollStart();
  } catch (err) {
    serverError(err.message);
    toast(err.message, 'bad', 7000);
    await loadServerStatus();
  } finally {
    if (button) button.disabled = false;
  }
}

async function stopServer() {
  serverError('');
  const stopBtn = $('#srv-stop');
  if (stopBtn) stopBtn.disabled = true;
  try {
    const data = await api('/serving/stop', { method: 'POST', body: {} });
    renderServerStatus(data.status);
    toast(data.stopped ? 'Server stopped.' : 'The server was not running.', data.stopped ? 'ok' : 'warn');
    await loadServerModels();
    await loadServerLog();
  } catch (err) {
    serverError(err.message);
    toast(err.message, 'bad', 7000);
  } finally {
    if (stopBtn) stopBtn.disabled = false;
  }
}

async function copyFrom(id) {
  const node = document.getElementById(id);
  const text = node ? (node.textContent || '').trim() : '';
  if (!text || text === '—') {
    toast('Nothing to copy yet.', 'warn');
    return;
  }
  try {
    await navigator.clipboard.writeText(text);
    toast('Copied', 'ok');
    return;
  } catch {
    /* fall back to a selection copy */
  }
  try {
    const range = document.createRange();
    range.selectNodeContents(node);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    const copied = document.execCommand('copy');
    selection.removeAllRanges();
    if (copied) toast('Copied', 'ok');
    else toast(text, 'warn', 7000);
  } catch {
    toast(text, 'warn', 7000);
  }
}

/* ---------------- chat (piece 4) ---------------- */

const CHAT_SETTINGS_KEY = 'bubba.chat.settings';
const CHAT_DEFAULT_SETTINGS = {
  system: '',
  temperature: 0.7,
  max_tokens: 1024,
  // Memory is on by default: a turn that is not retrieved for leaves the store
  // and the graph empty for the model under test.
  use_memory: true,
  // Off by default: the demo tool is a check of the tool loop, not a feature.
  tools: false,
  open: false,
};
const CHAT_THEME_KEY = 'bubba.theme';

function chatSettingsLoad() {
  try {
    const raw = window.localStorage.getItem(CHAT_SETTINGS_KEY);
    if (!raw) return { ...CHAT_DEFAULT_SETTINGS };
    const parsed = JSON.parse(raw);
    return { ...CHAT_DEFAULT_SETTINGS, ...(parsed && typeof parsed === 'object' ? parsed : {}) };
  } catch {
    return { ...CHAT_DEFAULT_SETTINGS };
  }
}

function chatSettingsSave(settings) {
  try {
    window.localStorage.setItem(CHAT_SETTINGS_KEY, JSON.stringify(settings));
  } catch {
    /* private mode: the settings last for this page only */
  }
}

function applyChatSettings(next) {
  S.chat.settings = { ...CHAT_DEFAULT_SETTINGS, ...(next || {}) };
  chatSettingsSave(S.chat.settings);
}

function chatSettingsFromForm() {
  const current = S.chat.settings || CHAT_DEFAULT_SETTINGS;
  const systemNode = $('#chat-system');
  const tempNode = $('#chat-temp');
  const maxNode = $('#chat-max');
  const memNode = $('#chat-mem');
  const toolsNode = $('#chat-tools');
  applyChatSettings({
    system: systemNode ? systemNode.value : current.system,
    temperature: tempNode ? clamp(Number(tempNode.value) || 0, 0, 2) : current.temperature,
    max_tokens: maxNode
      ? clamp(Math.round(Number(maxNode.value) || 1024), 1, 262144)
      : current.max_tokens,
    use_memory: memNode ? memNode.checked : current.use_memory,
    tools: toolsNode ? toolsNode.checked : current.tools,
    open: current.open,
  });
  return S.chat.settings;
}

function syncChatSettingsForm() {
  const settings = S.chat.settings || CHAT_DEFAULT_SETTINGS;
  if ($('#chat-system')) $('#chat-system').value = settings.system || '';
  if ($('#chat-temp')) $('#chat-temp').value = String(settings.temperature);
  if ($('#chat-max')) $('#chat-max').value = String(settings.max_tokens);
  if ($('#chat-mem')) $('#chat-mem').checked = Boolean(settings.use_memory);
  if ($('#chat-tools')) $('#chat-tools').checked = Boolean(settings.tools);
  setSettingsOpen(Boolean(settings.open));
}

/* ---------------------------------------------------------------- theme */

function systemTheme() {
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches
    ? 'dark'
    : 'light';
}

function currentTheme() {
  const set = document.documentElement.dataset.theme;
  if (set === 'light' || set === 'dark') return set;
  return systemTheme();
}

function storedTheme() {
  try {
    const saved = window.localStorage.getItem(CHAT_THEME_KEY);
    return saved === 'light' || saved === 'dark' ? saved : null;
  } catch {
    return null;
  }
}

// `remember` is true only when the person pressed the toggle. Until then the
// page follows the system and stores nothing, so a later system change wins.
function applyTheme(theme, remember) {
  document.documentElement.dataset.theme = theme;
  if (remember) {
    try {
      window.localStorage.setItem(CHAT_THEME_KEY, theme);
    } catch {
      /* private mode: the choice lasts for this page only */
    }
  }
  const button = $('#cw-theme');
  if (button) {
    button.textContent = theme === 'dark' ? 'Light' : 'Dark';
    button.setAttribute(
      'aria-label',
      theme === 'dark' ? 'Switch to the light theme' : 'Switch to the dark theme',
    );
  }
}

function bindTheme() {
  applyTheme(storedTheme() || systemTheme(), false);
  const media = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
  if (media && media.addEventListener) {
    media.addEventListener('change', () => {
      if (!storedTheme()) applyTheme(systemTheme(), false);
    });
  }
  const button = $('#cw-theme');
  if (button) {
    button.addEventListener('click', () => {
      applyTheme(currentTheme() === 'dark' ? 'light' : 'dark', true);
    });
  }
}

/* ------------------------------------------------------------- settings */

function setSettingsOpen(open) {
  const drawer = $('#chat-settings');
  const button = $('#chat-settings-toggle');
  if (!drawer || !button) return;
  drawer.hidden = !open;
  button.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (open) {
    const first = $('#chat-system');
    if (first) first.focus();
  }
  const settings = S.chat.settings || CHAT_DEFAULT_SETTINGS;
  if (settings.open !== open) applyChatSettings({ ...settings, open });
}

/* ------------------------------------------------------------- page state */

function chatError(message) {
  const node = $('#chat-error');
  if (!node) return;
  node.textContent = message || '';
  node.hidden = !message;
}

function chatServerRunning() {
  return Boolean(S.chat.server && S.chat.server.running);
}

async function loadChatState() {
  try {
    const data = await api('/chat/state');
    S.chat.server = data.server || null;
    S.chat.conversations = Array.isArray(data.conversations) ? data.conversations : [];
    S.chat.models = Array.isArray(data.models) ? data.models : [];
  } catch (err) {
    S.chat.server = null;
    chatError(`Cannot read the chat state: ${err.message}`);
  }
  renderChatServer();
  renderChatModelPicker();
  chatModelWarn();
  renderChatList();
  if (!S.chat.conversation) renderChatTranscript();
}

/* ------------------------------------------------- model picker (piece C1d) */

function chatPickedModel() {
  return (
    (S.chat.conversation && S.chat.conversation.model) ||
    S.chat.pickedModel ||
    (S.chat.server && S.chat.server.model) ||
    null
  );
}

function chatModelByFolder(folder) {
  if (!folder) return null;
  return (
    (S.chat.models || []).find(
      (m) => m.folder === folder || m.id === folder || m.path === folder,
    ) || null
  );
}

function chatModelMismatch() {
  const picked = chatPickedModel();
  const running = S.chat.server && S.chat.server.model;
  return Boolean(picked && running && picked !== running);
}

function chatModelWarn() {
  if (!chatModelMismatch()) return;
  const model = chatModelByFolder(chatPickedModel());
  const name = model ? model.label || model.folder : chatPickedModel();
  chatError(`${name} is not running. Start it on the Server page, or pick the running model.`);
}

function setChatModelMenu(open) {
  const menu = $('#cw-model-menu');
  const button = $('#cw-model-btn');
  if (!menu || !button) return;
  menu.hidden = !open;
  button.setAttribute('aria-expanded', String(open));
}

function renderChatModelPicker() {
  const models = S.chat.models || [];
  const running = S.chat.server && S.chat.server.model;
  const picked = chatPickedModel();
  const chosen = chatModelByFolder(picked) || chatModelByFolder(running);
  const label = chosen ? chosen.label || chosen.folder : picked || 'No model';
  const nameNode = $('#cw-model-name');
  if (nameNode) nameNode.textContent = label;
  const button = $('#cw-model-btn');
  if (button) {
    button.title = chosen && chosen.token_line ? `${label} — ${chosen.token_line}` : label;
  }
  const menu = $('#cw-model-menu');
  if (!menu) return;
  menu.replaceChildren();
  if (!models.length) {
    menu.append(el('p', { class: 'hint', text: 'No local models found in exports/.' }));
    return;
  }
  for (const model of models) {
    const name = model.label || model.folder;
    const item = el('button', {
      class: 'cw-model-item',
      type: 'button',
      role: 'option',
      'aria-selected': String(Boolean(chosen) && model.folder === chosen.folder),
    });
    const head = el('span', { class: 'cw-model-item-name' });
    head.append(el('span', { text: name }));
    if (model.folder === running) {
      head.append(el('span', { class: 'cw-model-tag is-running', text: 'running' }));
    }
    item.append(head);
    // The same line the Server page shows. A non-local model shows none.
    if (model.local && model.token_line) {
      item.append(el('span', { class: 'cw-model-item-line', text: model.token_line }));
    }
    item.addEventListener('click', () => chatPickModel(model.folder));
    menu.append(item);
  }
}

async function chatPickModel(folder) {
  setChatModelMenu(false);
  if (S.chat.streaming) {
    toast('Stop the current answer first.', 'warn');
    return;
  }
  const chosen = chatModelByFolder(folder);
  const name = chosen ? chosen.label || chosen.folder : folder;
  S.chat.pickedModel = folder;
  // A new conversation: the pick cannot change the history of the old one.
  newChat();
  renderChatModelPicker();
  chatModelWarn();
  const running = S.chat.server && S.chat.server.model;
  if (!running || folder !== running) {
    toast(`${name} is not running. Start it on the Server page.`, 'warn', 6000);
  } else {
    toast(`New chat with ${name}.`, 'ok');
  }
}

function renderChatServer() {
  const server = S.chat.server;
  const running = Boolean(server && server.running);
  const empty = $('#chat-noserver');
  const body = $('#chat-layout');
  if (empty) empty.hidden = running;
  if (body) body.hidden = !running;

  const sub = $('#chat-server-sub');
  if (sub) {
    if (running) {
      // The training numbers live in the picker, not in this line twice.
      const bits = [`${server.model_name || server.model || 'the model'} on port ${server.port}`];
      bits.push(server.memory ? 'memory store loaded' : 'no memory store');
      bits.push(server.jspace ? 'J-Space on' : 'J-Space off');
      sub.textContent = bits.join(' · ');
    } else {
      sub.textContent = (server && server.hint) || 'No inference server is running.';
    }
  }

  // Never talk to old weights without saying so.
  const stale = $('#chat-stale');
  if (stale) stale.hidden = !(running && server && server.stale_line);
  if (running && server && server.stale_line) setText('#chat-stale-text', server.stale_line);

  const memNode = $('#chat-mem');
  const memHint = $('#chat-mem-hint');
  const supportsMemory = Boolean(running && server && server.memory);
  if (memNode) {
    memNode.disabled = !supportsMemory;
    memNode.title = supportsMemory ? '' : 'this server was started without the memory store';
    if (!supportsMemory && memNode.checked) {
      memNode.checked = false;
      chatSettingsFromForm();
    }
  }
  if (memHint) {
    if (!running) memHint.textContent = 'Needs a running server.';
    else if (!server.memory) memHint.textContent = 'this server was started without the memory store';
    else memHint.textContent = 'Sends use_memory: true.';
  }

  chatSetBusy(Boolean(S.chat.streaming));
  chatAutosize();
}

function renderChatList() {
  const list = $('#chat-list');
  if (!list) return;
  clear(list);
  const items = S.chat.conversations || [];
  setText('#chat-count', items.length ? `${items.length} saved` : 'No chats yet');
  if (!items.length) {
    list.append(el('div', { class: 'cw-empty', text: 'No saved chats. Send a message to make one.' }));
    return;
  }
  for (const item of items) {
    const current = S.chat.conversation && S.chat.conversation.id === item.id;
    const turns = Number(item.turns) || 0;
    const button = el(
      'button',
      {
        class: 'cw-item',
        type: 'button',
        title: item.title || 'Untitled',
        attrs: current ? { 'aria-current': 'true' } : {},
      },
      el('span', { class: 'cw-item-title', text: item.title || 'Untitled' }),
      el('span', {
        class: 'cw-item-meta',
        text: `${turns} message${turns === 1 ? '' : 's'} · ${timeAgo(item.updated_at)}`,
      }),
    );
    button.addEventListener('click', () => {
      void openChat(item.id);
    });
    list.append(button);
  }
}

function chatUpdateMeta() {
  const conv = S.chat.conversation;
  const turns = conv ? conv.messages.filter((m) => m.role !== 'system').length : 0;
  setText('#chat-title', conv && conv.title ? conv.title : 'New chat');
  setText('#chat-sub', turns ? `${turns} message${turns === 1 ? '' : 's'}` : 'no messages yet');
  const rename = $('#chat-rename');
  const del = $('#chat-delete');
  if (rename) rename.disabled = !conv || !conv.id;
  if (del) del.disabled = !conv || !conv.id;
}

function chatSetBusy(busy) {
  const running = chatServerRunning();
  const stop = $('#chat-stop');
  const send = $('#chat-send');
  const input = $('#chat-input');
  if (stop) stop.hidden = !busy;
  if (send) send.disabled = busy || !running || !input || !input.value.trim();
  if (input) input.disabled = busy || !running;
  // Without this a screen reader re-announces the whole answer on every token.
  const log = $('#chat-transcript');
  if (log) log.setAttribute('aria-busy', busy ? 'true' : 'false');
  const hint = $('#chat-composer-hint');
  if (hint) {
    hint.textContent = busy
      ? 'Streaming. Stop keeps the part already received.'
      : 'Enter sends · Shift+Enter adds a line';
  }
}

function chatAutosize() {
  const input = $('#chat-input');
  if (!input) return;
  input.style.height = 'auto';
  input.style.height = `${Math.min(input.scrollHeight, 200)}px`;
}

/* ------------------------------------------------------------- rendering */

function renderChatMeta(metaNode, message) {
  if (!metaNode) return;
  clear(metaNode);
  const usage = message.usage || null;
  const timings = message.timings || null;
  const spots = [];
  if (usage && timings && isNum(timings.decode_ms) && timings.decode_ms > 0 && isNum(usage.completion_tokens)) {
    const rate = usage.completion_tokens / (timings.decode_ms / 1000);
    if (Number.isFinite(rate) && rate > 0) spots.push(`${rate.toFixed(1)} tok/s`);
  }
  if (usage && isNum(usage.completion_tokens)) spots.push(`${usage.completion_tokens} tokens`);
  if (timings && isNum(timings.total_ms)) spots.push(`${(timings.total_ms / 1000).toFixed(2)} s`);
  if (message.model) spots.push(message.model);
  for (const spot of spots) metaNode.append(el('span', { text: spot }));
  const trimNote = message.memory && message.memory.trim_line;
  if (trimNote) metaNode.append(el('span', { class: 'cw-stopped', text: trimNote }));
  if (message.error) {
    metaNode.append(el('span', { class: 'cw-stopped', text: `failed: ${message.error}` }));
  } else if (message.stopped) {
    metaNode.append(el('span', { class: 'cw-stopped', text: 'stopped' }));
  } else if (message.finish_reason === 'length') {
    metaNode.append(el('span', { text: 'hit the token limit' }));
  } else if (message.finish_reason && message.finish_reason !== 'stop') {
    metaNode.append(el('span', { text: message.finish_reason }));
  }
}

async function copyText(text, button) {
  let done = false;
  try {
    await navigator.clipboard.writeText(text);
    done = true;
  } catch {
    try {
      const area = document.createElement('textarea');
      area.value = text;
      area.setAttribute('readonly', '');
      area.style.position = 'fixed';
      area.style.opacity = '0';
      document.body.append(area);
      area.select();
      done = document.execCommand('copy');
      area.remove();
    } catch {
      done = false;
    }
  }
  if (button) {
    button.textContent = done ? 'Copied' : 'Copy failed';
    window.setTimeout(() => {
      button.textContent = 'Copy';
    }, 1600);
  }
}

function codeBlock(raw) {
  const text = String(raw).replace(/^\n+/, '').replace(/\n+$/, '');
  const lines = text.split('\n');
  const first = lines.length ? lines[0].trim() : '';
  const labelled = /^[A-Za-z0-9_+#.-]{1,20}$/.test(first) && lines.length > 1;
  const lang = labelled ? first : '';
  const code = labelled ? lines.slice(1).join('\n') : text;
  const box = el('div', { class: 'cw-code' });
  const button = el('button', { class: 'cw-copy', type: 'button', text: 'Copy' });
  button.addEventListener('click', () => {
    void copyText(code, button);
  });
  box.append(button);
  if (lang) box.append(el('span', { class: 'cw-code-lang', text: lang }));
  box.append(el('pre', {}, el('code', { text: code })));
  return box;
}

function renderAnswerText(node, text) {
  clear(node);
  const parts = String(text || '').split('```');
  parts.forEach((part, index) => {
    if (index % 2 === 1) {
      node.append(codeBlock(part));
      return;
    }
    const body = part.replace(/^\n+/, '').replace(/\n+$/, '');
    if (!body) return;
    // A blank line starts a paragraph; several in a row are one break, the way
    // the answer reads. The saved text is left exactly as the server sent it.
    for (const block of body.split(/\n{2,}/)) {
      const para = block.replace(/^\n+|\n+$/g, '');
      if (para) node.append(el('p', { text: para }));
    }
  });
}

function panelButton(label, id, controls, dot) {
  return el(
    'button',
    {
      class: 'cw-panel-btn',
      type: 'button',
      id,
      attrs: { 'aria-expanded': 'false', 'aria-controls': controls },
    },
    el('span', { class: 'cw-dot' }),
    el('span', { text: label }),
    dot ? el('span', { class: 'cw-chip', text: dot }) : null,
  );
}

/* Four buttons, one per system: Memory, Graph, Graph RAG, J-Space. Each opens
 * the live record of this turn, not a placeholder. One is open at a time. */
function chatPanels(answerIndex, message) {
  const wrap = el('div', { class: 'cw-panels' });
  const row = el('div', { class: 'cw-panel-row' });
  const memory = message.memory || null;
  const memoryCount = memory && memory.used ? Number(memory.items) || 0 : 0;
  const specs = [
    {
      kind: 'memory',
      label: 'Memory',
      chip: memory ? (memory.used ? String(memoryCount) : 'off') : '',
    },
    { kind: 'graph', label: 'Graph', chip: '' },
    { kind: 'rag', label: 'Graph RAG', chip: '' },
    { kind: 'jspace', label: 'J-Space', chip: '' },
  ];
  const pairs = specs.map((spec) => {
    const region = el('div', {
      class: 'cw-region',
      id: `cw-region-${spec.kind}-${answerIndex}`,
      hidden: true,
      attrs: {
        role: 'region',
        'aria-labelledby': `cw-btn-${spec.kind}-${answerIndex}`,
        tabindex: '-1',
      },
    });
    const button = panelButton(
      spec.label,
      `cw-btn-${spec.kind}-${answerIndex}`,
      region.id,
      spec.chip,
    );
    return { kind: spec.kind, button, region };
  });
  for (const pair of pairs) {
    pair.button.addEventListener('click', () => {
      void togglePanel(pair, answerIndex, pairs);
    });
  }
  for (const pair of pairs) row.append(pair.button);
  wrap.append(row);
  for (const pair of pairs) wrap.append(pair.region);
  return wrap;
}

function turnCacheKey(index) {
  const conv = S.chat.conversation;
  return `${conv && conv.id ? conv.id : 'unsaved'}:${index}`;
}

async function togglePanel(pair, answerIndex, others = []) {
  const open = pair.button.getAttribute('aria-expanded') === 'true';
  for (const other of others) {
    if (other === pair) continue;
    other.region.hidden = true;
    other.button.setAttribute('aria-expanded', 'false');
  }
  pair.button.setAttribute('aria-expanded', 'false');
  if (open) return;
  pair.button.setAttribute('aria-expanded', 'true');
  pair.region.hidden = false;
  const conv = S.chat.conversation;
  if (!conv || !conv.id) {
    clear(pair.region);
    pair.region.append(el('p', { class: 'cw-note', text: 'This answer is not saved yet.' }));
    return;
  }
  if (pair.region.dataset.loaded === '1') {
    pair.region.scrollIntoView({ block: 'nearest' });
    return;
  }
  clear(pair.region);
  pair.region.append(el('p', { class: 'cw-loading', text: 'Loading from the store…' }));
  const key = turnCacheKey(answerIndex);
  S.chat.turnCache = S.chat.turnCache || new Map();
  try {
    let data = S.chat.turnCache.get(key);
    if (!data) {
      data = await api(`/chat/turns/${encodeURIComponent(conv.id)}/${answerIndex}`);
      S.chat.turnCache.set(key, data);
    }
    clear(pair.region);
    if (pair.kind === 'jspace') renderJspaceRegion(pair.region, data.jspace || null);
    else if (pair.kind === 'graph') renderGraphRegion(pair.region, data.graph || null);
    else if (pair.kind === 'rag') renderRagRegion(pair.region, data.rag || null);
    else renderMemoryRegion(pair.region, data.memory || null);
    pair.region.dataset.loaded = '1';
  } catch (err) {
    clear(pair.region);
    pair.region.append(
      el('p', { class: 'cw-note', text: `Could not read the store: ${err.message}` }),
    );
  }
  // The panel opens below the answer, often past the bottom of the transcript.
  if (S.chat.streaming) return;
  pair.region.scrollIntoView({ block: 'nearest' });
}

function renderJspaceRegion(region, data) {
  if (!data || !data.found) {
    region.append(
      el('p', {
        class: 'cw-note',
        text: (data && data.line) || 'This answer has no J-Space record.',
      }),
    );
    return;
  }
  // The plain sentence comes first; identifiers and file paths go behind a
  // disclosure, because nobody reads a 64-character hash to learn what happened.
  const layers = Array.isArray(data.layers) ? data.layers.length : 0;
  const positions = Array.isArray(data.positions) ? data.positions.length : 0;
  const when = data.record && data.record.created_at ? `, captured ${data.record.created_at}` : '';
  region.append(
    el('p', {
      class: 'cw-note',
      text: `Readout for this answer: ${layers} layer(s), ${positions} position(s)${when}.`,
    }),
  );
  const chips = el('div', { class: 'cw-chips' });
  if (data.handle) chips.append(el('span', { class: 'cw-chip', text: `handle ${data.handle}` }));
  if (data.record_id) chips.append(el('span', { class: 'cw-chip', text: data.record_id }));
  if (data.source) chips.append(el('span', { class: 'cw-chip', text: `from ${data.source}` }));
  const values = data.values && typeof data.values === 'object' ? data.values : null;
  if (values) {
    const keys = Object.keys(values);
    if (keys.length) {
      region.append(el('h3', { text: 'Readout' }));
      const list = el('dl', { class: 'cw-kv' });
      for (const key of keys) {
        const value = values[key];
        const text = typeof value === 'object' && value !== null ? JSON.stringify(value) : String(value);
        list.append(el('dt', { text: key }), el('dd', { text: text }));
      }
      region.append(list);
    }
  }
  if (chips.childElementCount || (data.record && data.record.content)) {
    const details = el('details', { class: 'cw-details' });
    details.append(el('summary', { text: 'Identifiers' }));
    if (chips.childElementCount) details.append(chips);
    if (data.record && data.record.content) {
      details.append(el('p', { class: 'cw-note', text: data.record.content }));
    }
    region.append(details);
  }
}

function renderMemoryRegion(region, data) {
  if (!data || !data.found) {
    region.append(
      el('p', {
        class: 'cw-note',
        text: (data && data.line) || 'This answer used no memory.',
      }),
    );
    return;
  }
  const records = Array.isArray(data.records) ? data.records : [];
  const evidence = Array.isArray(data.evidence) ? data.evidence : [];
  const bits = [];
  if (records.length) bits.push(`${records.length} record${records.length === 1 ? '' : 's'}`);
  if (evidence.length) {
    bits.push(`${evidence.length} evidence item${evidence.length === 1 ? '' : 's'}`);
  }
  if (isNum(data.tokens)) bits.push(`${data.tokens} tokens`);
  region.append(
    el('p', {
      class: 'cw-note',
      text: bits.length
        ? `This answer used ${bits.join(', ')}.`
        : 'The store holds no record text for this answer.',
    }),
  );

  const chips = el('div', { class: 'cw-chips' });
  if (data.pack_id) chips.append(el('span', { class: 'cw-chip', text: `pack ${data.pack_id}` }));
  if (isNum(data.items)) chips.append(el('span', { class: 'cw-chip', text: `${data.items} items` }));
  if (data.budget) chips.append(el('span', { class: 'cw-chip', text: `budget ${data.budget}` }));
  if (isNum(data.confidence)) {
    chips.append(el('span', { class: 'cw-chip', text: `confidence ${Number(data.confidence).toFixed(2)}` }));
  }
  if (data.source) chips.append(el('span', { class: 'cw-chip', text: `from ${data.source}` }));
  if (chips.childElementCount) {
    const details = el('details', { class: 'cw-details' });
    details.append(el('summary', { text: 'Pack' }), chips);
    region.append(details);
  }

  if (records.length) {
    region.append(el('h3', { text: 'Records used' }));
    const list = el('ul', { class: 'cw-records' });
    for (const record of records) {
      const item = el('li', { class: 'cw-record' });
      item.append(
        el('div', {
          class: 'cw-record-id',
          text: `${record.id || 'record'}${record.kind ? ` · ${record.kind}` : ''}`,
        }),
      );
      item.append(el('p', { class: 'cw-record-text', text: record.content || '' }));
      list.append(item);
    }
    region.append(list);
  }

  if (evidence.length) {
    region.append(el('h3', { text: `Evidence the server sent (${evidence.length})` }));
    const list = el('ul', { class: 'cw-records' });
    for (const item of evidence.slice(0, 24)) {
      const row = el('li', { class: 'cw-record' });
      row.append(el('p', { class: 'cw-record-text', text: String(item.quote || item.summary || '') }));
      const meta = el('div', { class: 'cw-record-id' });
      const line = [];
      if (item.record_id) line.push(item.record_id);
      if (item.kind) line.push(item.kind);
      if (isNum(item.confidence)) line.push(`confidence ${Number(item.confidence).toFixed(2)}`);
      if (Array.isArray(item.channels) && item.channels.length) line.push(item.channels.join(', '));
      meta.textContent = line.join(' · ');
      row.append(meta);
      list.append(row);
    }
    region.append(list);
  }

  const pack = data.pack || null;
  if (pack && pack.rendered) {
    const details = el('details', { class: 'cw-details' });
    details.append(el('summary', { text: 'Evidence pack text' }));
    details.append(el('pre', { class: 'cw-record-text', text: pack.rendered }));
    region.append(details);
  }
}

function renderGraphRegion(region, data) {
  if (!data || !data.found) {
    region.append(
      el('p', {
        class: 'cw-note',
        text: (data && data.line) || 'The graph returned nothing for this turn.',
      }),
    );
    return;
  }
  const counts = data.counts || {};
  region.append(
    el('p', {
      class: 'cw-note',
      text:
        `The graph returned ${counts.items || 0} item(s) for this turn: ` +
        `${counts.nodes || 0} node(s) and ${counts.edges || 0} edge(s) between them.`,
    }),
  );
  const items = Array.isArray(data.items) ? data.items : [];
  if (items.length) {
    region.append(el('h3', { text: 'What it returned' }));
    const list = el('ul', { class: 'cw-records' });
    for (const item of items.slice(0, 24)) {
      const row = el('li', { class: 'cw-record' });
      row.append(el('p', { class: 'cw-record-text', text: String(item.quote || '') }));
      const meta = el('div', { class: 'cw-record-id' });
      const line = [];
      if (item.record_id) line.push(item.record_id);
      if (isNum(item.confidence)) line.push(`confidence ${Number(item.confidence).toFixed(2)}`);
      if (Array.isArray(item.channels) && item.channels.length) line.push(item.channels.join(', '));
      meta.textContent = line.join(' · ');
      row.append(meta);
      list.append(row);
    }
    region.append(list);
  }
  const nodes = Array.isArray(data.nodes) ? data.nodes : [];
  if (nodes.length) {
    region.append(el('h3', { text: `Nodes (${nodes.length})` }));
    const list = el('ul', { class: 'cw-records' });
    for (const node of nodes.slice(0, 24)) {
      const row = el('li', { class: 'cw-record' });
      row.append(el('div', { class: 'cw-record-id', text: `${node.name || node.id}${node.type ? ` · ${node.type}` : ''}` }));
      if (node.id) row.append(el('p', { class: 'cw-note', text: node.id }));
      list.append(row);
    }
    region.append(list);
  }
  const edges = Array.isArray(data.edges) ? data.edges : [];
  if (edges.length) {
    region.append(el('h3', { text: `Edges (${edges.length})` }));
    const list = el('ul', { class: 'cw-records' });
    for (const edge of edges.slice(0, 24)) {
      const row = el('li', { class: 'cw-record' });
      row.append(
        el('p', {
          class: 'cw-record-text',
          text: `${edge.src || '?'} —${edge.relation || 'related to'}→ ${edge.dst || '?'}`,
        }),
      );
      list.append(row);
    }
    region.append(list);
  }
  if (data.note) region.append(el('p', { class: 'cw-hint', text: data.note }));
}

function renderRagRegion(region, data) {
  if (!data || !data.found) {
    region.append(
      el('p', {
        class: 'cw-note',
        text: (data && data.line) || 'Graph RAG retrieved nothing for this turn.',
      }),
    );
    return;
  }
  const items = Array.isArray(data.items) ? data.items : [];
  const bits = [`${items.length} chunk${items.length === 1 ? '' : 's'}`];
  if (isNum(data.tokens)) bits.push(`${data.tokens} tokens`);
  if (data.budget) bits.push(`${data.budget} budget`);
  region.append(el('p', { class: 'cw-note', text: `Graph RAG retrieved ${bits.join(', ')}.` }));
  if (data.query) region.append(el('p', { class: 'cw-hint', text: `Query: ${data.query}` }));
  const channels = data.channels && typeof data.channels === 'object' ? data.channels : {};
  const keys = Object.keys(channels);
  if (keys.length) {
    const chips = el('div', { class: 'cw-chips' });
    for (const key of keys) chips.append(el('span', { class: 'cw-chip', text: `${key} ${channels[key]}` }));
    region.append(chips);
  }
  if (items.length) {
    region.append(el('h3', { text: 'Retrieved chunks' }));
    const list = el('ul', { class: 'cw-records' });
    for (const item of items.slice(0, 24)) {
      const row = el('li', { class: 'cw-record' });
      row.append(el('p', { class: 'cw-record-text', text: String(item.quote || '') }));
      const meta = el('div', { class: 'cw-record-id' });
      const line = [];
      if (item.record_id) line.push(item.record_id);
      if (item.kind) line.push(item.kind);
      if (Array.isArray(item.channels) && item.channels.length) line.push(item.channels.join(', '));
      if (isNum(item.confidence)) line.push(`confidence ${Number(item.confidence).toFixed(2)}`);
      meta.textContent = line.join(' · ');
      row.append(meta);
      list.append(row);
    }
    region.append(list);
  }
  if (data.pack_id || data.plan) {
    const details = el('details', { class: 'cw-details' });
    details.append(el('summary', { text: 'Trace' }));
    if (data.pack_id) details.append(el('p', { class: 'cw-note', text: `pack ${data.pack_id}` }));
    if (data.plan && Object.keys(data.plan).length) {
      details.append(el('pre', { class: 'cw-record-text', text: JSON.stringify(data.plan, null, 2) }));
    }
    region.append(details);
  }
  if (data.rendered) {
    const details = el('details', { class: 'cw-details' });
    details.append(el('summary', { text: 'Evidence pack text' }));
    details.append(el('pre', { class: 'cw-record-text', text: data.rendered }));
    region.append(details);
  }
}

function chatToolCallsNode(calls) {
  const box = el('div', { class: 'cw-tool-calls' });
  calls.forEach((call) => {
    if (!call || !call.name) return;
    const args = JSON.stringify(call.arguments || {});
    box.append(el('div', { class: 'cw-tool-call', text: `Tool call: ${call.name}(${args})` }));
  });
  return box;
}

function chatAnswerNode(message, index) {
  const wrap = el('div', { class: 'cw-msg cw-msg-assistant' });
  const content = el('div', { class: 'cw-content' });
  renderAnswerText(content, message.content || '');
  wrap.append(content);
  if (Array.isArray(message.tool_calls) && message.tool_calls.length) {
    wrap.append(chatToolCallsNode(message.tool_calls));
  }
  const meta = el('div', { class: 'cw-meta' });
  renderChatMeta(meta, message);
  wrap.append(meta);
  if (message.content) wrap.append(chatPanels(index, message));
  return wrap;
}

function chatMessageNode(message, index) {
  if (message.role === 'user') {
    return el(
      'div',
      { class: 'cw-msg cw-msg-user' },
      el('div', { class: 'cw-bubble', text: message.content || '' }),
    );
  }
  return chatAnswerNode(message, index);
}

function renderChatTranscript() {
  const box = $('#chat-transcript');
  if (!box) return;
  const conv = S.chat.conversation;
  const messages = conv ? conv.messages : [];
  clear(box);
  const thread = el('div', { class: 'cw-thread' });
  if (!messages.length) {
    const server = S.chat.server;
    thread.append(
      el(
        'div',
        { class: 'cw-empty' },
        el('h3', { text: 'What do you want to ask?' }),
        el('p', {
          text: `${server && server.model_name ? server.model_name : 'The local model'} answers from this computer. The answer streams in, and each answer has J-Space and Memory panels under it.`,
        }),
      ),
    );
  } else {
    messages.forEach((message, index) => {
      thread.append(chatMessageNode(message, index));
    });
  }
  box.append(thread);
  box.scrollTop = box.scrollHeight;
  chatUpdateMeta();
}

function newChat() {
  if (S.chat.streaming) {
    toast('Stop the current answer first.', 'warn');
    return;
  }
  S.chat.conversation = {
    id: null,
    title: 'New chat',
    messages: [],
    // A new chat keeps the model that was picked for it.
    model: S.chat.pickedModel || null,
  };
  S.chat.turnCache = new Map();
  chatError('');
  renderChatTranscript();
  renderChatList();
  renderChatModelPicker();
  chatModelWarn();
  // A new chat has no id yet, so the route drops back to the plain view.
  if (location.hash !== '#chat') location.hash = 'chat';
  const input = $('#chat-input');
  if (input) input.focus();
}

async function openChat(id, { fromRoute = false } = {}) {
  if (S.chat.streaming) {
    toast('Stop the current answer first.', 'warn');
    return;
  }
  try {
    const data = await api(`/chat/conversations/${encodeURIComponent(id)}`);
    S.chat.conversation = {
      id: data.id || id,
      title: data.title || 'Untitled',
      messages: Array.isArray(data.messages) ? data.messages : [],
      // The model this conversation used, so a reload can say who answered.
      model: data.model || null,
    };
    S.chat.pickedModel = S.chat.conversation.model;
    S.chat.turnCache = new Map();
    chatError('');
    renderChatModelPicker();
    chatModelWarn();
    renderChatTranscript();
    renderChatList();
    const body = $('#chat-layout');
    if (body && body.classList.contains('cw-side-open')) body.classList.remove('cw-side-open');
    // The conversation lives in the URL, so a refresh keeps it. A route that
    // already carries this id is left alone, which stops a loop.
    const hash = `#chat/${encodeURIComponent(S.chat.conversation.id || id)}`;
    if (!fromRoute && location.hash !== hash) location.hash = hash;
  } catch (err) {
    chatError(`Could not open that chat: ${err.message}`);
    if (fromRoute) toast('That chat is not here. Pick one from the list.', 'bad');
  }
}

function chatTitleFrom(text) {
  const line = String(text || '').replace(/\s+/g, ' ').trim();
  if (!line) return 'New chat';
  return line.length > 50 ? `${line.slice(0, 50).trimEnd()}…` : line;
}

async function saveChatConversation() {
  const conv = S.chat.conversation;
  if (!conv || !conv.messages.length) return;
  const messages = conv.messages.filter((m) => m.role === 'user' || m.content);
  try {
    const model = conv.model || S.chat.pickedModel || null;
    if (!conv.id) {
      const created = await api('/chat/conversations', {
        method: 'POST',
        body: { title: conv.title, model },
      });
      conv.id = created.id;
    }
    const saved = await api(`/chat/conversations/${encodeURIComponent(conv.id)}`, {
      method: 'PUT',
      body: { title: conv.title, messages, model },
    });
    if (saved && saved.title) conv.title = saved.title;
    chatUpdateMeta();
    const data = await api('/chat/state');
    S.chat.conversations = Array.isArray(data.conversations) ? data.conversations : [];
    if (data.server) S.chat.server = data.server;
    renderChatList();
  } catch (err) {
    chatError(`Could not save this chat: ${err.message}`);
  }
}

async function renameChat() {
  const conv = S.chat.conversation;
  if (!conv || !conv.id) return;
  const next = window.prompt('New title', conv.title || '');
  if (next === null) return;
  const title = String(next).replace(/\s+/g, ' ').trim().slice(0, 120);
  if (!title || title === conv.title) return;
  conv.title = title;
  chatUpdateMeta();
  await saveChatConversation();
  toast('Renamed.', 'ok');
}

async function deleteChat() {
  const conv = S.chat.conversation;
  if (!conv || !conv.id) return;
  const ok = await confirmDialog({
    title: 'Delete this chat?',
    body: `“${conv.title || 'Untitled'}” is removed from data/chat/. This cannot be undone.`,
    confirmLabel: 'Delete',
  });
  if (!ok) return;
  try {
    await api(`/chat/conversations/${encodeURIComponent(conv.id)}`, { method: 'DELETE' });
    newChat();
    await loadChatState();
    toast('Chat deleted.', 'ok');
  } catch (err) {
    chatError(`Could not delete that chat: ${err.message}`);
  }
}

/* --------------------------------------------------------------- streaming */

function appendChatText(answer, piece) {
  if (!piece) return;
  answer.content += piece;
  const live = S.chat.live;
  if (!live || live.answer !== answer || !live.textNode) return;
  const box = $('#chat-transcript');
  const pinned = box ? box.scrollHeight - box.scrollTop - box.clientHeight < 60 : true;
  paintStreamingText(live.textNode, answer.content);
  live.textNode.classList.add('cw-cursor');
  if (pinned && box) box.scrollTop = box.scrollHeight;
}

// Keep the same paragraph shape while streaming that the finished answer gets,
// so the text does not reflow when the stream ends.
function paintStreamingText(node, text) {
  const blocks = String(text || '').split(/\n{2,}/);
  for (let i = 0; i < blocks.length; i += 1) {
    const body = blocks[i].replace(/^\n+|\n+$/g, '');
    const existing = node.children[i];
    if (existing) {
      if (existing.textContent !== body) existing.textContent = body;
    } else {
      node.append(el('p', { text: body }));
    }
  }
  while (node.children.length > blocks.length) node.lastElementChild.remove();
}

function handleChatFrame(frame, answer) {
  const dataLines = frame.split('\n').filter((line) => line.startsWith('data:'));
  if (!dataLines.length) return false;
  const text = dataLines
    .map((line) => line.slice(5).trimStart())
    .join('\n')
    .trim();
  if (!text) return false;
  if (text === '[DONE]') return true;
  let payload = null;
  try {
    payload = JSON.parse(text);
  } catch {
    return false;
  }
  if (!payload || typeof payload !== 'object') return false;
  if (payload.error) {
    answer.error = payload.error.message || 'the server sent an error';
    return false;
  }
  if (payload.model && !answer.model) answer.model = payload.model;
  const choice = Array.isArray(payload.choices) ? payload.choices[0] : null;
  if (choice && choice.delta && typeof choice.delta.content === 'string') {
    appendChatText(answer, choice.delta.content);
  }
  if (choice && choice.finish_reason) answer.finish_reason = choice.finish_reason;
  if (payload.timings) answer.timings = payload.timings;
  if (payload.usage) answer.usage = payload.usage;
  if (payload.memory !== undefined) answer.memory = payload.memory;
  if (payload.jspace !== undefined) answer.jspace = payload.jspace;
  if (payload.tool_calls !== undefined) answer.tool_calls = payload.tool_calls;
  const live = S.chat.live;
  if (live && live.answer === answer && live.metaNode) renderChatMeta(live.metaNode, answer);
  return false;
}

async function sendChat(event) {
  if (event && event.preventDefault) event.preventDefault();
  if (S.chat.streaming) return;
  const input = $('#chat-input');
  const text = input ? input.value.trim() : '';
  if (!text) return;
  const server = S.chat.server;
  if (!server || !server.running) {
    chatError('No inference server is running. Start one on the Server page.');
    return;
  }
  if (chatModelMismatch()) {
    // The chosen model is not the one on the port: say so before a request.
    chatModelWarn();
    return;
  }
  const settings = chatSettingsFromForm();
  if (!S.chat.conversation) S.chat.conversation = { id: null, title: 'New chat', messages: [] };
  const conv = S.chat.conversation;
  if (!conv.messages.length) conv.title = chatTitleFrom(text);

  const userMessage = { role: 'user', content: text, created_at: new Date().toISOString() };
  const answer = {
    role: 'assistant',
    content: '',
    memory: null,
    jspace: null,
    timings: null,
    usage: null,
    model: server.model || null,
    finish_reason: null,
    stopped: false,
    created_at: new Date().toISOString(),
  };
  conv.messages.push(userMessage, answer);
  input.value = '';
  chatAutosize();
  chatError('');
  renderChatTranscript();

  const box = $('#chat-transcript');
  const nodes = box ? box.querySelectorAll('.cw-msg-assistant') : [];
  const node = nodes.length ? nodes[nodes.length - 1] : null;
  S.chat.live = node ? { answer, textNode: $('.cw-content', node), metaNode: $('.cw-meta', node) } : null;

  const controller = new AbortController();
  S.chat.streaming = controller;
  chatSetBusy(true);

  const body = {
    messages: conv.messages
      .filter((m) => m.role === 'user' || (m.role === 'assistant' && m.content))
      .map((m) => ({ role: m.role, content: m.content })),
    model: conv.model || S.chat.pickedModel || null,
    system: settings.system || '',
    temperature: settings.temperature,
    max_tokens: settings.max_tokens,
    use_memory: Boolean(settings.use_memory && server.memory),
    // One demo tool, so the schema reaches the model and a call can come back.
    tools: Boolean(settings.tools),
    // The turn is written back to memory and the graph under this id, and
    // J-Space is logged for it, so the four panels have a real record.
    session_id: conv.id || null,
    remember: true,
  };

  let failure = null;
  try {
    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-TrainWebsite': '1' },
      body: JSON.stringify(body),
      signal: controller.signal,
      cache: 'no-store',
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status}`;
      try {
        const payload = await res.json();
        if (payload && typeof payload.detail === 'string') detail = payload.detail;
        else if (payload && payload.error && payload.error.message) detail = payload.error.message;
      } catch {
        /* not JSON */
      }
      throw new Error(detail);
    }
    if (!res.body) throw new Error('the console sent no stream');
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finished = false;
    while (!finished) {
      const chunk = await reader.read();
      if (chunk.done) break;
      buffer += decoder.decode(chunk.value, { stream: true });
      let cut = buffer.indexOf('\n\n');
      while (cut >= 0) {
        const frame = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        if (handleChatFrame(frame, answer)) {
          finished = true;
          buffer = '';
          break;
        }
        cut = buffer.indexOf('\n\n');
      }
    }
    if (finished) {
      try {
        await reader.cancel();
      } catch {
        /* the body is already closed */
      }
    }
  } catch (err) {
    if (err && err.name === 'AbortError') answer.stopped = true;
    else failure = err;
  } finally {
    S.chat.streaming = null;
    chatSetBusy(false);
    S.chat.live = null;
    const idx = conv.messages.indexOf(answer);
    if (idx >= 0) conv.messages[idx] = answer;
    renderChatTranscript();
    if (failure) chatError(`The answer stopped: ${failure.message}`);
    else if (answer.error) chatError(answer.error);
    await saveChatConversation();
  }
}

function stopChat() {
  const controller = S.chat.streaming;
  if (!controller) return;
  controller.abort();
}

/* ----------------------------------------------------------------- project */

/* The Project panel: the graph the store holds, grouped by type, with a name
 * search, a node detail and a Graph RAG preview.
 *
 * The store keeps ONE graph, so the panel says that in one line instead of
 * pretending each project has its own. Nothing here writes: the graph route
 * reads a snapshot, the node route reads the same snapshot, and the RAG trace
 * runs on a throwaway copy of the store.
 */

const PROJECT_NODE_LIMIT = 120;
const PROJECT_LINK_LIMIT = 40;

function projectState() {
  if (!S.chat.project) S.chat.project = { data: null, query: '', open: null };
  return S.chat.project;
}

async function loadProject(force) {
  const body = $('#cw-project-body');
  if (!body) return;
  if (body.dataset.loaded === '1' && !force) return;
  const state = projectState();
  clear(body);
  body.append(el('p', { class: 'cw-loading', text: 'Loading the graph from the store…' }));
  try {
    const data = await api('/chat/graph?project_id=default');
    state.data = data;
    clear(body);
    body.append(projectHeader(data), projectNodesCard(), projectDetailCard(), projectRagCard());
    body.dataset.loaded = '1';
    renderProjectNodes();
  } catch (err) {
    clear(body);
    body.append(el('p', { class: 'cw-note', text: `Could not read the graph: ${err.message}` }));
  }
}

function projectHeader(data) {
  const card = el('div', { class: 'cw-card cw-proj-head' });
  card.append(el('h3', { text: 'Graph knowledge' }));
  card.append(
    el('p', {
      class: 'cw-note',
      text: data.line || 'The graph is shared by every project today.',
    }),
  );
  const counts = data.counts || {};
  const chips = el('div', { class: 'cw-chips' });
  if (isNum(counts.nodes)) chips.append(el('span', { class: 'cw-chip', text: `${counts.nodes} nodes` }));
  if (isNum(counts.edges)) chips.append(el('span', { class: 'cw-chip', text: `${counts.edges} edges` }));
  const types = (data.meta && data.meta.types) || [];
  if (types.length) chips.append(el('span', { class: 'cw-chip', text: `${types.length} types` }));
  card.append(chips);
  if (data.meta && data.meta.truncated) {
    card.append(
      el('p', {
        class: 'cw-note',
        text: 'The store holds more than this panel shows: the list stops at the first 200 nodes.',
      }),
    );
  }
  return card;
}

function projectNodesCard() {
  const card = el('div', { class: 'cw-card cw-proj-nodes' });
  card.append(el('h3', { text: 'Nodes' }));
  const search = el('input', {
    class: 'cw-proj-search',
    id: 'cw-proj-search',
    type: 'search',
    placeholder: 'Search a node by name',
    maxlength: '200',
  });
  search.setAttribute('aria-label', 'Search a node by name');
  search.addEventListener('input', () => {
    projectState().query = search.value.trim().toLowerCase();
    renderProjectNodes();
  });
  card.append(search);
  card.append(el('div', { class: 'cw-proj-groups', id: 'cw-proj-groups' }));
  card.append(el('p', { class: 'cw-note', id: 'cw-proj-count' }));
  return card;
}

function renderProjectNodes() {
  const state = projectState();
  const box = $('#cw-proj-groups');
  const count = $('#cw-proj-count');
  if (!box) return;
  const data = state.data || {};
  const nodes = Array.isArray(data.nodes) ? data.nodes : [];
  clear(box);
  if (!nodes.length) {
    box.append(
      el('p', {
        class: 'cw-note',
        text: 'This project has no graph data yet. The store holds no nodes, so there is nothing to draw.',
      }),
    );
    if (count) count.textContent = '';
    return;
  }
  const query = state.query || '';
  const matched = query
    ? nodes.filter((node) => String(node.name || node.id || '').toLowerCase().includes(query))
    : nodes;
  if (!matched.length) {
    box.append(
      el('p', {
        class: 'cw-note',
        text: `No node name holds “${query}”. ${nodes.length} nodes are loaded.`,
      }),
    );
    if (count) count.textContent = '';
    return;
  }
  const groups = new Map();
  for (const node of matched) {
    const type = node.type || 'other';
    if (!groups.has(type)) groups.set(type, []);
    groups.get(type).push(node);
  }
  const order = [...groups.entries()].sort(
    (left, right) => right[1].length - left[1].length || left[0].localeCompare(right[0]),
  );
  let shown = 0;
  for (const [type, items] of order) {
    if (shown >= PROJECT_NODE_LIMIT) break;
    const group = el('section', { class: 'cw-proj-group' });
    const head = el('div', { class: 'cw-proj-grouphead' });
    head.append(
      el('span', { class: 'cw-proj-type', text: type }),
      el('span', { class: 'cw-proj-total', text: String(items.length) }),
    );
    group.append(head);
    const list = el('ul', { class: 'cw-proj-list' });
    for (const node of items) {
      if (shown >= PROJECT_NODE_LIMIT) break;
      shown += 1;
      const button = el('button', { class: 'cw-proj-node', type: 'button' });
      button.title = node.id || '';
      button.append(el('span', { class: 'cw-proj-name', text: node.name || node.id }));
      if (isNum(node.degree)) {
        const links = node.degree === 1 ? '1 link' : `${node.degree} links`;
        button.append(el('span', { class: 'cw-proj-deg', text: links }));
      }
      button.addEventListener('click', () => void openProjectNode(node));
      list.append(el('li', {}, button));
    }
    group.append(list);
    box.append(group);
  }
  if (count) {
    count.textContent = query
      ? `${shown} of ${matched.length} matching nodes shown, from ${nodes.length} loaded.`
      : `${shown} of ${nodes.length} nodes shown, grouped by type.`;
  }
}

function projectDetailCard() {
  const card = el('div', { class: 'cw-card cw-proj-detail', id: 'cw-proj-detail', hidden: true });
  const head = el('div', { class: 'cw-proj-detailhead' });
  head.append(el('h3', { id: 'cw-proj-detail-title', text: 'Node' }));
  const close = el('button', { class: 'cw-icon-btn', type: 'button', text: '✕' });
  close.setAttribute('aria-label', 'Close the node');
  close.addEventListener('click', closeProjectNode);
  head.append(close);
  card.append(head, el('div', { id: 'cw-proj-detail-body' }));
  return card;
}

function projectFacts(node) {
  const facts = el('dl', { class: 'cw-proj-facts' });
  const rows = [
    ['type', node.type || '—'],
    ['confidence', isNum(node.confidence) ? node.confidence.toFixed(2) : '—'],
    ['links', isNum(node.degree) ? String(node.degree) : '—'],
    ['id', node.id || '—'],
  ];
  for (const [key, value] of rows) {
    facts.append(el('dt', { text: key }), el('dd', { text: value }));
  }
  return facts;
}

function localLinks(nodeId) {
  const data = projectState().data || {};
  const nodes = Array.isArray(data.nodes) ? data.nodes : [];
  const names = new Map(nodes.map((node) => [node.id, node.name || node.id]));
  const links = [];
  for (const edge of Array.isArray(data.edges) ? data.edges : []) {
    if (edge.src !== nodeId && edge.dst !== nodeId) continue;
    const out = edge.src === nodeId;
    const other = out ? edge.dst : edge.src;
    links.push({
      direction: out ? 'out' : 'in',
      relation: edge.relation,
      node_id: other,
      name: names.get(other) || other,
    });
  }
  return links;
}

async function openProjectNode(node) {
  const card = $('#cw-proj-detail');
  const body = $('#cw-proj-detail-body');
  const title = $('#cw-proj-detail-title');
  if (!card || !body) return;
  projectState().open = node.id;
  card.hidden = false;
  if (title) title.textContent = node.name || node.id;
  clear(body);
  body.append(projectFacts(node), el('p', { class: 'cw-note', text: 'Reading the links…' }));
  let detail = null;
  try {
    detail = await api(`/internals/graph/node/${encodeURIComponent(node.id)}`);
  } catch {
    detail = null;
  }
  if (projectState().open !== node.id) return;
  clear(body);
  body.append(projectFacts(node));
  const links = detail && Array.isArray(detail.neighbours) ? detail.neighbours : localLinks(node.id);
  if (!links.length) {
    body.append(el('p', { class: 'cw-note', text: 'This node has no links in the graph.' }));
  } else {
    const list = el('ul', { class: 'cw-proj-links' });
    for (const link of links.slice(0, PROJECT_LINK_LIMIT)) {
      const row = el('li', { class: 'cw-proj-link' });
      row.append(
        el('span', { class: 'cw-proj-dir', text: link.direction === 'out' ? '→' : '←' }),
        el('span', { class: 'cw-proj-rel', text: link.relation || 'related' }),
        el('span', { class: 'cw-proj-other', text: link.name || link.node_id }),
      );
      list.append(row);
    }
    body.append(list);
    if (links.length > PROJECT_LINK_LIMIT) {
      body.append(
        el('p', {
          class: 'cw-note',
          text: `Showing ${PROJECT_LINK_LIMIT} of ${links.length} links.`,
        }),
      );
    }
  }
  const records = detail && Array.isArray(detail.records) ? detail.records : [];
  if (records.length) {
    body.append(
      el('p', {
        class: 'cw-note',
        text: `${records.length} memory record${records.length === 1 ? '' : 's'} back this node.`,
      }),
    );
  }
  if (!detail) {
    body.append(
      el('p', {
        class: 'cw-note',
        text: 'The node detail could not be read; these links come from the graph list.',
      }),
    );
  }
}

function closeProjectNode() {
  const card = $('#cw-proj-detail');
  if (card) card.hidden = true;
  projectState().open = null;
}

function projectRagCard() {
  const card = el('div', { class: 'cw-card cw-proj-rag' });
  card.append(el('h3', { text: 'Graph RAG' }));
  card.append(
    el('p', {
      class: 'cw-note',
      text: 'What a question would pull back from this graph before it answers. The trace runs on a copy of the store and writes nothing.',
    }),
  );
  const row = el('div', { class: 'cw-proj-ask' });
  const input = el('input', {
    class: 'cw-proj-search',
    id: 'cw-rag-q',
    type: 'search',
    placeholder: 'Ask a question',
    maxlength: '2000',
  });
  input.setAttribute('aria-label', 'Question for the Graph RAG preview');
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter') {
      event.preventDefault();
      void runProjectRag();
    }
  });
  const go = el('button', { class: 'cw-btn', id: 'cw-rag-go', type: 'button', text: 'Preview' });
  go.addEventListener('click', () => void runProjectRag());
  row.append(input, go);
  card.append(row);
  const error = el('p', { class: 'cw-proj-error', id: 'cw-rag-error', hidden: true });
  error.setAttribute('role', 'alert');
  card.append(error);
  const table = el('table', { class: 'cw-proj-table' });
  const head = el('tr');
  for (const label of ['Step', 'What', 'Detail']) head.append(el('th', { text: label }));
  table.append(el('thead', {}, head), el('tbody', { id: 'cw-rag-rows' }));
  card.append(table);
  card.append(el('p', { class: 'cw-note', id: 'cw-rag-sum', text: 'No preview yet.' }));
  return card;
}

function projectScore(value) {
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(2) : '—';
}

function projectRagRow(step, what, detail) {
  const row = el('tr');
  row.append(
    el('td', { class: 'cw-proj-step', text: step }),
    el('td', { text: what }),
    el('td', { class: 'cw-proj-detail-cell', text: detail }),
  );
  return row;
}

function renderProjectRag(payload) {
  const rows = $('#cw-rag-rows');
  const sum = $('#cw-rag-sum');
  if (!rows) return;
  clear(rows);
  const seeds = (Array.isArray(payload.seeds) ? payload.seeds : []).filter((seed) => seed.used);
  for (const seed of seeds.slice(0, 5)) {
    const excerpt = String(seed.excerpt || '');
    const short = excerpt.length > 90 ? `${excerpt.slice(0, 90)}…` : excerpt;
    const row = projectRagRow(`seed ${seed.position}`, seed.kind || 'record', `score ${projectScore(seed.score)} · ${short}`);
    row.title = excerpt;
    rows.append(row);
  }
  const walk = payload.walk || {};
  const items = Array.isArray(walk.graph_items) ? walk.graph_items : [];
  for (const item of items.slice(0, 8)) {
    const what =
      item.kind === 'edge'
        ? `${item.relation || 'edge'}: ${item.src_name || item.src || '?'} → ${item.dst_name || item.dst || '?'}`
        : `node: ${item.node_id || item.item_id || '?'}`;
    const hop = item.hop === null || item.hop === undefined ? 'walk' : `hop ${item.hop}`;
    rows.append(projectRagRow(hop, what, projectScore(item.confidence)));
  }
  const pack = payload.pack || {};
  rows.append(
    projectRagRow(
      'pack',
      `${pack.items || 0} items, ${pack.graph_items || 0} from the graph`,
      `${pack.tokens || 0} of ${pack.max_tokens || 0} tokens · confidence ${Math.round(
        (Number(pack.confidence) || 0) * 100,
      )}%`,
    ),
  );
  if (!rows.children.length) rows.append(projectRagRow('—', 'nothing', 'the store returned no seeds'));
  if (sum) {
    const timings = payload.timings_ms || {};
    const warnings = Array.isArray(payload.warnings) ? payload.warnings : [];
    const line = `${payload.query || ''} · ${payload.budget || 'standard'} budget · ${
      timings.retrieve || 0
    } ms. Nothing was written.`;
    sum.textContent = warnings.length ? `${line} ${warnings[0]}` : line;
  }
}

async function runProjectRag() {
  const input = $('#cw-rag-q');
  const query = (input && input.value.trim()) || '';
  const error = $('#cw-rag-error');
  const rows = $('#cw-rag-rows');
  const sum = $('#cw-rag-sum');
  const go = $('#cw-rag-go');
  if (error) {
    error.hidden = true;
    error.textContent = '';
  }
  if (!query) {
    if (error) {
      error.hidden = false;
      error.textContent = 'Type a question first.';
    }
    return;
  }
  if (go) go.disabled = true;
  if (sum) sum.textContent = 'Running the retrieve…';
  try {
    const payload = await api('/internals/rag/trace', { method: 'POST', body: { query } });
    renderProjectRag(payload);
  } catch (err) {
    if (rows) clear(rows);
    if (sum) sum.textContent = 'No preview. Nothing was written.';
    if (error) {
      error.hidden = false;
      error.textContent = `The preview failed: ${err.message}`;
    }
  } finally {
    if (go) go.disabled = false;
  }
}

function setProjectOpen(open) {
  const panel = $('#cw-project');
  const button = $('#cw-project-toggle');
  const body = $('#chat-layout');
  if (!panel || !button) return;
  panel.hidden = !open;
  button.setAttribute('aria-expanded', open ? 'true' : 'false');
  if (body) body.classList.toggle('cw-project-open', open);
  if (open) void loadProject(false);
}

function bindChat() {
  S.chat.settings = chatSettingsLoad();
  S.chat.turnCache = S.chat.turnCache || new Map();
  syncChatSettingsForm();
  bindTheme();
  const form = $('#chat-form');
  if (form) form.addEventListener('submit', sendChat);
  const input = $('#chat-input');
  if (input) {
    input.addEventListener('keydown', (event) => {
      if (event.key === 'Enter' && !event.shiftKey) {
        event.preventDefault();
        void sendChat();
      }
    });
    input.addEventListener('input', () => {
      chatError('');
      chatAutosize();
      chatSetBusy(false);
    });
    chatAutosize();
  }
  chatSetBusy(false);
  if ($('#chat-stop')) $('#chat-stop').addEventListener('click', stopChat);
  if ($('#chat-new')) $('#chat-new').addEventListener('click', newChat);
  if ($('#cw-model-btn')) {
    $('#cw-model-btn').addEventListener('click', () => {
      const menu = $('#cw-model-menu');
      setChatModelMenu(Boolean(menu && menu.hidden));
    });
    // A click anywhere else, or Escape, closes the list.
    document.addEventListener('click', (event) => {
      if (!event.target.closest || !event.target.closest('.cw-model')) setChatModelMenu(false);
    });
    document.addEventListener('keydown', (event) => {
      if (event.key === 'Escape') setChatModelMenu(false);
    });
  }
  if ($('#chat-rename')) {
    $('#chat-rename').addEventListener('click', () => {
      void renameChat();
    });
  }
  if ($('#chat-delete')) {
    $('#chat-delete').addEventListener('click', () => {
      void deleteChat();
    });
  }
  const toggle = $('#chat-settings-toggle');
  if (toggle) {
    toggle.addEventListener('click', () => {
      const drawer = $('#chat-settings');
      setSettingsOpen(!drawer || drawer.hidden);
    });
  }
  if ($('#cw-settings-close')) {
    $('#cw-settings-close').addEventListener('click', () => setSettingsOpen(false));
  }
  const projectToggle = $('#cw-project-toggle');
  if (projectToggle) {
    projectToggle.addEventListener('click', () => {
      setProjectOpen(projectToggle.getAttribute('aria-expanded') !== 'true');
    });
  }
  if ($('#cw-project-close')) {
    $('#cw-project-close').addEventListener('click', () => setProjectOpen(false));
  }
  const sideToggle = $('#cw-side-toggle');
  if (sideToggle) {
    sideToggle.addEventListener('click', () => {
      const body = $('#chat-layout');
      if (!body) return;
      const open = body.classList.toggle('cw-side-open');
      sideToggle.setAttribute('aria-expanded', open ? 'true' : 'false');
    });
  }
  for (const id of ['#chat-system', '#chat-temp', '#chat-max']) {
    const node = $(id);
    if (node) {
      node.addEventListener('change', () => {
        chatSettingsFromForm();
      });
    }
  }
  const memNode = $('#chat-mem');
  if (memNode) {
    memNode.addEventListener('change', () => {
      chatSettingsFromForm();
    });
  }
  document.addEventListener('keydown', (event) => {
    if (event.key !== 'Escape') return;
    const drawer = $('#chat-settings');
    if (drawer && !drawer.hidden) {
      setSettingsOpen(false);
      const toggle = $('#chat-settings-toggle');
      if (toggle) toggle.focus();
      return;
    }
    const project = $('#cw-project');
    if (project && !project.hidden) {
      setProjectOpen(false);
      const toggle = $('#cw-project-toggle');
      if (toggle) toggle.focus();
    }
  });
  chatUpdateMeta();
}

/* ---------------- snapshots (piece C1b) ---------------- */

const SNAPSHOT_TARGET_NOTE = 'The token goal is not set. Put target_tokens in configs/training-target.json.';

function fmtCount(n) {
  const value = Number(n);
  if (!Number.isFinite(value)) return '—';
  return value.toLocaleString('en-US');
}

function fmtWhen(value) {
  if (!value) return '—';
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

async function loadSnapshots() {
  const error = $('#sn-error');
  if (error) error.hidden = true;
  const refresh = $('#sn-refresh');
  if (refresh) refresh.disabled = true;
  try {
    S.snapshots = await api('/snapshots');
    renderSnapshots();
  } catch (err) {
    if (error) {
      error.hidden = false;
      error.textContent = `Could not read the snapshots: ${err.message}`;
    }
  } finally {
    if (refresh) refresh.disabled = false;
  }
}

function snapshotPercent(item) {
  if (item.percent === null || item.percent === undefined) return SNAPSHOT_TARGET_NOTE;
  return `${item.percent}% of the base model's family figure, not this checkpoint`;
}

function renderSnapshots() {
  const data = S.snapshots || {};
  const items = Array.isArray(data.items) ? data.items : [];
  const models = Array.isArray(data.models) ? data.models : [];
  const disk = data.disk || {};

  const diskBox = $('#sn-disk');
  if (diskBox) {
    clear(diskBox);
    diskBox.append(
      el('span', {}, 'Snapshots use ', el('strong', { text: disk.used || '0 B' })),
      el('span', {}, 'Free on that drive: ', el('strong', { text: disk.free || '—' }), ` of ${disk.total || '—'}`),
      el('span', {}, `${fmtCount(items.length)} snapshot${items.length === 1 ? '' : 's'}`),
    );
    if (data.low_warning) diskBox.append(el('p', { class: 'sn-warn', text: data.low_warning }));
  }

  const count = $('#sn-count');
  if (count) count.textContent = `${fmtCount(items.length)} snapshot${items.length === 1 ? '' : 's'}`;

  const list = $('#sn-list');
  if (list) {
    clear(list);
    if (!items.length) {
      list.append(
        el('p', {
          class: 'sn-empty',
          text: 'No snapshots yet. The first training run copies the weights here before it starts.',
        }),
      );
    }
    for (const item of items) list.append(snapshotRow(item));
  }

  const current = $('#sn-current');
  if (current) {
    clear(current);
    if (!models.length) {
      current.append(el('p', { class: 'sn-empty', text: 'No model folder found under exports/.' }));
    }
    for (const model of models) {
      const row = el('div', { class: 'sn-row-main' });
      // One number: base training plus our runs. The split stays in the
      // record and is not printed here.
      const seen = isNum(model.tokens_total)
        ? model.tokens_total
        : (isNum(model.own_tokens) ? model.own_tokens : 0);
      const seenText = `${fmtCompact(seen)} tokens seen`;
      row.append(
        el('div', { class: 'sn-model', text: `${model.name} · ${model.folder}` }),
        el('p', {
          class: 'sn-note',
          title: `${fmtCount(seen)} tokens: base training plus every run`,
          text: model.run_id
            ? `${seenText} · step ${fmtCount(model.step)} · from run ${model.run_id} · ${fmtWhen(model.date)}`
            : `${seenText} · no merged run yet${model.base ? ` · from ${model.base}` : ''}`,
        }),
      );
      if (model.percent !== null && model.percent !== undefined) {
        const bar = el('div', { class: 'sn-bar' }, el('i', { style: `width: ${Math.min(100, model.percent)}%` }));
        row.append(el('p', { class: 'sn-note', text: snapshotPercent(model) }), bar);
      }
      current.append(row);
    }
  }
}

function snapshotRow(item) {
  const row = el('div', { class: 'sn-row' });
  const main = el(
    'div',
    { class: 'sn-row-main' },
    el('div', { class: 'sn-model', text: item.name || item.model || item.id }),
    el('p', { class: 'sn-note', text: item.note || 'no note' }),
  );
  const when = el(
    'div',
    { class: 'sn-fact' },
    fmtWhen(item.created_at),
    el('span', { text: item.id }),
  );
  const tokens = el(
    'div',
    { class: 'sn-fact' },
    `${isNum(item.tokens_total) && item.tokens_total > 0 ? `${fmtCount(item.tokens_total)} tokens` : '—'} · ${item.size || '—'}`,
    el('span', {
      text: `${item.step ? `step ${fmtCount(item.step)} · ` : ''}${
        item.percent === null || item.percent === undefined
          ? 'token goal not set'
          : `${item.percent}% of the goal`
      }`,
    }),
  );
  const actions = el(
    'div',
    { class: 'sn-actions' },
    el('button', {
      class: 'sn-action',
      type: 'button',
      text: 'Roll back',
      onclick: () => void snapshotsRollback(item),
    }),
    el('button', {
      class: 'sn-action danger',
      type: 'button',
      text: 'Delete',
      onclick: () => void snapshotsDelete(item),
    }),
  );
  row.append(main, when, tokens, actions);
  return row;
}

async function snapshotsRollback(item) {
  const ok = await confirmDialog({
    title: 'Roll back these weights?',
    body: `The console first copies the current weights into a new snapshot, then puts ${item.id} back as the weights of ${item.folder}. The model name stays the same, and both snapshots stay on disk.`,
    confirmLabel: 'Roll back',
  });
  if (!ok) return;
  try {
    const result = await api(`/snapshots/${encodeURIComponent(item.id)}/rollback`, { method: 'POST' });
    toast(result.message || 'Rolled back.', 'ok', 7000);
  } catch (err) {
    toast(`Roll back failed: ${err.message}`, 'bad', 8000);
  }
  await loadSnapshots();
}

async function snapshotsDelete(item) {
  const ok = await confirmDialog({
    title: 'Delete this snapshot?',
    body: `${item.id} is removed from disk. Nothing else changes: the current weights and every other snapshot stay. This cannot be undone.`,
    confirmLabel: 'Delete',
  });
  if (!ok) return;
  try {
    const result = await api(`/snapshots/${encodeURIComponent(item.id)}`, { method: 'DELETE' });
    toast(result.message || 'Snapshot deleted.', 'ok', 5000);
  } catch (err) {
    toast(`Could not delete: ${err.message}`, 'bad', 8000);
  }
  await loadSnapshots();
}

function bindSnapshots() {
  const refresh = $('#sn-refresh');
  if (refresh) refresh.addEventListener('click', () => void loadSnapshots());
}

/* ---------------- init ---------------- */

function setBrandLine() {
  // The eyebrow used to print a parameter count and a context length that were
  // never measured on this checkpoint. It names the product instead.
  const eyebrow = document.querySelector('.topbar-title .eyebrow');
  if (eyebrow) eyebrow.textContent = 'BUBBA · LOCAL';
}

async function init() {
  setBrandLine();
  bindModal();
  bindNav();
  bindOverview();
  bindNewRun();
  bindDatasets();
  bindRuns();
  bindExport();
  bindDoctor();
  bindServer();
  bindChat();
  bindSnapshots();
  initChartHover();

  window.addEventListener('hashchange', applyRoute);
  window.addEventListener('resize', debounce(redrawCharts, 100));

  applyRoute();
  await Promise.allSettled([loadHealth(), loadGpu(), loadModels(), loadDatasetsForRun(), loadRuns()]);
  renderNewRun();
  renderOverview();
  startPolling();
  setTimeout(redrawCharts, 120);
}

document.addEventListener('DOMContentLoaded', init);
