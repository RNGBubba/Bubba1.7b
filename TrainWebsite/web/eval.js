/* The Eval page: fill both forms from the server, preview the command, run one
   job, poll its progress, and frame the EvalScope dashboard. */

const HEADERS = { 'Content-Type': 'application/json', 'x-trainwebsite': '1' };
const POLL_MS = 2000;

const $ = (id) => document.getElementById(id);
// The page ids say "es", the form kind says "evalscope": one mapping, used
// everywhere, so a panel can never write into the other panel's fields.
const prefixOf = (kind) => (kind === 'our' ? 'our' : 'es');

function formValues(form) {
  const data = {};
  for (const element of form.elements) {
    if (!element.name) continue;
    data[element.name] = element.value;
  }
  return data;
}

function fill(form, values) {
  for (const element of form.elements) {
    if (!element.name) continue;
    if (values[element.name] === undefined || values[element.name] === null) continue;
    element.value = String(values[element.name]);
  }
}

async function api(path, options = {}) {
  const response = await fetch(path, options);
  let body = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  if (!response.ok) {
    const detail = (body && body.detail) || `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return body;
}

function showOutputs(target, outputs) {
  target.innerHTML = '';
  if (!outputs) return;
  const folder = document.createElement('div');
  folder.className = 'file-row';
  folder.innerHTML = `<span class="file-name">folder</span><span class="file-path"></span>`;
  folder.querySelector('.file-path').textContent = outputs.folder || '';
  target.appendChild(folder);
  for (const name of outputs.files || []) {
    const row = document.createElement('div');
    row.className = 'file-row';
    row.innerHTML = `<span class="file-name">file</span><span class="file-path"></span>`;
    row.querySelector('.file-path').textContent = name;
    target.appendChild(row);
  }
}

function debounce(fn, ms) {
  let timer = null;
  return (...args) => {
    clearTimeout(timer);
    timer = setTimeout(() => fn(...args), ms);
  };
}

async function preview(kind) {
  const prefix = prefixOf(kind);
  const form = kind === 'our' ? $('our-form') : $('es-form');
  const body = { kind, ...formValues(form) };
  try {
    const plan = await api('/api/eval/preview', {
      method: 'POST',
      headers: HEADERS,
      body: JSON.stringify(body),
    });
    $(`${prefix}-command`).textContent = plan.command;
    showOutputs($(`${prefix}-outputs`), plan.outputs);
    $(`${prefix}-notes`).textContent = (plan.notes || []).join(' ');
  } catch (error) {
    $(`${prefix}-command`).textContent = `cannot build the command: ${error.message}`;
  }
}

const previewOur = debounce(() => preview('our'), 250);
const previewEs = debounce(() => preview('evalscope'), 250);

function renderScores(target, scores) {
  target.innerHTML = '';
  const names = Object.keys(scores || {});
  if (!names.length) {
    target.innerHTML = '<div class="empty small">No score yet.</div>';
    return;
  }
  for (const name of names) {
    const item = scores[name] || {};
    const row = document.createElement('div');
    row.className = 'row';
    const score = typeof item.score === 'number' ? `${(item.score * 100).toFixed(1)}%` : '—';
    row.innerHTML = '<span></span><b></b>';
    row.querySelector('span').textContent = item.pretty || name;
    row.querySelector('b').textContent = `${score} · ${item.correct ?? '—'}/${item.num ?? '—'}`;
    target.appendChild(row);
  }
}

function renderStatus(payload) {
  const job = payload.job || {};
  const prefix = job.kind === 'evalscope' ? 'es' : 'our';
  const state = payload.state || (payload.running ? 'running' : 'idle');
  $(`${prefix}-state`).textContent = state;
  const availability = payload.availability || {};
  if (availability.reason) $('card-line').textContent = availability.reason;

  if (prefix !== 'our') return;
  $('our-progress').hidden = false;
  const progress = payload.progress || {};
  const done = progress.done ?? 0;
  const total = progress.total ?? 0;
  const percent = total ? Math.round((100 * done) / total) : 0;
  $('our-bar').style.width = `${percent}%`;
  $('our-p-state').textContent = state;
  $('our-p-dataset').textContent = progress.dataset || '—';
  $('our-p-rows').textContent = total ? `${done} / ${total}` : '—';
  $('our-p-time').textContent =
    typeof payload.elapsed_s === 'number' ? `${Math.round(payload.elapsed_s)} s` : '—';
  $('our-log').textContent = payload.log_tail || '—';
  renderScores($('our-scores'), payload.scores || {});
  const outputs = payload.outputs || {};
  if (outputs.folder) {
    $('our-message').textContent = `${state} · ${outputs.folder}`;
  }
}

async function poll() {
  try {
    const payload = await api('/api/eval/status');
    renderStatus(payload);
  } catch (error) {
    $('card-line').textContent = `cannot read the eval status: ${error.message}`;
  }
}

async function run(kind) {
  const form = kind === 'our' ? $('our-form') : $('es-form');
  const message = $(`${prefixOf(kind)}-message`);
  message.textContent = 'starting…';
  try {
    const body = { kind, ...formValues(form) };
    const payload = await api('/api/eval/start', {
      method: 'POST',
      headers: HEADERS,
      body: JSON.stringify(body),
    });
    message.textContent = `started ${payload.job_id}`;
    renderStatus(payload);
    poll();
  } catch (error) {
    message.textContent = error.message;
  }
}

async function stop(kind) {
  const message = $(`${prefixOf(kind)}-message`);
  try {
    const payload = await api('/api/eval/stop', { method: 'POST', headers: HEADERS });
    message.textContent = payload.message || 'stopped';
    poll();
  } catch (error) {
    message.textContent = error.message;
  }
}

function renderDashboard(payload) {
  $('dash-state').textContent = payload.running ? 'running' : 'stopped';
  $('dash-open').hidden = !payload.running;
  if (payload.running) {
    $('dash-open').href = payload.url;
    const frame = $('dash-frame');
    frame.hidden = false;
    if (frame.src !== payload.url) frame.src = payload.url;
    $('dash-note').textContent = `Running on ${payload.url} as a child of this site.`;
  } else {
    $('dash-frame').hidden = true;
    $('dash-frame').removeAttribute('src');
    $('dash-note').textContent = 'The dashboard runs on 127.0.0.1:8766 only, as a child of this site.';
  }
}

async function dashboardAction(action) {
  $('dash-message').textContent = action === 'start' ? 'starting…' : 'stopping…';
  try {
    const payload = await api(`/api/eval/dashboard/${action}`, { method: 'POST', headers: HEADERS });
    $('dash-message').textContent = payload.message || '';
    renderDashboard(payload);
  } catch (error) {
    $('dash-message').textContent = error.message;
  }
}

async function load() {
  try {
    const payload = await api('/api/eval/defaults');
    fill($('our-form'), payload.defaults.our);
    fill($('es-form'), payload.defaults.evalscope);
    renderDashboard(payload.dashboard);
    const availability = payload.availability || {};
    $('card-line').textContent = availability.reason || '';
  } catch (error) {
    $('card-line').textContent = `cannot read the defaults: ${error.message}`;
  }
  preview('our');
  preview('evalscope');
  poll();
}

$('our-form').addEventListener('input', previewOur);
$('es-form').addEventListener('input', previewEs);
$('our-form').addEventListener('submit', (event) => {
  event.preventDefault();
  run('our');
});
$('es-form').addEventListener('submit', (event) => {
  event.preventDefault();
  run('evalscope');
});
$('our-stop').addEventListener('click', () => stop('our'));
$('es-stop').addEventListener('click', () => stop('evalscope'));
$('dash-start').addEventListener('click', () => dashboardAction('start'));
$('dash-stop').addEventListener('click', () => dashboardAction('stop'));

load();
setInterval(poll, POLL_MS);
