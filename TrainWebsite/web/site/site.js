'use strict';

const B = (() => {
  const API = '/api/v2';
  const ROUTES = ['start', 'setup', 'train', 'serve', 'chat', 'code', 'memory', 'eval', 'settings'];
  const TITLES = {
    start: ['Start', 'One local workspace for training, serving, chat, code and checks.'],
    setup: ['Setup', 'Check this PC, then make the safe local repair before the first run.'],
    train: ['Train', 'Add a model, choose a dataset, and start a run you can watch.'],
    serve: ['Serve', 'Start one model on the local card and read what the server reports.'],
    chat: ['Chat', 'Talk to the model the Serve page is running.'],
    code: ['Code', 'Read, edit and revert files in this project.'],
    memory: ['Memory', 'See what the memory store actually holds. Nothing is invented.'],
    eval: ['Eval', 'Plan a checked run against the model you are serving.'],
    settings: ['Settings', 'Folders, theme, processes and the two fixed policies.'],
  };
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  const num = (value) => {
    const n = Number(value);
    if (!Number.isFinite(n)) return '0';
    if (Math.abs(n) >= 1e9) return (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(1) + 'M';
    if (Math.abs(n) >= 1e3) return (n / 1e3).toFixed(1) + 'k';
    return String(Math.round(n));
  };
  const bytes = (value) => {
    let n = Number(value || 0);
    const units = ['B', 'KB', 'MB', 'GB', 'TB'];
    let i = 0;
    while (n >= 1000 && i < units.length - 1) { n /= 1000; i += 1; }
    return (i === 0 ? Math.round(n) : n.toFixed(1)) + ' ' + units[i];
  };
  const ago = (value) => {
    if (!value) return 'not yet';
    const then = new Date(value).getTime();
    if (!Number.isFinite(then)) return 'not yet';
    const seconds = Math.max(0, (Date.now() - then) / 1000);
    if (seconds < 60) return 'just now';
    if (seconds < 3600) return Math.floor(seconds / 60) + 'm ago';
    if (seconds < 86400) return Math.floor(seconds / 3600) + 'h ago';
    return Math.floor(seconds / 86400) + 'd ago';
  };
  const pill = (state) => {
    const text = esc(state || 'unknown');
    const cls = state === 'finished' ? 'good' : state === 'failed' ? 'bad' : state === 'stopped' || state === 'interrupted' ? 'warn' : state === 'running' || state === 'adopted' ? 'accent' : '';
    return `<span class="pill ${cls}">${text}</span>`;
  };
  const note = (text, kind = '') => `<div class="note ${kind}">${esc(text)}</div>`;

  async function api(path, options = {}) {
    const headers = { 'X-TrainWebsite': '1', ...(options.headers || {}) };
    if (options.body && !headers['Content-Type']) headers['Content-Type'] = 'application/json';
    const response = await fetch(API + path, { ...options, headers, cache: 'no-store' });
    const text = await response.text();
    let data = null;
    try { data = text ? JSON.parse(text) : null; } catch { data = { error: { message: text.slice(0, 500) } }; }
    if (!response.ok) {
      const detail = data && data.error ? data.error : {};
      const error = new Error(detail.message || `Request failed (${response.status}).`);
      error.status = response.status;
      error.code = detail.code || 'http_' + response.status;
      error.action = detail.action || '';
      error.data = data;
      throw error;
    }
    return data;
  }

  const post = (path, body) => api(path, { method: 'POST', body: body === undefined ? undefined : JSON.stringify(body) });
  const patch = (path, body) => api(path, { method: 'PATCH', body: JSON.stringify(body) });
  const put = (path, body) => api(path, { method: 'PUT', body: JSON.stringify(body) });
  const del = (path) => api(path, { method: 'DELETE' });

  async function safe(fn, fallback = null) {
    try { return await fn(); } catch { return fallback; }
  }

  function pageName() {
    const clean = location.pathname.replace(/\/+$/, '');
    if (!clean) return 'start';
    const head = clean.replace(/^\/+/, '').split('/')[0];
    return ROUTES.includes(head) ? head : 'start';
  }

  function go(path) {
    if (location.pathname === path) { render(); return; }
    history.pushState({}, '', path);
    render();
  }

  function toast(message, bad = false) {
    const box = document.createElement('div');
    box.className = 'toast' + (bad ? ' bad' : '');
    box.innerHTML = `<strong>${bad ? 'Not done' : 'Done'}</strong><div>${esc(message)}</div>`;
    $('#toasts').appendChild(box);
    setTimeout(() => box.remove(), 7000);
  }

  function errorHtml(error, retry = '') {
    return `<div class="empty"><strong>${esc(error.message || 'The request failed.')}</strong>
      <p>${esc(error.action || 'Check the page and try again.')}</p>
      ${error.code ? `<p class="tiny mono">${esc(error.code)}</p>` : ''}
      ${retry ? `<button class="btn small" data-go="${esc(retry)}" type="button">Open ${esc(retry)}</button>` : ''}
    </div>`;
  }

  function pageError(error) {
    const main = $('#app');
    main.innerHTML = `<div class="hero"><span class="kicker">local console</span><h2>The page could not load.</h2><p>The site is up, but this page's data call failed.</p></div>${errorHtml(error)}`;
  }

  function setHealth(health) {
    const dot = $('#side-dot');
    const text = $('#side-state');
    const hp = $('#health-pill');
    if (!health) {
      dot.className = 'dot bad';
      text.textContent = 'local server is not answering';
      hp.innerHTML = '<span class="dot bad"></span> offline';
      return;
    }
    dot.className = 'dot ok';
    const gpu = health.gpu && (health.gpu.name || health.gpu.device) ? health.gpu.name || health.gpu.device : 'no CUDA card detected';
    text.textContent = gpu;
    hp.innerHTML = `<span class="dot ok"></span> ${health.active_jobs ? health.active_jobs + ' active' : 'ready'}`;
    if (window.B && B.health) B.health = health;
  }

  async function refreshHealth() {
    const health = await safe(() => api('/health'), null);
    if (health) B.health = health;
    setHealth(health);
    return health;
  }

  function applyTheme(theme) {
    const light = theme === 'light';
    document.body.classList.toggle('light', light);
    const btn = $('#theme-btn');
    if (btn) btn.textContent = light ? 'Dark theme' : 'Light theme';
    localStorage.setItem('bubba-theme', light ? 'light' : 'dark');
  }

  function bindChrome() {
    $$('[data-nav]').forEach((link) => {
      link.addEventListener('click', (event) => {
        if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        go(link.getAttribute('href'));
      });
    });
    document.addEventListener('click', (event) => {
      const link = event.target.closest('[data-go]');
      if (!link) return;
      event.preventDefault();
      go(link.getAttribute('data-go'));
    });
    const theme = $('#theme-btn');
    if (theme) theme.addEventListener('click', async () => {
      const next = document.body.classList.contains('light') ? 'dark' : 'light';
      applyTheme(next);
      await safe(() => patch('/settings', { ui: { theme: next } }));
    });
    window.addEventListener('popstate', render);
  }

  async function render() {
    const page = pageName();
    $$('.nav a').forEach((link) => link.classList.toggle('active', link.dataset.nav === page));
    const [title, subtitle] = TITLES[page] || TITLES.start;
    $('#page-title').textContent = title;
    $('#page-subtitle').textContent = subtitle;
    document.title = `BubbaAI - ${title}`;
    const main = $('#app');
    if (!B.pages[page]) {
      main.innerHTML = `<div class="empty"><strong>This page has not loaded.</strong><p>Reload the site once.</p></div>`;
      return;
    }
    main.innerHTML = `<div class="loading"><span class="spinner"></span> Reading the local site...</div>`;
    try {
      await B.pages[page]();
    } catch (error) {
      if (!error.status) console.error(error);
      pageError(error);
    }
  }

  async function boot() {
    applyTheme(localStorage.getItem('bubba-theme') || 'dark');
    bindChrome();
    const health = await refreshHealth();
    // The first run opens the setup page once. The flag is in /health, so a
    // normal page does not start the torch check. The header keeps a way back.
    const setup = health && health.setup;
    if (setup && setup.first_run && pageName() !== 'setup') {
      history.replaceState({}, '', '/setup');
    }
    await render();
    // A run killed while the site was down is closed on every page load and
    // refresh. The trainer script checks the recorded pid; a live run stays live.
    // It runs after the first render so a slow subprocess cannot block the page.
    safe(() => post('/train/recover', {}), null).then((recovered) => {
      if (recovered && recovered.dead && recovered.dead.length) {
        toast(recovered.message || 'A dead run was marked interrupted with its last checkpoint.');
      }
    });
    setInterval(refreshHealth, 20000);
  }

  const B = {
    API, ROUTES, TITLES, $, $$, esc, num, bytes, ago, pill, note,
    api, post, patch, put, del, safe, pageName, go, toast, errorHtml,
    refreshHealth, applyTheme, render, boot, pages: {}, health: null,
  };
  return B;
})();
window.B = B;

// --------------------------------------------------------------------- Start
B.pages.start = async function startPage() {
  const [health, runs, snapshots, doctor] = await Promise.all([
    B.refreshHealth(),
    B.safe(() => B.api('/train/runs?limit=5'), { items: [], legacy_hidden: 0 }),
    B.safe(() => B.api('/train/snapshots'), { items: [], backup_budget: {} }),
    B.safe(() => B.api('/doctor'), null),
  ]);
  if (!health) throw new Error('The local API did not answer.');
  const gpu = health.gpu || {};
  const ram = health.ram || {};
  const active = health.active;
  const modelCount = Number(health.models || 0);
  const firstRoot = (health.paths && health.paths.model_roots && health.paths.model_roots[0]) || 'TrainWebsite/exports';
  const activeText = active ? `${active.kind || 'job'} ${active.id}` : 'No job is running';
  const step = active && active.status ? active.status.step : null;
  const loss = active && active.status ? active.status.loss : null;
  const newest = (snapshots.items || [])[0];
  const budget = snapshots.backup_budget || {};
  const root = B.$('#app');
  root.innerHTML = `
    <section class="hero">
      <span class="kicker">BubbaAI v2 - local only</span>
      <h2>One console. Your card. Nothing leaves this PC.</h2>
      <p>This site trains, serves, chats, codes and checks the model in the new home. No account, no cloud key, no hidden path.</p>
      <div class="hero-actions">
        ${modelCount && health.servable_models ? `<a class="btn primary" href="/chat" data-nav="chat">Open Chat</a>` : `<a class="btn primary" href="/train" data-nav="train">${modelCount ? 'Prepare a run' : 'Add your first model'}</a>`}
        <a class="btn" href="/serve" data-nav="serve">Serve a model</a>
        <button class="btn ghost" type="button" data-refresh>Refresh</button>
      </div>
    </section>

    ${modelCount === 0 ? `<div class="note warn" style="margin-bottom:18px"><strong>No model is in the new home yet.</strong> The chat cannot answer until a model folder is here. Put it under <code>${B.esc(firstRoot)}</code> with <code>config.json</code>, a tokenizer and at least one weight file, then rescan on the Train page. Nothing is borrowed from the old folder.</div>` : ''}
    ${health.servable_models === 0 && modelCount > 0 ? `<div class="note warn" style="margin-bottom:18px">There are model folders, but none is ready to serve. Open Train to see the missing part on each card.</div>` : ''}

    <div class="grid four">
      <article class="card"><span class="kicker">Card</span><div class="big">${gpu.name ? B.esc(gpu.name) : 'No CUDA card'}</div><p>${gpu.mem_total ? B.bytes(gpu.mem_total * 1048576) + ' total video memory' : gpu.memory_total ? B.bytes(gpu.memory_total) + ' total video memory' : gpu.name ? 'The driver reported the card but not its video memory. Training still needs a card.' : 'The driver did not report a card. Training still needs one.'}</p></article>
      <article class="card"><span class="kicker">RAM against the 60% cap</span><div class="big">${ram.total ? B.bytes(ram.total) : 'not read'}</div><p>${ram.available !== undefined ? B.bytes(ram.available) + ' available' : 'The machine did not report memory.'} The trainer may use at most 60%.</p></article>
      <article class="card"><span class="kicker">Models in this home</span><div class="big">${modelCount}</div><p>${health.servable_models || 0} ready to serve. The registry only scans this folder's model roots.</p></article>
      <article class="card"><span class="kicker">Datasets</span><div class="big">${health.datasets || 0}</div><p>Folders or Hugging Face names. Import is on the Train page.</p></article>
    </div>

    <section class="section">
      <div class="section-head"><div><h2>Now</h2><p>${B.esc(activeText)}</p></div><a href="/train" data-nav="train" class="btn small">Runs</a></div>
      <div class="grid two">
        <article class="card">
          <div class="spread"><h3>${active ? 'Active job' : 'Nothing is running'}</h3>${active ? B.pill(active.state) : '<span class="pill">idle</span>'}</div>
          ${active ? `<div class="stack" style="margin-top:12px">
            <div class="kv"><dt>Id</dt><dd class="mono">${B.esc(active.id)}</dd><dt>Kind</dt><dd>${B.esc(active.kind)}</dd><dt>Step</dt><dd>${step === null || step === undefined ? 'not reported' : B.num(step)}</dd><dt>Loss</dt><dd>${loss === null || loss === undefined ? 'not yet' : Number(loss).toFixed(4)}</dd><dt>Heartbeat</dt><dd>${B.ago(active.supervisor && active.supervisor.heartbeat_at)}</dd></div>
            <div class="row"><button class="btn danger small" type="button" data-stop="${B.esc(active.id)}" data-stop-kind="${B.esc(active.kind)}" data-stop-pid="${B.esc(active.pid || '')}">Stop job</button><a class="btn small" href="/${B.esc(active.kind === 'serve' ? 'serve' : 'train')}" data-nav="${B.esc(active.kind === 'serve' ? 'serve' : 'train')}">Open ${B.esc(active.kind === 'serve' ? 'Serve' : 'Train')}</a></div>
          </div>` : `<p style="margin-top:10px">Start a run from Train. A closed browser tab does not stop it; the supervisor and heartbeat keep it honest.</p>`}
        </article>
        <article class="card">
          <div class="spread"><h3>Newest snapshot</h3><span class="pill">${B.esc(budget.under_cap ? 'budget under cap' : 'budget over cap')}</span></div>
          ${newest ? `<div class="kv" style="margin-top:12px"><dt>Name</dt><dd class="mono">${B.esc(newest.id)}</dd><dt>Size</dt><dd>${B.bytes(newest.bytes)}</dd><dt>Folder</dt><dd class="mono small">${B.esc(newest.path)}</dd></div>` : `<p style="margin-top:10px">No snapshot yet. A snapshot is created by the trainer workstream; this page will list it when it appears.</p>`}
          <hr class="subtle-hr"><p class="small">Backup budget: ${B.bytes(budget.used_bytes)} used of 400 GB. ${B.esc(budget.under_cap ? 'Under the cap.' : 'Over the cap: free a slot.')}</p>
        </article>
      </div>
    </section>

    <section class="section">
      <div class="section-head"><div><h2>Recent runs</h2><p>${runs.legacy_hidden ? `${runs.legacy_hidden} old run folders are hidden, not deleted.` : 'Only runs with a job record and a config are listed.'}</p></div><a href="/train" data-nav="train" class="btn small">All runs</a></div>
      ${(runs.items || []).length ? `<div class="table-wrap"><table><thead><tr><th>Run</th><th>State</th><th>Step</th><th>Loss</th><th>Updated</th><th></th></tr></thead><tbody>
        ${runs.items.map((run) => `<tr><td class="mono">${B.esc(run.id)}</td><td>${B.pill(run.state)}</td><td>${B.num((run.status || {}).step || 0)}</td><td>${(run.status || {}).loss === undefined || (run.status || {}).loss === null ? '-' : Number(run.status.loss).toFixed(4)}</td><td>${B.ago(run.updated_at)}</td><td><a class="btn small" href="/train" data-nav="train">Open</a></td></tr>`).join('')}
      </tbody></table></div>` : `<div class="empty"><strong>No runs yet.</strong><p>Start one from Train after a model and dataset are ready.</p></div>`}
    </section>

    <section class="section">
      <div class="grid two">
        <article class="card"><h3>Doctor</h3>${doctor ? `<p>The last doctor report is on disk. It is read-only here.</p><pre>${B.esc(JSON.stringify(doctor, null, 2).slice(0, 1200))}</pre>` : `<p>No doctor report yet. The rebuilt doctor job is not built in this pass; the Start page will show its report when the trainer workstream writes one.</p>`}</article>
        <article class="card"><h3>Console</h3><p>The console stays the process manager. It starts and stops the site, and it only stops the process it owns.</p><pre>${B.esc('.\\TrainWebsite\\start.ps1')}</pre><p class="small mono">${B.esc(location.origin)} - loopback only</p></article>
      </div>
    </section>`;
  B.$$('[data-refresh]', root).forEach((button) => button.addEventListener('click', () => B.render()));
  B.$$('[data-stop]', root).forEach((button) => button.addEventListener('click', async () => {
    if (!confirm('Stop this job? It will be reported as stopped, not finished.')) return;
    const kind = button.dataset.stopKind;
    const id = button.dataset.stop;
    try {
      if (kind === 'train') await B.post('/train/runs/' + encodeURIComponent(id) + '/stop');
      else if (kind === 'serve') await B.post('/serve/stop');
      else if (kind === 'eval') await B.post('/eval/jobs/' + encodeURIComponent(id) + '/stop');
      else if (kind === 'dashboard') await B.api('/eval/dashboard', { method: 'DELETE' });
      else if (button.dataset.stopPid) await B.post('/processes/' + encodeURIComponent(button.dataset.stopPid) + '/stop');
      else throw new Error('This job kind does not have a stop route yet.');
      B.toast('Stop requested.'); B.render();
    } catch (error) { B.toast(error.message, true); }
  }));
};

// --------------------------------------------------------------------- Train
B.trainTab = 'new';
B.trainData = null;

B.pages.train = async function trainPage() {
  const [defaults, datasets, runs, snapshots] = await Promise.all([
    B.api('/train/defaults'),
    B.safe(() => B.api('/datasets'), { items: [] }),
    B.safe(() => B.api('/train/runs?limit=50'), { items: [], legacy_hidden: 0 }),
    B.safe(() => B.api('/train/snapshots'), { items: [], backup_budget: {} }),
  ]);
  B.trainData = { defaults, datasets, runs, snapshots };
  const root = B.$('#app');
  root.innerHTML = `
    <div class="spread" style="margin-bottom:18px">
      <div class="row"><span class="pill ${defaults.model_ready ? 'good' : 'warn'}">${defaults.model_ready ? 'models ready' : 'no usable model'}</span><span class="pill ${defaults.dataset_ready ? 'good' : 'warn'}">${defaults.dataset_ready ? defaults.datasets.length + ' datasets' : 'no dataset'}</span><span class="pill">context ${B.num(defaults.context)}</span></div>
      <div class="row"><button class="btn small" type="button" data-rescan>Rescan models</button><button class="btn small" type="button" data-reload>Reload</button></div>
    </div>
    <div class="tabs" role="tablist">
      ${[['new', 'New run'], ['models', 'Models'], ['datasets', 'Datasets'], ['runs', 'Runs'], ['snapshots', 'Snapshots']].map(([key, label]) => `<button class="tab ${B.trainTab === key ? 'active' : ''}" data-train-tab="${key}" type="button">${label}</button>`).join('')}
    </div>
    <div id="train-body"></div>`;
  B.$$('[data-train-tab]', root).forEach((tab) => tab.addEventListener('click', () => {
    B.trainTab = tab.dataset.trainTab;
    B.$$('[data-train-tab]', root).forEach((item) => item.classList.toggle('active', item === tab));
    B.renderTrainTab();
  }));
  B.$$('[data-rescan]', root).forEach((button) => button.addEventListener('click', async () => {
    try { const result = await B.post('/models/rescan', {}); B.toast(`Rescan found ${result.added} model folder(s).`); B.pages.train(); } catch (error) { B.toast(error.message, true); }
  }));
  B.$$('[data-reload]', root).forEach((button) => button.addEventListener('click', () => B.pages.train()));
  B.renderTrainTab();
};

B.trainPlanValues = function trainPlanValues() {
  return {
    model_id: B.$('#train-model').value,
    dataset_id: B.$('#train-dataset').value,
    context: Number(B.$('#train-context').value),
    batch_size: Number(B.$('#train-batch').value),
    grad_accum: Number(B.$('#train-accum').value),
    max_steps: Number(B.$('#train-steps').value),
    learning_rate: Number(B.$('#train-lr').value),
  };
};

B.trainPlanKey = function trainPlanKey(values) {
  return JSON.stringify(values);
};

B.clearTrainPlan = function clearTrainPlan() {
  B.trainPlan = null;
  const box = B.$('#train-plan');
  if (box) {
    box.innerHTML = '<div class="note plain">The form changed. Press <strong>Check plan</strong>, or press Start run; Start runs the plan check first and starts only after the trainer returns a plan line.</div>';
  }
};

B.checkTrainPlan = async function checkTrainPlan(button, options) {
  const box = B.$('#train-plan');
  if (!box || B.trainPlanBusy) return B.trainPlan;
  const values = B.trainPlanValues();
  const key = B.trainPlanKey(values);
  const fromStart = !!(options && options.fromStart);
  B.trainPlanBusy = true;
  B.trainPlan = null;
  box.innerHTML = '<div class="loading"><span class="spinner"></span> Running the trainer preflight...</div>';
  if (button) button.disabled = true;
  try {
    const plan = await B.post('/train/preflight', values);
    if (plan.ok && plan.plan_line) {
      B.trainPlan = { key, line: plan.plan_line };
      box.innerHTML = `<div class="note good"><strong>Plan before start.</strong><p>${B.esc(plan.plan_line)}</p>${fromStart ? '<p class="small">The plan is checked. Press <strong>Start run</strong> again to begin.</p>' : ''}</div>`;
    } else if (plan.ok) {
      box.innerHTML = `<div class="note warn"><strong>No measured rate yet.</strong><p>${B.esc(plan.rate_note || 'The trainer did not return a plan line.')}</p><p class="small">A run will not start until the trainer can return a plan line.</p></div>`;
    } else {
      box.innerHTML = `<div class="note bad"><strong>The preflight refused this run.</strong><p>${B.esc(plan.reason || 'The trainer refused without a reason.')}</p><p class="small">Fix what the trainer named, then check again. The run has not started.</p></div>`;
    }
  } catch (error) {
    B.trainPlan = null;
    box.innerHTML = `<div class="note bad"><strong>The preflight did not answer.</strong><p>${B.esc(error.message)}</p></div>`;
  } finally {
    B.trainPlanBusy = false;
    if (button) button.disabled = false;
  }
  return B.trainPlan;
};

document.addEventListener('click', (event) => {
  const button = event.target && event.target.closest ? event.target.closest('[data-check-plan]') : null;
  if (button && B.checkTrainPlan) B.checkTrainPlan(button);
});

B.snapshotRunLabel = function snapshotRunLabel(item) {
  return item && item.run_id ? String(item.run_id) : 'no source run recorded';
};

B.snapshotRollbackPrompt = function snapshotRollbackPrompt(item) {
  const model = item.folder || item.model || 'this model';
  return `Roll back ${model} to snapshot ${item.id} (${item.name || item.id})? It holds the weights from ${B.snapshotRunLabel(item)}. Runs made after this snapshot stay on disk and in Runs, but they stop being the current lineage. The current weights are saved as a new before-rollback snapshot first.`;
};

B.snapshotDeletePrompt = function snapshotDeletePrompt(item) {
  const model = item.folder || item.model || 'this model';
  return `Delete snapshot ${item.id} (${item.name || item.id}) for ${model}? This removes only its folder at ${item.path} and frees its ${B.bytes(item.bytes)}. Model weights, runs, checkpoints and the other snapshots stay.`;
};

B.renderTrainTab = function renderTrainTab() {
  const body = B.$('#train-body');
  if (!body || !B.trainData) return;
  const { defaults, datasets, runs, snapshots } = B.trainData;
  if (B.trainTab === 'new') {
    body.innerHTML = `
      <div class="grid two">
        <article class="card">
          <div class="spread"><h3>Start a run</h3><span class="pill">merge: finished only</span></div>
          ${!defaults.models.length ? `<div class="note warn" style="margin-top:12px">No model folder is ready. Add one under a model root and rescan. The form stays disabled; nothing is invented.</div>` : ''}
          <form id="train-form" class="stack" style="margin-top:14px">
            <div class="form-grid">
              <div class="field wide"><label for="train-model">Model</label><select class="select" id="train-model" ${!defaults.models.length ? 'disabled' : ''}>${defaults.models.map((model) => `<option value="${B.esc(model.id)}" ${model.servable || model.usable ? '' : 'disabled'}>${B.esc(model.display_name)} - ${B.esc(model.status)}${model.params ? ' - ' + B.num(model.params) + ' params' : ''}</option>`).join('')}</select><span class="hint">A new folder appears after Rescan; no code change.</span></div>
              <div class="field wide"><label for="train-dataset">Dataset</label><select class="select" id="train-dataset" ${!datasets.items.length ? 'disabled' : ''}>${datasets.items.map((item) => `<option value="${B.esc(item.id)}">${B.esc(item.name)} - ${B.esc(item.format)}</option>`).join('')}</select><span class="hint">${datasets.items.length ? 'Reference or managed copy, both listed.' : 'Import a folder in Datasets first.'}</span></div>
              <div class="field"><label for="train-context">Context tokens</label><input class="input" id="train-context" type="number" min="${defaults.context_min}" max="${defaults.context_max}" step="1024" value="${defaults.context}"><span class="hint">4,096 to 32,768. Default 8,192.</span></div>
              <div class="field"><label for="train-batch">Batch size</label><input class="input" id="train-batch" type="number" min="1" max="8" value="1"><span class="hint">One at a time is safest; the Setup fit test reads the real card.</span></div>
              <div class="field"><label for="train-accum">Gradient accumulation</label><input class="input" id="train-accum" type="number" min="1" max="512" value="1"></div>
              <div class="field"><label for="train-steps">Max steps</label><input class="input" id="train-steps" type="number" min="1" max="1000000" value="100"></div>
              <div class="field"><label for="train-lr">Learning rate</label><input class="input" id="train-lr" type="number" min="0.0000001" max="1" step="any" value="0.0002"></div>
            </div>
            <div id="context-warning">${defaults.context > 8192 ? `<div class="note warn">${B.esc(defaults.context_warning)}</div>` : `<div class="note plain">The site warns above 8,192 tokens, with the measured cost. It never blocks a value up to 32,768.</div>`}</div>
            <div id="train-plan"><div class="note plain">Press <strong>Check plan</strong> to see the trainer's own steps, tokens, hours and disk before you start. Start runs the same check first and starts only after the trainer returns a plan line. A refusal is shown word for word; the page never invents a number.</div></div>
            <div class="note">The supervisor starts the trainer, writes the job record, and keeps a heartbeat. A run whose process is gone is reported interrupted when recover.py has recorded it, and failed when the trainer stopped with an error. Neither is green.</div>
            <div class="row"><button class="btn primary" type="submit" ${!defaults.models.length || !datasets.items.length ? 'disabled' : ''}>Start run</button><button class="btn" type="button" data-check-plan>Check plan</button><button class="btn" type="button" data-preview>Preview dataset</button></div>
          </form>
        </article>
        <article class="card">
          <div class="spread"><h3>Dataset preview</h3><span class="pill">first rows</span></div>
          <div id="preview-box" style="margin-top:12px"><p>Choose a dataset and press Preview. A bad format returns a plain error; it does not start a run.</p></div>
          <hr class="subtle-hr">
          <h4>Estimate facts</h4>
          <div class="kv"><dt>Card</dt><dd>${defaults.gpu && defaults.gpu.name ? B.esc(defaults.gpu.name) : 'not reported'}</dd><dt>Free on ${B.esc(defaults.free_drive || 'the run drive')}</dt><dd>${B.bytes(defaults.free_bytes)}</dd><dt>Card lease</dt><dd>${defaults.lease ? B.esc(defaults.lease.kind + ' ' + defaults.lease.id) : 'free'}</dd><dt>Merge policy</dt><dd>finished only</dd></div>
        </article>
      </div>`;
    const form = B.$('#train-form');
    const context = B.$('#train-context');
    context.addEventListener('input', () => {
      const value = Number(context.value || 0);
      B.$('#context-warning').innerHTML = value > 8192 ? `<div class="note warn">${B.esc(defaults.context_warning)}</div>` : '<div class="note plain">The site warns above 8,192 tokens, with the measured cost. It never blocks a value up to 32,768.</div>';
    });
    B.$$('[data-preview]', body).forEach((button) => button.addEventListener('click', async () => {
      const select = B.$('#train-dataset');
      if (!select.value) return B.toast('Import a dataset first.', true);
      const box = B.$('#preview-box');
      box.innerHTML = '<div class="loading"><span class="spinner"></span> Reading rows...</div>';
      try {
        const preview = await B.post('/datasets/preview', { dataset_id: select.value, limit: 8 });
        box.innerHTML = `<div class="badge-row"><span class="pill">${B.esc(preview.format)}</span><span class="pill">${B.esc(preview.sampled_rows)} sampled rows</span><span class="pill">~${B.num(preview.estimated_tokens)} tokens</span></div><p class="small faint" style="margin:8px 0">${B.esc(preview.token_estimate_source)}</p><div class="table-wrap"><table><thead><tr><th>Row</th><th>Content</th></tr></thead><tbody>${preview.rows.map((row, index) => `<tr><td>${index + 1}</td><td>${B.esc(row.messages ? row.messages.map((m) => m.role + ': ' + m.content).join(' | ') : row.text || '')}</td></tr>`).join('')}</tbody></table></div>${preview.issues.length ? `<p class="small" style="margin-top:8px;color:var(--warn)">${B.esc(preview.issues.join('; '))}</p>` : ''}`;
      } catch (error) { box.innerHTML = B.errorHtml(error); }
    }));
    const clearOnChange = () => { if (B.trainPlan) B.clearTrainPlan(); };
    form.addEventListener('input', clearOnChange);
    form.addEventListener('change', clearOnChange);
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      if (!form.reportValidity()) return;
      const button = form.querySelector('button[type=submit]');
      const values = B.trainPlanValues();
      if (!B.trainPlan || B.trainPlan.key !== B.trainPlanKey(values)) {
        button.disabled = true;
        await B.checkTrainPlan(form.querySelector('[data-check-plan]'), { fromStart: true });
        button.disabled = false;
        return;
      }
      button.disabled = true;
      try {
        const job = await B.post('/train/runs', {
          model_id: B.$('#train-model').value,
          dataset_id: B.$('#train-dataset').value,
          context: Number(B.$('#train-context').value),
          batch_size: Number(B.$('#train-batch').value),
          grad_accum: Number(B.$('#train-accum').value),
          max_steps: Number(B.$('#train-steps').value),
          learning_rate: Number(B.$('#train-lr').value),
        });
        B.toast('Run started: ' + job.id + '. The supervisor is watching it.');
        B.trainTab = 'runs';
        B.pages.train();
      } catch (error) {
        B.toast(error.message, true);
        button.disabled = false;
      }
    });
  } else if (B.trainTab === 'models') {
    body.innerHTML = `<div class="section-head"><div><h2>Models in this home</h2><p>Only folders under the configured roots. No old-folder aliases.</p></div><button class="btn small" type="button" data-rescan>Rescan</button></div>
      ${defaults.models.length ? `<div class="grid two">${defaults.models.map((model) => `<article class="card"><div class="spread"><h3>${B.esc(model.display_name)}</h3>${B.pill(model.status)}</div><p class="mono small">${B.esc(model.folder)}</p><div class="kv" style="margin-top:12px"><dt>Params</dt><dd>${model.params ? B.num(model.params) : 'not recorded'}</dd><dt>Layers</dt><dd>${model.layers || 'not recorded'}</dd><dt>Context</dt><dd>${model.max_context ? B.num(model.max_context) : 'not recorded'}</dd><dt>Trained tokens</dt><dd>${B.num((model.training || {}).tokens_total || 0)}</dd><dt>Runs</dt><dd>${(model.training || {}).runs || 0}</dd><dt>Weights</dt><dd>${B.bytes(model.weights_bytes)}</dd></div>${model.issues.length ? `<div class="note warn" style="margin-top:12px">${B.esc(model.issues.join('; '))}</div>` : ''}<div class="row" style="margin-top:12px">${model.servable ? `<a class="btn small" href="/serve" data-nav="serve">Serve</a>` : ''}<span class="pill">${model.untrained ? 'untrained weights' : model.status}</span></div></article>`).join('')}</div>` : `<div class="empty"><strong>No model folder yet.</strong><p>Put a folder with <code>config.json</code>, a tokenizer and weights under <code>${B.esc((defaults.model_roots || ['the configured model root']).join(' or '))}</code>, then Rescan. The page has no old-model table.</p></div>`}`;
    B.$$('[data-rescan]', body).forEach((button) => button.addEventListener('click', async () => { try { const result = await B.post('/models/rescan', {}); B.toast('Rescan found ' + result.added + ' model(s).'); B.pages.train(); } catch (error) { B.toast(error.message, true); } }));
  } else if (B.trainTab === 'datasets') {
    body.innerHTML = `
      <div class="grid two">
        <article class="card"><h3>Import a folder</h3><p>The folder may be anywhere outside the site install. Reference keeps it where it is; copy makes a managed copy.</p>
          <form id="import-form" class="stack" style="margin-top:12px"><div class="field"><label for="import-path">Folder path</label><input class="input" id="import-path" placeholder="E:/Datasets/my-data" required></div><div class="field"><label for="import-mode">Mode</label><select class="select" id="import-mode"><option value="reference">Reference (never deleted on disk)</option><option value="copy">Managed copy</option></select></div><div class="row"><button class="btn primary" type="submit">Import</button></div><div id="import-error" hidden></div></form>
          <hr class="subtle-hr"><h4>Hugging Face</h4><form id="hf-form" class="inline-form"><div class="field"><label for="hf-q">Search</label><input class="input" id="hf-q" placeholder="TinyStories"></div><button class="btn" type="submit">Search</button></form><div id="hf-results" class="stack" style="margin-top:10px"><p class="small faint">Search is read-only. Download is not built in this pass; the page says so instead of pretending.</p></div>
        </article>
        <article class="card"><div class="spread"><h3>Datasets</h3><span class="pill">${datasets.items.length}</span></div><div id="dataset-list" style="margin-top:12px">${datasets.items.length ? datasets.items.map((item) => `<div class="list-item"><div><strong>${B.esc(item.name)}</strong><small>${B.esc(item.format)} - ${B.bytes(item.bytes)} - ${B.esc(item.managed ? 'managed copy' : 'reference')}</small><br><small class="mono">${B.esc(item.path)}</small></div><div class="row"><button class="btn small" type="button" data-dataset-preview="${B.esc(item.id)}">Preview</button><button class="btn danger small" type="button" data-dataset-delete="${B.esc(item.id)}">Forget</button></div></div>`).join('') : `<div class="empty"><strong>No dataset yet.</strong><p>Import a folder with .jsonl, .parquet, .json, .txt, .csv or .arrow.</p></div>`}</div></article>
      </div>
      <div class="section"><div class="section-head"><div><h2>Preview</h2><p>A bad format is a plain error. The run does not start.</p></div></div><div id="dataset-preview-box"><p class="muted">Choose Preview on a dataset.</p></div></div>`;
    B.$('#import-form').addEventListener('submit', async (event) => {
      event.preventDefault();
      const errorBox = B.$('#import-error');
      if (errorBox) { errorBox.hidden = true; errorBox.innerHTML = ''; }
      try {
        await B.post('/datasets/import', { path: B.$('#import-path').value, mode: B.$('#import-mode').value });
        B.toast('Dataset imported.'); B.pages.train();
      } catch (error) {
        B.toast(error.message, true);
        if (errorBox) { errorBox.hidden = false; errorBox.innerHTML = B.errorHtml(error); }
      }
    });
    B.$('#hf-form').addEventListener('submit', async (event) => {
      event.preventDefault();
      const box = B.$('#hf-results');
      box.innerHTML = '<div class="loading"><span class="spinner"></span> Asking Hugging Face...</div>';
      try {
        const result = await B.api('/datasets/search?q=' + encodeURIComponent(B.$('#hf-q').value));
        box.innerHTML = result.items.length ? result.items.map((item) => `<div class="list-item"><div><strong class="mono">${B.esc(item.repo)}</strong><small>${B.num(item.downloads)} downloads</small></div><button class="btn small" type="button" disabled title="Download is not built in this pass">Download</button></div>`).join('') + '<p class="small faint">Download is not built in this pass. Use the dataset tool, then Import folder.</p>' : '<p class="small faint">No result.</p>';
      } catch (error) { box.innerHTML = B.errorHtml(error); }
    });
    B.$$('[data-dataset-preview]', body).forEach((button) => button.addEventListener('click', async () => {
      const box = B.$('#dataset-preview-box');
      box.innerHTML = '<div class="loading"><span class="spinner"></span> Reading rows...</div>';
      try {
        const preview = await B.post('/datasets/preview', { dataset_id: button.dataset.datasetPreview, limit: 10 });
        box.innerHTML = `<div class="card"><div class="badge-row"><span class="pill">${B.esc(preview.format)}</span><span class="pill">${preview.sampled_rows} sampled</span><span class="pill">~${B.num(preview.estimated_tokens)} tokens</span></div><p class="small faint">${B.esc(preview.token_estimate_source)}</p><div class="table-wrap"><table><thead><tr><th>Row</th><th>Content</th></tr></thead><tbody>${preview.rows.map((row, index) => `<tr><td>${index + 1}</td><td>${B.esc(row.messages ? row.messages.map((m) => m.role + ': ' + m.content).join(' | ') : row.text || '')}</td></tr>`).join('')}</tbody></table></div></div>`;
      } catch (error) { box.innerHTML = B.errorHtml(error); }
    }));
    B.$$('[data-dataset-delete]', body).forEach((button) => button.addEventListener('click', async () => {
      if (!confirm('Forget this dataset? A reference stays on disk; a managed copy is not deleted unless you ask for it.')) return;
      try { await B.api('/datasets/' + encodeURIComponent(button.dataset.datasetDelete) + '?confirm=true', { method: 'DELETE' }); B.toast('Dataset forgotten.'); B.pages.train(); } catch (error) { B.toast(error.message, true); }
    }));
  } else if (B.trainTab === 'runs') {
    body.innerHTML = `<div class="section-head"><div><h2>Runs</h2><p>${runs.legacy_hidden ? runs.legacy_hidden + ' old run folders are hidden, not deleted.' : 'Only job records with a config are listed.'}</p></div><button class="btn small" type="button" data-reload>Refresh</button></div>
      ${runs.items.length ? `<div class="table-wrap"><table><thead><tr><th>Run</th><th>State</th><th>Step</th><th>Loss</th><th>Started</th><th></th></tr></thead><tbody>${runs.items.map((run) => `<tr><td class="mono">${B.esc(run.id)}</td><td>${B.pill(run.state)}</td><td>${B.num((run.status || {}).step || 0)}</td><td>${(run.status || {}).loss === undefined || (run.status || {}).loss === null ? '-' : Number(run.status.loss).toFixed(4)}</td><td>${B.ago(run.started_at || run.created_at)}</td><td><button class="btn small" type="button" data-open-run="${B.esc(run.id)}">Open</button></td></tr>`).join('')}</tbody></table></div>` : `<div class="empty"><strong>No run yet.</strong><p>Start one in New run after adding a model and dataset.</p></div>`}<div id="run-detail" class="section"></div>`;
    B.$$('[data-open-run]', body).forEach((button) => button.addEventListener('click', () => B.showRun(button.dataset.openRun)));
    B.$$('[data-reload]', body).forEach((button) => button.addEventListener('click', () => B.pages.train()));
  } else {
    body.innerHTML = `<div class="card"><div class="spread"><h3>Snapshots</h3><span class="pill">${snapshots.items.length}</span></div><p>Automatic snapshots from the trainer. Roll back restores one snapshot; delete removes one snapshot folder. Runs are never deleted here.</p>${snapshots.items.length ? `<div class="table-wrap" style="margin-top:12px"><table><thead><tr><th>Snapshot</th><th>Source run</th><th>Size</th><th>Folder</th><th></th></tr></thead><tbody>${snapshots.items.map((item) => `<tr><td><strong>${B.esc(item.name || item.id)}</strong><br><span class="mono small">${B.esc(item.id)}</span></td><td>${B.esc(B.snapshotRunLabel(item))}<br><small class="faint">${B.esc(item.created_at || 'creation time not recorded')}</small></td><td>${B.bytes(item.bytes)}</td><td class="mono small">${B.esc(item.path)}</td><td>${item.delete_blocked ? `<span class="small warn" data-snapshot-depends="${B.esc(item.id)}">Current base: ${B.esc(B.snapshotRunLabel({ run_id: item.dependent_run_id }))}; delete refused.</span>` : `<button class="btn danger small" type="button" data-delete-snapshot="${B.esc(item.id)}">Delete</button>`}<button class="btn small" type="button" data-rollback="${B.esc(item.id)}">Roll back</button></td></tr>`).join('')}</tbody></table></div>` : `<div class="empty" style="margin-top:12px"><strong>No snapshot yet.</strong><p>Snapshots are written by the trainer workstream. This page will list them when they exist.</p></div>`}<hr class="subtle-hr"><p class="small">Backup budget: ${B.bytes((snapshots.backup_budget || {}).used_bytes)} used of 400 GB. ${(snapshots.backup_budget || {}).under_cap ? 'Under the cap.' : 'Over the cap.'}</p></div>`;
    const byId = new Map((snapshots.items || []).map((item) => [String(item.id), item]));
    B.$$('[data-rollback]', body).forEach((button) => button.addEventListener('click', async () => {
      const item = byId.get(String(button.dataset.rollback));
      if (!item || !confirm(B.snapshotRollbackPrompt(item))) return;
      button.disabled = true;
      button.textContent = 'Rolling back...';
      B.toast('Rolling back. The current weights are copied first; this can take several minutes.');
      try {
        const result = await B.post('/train/snapshots/' + encodeURIComponent(item.id) + '/rollback', { confirm: true });
        B.toast(result.message || 'Snapshot restored.');
        B.pages.train();
      } catch (error) {
        B.toast(error.action ? error.message + ' ' + error.action : error.message, true);
        button.disabled = false;
        button.textContent = 'Roll back';
      }
    }));
    B.$$('[data-delete-snapshot]', body).forEach((button) => button.addEventListener('click', async () => {
      const item = byId.get(String(button.dataset.deleteSnapshot));
      if (!item || !confirm(B.snapshotDeletePrompt(item))) return;
      button.disabled = true;
      button.textContent = 'Deleting...';
      try {
        const result = await B.api('/train/snapshots/' + encodeURIComponent(item.id) + '?confirm=true', { method: 'DELETE' });
        B.toast(result.message || 'Snapshot deleted.');
        B.pages.train();
      } catch (error) {
        B.toast(error.action ? error.message + ' ' + error.action : error.message, true);
        button.disabled = false;
        button.textContent = 'Delete';
      }
    }));
  }
};

B.showRun = async function showRun(id) {
  const box = B.$('#run-detail');
  if (!box) return;
  box.innerHTML = '<div class="loading"><span class="spinner"></span> Reading the run record...</div>';
  try {
    const [job, logs, checkpoints] = await Promise.all([B.api('/train/runs/' + encodeURIComponent(id)), B.api('/train/runs/' + encodeURIComponent(id) + '/logs?offset=0'), B.safe(() => B.api('/train/runs/' + encodeURIComponent(id) + '/checkpoints'), { items: [], config: {} })]);
    const metrics = job.metrics || [];
    const maxLoss = Math.max(...metrics.map((row) => Number(row.loss) || 0), 2);
    const runConfig = checkpoints.config || job.config || {};
    const exportAdvice = job.export || { disabled: true, hint: 'Export waits until the run finishes.' };
    const canResume = checkpoints.items.length > 0 && ['stopped', 'failed', 'interrupted', 'finished'].includes(job.state);
    const resumeBlock = canResume ? `<hr class="subtle-hr"><h4>Resume from a checkpoint</h4><div class="field"><label for="resume-checkpoint">Checkpoint</label><select class="select" id="resume-checkpoint">${checkpoints.items.map((item) => `<option value="${B.esc(item.path)}" data-step="${B.esc(item.step)}">${B.esc(item.name)} - starts at step ${B.num(item.step)}</option>`).join('')}</select></div><p class="small" id="resume-step-line">Starts at step ${B.num(checkpoints.items[0].step)} from ${B.esc(checkpoints.items[0].name)}.</p><button class="btn primary small" type="button" data-resume-run>Resume from this checkpoint</button><p class="tiny faint" style="margin-top:6px">This starts a new run with <code>RunConfig.resume_from</code> set. It never edits the old run.</p>` : `<hr class="subtle-hr"><h4>Resume</h4><p class="small faint">${checkpoints.items.length ? 'This run is still live; stop it before resuming.' : 'No complete checkpoint, so there is nothing to resume from.'}</p>`;
    box.innerHTML = `<div class="spread"><div><span class="kicker">run</span><h2 class="mono">${B.esc(job.id)}</h2></div><div class="row">${B.pill(job.state)}<button class="btn small" type="button" data-back-runs>Back</button></div></div>
      <div class="grid two" style="margin-top:14px"><article class="card"><h3>Lifecycle</h3><div class="kv" style="margin-top:10px"><dt>State</dt><dd>${B.pill(job.state)}</dd><dt>Pid</dt><dd class="mono">${job.pid || 'none'}</dd><dt>Heartbeat</dt><dd>${B.ago((job.supervisor || {}).heartbeat_at)}</dd><dt>Started</dt><dd>${B.ago(job.started_at)}</dd><dt>Ended</dt><dd>${B.ago(job.ended_at)}</dd><dt>Reason</dt><dd>${B.esc((job.terminal || {}).reason || (job.error || {}).message || 'none')}</dd>${runConfig.resume_from ? `<dt>Resume from</dt><dd class="mono small">${B.esc(runConfig.resume_from)}</dd><dt>Starts at step</dt><dd>${B.num(runConfig.resume_step || 0)}</dd>` : ''}</div>${resumeBlock}<div class="row" style="margin-top:14px"><button class="btn danger small" type="button" data-stop-run="${B.esc(job.id)}" ${['stopped','failed','interrupted','finished'].includes(job.state) ? 'disabled' : ''}>Stop</button><button class="btn danger small" type="button" data-delete-run="${B.esc(job.id)}" ${['stopped','failed','interrupted','finished'].includes(job.state) ? '' : 'disabled'}>Delete</button><button class="btn small" type="button" data-export-run="${B.esc(job.id)}" ${exportAdvice.disabled ? 'disabled' : ''}>Export</button></div><p class="small faint" data-export-note>${B.esc(exportAdvice.hint || '')}</p></article>
      <article class="card"><h3>Metrics</h3>${metrics.length ? `<div class="chart">${metrics.slice(-60).map((row) => `<span style="height:${Math.max(3, (Number(row.loss) || 0) / maxLoss * 100)}%" title="step ${B.esc(row.step)} loss ${Number(row.loss).toFixed(4)}"></span>`).join('')}</div><p class="small">${metrics.length} metric rows. Last loss ${Number(metrics[metrics.length - 1].loss || 0).toFixed(4)}.</p>` : '<p>No metrics yet.</p>'}<hr class="subtle-hr"><h4>Log tail</h4><pre>${B.esc((logs.text || '').slice(-4000) || 'No log output yet.')}</pre></article></div>`;
    B.$$('[data-back-runs]', box).forEach((button) => button.addEventListener('click', () => { B.trainTab = 'runs'; B.pages.train(); }));
    B.$$('[data-stop-run]', box).forEach((button) => button.addEventListener('click', async () => {
      if (!confirm('Stop this run? It will be stopped, not finished.')) return;
      try { await B.post('/train/runs/' + encodeURIComponent(button.dataset.stopRun) + '/stop'); B.toast('Stop requested.'); B.showRun(id); } catch (error) { B.toast(error.message, true); }
    }));
    B.$$('[data-delete-run]', box).forEach((button) => button.addEventListener('click', async () => {
      if (!confirm('Delete this run folder? This cannot be undone.')) return;
      try { await B.api('/train/runs/' + encodeURIComponent(button.dataset.deleteRun) + '?confirm=true', { method: 'DELETE' }); B.toast('Run deleted.'); B.pages.train(); } catch (error) { B.toast(error.message, true); }
    }));
    B.$$('[data-export-run]', box).forEach((button) => button.addEventListener('click', async () => {
      try { await B.post('/train/runs/' + encodeURIComponent(button.dataset.exportRun) + '/export', {}); B.toast('Export job started.'); } catch (error) { B.toast(error.message, true); }
    }));
    const resumeSelect = B.$('#resume-checkpoint');
    const showResumeStep = () => {
      if (!resumeSelect) return;
      const option = resumeSelect.options[resumeSelect.selectedIndex];
      const line = B.$('#resume-step-line');
      if (line && option) line.textContent = `Starts at step ${B.num(option.dataset.step)} from ${option.textContent.split(' - ')[0]}.`;
    };
    resumeSelect?.addEventListener('change', showResumeStep);
    B.$('[data-resume-run]')?.addEventListener('click', async () => {
      if (!resumeSelect || !resumeSelect.value) return;
      const option = resumeSelect.options[resumeSelect.selectedIndex];
      const name = option.textContent.split(' - ')[0];
      if (!confirm(`Resume from ${name} at step ${option.dataset.step}? This starts a new run.`)) return;
      try {
        const newJob = await B.post('/train/runs', {
          model_id: runConfig.model_id,
          dataset_id: runConfig.dataset_id,
          context: runConfig.context || runConfig.seq_len || 8192,
          batch_size: runConfig.batch_size || 1,
          grad_accum: runConfig.grad_accum || 1,
          max_steps: runConfig.max_steps || 100,
          learning_rate: runConfig.learning_rate || 0.0002,
          resume_from: resumeSelect.value,
        });
        B.toast(`Resume started: ${newJob.id} from ${name} at step ${option.dataset.step}.`);
        B.showRun(newJob.id);
      } catch (error) { B.toast(error.message, true); }
    });
  } catch (error) { box.innerHTML = B.errorHtml(error); }
};

window.addEventListener('load', B.boot);
