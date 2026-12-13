'use strict';

/* Serve, Chat, Code, Memory, Eval and Settings.  The core helpers and the
   Start/Train pages are in site.js.  This file only adds page renderers. */

// --------------------------------------------------------------------- Serve
// The release path: the site starts the backend's own CLI, and every field on
// this page comes from the engine config or from the backend's own /health.
// The page never builds a llama-server flag list.
B.pages.serve = async function servePage() {
  const [engines, status, models, settings, memory, reports] = await Promise.all([
    B.api('/serve/engines'),
    B.safe(() => B.api('/serve/status'), { running: false }),
    B.api('/models'),
    B.safe(() => B.api('/settings'), {}),
    B.safe(() => B.api('/memory/status'), { available: false }),
    B.safe(() => B.api('/serve/fixed-eval-reports'), { items: [] }),
  ]);
  const llama = engines.llamacpp || {};
  const torch = engines.pytorch || {};
  const list = models.items || [];
  const servable = list.filter((model) => model.servable);
  const running = !!status.running;
  const state = status.state || '';
  // A running server is the source. A reload must not show the default form
  // while the server is on another engine or context.
  const engine = running && status.engine === 'pytorch'
    ? 'pytorch'
    : running ? 'llamacpp' : (B.serveEngine === 'pytorch' ? 'pytorch' : 'llamacpp');
  B.serveEngine = engine;
  const facts = engine === 'llamacpp' ? llama : torch;
  const isLlama = engine === 'llamacpp';
  const health = status.health || null;
  const server = (health && health.result) || {};
  const up = !!(health && health.status === 'ok');
  const modelDown = !!(running && health && health.status && !['ok', 'loading'].includes(health.status));
  const setupContext = isLlama && llama.setup ? Number(llama.setup.context || 0) : 0;
  const context = Number((running && status.context) || B.serveContext || setupContext || facts.context || 8192);
  const warnAbove = Number(facts.warn_above || 0);
  const longNote = isLlama && warnAbove && context > warnAbove
    ? `This context is above ${Number(warnAbove || 0).toLocaleString('en-US')} tokens. The prompt reads slowly and the cache takes more than a gigabyte of video memory. It is allowed.`
    : '';
  const cacheSetting = (running && status.cache_setting) || B.torchCache || 'bf16';
  const serverTorch = running && status.model_id && list.some((model) => model.id === status.model_id)
    ? status.model_id : '';
  const selectedTorch = serverTorch || (B.torchModel && list.some((model) => model.id === B.torchModel) ? B.torchModel : ((servable[0] || list[0] || {}).id || ''));
  B.torchModel = selectedTorch;
  const currentTorch = list.find((model) => model.id === selectedTorch) || {};
  const port = status.port || facts.port || (settings.server || {}).model_port || 8000;
  const serverCache = up && server.cache_type_k
    ? `${B.esc(server.cache_type_k)} key, ${B.esc(server.cache_type_v || 'not reported')} value`
    : null;
  const configCache = isLlama && facts.cache_type_k
    ? `${B.esc(facts.cache_type_k)} key, ${B.esc(facts.cache_type_v || 'not reported')} value - from the engine config`
    : null;
  const engineIssues = (facts.issues || []).filter(Boolean);
  const command = status.command;
  const lastError = status.last_error;
  const root = B.$('#app');
  const exact = (value) => Number(value || 0).toLocaleString('en-US');

  const stateCard = up
    ? `<div class="kv" style="margin-top:12px">
        <dt>Server</dt><dd><span class="pill good">up</span> status ${B.esc(health.status)}</dd>
        <dt>Engine</dt><dd>${B.esc(health.engine || facts.label)}</dd>
        <dt>Model</dt><dd>${B.esc(server.alias || status.alias || 'not reported')}</dd>
        <dt>File</dt><dd class="mono small">${B.esc(server.gguf || status.gguf || 'not reported')}</dd>${llama.setup && llama.setup.quant ? `<dt>Setup choice</dt><dd>${B.esc(llama.setup.quant)} at ${B.esc(Number(llama.setup.context || 0).toLocaleString('en-US'))} tokens</dd>` : ''}
        <dt>Context</dt><dd>${server.context ? exact(server.context) + ' tokens' : 'not reported'}</dd>
        <dt>Key cache</dt><dd class="mono">${B.esc(server.cache_type_k || 'not reported')}</dd>
        <dt>Value cache</dt><dd class="mono">${B.esc(server.cache_type_v || 'not reported')}</dd>
        <dt>Model pid</dt><dd class="mono">${B.esc(server.pid || 'not reported')}</dd>
        <dt>Model port</dt><dd class="mono">${B.esc(server.port || 'not reported')}</dd>
        <dt>Site port</dt><dd class="mono">${B.esc(status.port || 'not reported')}</dd>
        <dt>Loaded</dt><dd>${server.load_seconds !== null && server.load_seconds !== undefined ? B.esc(server.load_seconds) + ' s at ' + B.esc(server.started_at || 'not reported') : 'not reported'}</dd>
        <dt>VRAM</dt><dd>${B.esc((status.vram || {}).text || 'not reported')}${(status.vram || {}).source ? `<span class="small faint"> - ${B.esc(status.vram.source)}, read ${B.esc(status.vram.read_at || 'not recorded')}${status.vram.detail ? '; ' + B.esc(status.vram.detail) : ''}</span>` : ''}</dd>
      </div>`
    : '';
  const commandBlock = up && command
    ? `<h4 style="margin-top:14px">The exact command the server ran</h4><pre>${B.esc(command)}</pre>`
    : '';
  const healthBlock = up && health
    ? `<details style="margin-top:12px"><summary class="small faint">The server's own /health, unchanged</summary><pre>${B.esc(JSON.stringify(health, null, 2))}</pre></details>`
    : '';
  const downBlock = !up
    ? (lastError
      ? `<div class="note bad" style="margin-top:12px"><strong>The model server is not running.</strong><p>${B.esc(lastError)}</p></div>`
      : '') +
      (running && !lastError
        ? `<div class="loading" style="margin-top:12px"><span class="spinner"></span> The site started the backend (${B.esc(state)}). It has not answered /health yet. The model load can take a few seconds.</div>`
        : (!running ? '<p style="margin-top:10px">No model server is running. This card shows only what the server reports; it invents nothing.</p>' : ''))
    : '';

  root.innerHTML = `
    <div class="spread" style="margin-bottom:18px">
      <div class="badge-row"><span class="pill ${up ? 'good' : modelDown ? 'bad' : running ? 'warn' : ''}">${up ? 'server up' : modelDown ? 'server down' : running ? 'server ' + B.esc(state) : 'server stopped'}</span><span class="pill">${B.esc(facts.label || engine)}</span><span class="pill">${servable.length} PyTorch model${servable.length === 1 ? '' : 's'} ready</span><span class="pill">${(engines.tool_calls || {}).proved ? 'tools on in Chat' : 'tools off'}</span></div>
      <button class="btn small" type="button" data-serve-refresh>Refresh</button>
    </div>
    <div class="grid two">
      <article class="card">
        <div class="spread"><h3>Start one model</h3>${running ? B.pill(modelDown ? 'down' : state || 'running') : '<span class="pill">stopped</span>'}</div>
        <div class="field" style="margin-top:14px"><label for="serve-engine">Engine</label><select class="select" id="serve-engine" ${running ? 'disabled' : ''}><option value="llamacpp" ${isLlama ? 'selected' : ''}>llama.cpp - the release path (no torch)</option><option value="pytorch" ${isLlama ? '' : 'selected'}>PyTorch - development (needs torch and a model folder)</option></select></div>
        ${isLlama ? `<div class="kv" style="margin-top:12px"><dt>Model</dt><dd>${B.esc(llama.model_name || 'not named')} <span class="mono small">(${B.esc(llama.alias || 'no alias')})</span></dd><dt>File</dt><dd class="mono small">${B.esc((llama.setup && llama.setup.gguf) || llama.gguf || 'not set')}</dd><dt>Cache</dt><dd>${configCache || 'not set in the engine config'}</dd><dt>Config</dt><dd class="mono small">${B.esc(llama.config_path || 'missing')}</dd></div><p class="small faint" style="margin-top:8px">The flags live in the engine config. The page starts the backend's own command and shows the exact command the server ran.</p>${engineIssues.length ? `<div class="note bad" style="margin-top:10px"><strong>The engine config is not ready.</strong><p>${B.esc(engineIssues.join(' '))}</p></div>` : ''}` : `<div class="field" style="margin-top:12px"><label for="serve-model">Model</label><select class="select" id="serve-model" ${!list.length || running ? 'disabled' : ''}>${list.map((model) => `<option value="${B.esc(model.id)}" ${model.id === selectedTorch ? 'selected' : ''}>${B.esc(model.display_name)} - ${B.esc(model.status)} - ${B.bytes(model.weights_bytes)}</option>`).join('')}</select><span class="hint">${servable.length ? 'The PyTorch engine loads this folder into Python.' : 'No model folder is ready. Add one on Train, or use llama.cpp.'}</span></div>${currentTorch.issues && currentTorch.issues.length ? `<div class="note warn" style="margin-top:10px">${B.esc(currentTorch.issues.join('; '))}</div>` : ''}`}
        <div id="serve-start-error"></div>
        <form id="serve-form" class="stack" style="margin-top:14px">
          <div class="form-grid">
            <div class="field"><label for="serve-context">Context tokens</label><input class="input" id="serve-context" type="number" min="${B.esc(facts.min_context || 4096)}" max="${B.esc(facts.max_context || 262144)}" step="1024" value="${context}" ${running ? 'disabled' : ''}><span class="hint">${exact(facts.min_context || 4096)} to ${exact(facts.max_context || 262144)}. Outside that range the site refuses with the numbers.</span></div>
            ${isLlama ? '<div class="field"><label>Cache</label><div class="note plain" style="margin-top:6px">' + (configCache || 'not set') + '</div><span class="hint">Read from the engine config; the server reports its own value when it runs.</span></div>' : `<div class="field"><label for="serve-cache">Cache</label><select class="select" id="serve-cache" ${running ? 'disabled' : ''}><option value="bf16" ${cacheSetting === 'bf16' ? 'selected' : ''}>bf16 - exact, more memory</option><option value="fp8" ${cacheSetting === 'fp8' ? 'selected' : ''}>fp8 - half memory, lossy</option></select></div>`}
            <div class="field"><label for="serve-port">Port the site talks to</label><input class="input" id="serve-port" type="number" min="1024" max="65535" value="${B.esc(port)}" ${running ? 'disabled' : ''}><span class="hint">A busy port is refused before anything starts.</span></div>
          </div>
          <div id="serve-context-note">${longNote ? `<div class="note warn">${B.esc(longNote)}</div>` : ''}${status.warning ? `<div class="note warn">${B.esc(status.warning)}</div>` : ''}</div>
          ${isLlama ? '' : '<div id="serve-estimate"><div class="note plain">Choose a model and press Estimate. The fit uses the model own weights and key/value shape.</div></div>'}
          <p class="small">${B.esc((engines.tool_calls || {}).text || '')}</p>
          <p class="small faint">One model on the card at a time. The lease is checked before any start. J-Space is not offered here: it needs the PyTorch engine and a memory store.</p>
          <div class="row"><button class="btn primary" type="submit" ${running || !facts.ready ? 'disabled' : ''}>Start server</button>${isLlama ? '' : '<button class="btn" type="button" data-estimate>Estimate</button>'}${running ? '<button class="btn danger" type="button" data-serve-stop>Stop server</button>' : ''}</div>
        </form>
      </article>
      <article class="card">
        <div class="spread"><h3>What the server says</h3>${up ? '<span class="pill good">health ok</span>' : modelDown ? '<span class="pill bad">down</span>' : running ? B.pill(state || 'starting') : '<span class="pill">not running</span>'}</div>
        ${stateCard}
        ${commandBlock}
        ${downBlock}
        ${healthBlock}
        ${!up && running && !lastError ? '<p class="small faint">The page asks the backend for /health and shows the body unchanged.</p>' : ''}
        <div id="serve-log" style="margin-top:12px">${running ? '<button class="btn small" type="button" data-serve-log>Read log</button>' : ''}</div>
        <hr class="subtle-hr">
        <h4>Fixed-eval reports</h4>
        ${reports.items && reports.items.length ? `<div class="list">${reports.items.map((item) => `<div class="list-item"><div><strong class="mono">${B.esc(item.path.split(/[\\\\/]/).pop())}</strong><small>read-only report</small></div></div>`).join('')}</div>` : '<p class="small">No fixed-eval report on disk yet.</p>'}
        <hr class="subtle-hr">
        <h4>GGUF path</h4>
        <form id="gguf-form" class="inline-form"><div class="field"><label for="gguf-path">Folder</label><input class="input" id="gguf-path" value="${B.esc((settings.paths || {}).gguf_root || '')}"></div><button class="btn small" type="submit">Save</button></form>
        <p class="small faint" style="margin-top:8px">GGUF export is not built in this pass. The path is a setting; no C: string is assumed.</p>
        <hr class="subtle-hr">
        <p class="small">Feature 50 is open: the separate EvalScope form. Feature 51 is built: Chat runs the serving owner's one tool loop and shows each call, its arguments and its result. Tools are set on Chat, not here.</p>
      </article>
    </div>`;

  const estimate = async () => {
    const box = B.$('#serve-estimate');
    const select = B.$('#serve-model');
    if (!box) return;
    if (!select || !select.value) return B.toast('No model is ready. Add a folder on Train first.', true);
    const model = select.value;
    const ctx = Number(B.$('#serve-context').value);
    const kind = B.$('#serve-cache').value;
    box.innerHTML = '<div class="loading"><span class="spinner"></span> Measuring the fit...</div>';
    try {
      const result = await B.api(`/serve/estimate?model_id=${encodeURIComponent(model)}&context=${ctx}&cache=${kind}`);
      box.innerHTML = `<div class="grid three" style="margin-top:4px"><div><span class="kicker">Weights</span><div class="big" style="font-size:20px">${B.bytes(result.weights_bytes)}</div></div><div><span class="kicker">KV cache</span><div class="big" style="font-size:20px">${result.cache_bytes === null ? 'unknown' : B.bytes(result.cache_bytes)}</div><p class="tiny">${B.esc(result.estimate_source)}</p></div><div><span class="kicker">Total</span><div class="big" style="font-size:20px">${B.bytes(result.total_bytes)}</div></div></div>${result.warning ? `<div class="note warn" style="margin-top:10px">${B.esc(result.warning)}</div>` : '<div class="note" style="margin-top:10px">This is an estimate, not a promise. The first start tells the truth.</div>'}`;
    } catch (error) { box.innerHTML = B.errorHtml(error); }
  };
  B.$$('[data-estimate]', root).forEach((button) => button.addEventListener('click', estimate));
  B.$$('[data-serve-refresh]', root).forEach((button) => button.addEventListener('click', () => B.pages.serve()));
  B.$('#serve-engine')?.addEventListener('change', (event) => { B.serveEngine = event.target.value; B.serveContext = Number(B.$('#serve-context').value); B.pages.serve(); });
  B.$('#serve-model')?.addEventListener('change', (event) => { B.torchModel = event.target.value; estimate(); });
  const contextInput = B.$('#serve-context');
  if (contextInput) {
    const repaintNote = () => {
      const box = B.$('#serve-context-note');
      if (!box) return;
      const value = Number(contextInput.value);
      const notes = [];
      if (isLlama && warnAbove && value > warnAbove) notes.push(`This context is above ${exact(warnAbove)} tokens. The prompt reads slowly and the cache takes more than a gigabyte of video memory. It is allowed.`);
      if (status.warning) notes.push(status.warning);
      box.innerHTML = notes.map((text) => `<div class="note warn">${B.esc(text)}</div>`).join('');
    };
    contextInput.addEventListener('input', repaintNote);
    contextInput.addEventListener('change', () => { B.serveContext = Number(contextInput.value); repaintNote(); });
  }
  B.$('#serve-cache')?.addEventListener('change', (event) => { B.torchCache = event.target.value; });
  B.$('#serve-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    const button = event.target.querySelector('button[type=submit]');
    button.disabled = true;
    const errorBox = B.$('#serve-start-error');
    if (errorBox) errorBox.innerHTML = '';
    const body = { engine, context: Number(B.$('#serve-context').value), port: Number(B.$('#serve-port').value) };
    if (!isLlama) { body.model_id = B.$('#serve-model').value; body.cache = B.$('#serve-cache').value; }
    try {
      await B.post('/serve/start', body);
      B.toast(isLlama ? 'The llama.cpp server is starting. The model load takes a few seconds.' : 'The PyTorch server is starting.');
      B.pages.serve();
    } catch (error) {
      if (errorBox) errorBox.innerHTML = B.errorHtml(error);
      B.toast(error.message, true);
      button.disabled = false;
    }
  });
  B.$$('[data-serve-stop]', root).forEach((button) => button.addEventListener('click', async () => {
    if (!confirm('Stop the model server?')) return;
    try { const result = await B.post('/serve/stop'); B.toast(result.message || 'The model server is stopped.'); B.pages.serve(); } catch (error) { B.toast(error.message, true); }
  }));
  B.$$('[data-serve-log]', root).forEach((button) => button.addEventListener('click', async () => {
    try { const log = await B.api('/serve/logs?lines=120'); B.$('#serve-log').innerHTML = `<pre>${B.esc(log.text || 'No log output yet.')}</pre>`; } catch (error) { B.$('#serve-log').innerHTML = B.errorHtml(error); }
  }));
  B.$('#gguf-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    try { await B.put('/serve/gguf-path', { path: B.$('#gguf-path').value }); B.toast('GGUF folder saved.'); } catch (error) { B.toast(error.message, true); }
  });
  if (running && !up && state !== 'failed') {
    setTimeout(() => { if (B.pageName() === 'serve') B.pages.serve(); }, 1500);
  }
};

// ---------------------------------------------------------------------- Chat
B.renderToolSteps = function renderToolSteps(steps) {
  if (!Array.isArray(steps) || !steps.length) return '';
  return `<div class="tool-steps"><h4>Tool steps</h4>${steps.map((step) => `<div class="tool-step"><div class="spread"><strong class="mono">${B.esc(step.name || 'tool')}</strong><span class="pill">round ${B.esc(step.round || 1)}</span></div><div class="tiny faint">call ${B.esc(step.call_id || 'no id')}</div><pre>arguments: ${B.esc(JSON.stringify(step.arguments || {}, null, 2))}\nresult:\n${B.esc(step.output || '(no result)')}</pre></div>`).join('')}</div>`;
};

B.chatMemory = { available: false, reason: 'The memory probe has not answered.', path: '' };

B.renderMemoryUsed = function renderMemoryUsed(memory, answer) {
  const used = (memory && Array.isArray(memory.used)) ? memory.used : [];
  const hasList = !!(memory && Array.isArray(memory.used));
  const text = String(answer || '');
  const cited = [...new Set(text.match(/\brec_[0-9a-f]{16}\b/g) || [])];
  const usedIds = new Set(used.map((record) => record.id).filter(Boolean));
  const unknown = cited.filter((id) => !usedIds.has(id));
  const refusalKnown = !!(memory && Object.prototype.hasOwnProperty.call(memory, 'refused')
    && memory.refused !== null && memory.refused !== undefined);
  const refusal = refusalKnown
    ? memory.refused === true
    : /\b(?:i do not know|i don't know|do not have that information|don't have that information|not in (?:the )?memory|no (?:such )?record|cannot find|can't find|unable to find|i cannot answer|i can't answer|not enough information|insufficient information|unable to answer)\b/i.test(text);
  const day = (value) => {
    const raw = String(value || '');
    const match = raw.match(/^\d{4}-\d{2}-\d{2}/);
    return match ? match[0] : 'day not recorded';
  };
  const when = (value) => {
    const raw = String(value || '');
    if (!raw) return '';
    return raw.replace('T', ' ').replace(/Z$/, '').slice(0, 16);
  };
  const checkText = (record) => {
    const status = String(record.check_status || '').toLowerCase();
    const reason = String(record.check_reason || '').trim();
    if (status === 'verified') {
      const kind = record.source_kind === 'code' ? 'code file'
        : record.source_kind === 'file' ? 'file'
        : record.source_kind === 'tool' ? 'tool result'
        : (record.source_kind || 'live source');
      const at = when(record.checked_at);
      return at
        ? `checked against the ${kind} at ${at}`
        : `checked against the ${kind}; the check time was not recorded`;
    }
    if (status === 'unverified') {
      const at = when(record.checked_at);
      if (at) return `check attempted at ${at}; not verified${reason ? ': ' + reason : ''}`;
      return `not re-checked${reason ? ': ' + reason : ''}`;
    }
    return reason ? `not re-checked: ${reason}` : 'not re-checked; no live check is recorded';
  };
  const line = (record) => {
    const matched = Array.isArray(record.matched_terms)
      ? record.matched_terms.map((term) => B.esc(String(term))).filter(Boolean)
      : [];
    const channels = Array.isArray(record.channels)
      ? record.channels.map((channel) => B.esc(String(channel))).filter(Boolean)
      : [];
    const numeric = Number(record.score);
    const hasScore = record.score !== null && record.score !== undefined
      && record.score !== '' && Number.isFinite(numeric);
    const score = hasScore ? numeric.toFixed(4) : 'not recorded';
    let why;
    if (record.matched_only_subject) {
      why = `match score ${score}; used only because it shares a subject word (word match only; no semantic channel)`
        + (matched.length ? `: ${matched.join(', ')}` : ' with the question');
    } else {
      why = `match score ${score}; matched words: ${matched.length ? matched.join(', ') : 'none recorded'}`;
      if (channels.length) why += `; found by ${channels.join(', ')}`;
    }
    return `<li><span class="mono">${B.esc(record.id || 'unknown id')}</span> · project ${B.esc(record.project_id || 'unknown')} · ${B.esc(day(record.created_at))} · "${B.esc(record.first_line || '(no text)')}" — ${why}; ${checkText(record)}.</li>`;
  };
  if (!used.length) {
    const unknownText = unknown.length
      ? ` The answer names ${unknown.map((id) => `<span class="mono">${B.esc(id)}</span>`).join(', ')}, but serving returned no used record.`
      : '';
    if (!hasList) {
      return `<div class="memory-evidence" style="margin-top:10px;border-top:1px solid var(--line-soft);padding-top:8px"><p class="small" style="margin:0"><strong>No memory record list was saved for this answer.</strong> The page cannot tell from this saved turn whether the answer used its weights or refused.${unknownText}</p></div>`;
    }
    const state = refusal ? 'The model refused to answer.' : 'The model answered from its weights.';
    return `<div class="memory-evidence" style="margin-top:10px;border-top:1px solid var(--line-soft);padding-top:8px"><p class="small" style="margin:0"><strong>No memory records were used.</strong> ${state}${unknownText}</p></div>`;
  }
  const sourced = cited.some((id) => usedIds.has(id));
  const note = unknown.length
    ? `<p class="tiny faint" style="margin:6px 0 0">The answer names a record id serving did not use: ${unknown.map((id) => `<span class="mono">${B.esc(id)}</span>`).join(', ')}.</p>`
    : (sourced || cited.length ? '' : '<p class="tiny faint" style="margin:6px 0 0">The answer names none of these record ids.</p>');
  return `<div class="memory-evidence" style="margin-top:10px;border-top:1px solid var(--line-soft);padding-top:8px">
    <div class="small"><strong>Memory records used</strong> (${used.length})</div>
    <ul style="margin:6px 0 0;padding-left:18px">${used.map(line).join('')}</ul>
    ${note}
  </div>`;
};

B.renderChatMessage = function renderChatMessage(message, project) {
  const content = `<div class="body">${B.esc(message.content || '')}</div>`;
  const stopped = message.stopped
    ? `<div class="note warn" style="margin-top:8px">Stopped${message.stop_reason ? ': ' + B.esc(message.stop_reason) : ''}. The partial reply was kept.</div>`
    : '';
  const assistant = message.role === 'assistant'
    ? B.renderMemoryUsed(message.memory, message.content)
      + (typeof project === 'function' ? project(message) : '')
      + B.renderToolSteps(message.tool_steps)
    : '';
  return `<div class="msg ${message.role === 'user' ? 'user' : ''}"><span class="who">${B.esc(message.role || 'user')}</span>${content}${stopped}${assistant}</div>`;
};

B.pages.chat = async function chatPage() {
  const [sessions, models, server, memory, memoryState, toolsState, projects] = await Promise.all([
    B.api('/chat/sessions?limit=80'),
    B.api('/models'),
    B.safe(() => B.api('/serve/status'), { running: false }),
    B.safe(() => B.api('/memory/status'), { available: false }),
    B.safe(() => B.api('/chat/memory'), { available: false, reason: 'The memory probe did not answer.', path: '' }),
    B.safe(() => B.api('/chat/tools'), { enabled: false, folder: '', folder_exists: false, engine: null, note: 'Tools are not available.', proved: false }),
    B.safe(() => B.api('/memory/projects'), { items: [] }),
  ]);
  B.chatTools = !!toolsState.enabled;
  B.chatMemory = memoryState;
  const list = sessions.items || [];
  if (!B.chatSession || !list.some((item) => item.id === B.chatSession)) B.chatSession = list[0] ? list[0].id : null;
  const modelList = models.items || [];
  const projectRows = (projects.items || []).filter((item) => item && item.id);
  const knownProjects = new Set(projectRows.map((item) => item.id));
  const requested = B.memoryProject || 'default';
  const project = knownProjects.has(requested) ? requested : (projects.default || 'default');
  if (project !== B.memoryProject) B.setMemoryProject(project);
  const projectLabel = project === 'shared' ? 'shared only' : `${project} + shared`;
  const nextTurnLine = project === 'shared'
    ? 'Next turn uses Project shared only: shared records only.'
    : `Next turn uses Project ${project} + shared: this project plus shared, never another project's.`;
  const offReason = String(memoryState.reason || 'Serving did not report a usable memory store.');
  const offLine = /[.!?]$/.test(offReason) ? offReason : `${offReason}.`;
  B.chatState = { list, modelList, server, memory, tools: toolsState, project };
  const serverUp = !!(server.running && (!server.health || ['ok', 'loading'].includes(server.health.status)));
  const engineLine = serverUp
    ? `Talking to <strong>${B.esc(server.model_id || 'the model')}</strong> on port ${B.esc(server.port)}.${server.engine === 'llamacpp' ? ` llama.cpp pid ${B.esc(server.server_pid || 'not reported')}, context ${server.context ? Number(server.context).toLocaleString('en-US') : 'not reported'}.` : ' PyTorch.'}`
    : 'No model server is running. Chat is read-only until Serve starts one.';
  const toolsBox = `<div class="tools-box" style="margin-top:10px;border-top:1px solid var(--line-soft);padding-top:10px">
    <div class="spread"><label class="row small"><input type="checkbox" id="chat-tools" ${toolsState.enabled ? 'checked' : ''} ${toolsState.engine === 'pytorch' ? 'disabled' : ''}> Tools</label><span class="pill ${toolsState.enabled ? 'good' : ''}">${toolsState.proved ? (toolsState.enabled ? 'on' : 'off') : 'off'}</span></div>
    <p class="small" id="chat-tools-note" style="margin:6px 0">${B.esc(toolsState.note || '')}</p>
    <div class="row"><input class="input" id="chat-tool-folder" style="flex:1" value="${B.esc(toolsState.folder || '')}" aria-label="Tool folder"><button class="btn small" type="button" data-save-tool-folder>Save folder</button></div>
    <p class="tiny faint" style="margin:6px 0 0">The model may read only this folder. The tools are list_files and read_file.</p>
  </div>`;
  const root = B.$('#app');
  root.innerHTML = `<div class="split">
    <aside class="card flat" style="padding:12px">
      <div class="spread" style="padding:4px 4px 10px"><h3>Conversations</h3><button class="btn primary small" type="button" data-new-chat ${!modelList.length ? 'disabled' : ''}>New</button></div>
      <div id="session-list" class="list">${list.length ? list.map((item) => `<div class="list-item ${item.id === B.chatSession ? 'active' : ''}" data-session="${B.esc(item.id)}"><div><strong>${B.esc(item.title || 'Untitled')}</strong><small>${item.message_count || 0} messages - ${B.ago(item.updated_at)}</small></div><span class="pill">${B.esc(item.model_id || 'no model')}</span></div>`).join('') : '<div class="empty"><strong>No conversation.</strong><p>Make one after a model is served.</p></div>'}</div>
      <div id="chat-server-note" class="note ${server.running ? '' : 'warn'}" style="margin-top:12px">${engineLine}</div>
      <hr class="subtle-hr"><p class="small faint">One tool loop, imported from the serving owner. A plain answer shows no tool panel. The model reads only the tool folder set below.</p>
    </aside>
    <section class="card" style="padding:0; overflow:hidden">
      <div id="chat-head" class="spread" style="padding:14px 16px; border-bottom:1px solid var(--line-soft)">
        <div><h3 id="chat-title">${B.esc((list.find((item) => item.id === B.chatSession) || {}).title || 'No conversation')}</h3><p id="chat-meta" class="small faint">${B.chatSession ? `Saved on this PC - next turn project ${B.esc(projectLabel)}` : `Start a conversation - next turn project ${B.esc(projectLabel)}`}</p></div>
        <div class="row">${B.chatSession ? '<button class="btn small" type="button" data-rename-chat>Rename</button><button class="btn danger small" type="button" data-delete-chat>Delete</button>' : ''}</div>
      </div>
      <div class="chat">
        <div class="messages" id="messages"><div class="empty"><strong>${B.chatSession ? 'Loading the transcript...' : 'No messages yet.'}</strong><p>${B.chatSession ? '' : 'Choose New. The model must be running to answer.'}</p></div></div>
        <div class="composer">
          <div class="messages-note" id="chat-project-line">${memoryState.available ? B.esc(nextTurnLine) : `Memory is off. ${B.esc(offLine)} No project records will be read.`}</div>
          <div id="chat-error"></div>
          <textarea class="textarea" id="chat-text" placeholder="${serverUp ? 'Write a message...' : 'Start the model on Serve first.'}" ${!serverUp || !B.chatSession ? 'disabled' : ''}></textarea>
          <div class="row" style="justify-content:space-between">
            <div class="row small">
              <label>Temp <input class="input" id="chat-temp" style="width:64px;padding:4px 6px" type="number" min="0" max="2" step="0.1" value="0.7"></label>
              <label>Max tokens <input class="input" id="chat-max" style="width:84px;padding:4px 6px" type="number" min="1" max="256000" step="1" value="1024"></label>
              <label class="row"><input id="chat-memory" type="checkbox" ${memoryState.available ? 'checked' : 'disabled'}> use memory</label>
            </div>
            <div class="row"><button class="btn small" type="button" data-chat-stop disabled>Stop</button><button class="btn primary" type="button" data-chat-send ${!serverUp || !B.chatSession ? 'disabled' : ''}>Send</button></div>
          </div>
          <p class="tiny faint" id="chat-context">The request may be up to 256,000 tokens with a warning. Above that the site refuses with the limit.</p>
          ${toolsBox}
        </div>
      </div>
    </section>
  </div>`;
  B.$$('[data-session]', root).forEach((item) => item.addEventListener('click', () => { B.chatSession = item.dataset.session; B.pages.chat(); }));
  B.$$('[data-new-chat]', root).forEach((button) => button.addEventListener('click', async () => {
    try {
      const record = await B.post('/chat/sessions', { title: 'New chat', model_id: (modelList.find((model) => model.servable) || {}).id || null });
      B.chatSession = record.id; B.pages.chat();
    } catch (error) { B.toast(error.message, true); }
  }));
  B.$$('[data-rename-chat]', root).forEach((button) => button.addEventListener('click', async () => {
    const record = B.chatState.list.find((item) => item.id === B.chatSession);
    const title = prompt('New title', record ? record.title : 'New chat');
    if (!title) return;
    try { await B.patch('/chat/sessions/' + encodeURIComponent(B.chatSession), { title }); B.pages.chat(); } catch (error) { B.toast(error.message, true); }
  }));
  B.$$('[data-delete-chat]', root).forEach((button) => button.addEventListener('click', async () => {
    if (!confirm('Delete this conversation from this PC?')) return;
    try { await B.api('/chat/sessions/' + encodeURIComponent(B.chatSession) + '?confirm=true', { method: 'DELETE' }); B.chatSession = null; B.toast('Chat deleted.'); B.pages.chat(); } catch (error) { B.toast(error.message, true); }
  }));
  if (!B.chatSession) return;
  const session = await B.api('/chat/sessions/' + encodeURIComponent(B.chatSession));
  B.chatState.session = session;
  const messages = session.messages || [];
  const turnProject = (message) => {
    if (!message || message.role !== 'assistant') return '';
    if (!message.project_id) {
      return '<div class="messages-note">Project: unknown, saved before projects. This answer did not record a project.</div>';
    }
    const label = message.project_id === 'shared' ? 'Project shared only' : `Project ${message.project_id} + shared`;
    return `<div class="messages-note">This turn ran as ${B.esc(label)}.</div>`;
  };
  B.$('#messages').innerHTML = messages.length ? messages.map((message) => B.renderChatMessage(message, turnProject)).join('') : '<div class="empty"><strong>No messages yet.</strong><p>Write the first one below.</p></div>';
  const box = B.$('#messages');
  box.scrollTop = box.scrollHeight;
  // A reload is a new page but not a new server stream.  If one is still
  // live, this page must be able to stop it with the same button.
  const live = await B.safe(() => B.api('/chat/sessions/' + encodeURIComponent(B.chatSession) + '/stream'), { active: false });
  if (live && live.active) {
    const meta = B.$('#chat-meta');
    if (meta) meta.textContent = 'A reply is still generating on the server. Press Stop to keep its partial text.';
    B.$$('[data-chat-stop]', root).forEach((button) => { button.disabled = false; });
  }
  const memoryToggle = B.$('#chat-memory');
  const projectLineBox = B.$('#chat-project-line');
  const repaintProjectLine = () => {
    if (!projectLineBox) return;
    const on = memoryState.available && (!memoryToggle || memoryToggle.checked);
    projectLineBox.textContent = on ? nextTurnLine : `Memory is off. ${offLine} No project records will be read.`;
  };
  memoryToggle?.addEventListener('change', repaintProjectLine);
  const text = B.$('#chat-text');
  const send = async () => {
    const content = text.value.trim();
    if (!content) return;
    text.value = '';
    const errorBox = B.$('#chat-error');
    if (errorBox) errorBox.innerHTML = '';
    B.$('#messages').insertAdjacentHTML('beforeend', `<div class="msg user"><span class="who">you</span><div class="body">${B.esc(content)}</div></div><div class="msg assistant" id="pending-reply"><span class="who">model</span><div class="body"><span class="spinner" style="width:13px;height:13px"></span></div><div id="pending-tools"></div></div>`);
    B.$('#messages').scrollTop = B.$('#messages').scrollHeight;
    B.chatState.abort = new AbortController();
    B.chatState.serverDown = false;
    const watchdog = setInterval(async () => {
      try {
        const current = await B.api('/serve/status');
        if (!current.running || (current.health && !['ok', 'loading'].includes(current.health.status))) {
          B.chatState.serverDown = true;
          B.chatState.abort?.abort();
        }
      } catch { /* the stream's own error path reports a failed status read */ }
    }, 2000);
    B.$$('[data-chat-stop]', root).forEach((button) => { button.disabled = false; });
    B.$$('[data-chat-send]', root).forEach((button) => { button.disabled = true; });
    try {
      const response = await fetch(`/api/v2/chat/sessions/${encodeURIComponent(B.chatSession)}/stream`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', 'X-TrainWebsite': '1' },
        body: JSON.stringify({ content, model_id: (B.chatState.server || {}).model_id || null, temperature: Number(B.$('#chat-temp').value), max_tokens: Number(B.$('#chat-max').value), memory: !!(B.chatMemory && B.chatMemory.available && (!B.$('#chat-memory') || B.$('#chat-memory').checked)), tools: !!B.chatTools, project_id: B.chatState.project || B.memoryProject || 'default' }),
        signal: B.chatState.abort.signal,
      });
      if (!response.ok) {
        const data = await response.json().catch(() => null);
        throw new Error((data && data.error && data.error.message) || `The model did not answer (${response.status}).`);
      }
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let answer = '';
      let steps = [];
      let saved = false;
      let stopped = false;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split('\n\n');
        buffer = events.pop() || '';
        for (const event of events) {
          const lines = event.split('\n');
          const kind = (lines.find((line) => line.startsWith('event:')) || '').slice(6).trim();
          const dataLine = lines.find((line) => line.startsWith('data:'));
          let payload = null;
          try { payload = dataLine ? JSON.parse(dataLine.slice(5).trim()) : null; } catch { payload = null; }
          if (kind === 'token' && payload && payload.text) {
            answer += payload.text;
            const pending = B.$('#pending-reply .body');
            if (pending) pending.textContent = answer;
          } else if (kind === 'tools' && payload) {
            steps = payload.steps || [];
            const box = B.$('#pending-tools');
            if (box) box.innerHTML = B.renderToolSteps(steps);
          } else if (kind === 'done' && payload && payload.message) {
            answer = payload.message.content || answer;
            steps = payload.tool_steps || steps;
            saved = true;
          } else if (kind === 'stopped' && payload && payload.message) {
            answer = payload.message.content || answer;
            steps = payload.message.tool_steps || steps;
            stopped = true;
            saved = true;
          } else if (kind === 'error') {
            const code = payload && payload.error && payload.error.code;
            if (['model_down', 'model_stream_failed', 'server_unreachable'].includes(code)) B.chatState.serverDown = true;
            throw new Error((payload && payload.error && payload.error.message) || 'The model did not answer.');
          }
        }
      }
      if (!saved) throw new Error('The reply did not finish. Check the Serve page.');
      const pending = B.$('#pending-reply');
      if (pending) {
        pending.removeAttribute('id');
        pending.querySelector('.body').textContent = answer || '(empty reply)';
        if (stopped) pending.insertAdjacentHTML('beforeend', '<div class="note warn" style="margin-top:8px">Stopped. The partial reply is saved.</div>');
        const box = B.$('#pending-tools');
        if (box) { box.innerHTML = B.renderToolSteps(steps); box.removeAttribute('id'); }
      }
      B.toast(stopped ? 'Stopped. The partial reply is saved.' : 'Reply saved in this chat.');
      await B.safe(() => B.pages.chat(), null);
    } catch (error) {
      const pending = B.$('#pending-reply');
      if (pending) pending.remove();
      const errorBox = B.$('#chat-error');
      if (B.chatState.serverDown) {
        B.chatState.server.running = false;
        const note = B.$('#chat-server-note');
        if (note) { note.className = 'note warn'; note.textContent = 'The model server is stopped. Start it on Serve.'; }
        if (errorBox) errorBox.innerHTML = B.errorHtml({ message: 'The model server stopped while it was answering. Start it again on Serve, then send the message again.', action: 'Open Serve and start the model.' }, 'serve');
        B.toast('The model server stopped while it was answering.', true);
      } else {
        if (errorBox) errorBox.innerHTML = B.errorHtml(error);
        B.toast(error.name === 'AbortError' ? 'Stopped in the browser. The server was not asked to kill a turn.' : error.message, true);
      }
    } finally {
      clearInterval(watchdog);
      B.chatState.serverDown = false;
      B.chatState.abort = null;
      B.$$('[data-chat-stop]', root).forEach((button) => { button.disabled = true; });
      B.$$('[data-chat-send]', root).forEach((button) => { button.disabled = !B.chatState.server.running; });
    }
  };
  B.$$('[data-chat-send]', root).forEach((button) => button.addEventListener('click', send));
  text?.addEventListener('keydown', (event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); send(); } });
  B.$$('[data-chat-stop]', root).forEach((button) => button.addEventListener('click', async () => {
    if (!B.chatSession) return;
    button.disabled = true;
    try {
      const result = await B.post('/chat/sessions/' + encodeURIComponent(B.chatSession) + '/stop');
      B.toast((result && result.message) || 'Stop requested.');
      await B.safe(() => B.pages.chat(), null);
    } catch (error) {
      if (/not running|unknown_stream/i.test(error.message || '')) {
        B.toast('The reply already ended.');
        await B.safe(() => B.pages.chat(), null);
      } else {
        B.toast(error.message, true);
      }
    }
  }));
  B.$('#chat-tools')?.addEventListener('change', async (event) => {
    try {
      const state = await B.put('/chat/tools', { enabled: event.target.checked });
      B.chatTools = !!state.enabled;
      event.target.checked = B.chatTools;
      const note = B.$('#chat-tools-note');
      if (note) note.textContent = state.note || '';
    } catch (error) {
      event.target.checked = !event.target.checked;
      B.toast(error.message, true);
    }
  });
  B.$('[data-save-tool-folder]')?.addEventListener('click', async () => {
    try {
      const state = await B.put('/chat/tools', { folder: B.$('#chat-tool-folder').value });
      B.toast('Tool folder saved.');
      const input = B.$('#chat-tool-folder');
      if (input) input.value = state.folder || input.value;
      const note = B.$('#chat-tools-note');
      if (note) note.textContent = state.note || '';
      B.chatTools = !!state.enabled;
      const box = B.$('#chat-tools');
      if (box) { box.checked = B.chatTools; box.disabled = state.engine === 'pytorch'; }
    } catch (error) { B.toast(error.message, true); }
  });
};

// ---------------------------------------------------------------------- Code
B.codeState = { treePath: '', file: null, change: null };

B.pages.code = async function codePage() {
  const [folders, tree, changes, server] = await Promise.all([
    B.safe(() => B.api('/code/folders'), { items: [] }),
    B.safe(() => B.api('/code/tree?root_id=project&path=' + encodeURIComponent(B.codeState.treePath)), { items: [] }),
    B.safe(() => B.api('/code/changes?root_id=project&limit=30'), { items: [] }),
    B.safe(() => B.api('/serve/status'), { running: false }),
  ]);
  B.codeState.server = server;
  B.codeState.tree = tree;
  const root = B.$('#app');
  root.innerHTML = `<div class="split">
    <aside class="card flat" style="padding:12px">
      <div class="spread"><h3>Files</h3><span class="pill">${B.esc((folders.items || [])[0]?.name || 'project')}</span></div>
      <p class="small faint" style="margin:8px 0">One edit limit: ${B.esc('200,000')} bytes. Above it the file is read-only.</p>
      <div class="tree" id="tree">${renderTree(tree.items || [], B.codeState.treePath)}</div>
      <hr class="subtle-hr"><h4>Changes</h4><div id="changes" class="list">${(changes.items || []).length ? changes.items.map((change) => `<div class="list-item" data-change="${B.esc(change.id)}"><div><strong class="mono">${B.esc(change.path)}</strong><small>${change.added >= 0 ? '+' : ''}${change.added} lines - ${B.ago(change.created_at)}</small></div>${change.reverted ? '<span class="pill">reverted</span>' : ''}</div>`).join('') : '<p class="small faint">No saved change yet.</p>'}</div>
    </aside>
    <section class="card" style="min-width:0">
      <div class="spread"><div><span class="kicker">file</span><h3 class="mono" id="file-name">${B.esc(B.codeState.file ? B.codeState.file.path : 'Choose a file')}</h3></div><div class="row">${B.codeState.file ? `<span class="pill">${B.bytes(B.codeState.file.bytes)}</span><span class="pill ${B.codeState.file.editable ? 'good' : 'warn'}">${B.codeState.file.editable ? 'editable' : 'read-only'}</span>` : ''}</div></div>
      <div id="file-box" style="margin-top:12px">${B.codeState.file ? renderFile(B.codeState.file) : '<div class="empty"><strong>Choose a text file.</strong><p>The tree is read-only for folders the site protects.</p></div>'}</div>
      <hr class="subtle-hr">
      <div class="grid two">
        <div><h4>Ask the local model</h4><p class="small faint">One-file proposal. Apply is a second, explicit click. The multi-step task and command approval are open, not built.</p><form id="propose-form" class="stack" style="margin-top:10px"><div class="field"><label for="propose-instruction">Instruction</label><textarea class="textarea" id="propose-instruction" placeholder="Make the error message plain."></textarea></div><button class="btn small" type="submit" ${server.running ? '' : 'disabled'}>Propose</button></form><div id="proposal-box" style="margin-top:10px"></div></div>
        <div><h4>Change log</h4><div id="change-box"><p class="small faint">Open a change on the left to see its diff and revert it.</p></div></div>
      </div>
    </section>
  </div>`;
  B.$$('[data-tree-dir]', root).forEach((button) => button.addEventListener('click', () => { B.codeState.treePath = button.dataset.treeDir; B.codeState.file = null; B.pages.code(); }));
  B.$$('[data-tree-file]', root).forEach((button) => button.addEventListener('click', () => B.openCodeFile(button.dataset.treeFile)));
  B.$$('[data-change]', root).forEach((item) => item.addEventListener('click', () => B.openChange(item.dataset.change)));
  B.$('#save-file')?.addEventListener('click', async () => {
    const editor = B.$('#editor');
    if (!editor || !B.codeState.file) return;
    try {
      const result = await B.put('/code/file', { root_id: 'project', path: B.codeState.file.path, text: editor.value, expected_sha256: B.codeState.file.sha256 });
      B.toast('File saved. A change record was written.');
      B.openCodeFile(result.path);
    } catch (error) { B.toast(error.message, true); }
  });
  B.$('#propose-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    if (!B.codeState.file) return B.toast('Open a file first.', true);
    const box = B.$('#proposal-box');
    box.innerHTML = '<div class="loading"><span class="spinner"></span> Waiting for the local model...</div>';
    try {
      const proposal = await B.post('/code/propose', { root_id: 'project', path: B.codeState.file.path, instruction: B.$('#propose-instruction').value });
      box.innerHTML = `<div class="note">A proposal is ready. Nothing was written.</div><details style="margin-top:8px"><summary class="small">Show proposal</summary><pre>${B.esc(proposal.text || '')}</pre></details><button class="btn primary small" type="button" data-apply-proposal="${B.esc(proposal.id)}">Apply this proposal</button>`;
      B.$('[data-apply-proposal]', box)?.addEventListener('click', async () => {
        if (!confirm('Write this proposal to the file?')) return;
        try { await B.post('/code/apply', { proposal_id: proposal.id, confirm: true }); B.toast('Proposal applied.'); B.pages.code(); } catch (error) { B.toast(error.message, true); }
      });
    } catch (error) { box.innerHTML = B.errorHtml(error); }
  });
};

function renderTree(items, base) {
  return items.map((item) => {
    if (item.kind === 'dir') return `<button class="dir" type="button" data-tree-dir="${B.esc(item.path)}">/${B.esc(item.name)}</button>`;
    return `<button class="file" type="button" data-tree-file="${B.esc(item.path)}">${B.esc(item.name)}</button>`;
  }).join('') || '<p class="small faint">This folder is empty.</p>';
}

function renderFile(file) {
  return `<div class="row" style="justify-content:space-between;margin-bottom:8px"><span class="small mono">${B.esc(file.path)}</span><div class="row">${file.editable ? '<button class="btn primary small" type="button" id="save-file">Save</button>' : '<span class="pill warn">read-only over the edit limit</span>'}</div></div><textarea class="textarea code-editor" id="editor" ${file.editable ? '' : 'readonly'}>${B.esc(file.text)}</textarea><p class="tiny faint" style="margin-top:6px">sha256 ${B.esc(file.sha256)} - ${file.lines} lines</p>`;
}

B.openCodeFile = async function openCodeFile(path) {
  try {
    const file = await B.api('/code/file?root_id=project&path=' + encodeURIComponent(path));
    B.codeState.file = file;
    B.pages.code();
  } catch (error) { B.toast(error.message, true); }
};

B.openChange = async function openChange(id) {
  try {
    const change = await B.api('/code/changes/' + encodeURIComponent(id));
    B.codeState.change = change;
    const box = B.$('#change-box');
    box.innerHTML = `<div class="spread"><strong class="mono">${B.esc(change.path)}</strong>${change.reverted ? '<span class="pill">reverted</span>' : '<button class="btn danger small" type="button" data-revert="' + B.esc(change.id) + '">Revert</button>'}</div><div class="diff" style="margin-top:8px">${diffText(change.before, change.after)}</div>`;
    B.$('[data-revert]', box)?.addEventListener('click', async () => {
      if (!confirm('Revert this change? The file is written back to its previous text.')) return;
      try { await B.post('/code/revert', { change_id: change.id, confirm: true }); B.toast('Change reverted.'); B.pages.code(); } catch (error) { B.toast(error.message, true); }
    });
  } catch (error) { B.toast(error.message, true); }
};

function diffText(before, after) {
  const oldLines = String(before || '').split('\n');
  const newLines = String(after || '').split('\n');
  const max = Math.max(oldLines.length, newLines.length);
  let html = '';
  for (let i = 0; i < max; i += 1) {
    if (oldLines[i] !== newLines[i]) {
      if (oldLines[i] !== undefined) html += `<span class="del">- ${B.esc(oldLines[i])}</span>\n`;
      if (newLines[i] !== undefined) html += `<span class="add">+ ${B.esc(newLines[i])}</span>\n`;
    } else if (oldLines[i] !== undefined) {
      html += `  ${B.esc(oldLines[i])}\n`;
    }
  }
  return html || '<span class="faint">No line change.</span>';
}

// --------------------------------------------------------------------- Memory
B.memoryPendingDelete = '';
B.memoryLastDelete = null;

B.memoryProject = (() => {
  try { return localStorage.getItem('bubba.memoryProject') || 'default'; } catch { return 'default'; }
})();

B.setMemoryProject = function setMemoryProject(value) {
  B.memoryProject = String(value || 'default').trim().toLowerCase() || 'default';
  try { localStorage.setItem('bubba.memoryProject', B.memoryProject); } catch { /* a private window keeps it for this page only */ }
};

B.memoryCountText = function memoryCountText(counts) {
  if (!counts || typeof counts.active_records !== 'number') {
    return { active: 'not read', superseded: 'not read', tombstones: 'not read', procedures: 'not read', live: 'not read' };
  }
  const total = Number(counts.procedures) || 0;
  const current = Number(counts.current_procedures) || 0;
  const superseded = Number(counts.superseded_records) || 0;
  const live = Number(counts.live_records) || (Number(counts.active_records) + superseded);
  return {
    active: B.num(counts.active_records),
    superseded: B.num(superseded),
    tombstones: B.num(counts.tombstones),
    procedures: total
      ? (current === total ? `${B.num(total)} current` : `${B.num(current)} current of ${B.num(total)}`)
      : 'none',
    live: B.num(live),
  };
};

B.pages.memory = async function memoryPage() {
  const requested = B.memoryProject || 'default';
  const [status, projects] = await Promise.all([
    B.api('/memory/status'),
    B.safe(() => B.api('/memory/projects'), { items: [] }),
  ]);
  const projectRows = (projects.items || []).filter((item) => item && item.id);
  const known = new Set(projectRows.map((item) => item.id));
  const project = known.has(requested) ? requested : (projects.default || 'default');
  if (project !== B.memoryProject) B.setMemoryProject(project);
  // Resolve the project before the graph or record request.  A stale
  // localStorage value must not fetch another project and display 0 as fact.
  const [graph, records] = await Promise.all([
    B.safe(() => B.api('/memory/graph?limit=200&project_id=' + encodeURIComponent(project)), null),
    B.safe(() => B.api('/memory/records?limit=50&project_id=' + encodeURIComponent(project)), null),
  ]);
  const projectLabel = project === 'shared' ? 'shared only' : `${project} + shared`;
  const scopeLine = project === 'shared'
    ? 'Project shared. A turn reads only shared records.'
    : `Project ${project} + shared. A turn sees its own project plus shared records and never another project's.`;
  const graphEmpty = project === 'shared' ? 'No nodes in shared.' : `No nodes in project ${project} or shared.`;
  const options = projectRows.length ? projectRows : [{ id: project, records: records ? records.total || 0 : 0 }];
  const root = B.$('#app');
  const last = B.memoryLastDelete;
  const counts = B.memoryCountText(status.counts);
  root.innerHTML = `
    ${last ? `<div class="note" style="margin-bottom:14px"><strong>Removed.</strong> ${B.esc(last.message || '')}</div>` : ''}
    <section class="section"><article class="card"><div class="spread"><h3>Project scope</h3><span class="pill">${B.esc(projectLabel)}</span></div>
      <div class="field" style="margin-top:12px"><label for="memory-project">Project</label><select class="select" id="memory-project">${options.map((item) => `<option value="${B.esc(item.id)}" ${item.id === project ? 'selected' : ''}>${B.esc(item.id)}</option>`).join('')}</select></div>
      <p class="small" style="margin-top:8px">${B.esc(scopeLine)}</p>
      <p class="small" style="margin-top:8px">${records ? `<strong>${B.num(records.total)}</strong> live records in ${B.esc(projectLabel)}.` : 'The record count could not be read; no count is claimed.'} The Store card below counts the whole store.</p>
    </article></section>
    <div class="grid two">
      <article class="card"><div class="spread"><h3>Store</h3>${status.available ? '<span class="pill good">available</span>' : '<span class="pill warn">not usable</span>'}</div><div class="kv" style="margin-top:12px"><dt>Path</dt><dd class="mono small">${B.esc(status.path)}</dd><dt>Integrity</dt><dd>${B.esc(status.integrity)}</dd><dt>Active records</dt><dd>${counts.active}</dd><dt>Superseded</dt><dd>${counts.superseded}</dd><dt>Tombstones</dt><dd>${counts.tombstones}</dd><dt>Procedures</dt><dd>${counts.procedures}</dd><dt>Tables</dt><dd>${Object.keys(status.tables || {}).length ? Object.entries(status.tables).map(([name, count]) => `${B.esc(name)} (${count})`).join(', ') : 'none read'}</dd></div><p class="tiny faint" style="margin-top:8px">The table count is raw rows. The split above counts active, superseded and tombstoned rows, plus procedures.</p>${status.message ? `<div class="note warn" style="margin-top:12px">${B.esc(status.message)}</div>` : ''}</article>
      <article class="card"><div class="spread"><h3>Project ${B.esc(projectLabel)}</h3><span class="pill">read only</span></div>${graph ? `<div class="badge-row" style="margin-top:12px"><span class="pill good">${B.num(graph.counts.nodes)} nodes</span><span class="pill">${B.num(graph.counts.edges)} edges</span><span class="pill">${B.num(graph.counts.records)} records</span></div><p class="small faint" style="margin-top:8px">${B.esc(graph.line || 'Read from graph_node in this scope.')}</p>${graph.nodes && graph.nodes.length ? `<div class="table-wrap" style="margin-top:12px"><table><thead><tr><th>Node</th><th>Type</th><th>Name</th></tr></thead><tbody>${graph.nodes.slice(0, 200).map((node) => `<tr><td class="mono">${B.esc(node.id || '')}</td><td>${B.esc(node.type || '')}</td><td>${B.esc(node.name || '')}</td></tr>`).join('')}</tbody></table></div>` : `<p style="margin-top:10px">${B.esc(graphEmpty)} This page shows no invented node.</p>`}` : `<p style="margin-top:10px">The graph is not read while the store is unavailable or the scope is refused. The expected path is above.</p>`}</article>
    </div>
    <section class="section"><div class="section-head"><div><h2>Records</h2><p>The ids and sources in ${B.esc(projectLabel)}. Delete needs the exact id typed.</p></div><span class="pill">${records ? `${records.items.length} shown of ${B.num(records.total)} live in ${B.esc(projectLabel)}` : 'record count not read'}</span></div>
      ${records && records.items.length ? `<div class="table-wrap"><table><thead><tr><th>Id</th><th>Kind</th><th>Source</th><th>Preview</th><th></th></tr></thead><tbody>${records.items.map((record) => `<tr><td class="mono">${B.esc(record.id)}</td><td>${B.esc(record.kind)}</td><td class="mono small">${B.esc(record.source)}</td><td class="small">${B.esc(record.summary || record.preview || '')}</td><td><button class="btn small" type="button" data-memory-delete="${B.esc(record.id)}">Choose delete</button></td></tr>`).join('')}</tbody></table></div>` : `<div class="empty"><strong>${records ? 'No live record.' : 'The record list was not read.'}</strong><p>${records ? (status.available ? B.esc(records.note || 'The store is readable and returned no reusable rows.') : 'The store is not readable, so no rows are shown.') : 'The record endpoint did not answer; no count or row is claimed.'}</p></div>`}
      <div class="card" style="margin-top:14px"><h3>Delete one record</h3><p class="small">This removes the record from lexical and vector search in one transaction. It is never one click.</p><div class="form-grid" style="margin-top:10px"><div class="field wide"><label for="memory-delete-id">Record id</label><input class="input mono" id="memory-delete-id" readonly value="${B.esc(B.memoryPendingDelete)}"></div><div class="field wide"><label for="memory-confirm">Type that exact id</label><input class="input mono" id="memory-confirm" autocomplete="off" placeholder="Type the id shown above"></div></div><div class="row" style="margin-top:10px"><button class="btn danger" type="button" data-memory-delete-confirm ${B.memoryPendingDelete ? '' : 'disabled'}>Delete record</button><span class="small faint">Nothing is deleted until the typed id matches.</span></div><div id="memory-delete-result" style="margin-top:10px"></div></div>
    </section>
    <section class="section"><div class="section-head"><div><h2>What is not built</h2><p>Honest open features, not fake buttons.</p></div></div><div class="grid three"><article class="card"><h3>J-Space capture</h3><p>Not built in this pass. A capture would need the card and a saved readout; no button pretends it ran.</p></article><article class="card"><h3>Graph RAG trace</h3><p>Not built in this pass. The trace reader and cancel route are open; the page does not invent a trace.</p></article><article class="card"><h3>Memory snapshot</h3><p>Not built in this pass. The store is read directly and no backup is written by this page.</p></article></div></section>
    <section class="section"><div class="card"><h3>Rules this page keeps</h3><p>An integrity check runs before a read. A missing or corrupt store is reported with its path and no rows. A fact is never invented to fill a table. The graph reader reads <code>graph_node</code> and <code>graph_edge</code>, the tables the store has.</p></div></section>`;
  B.$('#memory-project')?.addEventListener('change', (event) => {
    B.setMemoryProject(event.target.value);
    B.pages.memory();
  });
  B.$$('[data-memory-delete]', root).forEach((button) => button.addEventListener('click', () => {
    B.memoryPendingDelete = button.dataset.memoryDelete; B.memoryLastDelete = null;
    const input = B.$('#memory-delete-id'); if (input) input.value = B.memoryPendingDelete;
    const confirm = B.$('#memory-confirm'); if (confirm) { confirm.value = ''; confirm.focus(); }
    const go = B.$('[data-memory-delete-confirm]'); if (go) go.disabled = false;
  }));
  B.$('[data-memory-delete-confirm]')?.addEventListener('click', async () => {
    const id = B.memoryPendingDelete;
    const typed = (B.$('#memory-confirm')?.value || '').trim();
    const box = B.$('#memory-delete-result');
    if (!id) return;
    if (typed !== id) {
      if (box) box.innerHTML = '<div class="note warn">The typed id does not match. Nothing was deleted.</div>';
      return;
    }
    try {
      const result = await B.api('/memory/records/' + encodeURIComponent(id), { method: 'DELETE', body: JSON.stringify({ confirm: typed }) });
      B.memoryLastDelete = result; B.memoryPendingDelete = '';
      B.toast(result.message || 'Record removed.');
      await B.pages.memory();
    } catch (error) { if (box) box.innerHTML = B.errorHtml(error); }
  });
};

// ----------------------------------------------------------------------- Eval
B.pages.eval = async function evalPage() {
  const [defaults, jobs, dashboard] = await Promise.all([
    B.api('/eval/defaults'),
    B.safe(() => B.api('/eval/jobs?limit=30'), { items: [] }),
    B.safe(() => B.api('/eval/dashboard'), { running: false }),
  ]);
  const models = defaults.models || [];
  const transports = defaults.transports || [];
  const transportIds = transports.map((item) => item.id);
  const transport = B.evalTransport && transportIds.includes(B.evalTransport) ? B.evalTransport : (defaults.transport || (transports[0] || {}).id || 'pytorch');
  B.evalTransport = transport;
  const modelsFor = transport === 'llamacpp' ? (defaults.gguf_model ? [defaults.gguf_model] : []) : models;
  const selected = B.evalModel && modelsFor.some((model) => model.id === B.evalModel) ? B.evalModel : ((transport === 'llamacpp' ? (modelsFor[0] || {}).id : defaults.default_model) || (modelsFor[0] || {}).id || '');
  B.evalModel = selected;
  const root = B.$('#app');
  root.innerHTML = `
    <div class="spread" style="margin-bottom:18px"><div class="badge-row"><span class="pill ${defaults.server && defaults.server.running ? 'good' : 'warn'}">${defaults.server && defaults.server.running ? 'server running' : 'server required'}</span><span class="pill">${jobs.items.length} eval jobs</span><span class="pill">${dashboard.running ? 'dashboard running' : 'dashboard stopped'}</span><span class="pill">fixed set: ${B.num((defaults.fixed || {}).items || 0)} items</span><span class="pill">transport: ${B.esc(transport)}</span></div><button class="btn small" type="button" data-eval-refresh>Refresh</button></div>
    <div class="grid two">
      <article class="card"><div class="spread"><h3>Plan an eval</h3><span class="pill">one form</span></div><form id="eval-form" class="stack" style="margin-top:14px">
        <div class="form-grid"><div class="field"><label for="eval-transport">Transport</label><select class="select" id="eval-transport">${transports.length ? transports.map((item) => `<option value="${B.esc(item.id)}" ${item.id === transport ? 'selected' : ''}>${B.esc(item.label)}${item.ready ? '' : ' - not ready'}</option>`).join('') : '<option value="pytorch">PyTorch</option>'}</select><span class="hint">GGUF is the llama.cpp server we serve. PyTorch is the development engine.</span></div><div class="field wide"><label for="eval-model">Model</label><select class="select" id="eval-model">${modelsFor.length ? modelsFor.map((model) => `<option value="${B.esc(model.id)}" ${model.id === selected ? 'selected' : ''}>${B.esc(model.display_name)} - ${B.esc(model.status || (model.usable ? 'ready' : 'not ready'))}</option>`).join('') : '<option>No model</option>'}</select></div>
        <div class="field"><label for="eval-suite">Suite</label><select class="select" id="eval-suite"><option value="fixed">Fixed set (${B.num((defaults.fixed || {}).items || 0)} items)</option><option value="evalscope">EvalScope</option></select></div><div class="field"><label for="eval-limit">Limit</label><input class="input" id="eval-limit" type="number" min="1" value="${(defaults.fixed || {}).items || 100}"><span class="hint">The fixed set has ${B.num((defaults.fixed || {}).items || 0)} items; this is the whole set at that value.</span></div>
        <div class="field"><label for="eval-ctx">Context</label><input class="input" id="eval-ctx" type="number" min="4096" max="256000" value="8192"></div><div class="field"><label for="eval-batch">Batch</label><input class="input" id="eval-batch" type="number" min="1" value="1"></div>
        <div class="field"><label for="eval-seed">Seed</label><input class="input" id="eval-seed" type="number" value="42"></div></div>
        <div class="note">The eval reuses the running server. It never starts a second model or takes the card from training. Start the chosen transport's model on Serve first. ${transport === 'llamacpp' ? 'This is the GGUF llama.cpp transport.' : 'This is the PyTorch transport.'}</div>
        <div class="row"><button class="btn" type="button" data-eval-preview>Preview</button><button class="btn primary" type="submit" ${!modelsFor.length ? 'disabled' : ''}>Start eval</button></div>
        <div id="eval-preview"></div>
      </form></article>
      <article class="card"><div class="spread"><h3>EvalScope dashboard</h3><span class="pill">${dashboard.running ? 'running' : 'stopped'}</span></div><p style="margin-top:10px">The dashboard is its own job with a saved pid. It is not built in this pass; no process is started or claimed stopped.</p><div class="row" style="margin-top:12px"><button class="btn" type="button" data-dashboard-start>Start dashboard</button><button class="btn danger" type="button" data-dashboard-stop>Stop dashboard</button></div><div id="eval-dashboard-box" style="margin-top:10px"></div><hr class="subtle-hr"><p class="small faint">Feature 50 is open: there is no separate EvalScope command form. The one suite choice above is the whole form.</p></article>
    </div>
    <section class="section"><div class="section-head"><div><h2>Eval jobs</h2><p>Only real job records. A score and its transport come from the result file.</p></div></div>${jobs.items.length ? `<div class="table-wrap"><table><thead><tr><th>Id</th><th>State</th><th>Transport</th><th>Suite</th><th>Score</th><th>Created</th><th></th></tr></thead><tbody>${jobs.items.map((job) => `<tr><td class="mono">${B.esc(job.id)}</td><td>${B.pill(job.state)}</td><td>${B.esc(((job.config || {}).transport) || '-')}</td><td>${B.esc((job.config || {}).suite || '-')}</td><td>${job.result && job.result.score !== null && job.result.score !== undefined ? `${B.esc(job.result.score)}/${B.esc(job.result.total)}` : '-'}</td><td>${B.ago(job.created_at)}</td><td>${['running','starting','adopted'].includes(job.state) ? `<button class="btn small" type="button" data-eval-stop="${B.esc(job.id)}">Stop</button>` : ''}</td></tr>`).join('')}</tbody></table></div>` : '<div class="empty"><strong>No eval job.</strong><p>Preview a tiny fixed run against the running server; the result records its transport.</p></div>'}</section>`;
  const preview = async () => {
    const box = B.$('#eval-preview');
    box.innerHTML = '<div class="loading"><span class="spinner"></span> Checking the plan...</div>';
    try {
      const result = await B.post('/eval/preview', { model_id: B.$('#eval-model').value, transport: B.$('#eval-transport').value, suite: B.$('#eval-suite').value, limit: Number(B.$('#eval-limit').value), ctx: Number(B.$('#eval-ctx').value), batch_size: Number(B.$('#eval-batch').value), seed: Number(B.$('#eval-seed').value) });
      box.innerHTML = `<div class="note ${result.can_start ? '' : 'warn'}" style="margin-top:10px"><strong>${result.can_start ? 'Ready to start.' : 'Blocked.'}</strong> ${B.esc(result.blocking.join('; ') || `The server and model match on ${result.transport_label}.`)}</div>`;
    } catch (error) { box.innerHTML = B.errorHtml(error); }
  };
  B.$$('[data-eval-preview]', root).forEach((button) => button.addEventListener('click', preview));
  B.$$('[data-eval-refresh]', root).forEach((button) => button.addEventListener('click', () => B.pages.eval()));
  B.$('#eval-transport')?.addEventListener('change', (event) => { B.evalTransport = event.target.value; B.evalModel = null; B.pages.eval(); });
  B.$('#eval-form')?.addEventListener('submit', async (event) => {
    event.preventDefault();
    try {
      await B.post('/eval/jobs', { model_id: B.$('#eval-model').value, transport: B.$('#eval-transport').value, suite: B.$('#eval-suite').value, limit: Number(B.$('#eval-limit').value), ctx: Number(B.$('#eval-ctx').value), batch_size: Number(B.$('#eval-batch').value), seed: Number(B.$('#eval-seed').value) });
      B.toast('Eval job started.'); B.pages.eval();
    } catch (error) { B.toast(error.message, true); }
  });
  B.$$('[data-dashboard-start]', root).forEach((button) => button.addEventListener('click', async () => {
    try { await B.post('/eval/dashboard'); } catch (error) { B.$('#eval-dashboard-box').innerHTML = B.errorHtml(error); }
  }));
  B.$$('[data-dashboard-stop]', root).forEach((button) => button.addEventListener('click', async () => {
    try { await B.api('/eval/dashboard', { method: 'DELETE' }); } catch (error) { B.$('#eval-dashboard-box').innerHTML = B.errorHtml(error); }
  }));
  B.$$('[data-eval-stop]', root).forEach((button) => button.addEventListener('click', async () => {
    try { await B.post('/eval/jobs/' + encodeURIComponent(button.dataset.evalStop) + '/stop'); B.toast('Stop requested.'); B.pages.eval(); } catch (error) { B.toast(error.message, true); }
  }));
};

// ---------------------------------------------------------------------- Setup
B.pages.setup = async function setupPage() {
  const state = await B.api('/setup');
  drawSetup(state);
};

function setupCheckRow(check) {
  const status = check.ok ? 'Found' : 'Missing';
  const cls = check.ok ? 'good' : 'bad';
  return `<li class="setup-check ${check.ok ? 'ok' : 'bad'}">
    <div class="spread"><div class="row"><span class="setup-mark ${cls}" aria-hidden="true">${check.ok ? '✓' : '!'}</span><strong>${B.esc(check.label)}</strong></div><span class="pill ${cls}">${status}</span></div>
    <p>${B.esc(check.detail)}</p>
    ${check.ok ? '' : `<p class="setup-action"><strong>What to do:</strong> ${B.esc(check.action)}</p>`}
  </li>`;
}

function setupStepRow(step) {
  const label = step.state === 'failed' ? 'Stopped' : step.state === 'fixed' ? 'Fixed' : 'Found';
  const cls = step.state === 'failed' ? 'bad' : step.state === 'fixed' ? 'good' : '';
  return `<li class="setup-step ${cls}"><div class="spread"><strong>${B.esc(step.label)}</strong><span class="pill ${cls}">${label}</span></div><p>${B.esc(step.detail)}</p>${step.state === 'failed' ? `<p class="setup-action"><strong>What to do:</strong> ${B.esc(step.action)}</p>` : ''}</li>`;
}

function drawSetup(state) {
  const root = B.$('#app');
  const failed = (state.checks || []).filter((check) => !check.ok);
  const ready = !!state.ready;
  const completed = !!state.completed;
  const source = String(state.model_source || '').trim();
  const sourceHref = source.split('/').map((part) => encodeURIComponent(part)).join('/');
  const modelSource = source
    ? `<a href="https://huggingface.co/${sourceHref}" target="_blank" rel="noopener">${B.esc(source)}</a>`
    : 'not set in configs/paths.json';
  const buttonLabel = !ready
    ? (completed ? 'Fix what changed' : 'Set up what is missing')
    : completed ? 'Run the check again' : 'Finish setup';
  const stepBlock = (state.steps || []).length ? `<section class="section"><div class="section-head"><div><h2>What the button did</h2><p>It stops at the first failure. A step after that was not run.</p></div><span class="pill ${state.stopped_at ? 'bad' : 'good'}">${state.stopped_at ? 'stopped' : 'ready'}</span></div><ol class="setup-steps">${state.steps.map(setupStepRow).join('')}</ol>${state.stopped_at ? `<div class="note bad" style="margin-top:12px"><strong>Stopped at ${B.esc(state.stopped_at)}.</strong><p>${B.esc(state.stopped_reason || 'The first missing step did not pass.')}</p></div>` : ''}</section>` : '';
  const quantRows = state.quant_options || [];
  const selected = state.selection || {};
  const contexts = state.context_choices || [];
  const fit = state.fit || null;
  const fitClass = fit && fit.ok ? 'good' : fit ? 'bad' : 'plain';
  const verdictClass = (row) => row.verdict === 'fits' ? 'good' : (row.verdict === 'fits_smaller' ? 'warn' : 'bad');
  const verdictText = (row) => row.verdict === 'fits' ? 'fits' : row.verdict === 'fits_smaller' ? `fits at ${Number(row.fits_context || 0).toLocaleString('en-US')}` : row.verdict === 'not_built' ? 'not built yet' : 'does not fit';
  const contextLabel = (value) => Number(value || 0).toLocaleString('en-US');
  const quantTable = quantRows.length ? `<div class="table-wrap" style="margin-top:12px"><table><thead><tr><th>Quant</th><th>File</th><th>Needs at ${contextLabel(selected.context)}</th><th>Verdict</th></tr></thead><tbody>${quantRows.map((row) => `<tr><td><strong>${B.esc(row.label)}</strong></td><td>${row.built ? B.bytes(row.bytes) : 'not built yet'}</td><td>${row.needs_bytes === null || row.needs_bytes === undefined ? 'not measured' : B.bytes(row.needs_bytes)}</td><td><span class="pill ${verdictClass(row)}">${B.esc(verdictText(row))}</span><p class="tiny faint" style="margin-top:4px">${B.esc(row.detail || '')}</p></td></tr>`).join('')}</tbody></table></div>` : '<p class="small faint" style="margin-top:10px">No GGUF file is on disk yet. Build or download one, then run the check again.</p>';
  const chooserBlock = quantRows.length ? `<section class="section"><div class="card"><div class="spread"><h3>Quant and context</h3><span class="pill ${fit && fit.ok ? 'good' : fit ? 'bad' : ''}">${fit ? B.esc(fit.status || 'not measured') : 'not measured'}</span></div><p class="small" style="margin-top:8px">The fit uses the real file size plus the measured KV cost at this context. The card's free memory is read when the check runs. Anything scaled from the measured point is an estimate.</p><div class="grid two" style="margin-top:12px"><div class="field"><label for="setup-quant">Quant</label><select class="select" id="setup-quant">${quantRows.map((row) => `<option value="${B.esc(row.label)}" ${row.label === selected.quant ? 'selected' : ''} ${row.built ? '' : 'disabled'}>${B.esc(row.label)}${row.built ? ' - ' + B.bytes(row.bytes) : ' - not built yet'}</option>`).join('')}</select></div><div class="field"><label for="setup-context">Context tokens</label><select class="select" id="setup-context">${contexts.map((value) => `<option value="${B.esc(value)}" ${Number(value) === Number(selected.context) ? 'selected' : ''}>${contextLabel(value)}</option>`).join('')}</select><span class="hint">The chosen context is the default for the next Serve start. At 32,768 or less it is also the default for the next training run.</span></div></div><div class="row" style="margin-top:12px"><button class="btn primary small" type="button" data-setup-choose>${fit && fit.ok ? 'Use this fit' : 'Save anyway'}</button>${fit && !fit.ok ? '<span class="hint">Saving this choice will not make it fit. Pick a smaller context or quant.</span>' : ''}</div>${fit ? `<div class="note ${fitClass}" style="margin-top:12px"><strong>${fit.ok ? 'This choice fits.' : 'This choice does not fit.'}</strong><p>${B.esc(fit.detail || '')}</p>${fit.action ? `<p class="small"><strong>What to do:</strong> ${B.esc(fit.action)}</p>` : ''}</div>` : ''}${quantTable}<p class="small faint" style="margin-top:10px">Quant files are read from the base folder, the GGUF cache and the serving config. A quant with no file is listed as not built; its size is never invented.</p></div></section>` : '';
  root.innerHTML = `
    <section class="hero">
      <span class="kicker">first run · local only</span>
      <h2>Set up this PC before the model starts.</h2>
      <p>This page checks the machine and makes the safe local repair. It does not ask for a login, an account or a cloud key. Everything stays on this PC.</p>
      <p class="small" style="margin-top:10px">${completed && !ready ? 'Setup was complete, but a check now needs attention. Fix it here, then finish again.' : completed ? `Setup is complete${state.completed_at ? ' (last checked ' + B.esc(state.completed_at) + ')' : ''}.` : 'This page appears first and steps aside after you finish. Use Setup in the header to return.'}</p>
    </section>
    <div class="grid two setup-grid">
      <article class="card">
        <div class="spread"><h3>What this needs</h3><span class="pill">no cloud</span></div>
        <ul class="setup-needs">${(state.needs || []).map((item) => `<li><strong>${B.esc(item.label)}</strong><span>${B.esc(item.detail)}</span></li>`).join('')}</ul>
      </article>
      <article class="card">
        <div class="spread"><h3>What this PC has</h3><span class="pill ${ready ? 'good' : 'warn'}">${failed.length ? failed.length + ' missing' : 'all found'}</span></div>
        <p class="small" style="margin-top:8px">${B.esc(state.summary || 'The check has not answered yet.')}</p>
        <ol class="setup-checks">${(state.checks || []).map(setupCheckRow).join('')}</ol>
        <div class="row" style="margin-top:14px"><button class="btn primary" type="button" data-setup-run>${B.esc(buttonLabel)}</button></div>
        <p class="small faint" style="margin-top:8px">${ready ? (completed ? 'The local setup is recorded. The header link runs the checks again.' : 'All checks pass. Finish setup to open Start next time.') : 'The button makes the safe missing local repair. If a step cannot be fixed here, it stops with the plain reason and the next action.'}</p>
      </article>
    </div>
    ${chooserBlock}
    ${failed.length ? `<div class="note warn" style="margin-top:16px"><strong>The first thing to fix is ${B.esc(failed[0].label)}.</strong><p>${B.esc(failed[0].detail)} ${B.esc(failed[0].action)}</p></div>` : ''}
    ${stepBlock}
    <section class="section"><div class="card"><h3>Where this runs</h3><div class="kv" style="margin-top:10px"><dt>Project</dt><dd class="mono small">${B.esc(state.project || 'not reported')}</dd><dt>Base folder</dt><dd class="mono small">${B.esc(state.base_model || 'not set in configs/paths.json')}</dd><dt>Store</dt><dd class="mono small">${B.esc(state.store || 'not reported')}</dd><dt>Port</dt><dd>${B.esc(state.port || 'not reported')} (loopback only)</dd></div><p class="small" style="margin-top:10px"><strong>Model files:</strong> the source is ${modelSource}. It needs no account or token. The LFM Open License v1.0 applies: free for annual revenue under $10 million, not open source. This page does not download the files.</p><p class="small faint" style="margin-top:8px">The page reads the paths and checks the machine. It never downloads model weights and never signs in to a service.</p></div></section>`;
  const choose = B.$('[data-setup-choose]', root);
  if (choose) choose.addEventListener('click', async () => {
    const quant = B.$('#setup-quant')?.value;
    const context = Number(B.$('#setup-context')?.value || 0);
    if (!quant || !context) return B.toast('Choose a quant and a context.', true);
    if (fit && !fit.ok) B.toast('Saving a choice that does not fit. Pick a smaller context or quant if you want it to run.', true);
    choose.disabled = true;
    try {
      const fresh = await B.post('/setup/select', { quant, context });
      drawSetup(fresh);
      B.toast(fresh.fit && fresh.fit.ok ? 'This choice fits. It is saved for the next run.' : 'The choice is saved, but it does not fit. Read the shortfall.', !(fresh.fit && fresh.fit.ok));
    } catch (error) {
      B.toast(error.message, true);
      choose.disabled = false;
    }
  });
  const run = B.$('[data-setup-run]', root);
  if (run) run.addEventListener('click', async () => {
    run.disabled = true;
    run.textContent = ready ? (completed ? 'Checking...' : 'Finishing...') : 'Setting up...';
    try {
      if (ready) {
        if (completed) {
          const fresh = await B.api('/setup');
          drawSetup(fresh);
          B.toast(fresh.ready ? 'The PC is ready.' : 'A check needs attention.', !fresh.ready);
        } else {
          const done = await B.post('/setup/complete');
          B.toast('Setup is complete. Opening Start.');
          B.go('/');
        }
      } else {
        const result = await B.post('/setup/run');
        drawSetup(result);
        B.toast(result.ready ? 'All checks pass. Finish setup when you are ready.' : `Stopped at ${result.stopped_at || 'the first missing step'}.`, !result.ready);
      }
    } catch (error) {
      B.toast(error.message, true);
      if (run) { run.disabled = false; run.textContent = buttonLabel; }
    }
  });
}

// ------------------------------------------------------------------- Settings
B.pages.settings = async function settingsPage() {
  const [settings, processes, health] = await Promise.all([
    B.api('/settings'),
    B.safe(() => B.api('/processes'), { items: [] }),
    B.refreshHealth(),
  ]);
  const paths = settings.paths || {};
  const root = B.$('#app');
  root.innerHTML = `
    <div class="grid two">
      <article class="card"><div class="spread"><h3>Appearance</h3><span class="pill">saved on this PC</span></div><p style="margin-top:10px">Light or dark. The choice is a setting, not a browser-only flag.</p><div class="row" style="margin-top:12px"><button class="btn ${document.body.classList.contains('light') ? 'primary' : ''}" type="button" data-theme-set="light">Light</button><button class="btn ${document.body.classList.contains('light') ? '' : 'primary'}" type="button" data-theme-set="dark">Dark</button></div><hr class="subtle-hr"><p class="small">Server: <code>127.0.0.1:${B.esc((settings.server || {}).port || 8765)}</code>. Loopback only; no login.</p><p class="small">Merge policy: <strong>finished only</strong>. A stopped or failed run is never merged automatically.</p><p class="small">Legacy run folders: ${B.esc(health ? health.legacy_runs : 0)} hidden, not deleted.</p></article>
      <article class="card"><div class="spread"><h3>Processes</h3><span class="pill">${(processes.items || []).length} owned</span></div><p style="margin-top:10px">Only jobs this site started. A pid from another program is never in this list and is never stopped.</p>${(processes.items || []).length ? `<div class="table-wrap" style="margin-top:12px"><table><thead><tr><th>Pid</th><th>Kind</th><th>Job</th><th>State</th><th></th></tr></thead><tbody>${processes.items.map((item) => `<tr><td class="mono">${B.esc(item.pid)}</td><td>${B.esc(item.kind)}</td><td class="mono">${B.esc(item.id)}</td><td>${B.pill(item.state)}</td><td><button class="btn danger small" type="button" data-stop-pid="${B.esc(item.pid)}">Stop</button></td></tr>`).join('')}</tbody></table></div>` : '<div class="empty" style="margin-top:12px"><strong>No process this site started.</strong><p>Start a run or a server; it appears here with its fingerprint.</p></div>'}</article>
    </div>
    <section class="section"><div class="section-head"><div><h2>Folders</h2><p>Applied live. A relative path is read from the project folder.</p></div></div><div class="grid two">${folderCard('model_roots', 'Model roots', (paths.model_roots || []).join('; '), 'One folder per model. The first root gets new exports; every root is searched.')}${folderCard('datasets_root', 'Datasets', paths.datasets_root || '', 'A managed copy and a reference can both live here.')}${folderCard('snapshots_root', 'Snapshots', paths.snapshots_root || '', 'The trainer writes snapshots here.')}${folderCard('backup_root', 'Backups', paths.backup_root || '', 'The rotating workspace backups. Keep the total under 400 GB.')}${folderCard('gguf_root', 'GGUF cache', paths.gguf_root || '', 'The llama.cpp files. Any writable root is valid; no C: string is assumed.')}${folderCard('token_cache_root', 'Token cache', paths.token_cache_root || '', 'Safe to delete; the trainer rebuilds it.')}</div></section>
    <section class="section"><div class="grid two"><article class="card"><h3>Training</h3><div class="field" style="margin-top:10px"><label for="setting-context">Default context</label><input class="input" id="setting-context" type="number" min="4096" max="32768" value="${B.esc((settings.training || {}).context || 8192)}"><span class="hint">Default 8,192; the field on Train allows up to 32,768.</span></div><div class="row" style="margin-top:10px"><button class="btn small" type="button" data-save-training>Save context</button></div><hr class="subtle-hr"><div class="field"><label for="setting-code">Code edit limit (bytes)</label><input class="input" id="setting-code" type="number" min="1000" max="2000000" value="${B.esc((settings.code || {}).max_edit_bytes || 200000)}"></div><div class="row" style="margin-top:10px"><button class="btn small" type="button" data-save-code>Save limit</button></div></article><article class="card"><h3>Console</h3><p>The console starts and stops the site. It refuses to stop a process that is not its own.</p><pre>${B.esc('.\\TrainWebsite\\start.ps1')}</pre><p class="small mono">${B.esc(location.origin)}</p><hr class="subtle-hr"><h4>Contract lines</h4><p class="small">Feature 47: console start/stop is the one stated exception to the HTTP rule. Feature 49: the process API lists registry pids only.</p></article></div></section>`;
  B.$$('[data-theme-set]', root).forEach((button) => button.addEventListener('click', async () => {
    B.applyTheme(button.dataset.themeSet);
    try { await B.patch('/settings', { ui: { theme: button.dataset.themeSet } }); B.pages.settings(); } catch (error) { B.toast(error.message, true); }
  }));
  B.$$('[data-folder-key]', root).forEach((button) => button.addEventListener('click', async () => {
    const key = button.dataset.folderKey;
    const input = B.$('#folder-' + key);
    if (!input || !input.value.trim()) return B.toast('Give a folder.', true);
    try {
      if (key === 'model_roots') await B.put('/settings/folders/' + key, { roots: [{ path: input.value.trim() }] });
      else await B.put('/settings/folders/' + key, { path: input.value.trim() });
      B.toast('Folder saved.'); B.pages.settings();
    } catch (error) { B.toast(error.message, true); }
  }));
  B.$$('[data-save-training]', root).forEach((button) => button.addEventListener('click', async () => {
    try { await B.patch('/settings', { training: { context: Number(B.$('#setting-context').value) } }); B.toast('Training context saved.'); } catch (error) { B.toast(error.message, true); }
  }));
  B.$$('[data-save-code]', root).forEach((button) => button.addEventListener('click', async () => {
    try { await B.patch('/settings', { code: { max_edit_bytes: Number(B.$('#setting-code').value) } }); B.toast('Code limit saved.'); } catch (error) { B.toast(error.message, true); }
  }));
  B.$$('[data-stop-pid]', root).forEach((button) => button.addEventListener('click', async () => {
    if (!confirm('Stop this process? It is a job this site started.')) return;
    try { await B.post('/processes/' + encodeURIComponent(button.dataset.stopPid) + '/stop'); B.toast('Stop requested.'); B.pages.settings(); } catch (error) { B.toast(error.message, true); }
  }));
};

function folderCard(key, label, value, hint) {
  return `<article class="card"><div class="field"><label for="folder-${key}">${B.esc(label)}</label><input class="input" id="folder-${key}" value="${B.esc(value)}"><span class="hint">${B.esc(hint)}</span></div><button class="btn small" style="margin-top:10px" type="button" data-folder-key="${key}">Save</button></article>`;
}
