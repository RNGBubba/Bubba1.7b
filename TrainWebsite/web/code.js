/* The Code page: a VS Code-shaped three-pane editor.
 *
 * Left: the file tree, folders open and close, and the open folders stay open
 * for the session. Middle: the viewer and the editor. Right: the AI panel,
 * always visible beside the text, never a modal. Under them: the change log.
 *
 * The viewer is windowed. A file arrives 300 lines at a time and the page
 * renders only the rows on screen, so 5,000 lines cost 300 on the wire and a
 * few dozen rows in the DOM. A fold hides a block (from a caret in the gutter)
 * or a range (from the toolbar) without touching the file.
 *
 * Nothing is written without a click: Save, Apply and Yes-revert each call one
 * route, and the server checks the path again every time.
 */

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

const FOLDER_KEY = 'bubba.code.folder';
const THEME_KEY = 'bubba.theme';
const WINDOW_LINES = 300;
const ROW_H = 20;
const MAX_EDIT_LINES = 2000;
const MAX_EDIT_BYTES = 100_000;
const POLL_MS = 1200;

const S = {
  booted: false,
  folder: '',
  doc: { path: null, total: 0, bytes: 0, lines: [], more: false, savedText: '' },
  folds: [],
  wrap: false,
  editing: false,
  dirty: false,
  proposal: null,
  pane: 'tree',
  openDirs: new Map(),
  // path -> the <ul> that holds that folder's children (rebuilt on every draw).
  holders: new Map(),
  loading: false,
  taskId: null,
  taskTimer: null,
  task: null,
  pendingRevert: null,
  logs: [],
  openChange: null,
  server: null,
  picker: null,
};

/* ------------------------------------------------------------------ helpers */

function el(tag, props = {}, children = []) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === undefined || value === null) continue;
    if (key === 'class') node.className = value;
    else if (key === 'text') node.textContent = value;
    else if (key === 'hidden') node.hidden = Boolean(value);
    else if (key === 'html') node.innerHTML = value;
    else if (key.startsWith('on') && typeof value === 'function') node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, String(value));
  }
  for (const child of [].concat(children)) {
    if (child === null || child === undefined) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

async function api(path, options = {}) {
  const opts = { method: 'GET', ...options };
  const headers = { 'X-TrainWebsite': '1', ...(opts.headers || {}) };
  if (opts.body !== undefined) {
    headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(opts.body);
  }
  const res = await fetch(`/api${path}`, { ...opts, headers, cache: 'no-store' });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && body.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
    } catch {
      /* plain text error */
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  const text = await res.text();
  return text ? JSON.parse(text) : {};
}

let toastNode = null;
let toastTimer = null;
function toast(message, kind = 'ok') {
  if (!toastNode) {
    toastNode = el('div', { class: 'cd-toast', role: 'status' });
    document.body.append(toastNode);
  }
  toastNode.className = `cd-toast ${kind}`;
  toastNode.textContent = message;
  toastNode.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    if (toastNode) toastNode.hidden = true;
  }, 4200);
}

function ago(iso) {
  if (!iso) return '';
  const when = new Date(iso);
  if (Number.isNaN(when.getTime())) return '';
  const diff = (Date.now() - when.getTime()) / 1000;
  if (diff < 60) return 'just now';
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`;
  return when.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

function bytesLabel(value) {
  const size = Number(value) || 0;
  if (size < 1024) return `${size} B`;
  if (size < 1024 * 1024) return `${(size / 1024).toFixed(1)} KB`;
  return `${(size / (1024 * 1024)).toFixed(2)} MB`;
}

function setStatus(text, kind = '') {
  const node = $('#cd-status');
  if (!node) return;
  node.textContent = text;
  node.className = `cd-status${kind ? ` ${kind}` : ''}`;
}

function setSub(text) {
  const node = $('#cd-sub');
  if (node) node.textContent = text;
}

function showError(node, message) {
  if (!node) return;
  node.textContent = message || '';
  node.hidden = !message;
}

/* -------------------------------------------------------------------- theme */

function themeApply(value) {
  const wanted = value === 'dark' || value === 'light' ? value : '';
  if (wanted) document.documentElement.dataset.theme = wanted;
  else delete document.documentElement.dataset.theme;
  const dark = wanted
    ? wanted === 'dark'
    : window.matchMedia('(prefers-color-scheme: dark)').matches;
  const button = $('#cd-theme');
  if (button) {
    button.textContent = dark ? 'Light' : 'Dark';
    button.setAttribute('aria-label', dark ? 'Switch to the light theme' : 'Switch to the dark theme');
  }
  try {
    if (wanted) window.localStorage.setItem(THEME_KEY, wanted);
  } catch {
    /* private mode: the choice lasts for this page only */
  }
}

function themeLoad() {
  let stored = '';
  try {
    stored = window.localStorage.getItem(THEME_KEY) || '';
  } catch {
    stored = '';
  }
  themeApply(stored);
  return stored;
}

/* ------------------------------------------------------------------- folder */

async function chooseFolder(folder) {
  const text = String(folder || '').trim();
  if (!text) return;
  S.folder = text;
  try {
    window.localStorage.setItem(FOLDER_KEY, text);
  } catch {
    /* private mode */
  }
  setSub(text);
  S.openDirs.clear();
  S.folds = [];
  S.doc = { path: null, total: 0, bytes: 0, lines: [], more: false, savedText: '' };
  S.editing = false;
  S.dirty = false;
  renderDoc();
  setPath('No file open');
  void loadTree();
  void loadLog();
  void loadServer();
  setStatus('Folder ready. Choose a file.');
}

function storedFolder() {
  try {
    return window.localStorage.getItem(FOLDER_KEY) || '';
  } catch {
    return '';
  }
}

/* --------------------------------------------------------------------- tree */

async function loadTree() {
  const list = $('#cd-tree');
  if (!list) return;
  if (!S.folder) {
    list.replaceChildren();
    $('#cd-tree-foot').textContent = 'Choose a folder to see its files.';
    return;
  }
  try {
    const data = await api(`/code/tree?folder=${encodeURIComponent(S.folder)}&path=.`);
    S.holders.clear();
    list.replaceChildren(...renderLevel(data.entries, '.', 0));
    const dirs = data.entries.filter((entry) => entry.dir).length;
    const files = data.entries.length - dirs;
    $('#cd-tree-foot').textContent = `${dirs} folder${dirs === 1 ? '' : 's'}, ${files} file${files === 1 ? '' : 's'} at the top.`;
  } catch (err) {
    list.replaceChildren(el('p', { class: 'cd-tree-foot', text: err.message }));
  }
}

function renderLevel(entries, parent, depth) {
  const nodes = [];
  for (const entry of entries) {
    const path = parent === '.' ? entry.name : `${parent}/${entry.name}`;
    const open = entry.dir && S.openDirs.get(path);
    const row = el('div', { class: 'cd-tree-row', role: 'treeitem', 'aria-level': depth + 1 });
    if (entry.dir) {
      row.append(
        el('button', {
          class: `cd-caret${open ? '' : ''}`,
          type: 'button',
          text: open ? '▾' : '▸',
          'aria-label': `${open ? 'Close' : 'Open'} ${entry.name}`,
          'aria-expanded': open ? 'true' : 'false',
          onclick: (event) => {
            event.stopPropagation();
            void toggleDir(path, depth);
          },
        }),
      );
    } else {
      row.append(el('span', { class: 'cd-caret blank' }));
    }
    const isOpen = path === S.doc.path;
    row.append(
      el('button', {
        class: `cd-tree-item${entry.dir ? ' dir' : ''}`,
        type: 'button',
        'data-path': path,
        'data-dir': entry.dir ? '1' : '0',
        text: entry.name + (entry.dir ? '/' : ''),
        title: entry.dir ? path : `${path} · ${bytesLabel(entry.bytes)}`,
        style: `padding-left:${4 + depth * 8}px`,
        onclick: () => {
          if (entry.dir) void toggleDir(path, depth);
          else void openFile(path);
        },
      }),
    );
    if (isOpen) row.classList.add('is-open');
    nodes.push(row);
    if (entry.dir && open) {
      const holder = el('ul', { class: 'cd-tree-kids' });
      S.holders.set(path, holder);
      nodes.push(holder);
    }
  }
  return nodes;
}

async function toggleDir(path, depth) {
  S.openDirs.set(path, !S.openDirs.get(path));
  await loadTree();
  // loadTree redraws from the top, so every open folder below it is filled
  // again, shallow first: that is what keeps the state across a reload.
  await refillOpen();
  if (S.openDirs.get(path)) await fillDir(path, depth);
}

async function refillOpen() {
  const open = [...S.openDirs.entries()]
    .filter(([, isOpen]) => isOpen)
    .map(([path]) => path)
    .sort((left, right) => left.split('/').length - right.split('/').length);
  for (const path of open) {
    await fillDir(path, path.split('/').length - 1);
  }
}

async function fillDir(path, depth) {
  const holder = S.holders.get(path);
  if (!holder) return;
  try {
    const data = await api(
      `/code/tree?folder=${encodeURIComponent(S.folder)}&path=${encodeURIComponent(path)}`,
    );
    holder.replaceChildren(...renderLevel(data.entries, path, depth + 1));
  } catch (err) {
    holder.replaceChildren(el('li', { class: 'cd-tree-foot', text: err.message }));
  }
}

/* ------------------------------------------------------------------- viewer */

function setPath(text) {
  const node = $('#cd-path');
  if (node) node.textContent = text || 'No file open';
}

function openNeed() {
  const hasFile = Boolean(S.doc.path);
  const edit = $('#cd-edit');
  const save = $('#cd-save');
  const fold = $('#cd-fold');
  const propose = $('#cd-ai-propose');
  if (edit) {
    edit.disabled = !hasFile;
    edit.textContent = S.editing ? 'Preview' : 'Edit';
    edit.title = S.editing ? 'Go back to the read-only view' : 'Edit this file in the page';
  }
  if (save) save.disabled = !(S.editing && S.dirty);
  if (fold) fold.disabled = !hasFile || S.editing;
  if (propose) propose.disabled = !hasFile;
  const dirty = $('#cd-dirty');
  if (dirty) dirty.hidden = !S.dirty;
}

async function openFile(path) {
  if (S.dirty && S.doc.path !== path) {
    setStatus('Save or discard the unsaved text before you open another file.', 'warn');
    return;
  }
  S.folds = [];
  // Opening a file always leaves the editor: the panel shows the viewer again.
  S.editing = false;
  S.dirty = false;
  const editor = $('#cd-editor');
  if (editor) editor.hidden = true;
  const viewerPane = $('#cd-viewer');
  if (viewerPane) viewerPane.hidden = false;
  S.proposal = null;
  $('#cd-ai-diff').hidden = true;
  S.doc = { path, total: 0, bytes: 0, lines: [], more: false, savedText: '' };
  setPath(path);
  setStatus('Loading…');
  await loadMore(path, 0);
  renderDoc();
  openNeed();
  const viewer = $('#cd-viewer');
  if (viewer) viewer.scrollTop = 0;
  highlightTree();
}

function highlightTree() {
  for (const row of $$('#cd-tree .cd-tree-row')) {
    const button = $('.cd-tree-item', row);
    row.classList.toggle('is-open', Boolean(button && button.dataset.path === S.doc.path));
  }
}

async function loadMore(path, start) {
  if (S.loading) return;
  S.loading = true;
  try {
    const data = await api(
      `/code/file?folder=${encodeURIComponent(S.folder)}&path=${encodeURIComponent(path)}&start=${start}&count=${WINDOW_LINES}`,
    );
    if (S.doc.path !== path) return;
    S.doc.total = data.total;
    S.doc.bytes = data.bytes;
    S.doc.more = data.more;
    if (start === 0) S.doc.lines = [];
    S.doc.lines.push(...data.lines);
    setStatus(
      `${S.doc.path} · ${S.doc.total.toLocaleString()} lines · ${bytesLabel(S.doc.bytes)} · showing ${S.doc.lines.length.toLocaleString()}`,
    );
  } catch (err) {
    setStatus(err.message, 'warn');
  } finally {
    S.loading = false;
  }
}

/** The fold that starts on a line, if one starts there. */
function foldAt(line) {
  return S.folds.find((fold) => fold.start === line) || null;
}

function lineHidden(line) {
  return S.folds.some((fold) => line > fold.start && line <= fold.end);
}

/** Lines with folds applied, as [lineNumber, text] pairs. */
function visibleLines() {
  const rows = [];
  for (let index = 0; index < S.doc.lines.length; index += 1) {
    const line = index + 1;
    if (lineHidden(line)) continue;
    rows.push({ line, text: S.doc.lines[index] });
    const fold = foldAt(line);
    if (fold) {
      const hidden = Math.min(fold.end, S.doc.lines.length) - line;
      rows[rows.length - 1].folded = Math.max(0, hidden);
    }
  }
  return rows;
}

function foldable(line, next) {
  const text = (line || '').replace(/\s+$/, '');
  if (!text.trim()) return false;
  if (!/[{\[(]$|:\s*$/.test(text)) return false;
  if (next === undefined) return false;
  const base = indentOf(text);
  return indentOf(next) > base || /^[\s]*[)\]}]/.test(next);
}

function indentOf(text) {
  const match = /^[\t ]*/.exec(text || '');
  return match ? match[0].replace(/\t/g, '    ').length : 0;
}

function foldBlock(line) {
  const lines = S.doc.lines;
  const base = indentOf(lines[line - 1]);
  let end = line;
  for (let index = line; index < lines.length; index += 1) {
    const text = lines[index];
    if (!text.trim()) continue;
    if (indentOf(text) <= base) break;
    end = index + 1;
  }
  return end > line ? end : line;
}

function renderDoc() {
  const rows = $('#cd-rows');
  const empty = $('#cd-empty');
  const viewer = $('#cd-viewer');
  if (!rows || !viewer) return;
  const hasFile = Boolean(S.doc.path);
  if (empty) empty.hidden = hasFile;
  if (!hasFile) {
    rows.replaceChildren();
    return;
  }
  viewer.classList.toggle('cd-wrap', S.wrap);
  const items = visibleLines();
  if (S.wrap) {
    // Wrapping needs real heights, so the rows are static. The text is still
    // only what has been loaded, 300 lines at a time.
    const box = document.createDocumentFragment();
    for (const item of items) box.append(rowNode(item, false));
    rows.replaceChildren(box);
    rows.style.height = 'auto';
  } else {
    const height = Math.max(items.length * ROW_H, 1);
    rows.style.height = `${height}px`;
    const top = viewer.scrollTop;
    const view = viewer.clientHeight || 400;
    const first = Math.max(0, Math.floor(top / ROW_H) - 6);
    const last = Math.min(items.length, Math.ceil((top + view) / ROW_H) + 6);
    const box = document.createDocumentFragment();
    for (let index = first; index < last; index += 1) {
      const node = rowNode(items[index], true);
      node.style.top = `${index * ROW_H}px`;
      box.append(node);
    }
    rows.replaceChildren(box);
  }
}

function rowNode(item, absolute) {
  const row = el('div', { class: `cd-row${item.folded ? ' is-folded' : ''}`, 'data-line': item.line });
  const fold = foldAt(item.line);
  if (fold) {
    row.append(
      el('button', {
        class: 'cd-fold-btn',
        type: 'button',
        text: '▸',
        title: `Unfold ${fold.end - fold.start} lines`,
        'aria-label': `Unfold lines ${fold.start} to ${fold.end}`,
        onclick: (event) => {
          event.stopPropagation();
          unfoldAt(item.line);
        },
      }),
    );
  } else if (!S.editing && foldable(item.text, S.doc.lines[item.line])) {
    row.append(
      el('button', {
        class: 'cd-fold-btn',
        type: 'button',
        text: '▾',
        title: 'Fold this block',
        'aria-label': `Fold the block that starts on line ${item.line}`,
        onclick: (event) => {
          event.stopPropagation();
          const end = foldBlock(item.line);
          if (end > item.line) {
            S.folds.push({ start: item.line, end });
            renderDoc();
            foldHint();
          }
        },
      }),
    );
  } else {
    row.append(el('span', { class: 'cd-fold-btn' }));
  }
  row.append(el('span', { class: 'cd-gut', text: String(item.line) }));
  if (item.folded) {
    // The badge comes first so a long line cannot hide it.
    row.append(
      el('span', { class: 'cd-foldbadge', text: `⋯ ${item.folded} line${item.folded === 1 ? '' : 's'} folded` }),
    );
  }
  row.append(el('span', { class: 'cd-code', text: item.text === '' ? ' ' : item.text }));
  if (!absolute) row.style.minHeight = `${ROW_H}px`;
  return row;
}

function unfoldAt(line) {
  S.folds = S.folds.filter((fold) => fold.start !== line);
  foldHint();
  renderDoc();
}

function foldHint() {
  const node = $('#cd-fold-hint');
  if (!node) return;
  node.textContent = S.folds.length
    ? `${S.folds.length} fold${S.folds.length === 1 ? '' : 's'}`
    : 'No folds. Click ▾ in the gutter, or type a range.';
}

/* ------------------------------------------------------------------- editor */

async function startEdit() {
  if (!S.doc.path) return;
  if (S.doc.total > MAX_EDIT_LINES) {
    setStatus(
      `This file has ${S.doc.total.toLocaleString()} lines. The editor stops at ${MAX_EDIT_LINES.toLocaleString()} lines, so open a smaller file, or edit this one in another editor.`,
      'warn',
    );
    return;
  }
  if (S.doc.bytes > MAX_EDIT_BYTES) {
    setStatus(
      `This file is ${bytesLabel(S.doc.bytes)}. The editor stops at ${bytesLabel(MAX_EDIT_BYTES)}, so edit it in another editor.`,
      'warn',
    );
    return;
  }
  try {
    const data = await api(
      `/code/file?folder=${encodeURIComponent(S.folder)}&path=${encodeURIComponent(S.doc.path)}&start=0&count=2000`,
    );
    const text = data.lines.join('\n');
    S.doc.savedText = text;
    S.doc.lines = data.lines;
    S.doc.total = data.total;
    S.doc.more = false;
    const node = $('#cd-text');
    node.value = text;
    $('#cd-editor').hidden = false;
    $('#cd-viewer').hidden = true;
    S.editing = true;
    S.dirty = false;
    openNeed();
    syncGutter();
    node.focus();
    setStatus(`Editing ${S.doc.path}. Tab adds spaces, Ctrl+S saves.`);
  } catch (err) {
    setStatus(err.message, 'warn');
  }
}

function stopEdit() {
  // Unsaved text is never thrown away without a word.
  if (S.dirty) {
    setStatus('Save the text first, or close the file, before you leave the editor.', 'warn');
    return;
  }
  S.editing = false;
  $('#cd-editor').hidden = true;
  $('#cd-viewer').hidden = false;
  openNeed();
  void openFile(S.doc.path);
}

function syncGutter() {
  const text = $('#cd-text');
  const gutter = $('#cd-gutter');
  if (!text || !gutter) return;
  const count = text.value.split('\n').length;
  const lines = [];
  for (let index = 1; index <= count; index += 1) lines.push(index);
  gutter.textContent = lines.join('\n');
  gutter.scrollTop = text.scrollTop;
}

function markDirty() {
  const text = $('#cd-text');
  if (!text) return;
  S.dirty = text.value !== S.doc.savedText;
  openNeed();
  syncGutter();
}

async function saveFile() {
  if (!S.doc.path || !S.editing) return;
  const text = $('#cd-text').value;
  if (text === S.doc.savedText) {
    setStatus('Nothing to save: the file on disk already holds this text.');
    return;
  }
  const button = $('#cd-save');
  if (button) button.disabled = true;
  setStatus('Saving…');
  try {
    const result = await api('/code/save', {
      method: 'POST',
      body: { folder: S.folder, path: S.doc.path, text },
    });
    S.doc.savedText = text;
    S.dirty = false;
    S.doc.bytes = result.bytes_after;
    const added = result.added;
    const removed = result.removed;
    const words = [
      `${result.created ? 'Created' : 'Saved'} ${result.path}`,
      `${added} line${added === 1 ? '' : 's'} added`,
      `${removed} removed`,
      `now ${bytesLabel(result.bytes_after)}`,
    ];
    setStatus(`${words.join(' · ')}. This write is in the change log.`);
    toast(`${result.created ? 'Created' : 'Saved'} ${result.path}`);
    void loadLog();
    openNeed();
  } catch (err) {
    setStatus(`The save failed. ${err.message}`, 'warn');
    if (button) button.disabled = false;
  }
}

/* ---------------------------------------------------------------- change log */

async function loadLog() {
  const list = $('#cd-log');
  if (!list) return;
  if (!S.folder) {
    list.replaceChildren(el('p', { class: 'cd-hint', text: 'Choose a folder to see its changes.' }));
    return;
  }
  try {
    const data = await api(`/code/changes?folder=${encodeURIComponent(S.folder)}&limit=100`);
    S.logs = data.items || [];
    const sub = $('#cd-log-sub');
    if (sub) sub.textContent = `${data.total} change${data.total === 1 ? '' : 's'} · newest first`;
    if (!S.logs.length) {
      list.replaceChildren(
        el('p', {
          class: 'cd-hint',
          text: 'No changes yet in this folder. A save, an applied edit or an agent write shows here.',
        }),
      );
      return;
    }
    list.replaceChildren(...S.logs.map(changeRow));
  } catch (err) {
    list.replaceChildren(el('p', { class: 'cd-hint', text: err.message }));
  }
}

function changeRow(item) {
  const key = item.key;
  const wrap = el('div', { class: 'cd-change' });
  const row = el('button', { class: 'cd-change-row', type: 'button', 'aria-expanded': 'false' });
  row.append(
    el('span', { class: 'cd-change-path', text: item.path || '?' }),
    el('span', { class: 'cd-change-reason', text: item.reason || '' }),
    el('span', {
      class: 'cd-count',
      html: `<span class="plus">+${item.added}</span> <span class="minus">−${item.removed}</span>`,
    }),
    el('span', { class: 'cd-who', text: item.by === 'agent' ? 'agent' : item.by === 'revert' ? 'revert' : 'you' }),
    el('span', { class: 'cd-who', text: ago(item.at) }),
  );
  const body = el('div', { class: 'cd-change-body', hidden: true });
  row.addEventListener('click', () => {
    const open = body.hidden;
    body.hidden = !open;
    row.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) void showChange(item, body);
  });
  wrap.append(row, body);
  return wrap;
}

function queryFor(item) {
  const parts = [`folder=${encodeURIComponent(S.folder)}`];
  if (item.task) parts.push(`task=${encodeURIComponent(item.task)}`, `step=${item.step}`);
  else if (item.edit) parts.push(`edit=${encodeURIComponent(item.edit)}`);
  return parts.join('&');
}

async function showChange(item, body) {
  body.replaceChildren(el('p', { class: 'cd-hint', text: 'Reading the diff…' }));
  try {
    const data = await api(`/code/change?${queryFor(item)}`);
    const box = el('div', { class: 'cd-diff-body' });
    if (!data.hunks || !data.hunks.length) {
      box.append(el('p', { class: 'cd-hint', text: 'The diff is empty: the file text did not change.' }));
    } else {
      for (const hunk of data.hunks) {
        box.append(el('div', { class: 'cd-hunk-head', text: hunk.header }));
        for (const line of hunk.lines) {
          const mark = line.kind === 'add' ? '+' : line.kind === 'del' ? '-' : ' ';
          box.append(el('div', { class: `cd-dline ${line.kind}`, text: `${mark} ${line.text}` }));
        }
      }
    }
    const revert = el('button', { class: 'cd-btn danger', type: 'button', text: 'Revert this change' });
    revert.addEventListener('click', () => askRevert(item, revert));
    body.replaceChildren(box, revert);
  } catch (err) {
    body.replaceChildren(el('p', { class: 'cd-error', text: err.message }));
  }
}

function askRevert(item, button) {
  S.pendingRevert = item;
  const strip = $('#cd-confirm');
  const text = $('#cd-confirm-text');
  if (text) {
    text.textContent = `Revert writes ${item.path} back to the text from before this change. That is a real write to disk. Do it?`;
  }
  if (strip) strip.hidden = false;
  if (button) button.disabled = true;
}

function closeRevert() {
  S.pendingRevert = null;
  const strip = $('#cd-confirm');
  if (strip) strip.hidden = true;
  for (const button of $$('.cd-change-body .cd-btn.danger')) button.disabled = false;
}

async function doRevert() {
  const item = S.pendingRevert;
  if (!item) return;
  const body = { folder: S.folder, confirm: true };
  if (item.task) {
    body.task = item.task;
    body.step = item.step;
  } else {
    body.edit = item.edit;
  }
  try {
    const result = await api('/code/revert', { method: 'POST', body });
    closeRevert();
    toast(`Reverted ${result.path}`);
    setStatus(`Reverted ${result.path}: +${result.added} −${result.removed}. This revert is a change of its own in the log.`);
    void loadLog();
    if (S.doc.path === result.path) void openFile(result.path);
  } catch (err) {
    closeRevert();
    toast(err.message, 'bad');
    setStatus(`The revert did not happen. ${err.message}`, 'warn');
  }
}

/* ----------------------------------------------------------------- AI panel */

async function loadServer() {
  const pill = $('#cd-ai-model');
  try {
    const data = await api('/code/state');
    S.server = data.server || null;
    if (pill) {
      const running = Boolean(S.server && S.server.running);
      pill.textContent = running ? S.server.model_name || S.server.model || 'model' : 'no server';
      pill.title = running ? `Running on port ${S.server.port}` : 'No inference server is running.';
    }
    // A merge writes the model folder in place; a server that started before it
    // is serving the old weights, and this page says so.
    const stale = $('#cd-ai-stale');
    if (stale) {
      stale.hidden = !(S.server && S.server.stale_line);
      stale.textContent = (S.server && S.server.stale_line) || '';
    }
  } catch {
    if (pill) pill.textContent = 'no server';
  }
}

async function propose() {
  if (!S.doc.path) return;
  const ask = $('#cd-ai-ask');
  const instruction = (ask && ask.value.trim()) || '';
  if (!instruction) {
    showError($('#cd-ai-error'), 'Write what to change first, then press Propose edit.');
    return;
  }
  const button = $('#cd-ai-propose');
  if (button) button.disabled = true;
  showError($('#cd-ai-error'), '');
  $('#cd-ai-diff').hidden = true;
  setStatus('Asking the model for a new version of the file…');
  try {
    const data = await api('/code/propose', {
      method: 'POST',
      body: { folder: S.folder, path: S.doc.path, instruction },
    });
    if (!data.ok) {
      showError($('#cd-ai-error'), data.reason || 'The model did not return a usable file.');
      setStatus('No proposal. The file was not touched.');
      return;
    }
    S.proposal = data;
    renderProposal(data);
    if (data.warning) showError($('#cd-ai-error'), `Careful: ${data.warning}`);
    setStatus(`Proposal ready: +${data.added} −${data.removed}. The file is not touched until you press Apply.`);
  } catch (err) {
    showError($('#cd-ai-error'), err.message);
    setStatus('The proposal failed. The file was not touched.');
  } finally {
    if (button) button.disabled = !S.doc.path;
  }
}

function renderProposal(data) {
  const box = $('#cd-ai-diff-body');
  const sub = $('#cd-ai-diff-sub');
  if (sub) sub.textContent = `${data.path} · +${data.added} −${data.removed}`;
  box.replaceChildren();
  const hunks = parseHunks(data.diff || '');
  if (!hunks.length) {
    box.append(el('p', { class: 'cd-hint', text: 'The model returned the same text, so there is nothing to apply.' }));
  }
  for (const hunk of hunks) {
    box.append(el('div', { class: 'cd-hunk-head', text: hunk.header }));
    for (const line of hunk.lines) {
      const mark = line.kind === 'add' ? '+' : line.kind === 'del' ? '-' : ' ';
      box.append(el('div', { class: `cd-dline ${line.kind}`, text: `${mark} ${line.text}` }));
    }
  }
  $('#cd-ai-diff').hidden = false;
}

/** The server sends hunks with a stored diff; the raw diff is enough here. */
function parseHunks(diff) {
  const hunks = [];
  let current = null;
  for (const raw of diff.split('\n')) {
    if (raw.startsWith('+++') || raw.startsWith('---')) continue;
    if (raw.startsWith('@@')) {
      current = { header: raw, lines: [] };
      hunks.push(current);
      continue;
    }
    if (!current) continue;
    const mark = raw.slice(0, 1);
    if (mark === '+') current.lines.push({ kind: 'add', text: raw.slice(1) });
    else if (mark === '-') current.lines.push({ kind: 'del', text: raw.slice(1) });
    else current.lines.push({ kind: 'same', text: raw.slice(1) });
  }
  return hunks;
}

async function applyProposal() {
  const data = S.proposal;
  if (!data) return;
  const button = $('#cd-ai-apply');
  if (button) button.disabled = true;
  try {
    const result = await api('/code/apply', {
      method: 'POST',
      body: {
        folder: S.folder,
        path: data.path,
        text: data.after,
        reason: (data.summary || 'applied in the AI panel').slice(0, 200),
      },
    });
    $('#cd-ai-diff').hidden = true;
    S.proposal = null;
    toast(`Applied ${result.path}`);
    setStatus(`Applied to ${result.path}: +${result.added} −${result.removed}. The change is in the log.`);
    void loadLog();
    await openFile(result.path);
  } catch (err) {
    showError($('#cd-ai-error'), err.message);
    setStatus('Apply failed. The file was not written.');
  } finally {
    if (button) button.disabled = false;
  }
}

function discardProposal() {
  S.proposal = null;
  $('#cd-ai-diff').hidden = true;
  setStatus('Proposal discarded. The file was not touched.');
}

/* -------------------------------------------------------------- agent tasks */

async function startTask() {
  const goal = ($('#cd-task-goal') && $('#cd-task-goal').value.trim()) || '';
  if (!S.folder) {
    showError($('#cd-task-error'), 'Choose a folder first.');
    return;
  }
  if (!goal) {
    showError($('#cd-task-error'), 'Write what the task should do.');
    return;
  }
  showError($('#cd-task-error'), '');
  try {
    const task = await api('/code/tasks', {
      method: 'POST',
      body: { folder: S.folder, goal },
    });
    S.taskId = task.id;
    S.task = task;
    renderTask(task);
    pollTask();
  } catch (err) {
    showError($('#cd-task-error'), err.message);
  }
}

function pollTask() {
  clearTimeout(S.taskTimer);
  if (!S.taskId) return;
  S.taskTimer = setTimeout(async () => {
    try {
      const task = await api(`/code/tasks/${encodeURIComponent(S.taskId)}`);
      S.task = task;
      renderTask(task);
      const running = task.state === 'running' || task.state === 'waiting';
      if (running) pollTask();
      else {
        S.taskId = null;
        void loadLog();
        if (S.doc.path) void openFile(S.doc.path);
      }
    } catch {
      S.taskTimer = setTimeout(pollTask, POLL_MS);
    }
  }, POLL_MS);
}

function renderTask(task) {
  const state = $('#cd-task-state');
  if (state) {
    state.hidden = false;
    state.textContent = task.state || '—';
    state.title = task.end_reason || '';
  }
  const stop = $('#cd-task-stop');
  const start = $('#cd-task-start');
  const running = task.state === 'running' || task.state === 'waiting';
  if (stop) stop.hidden = !running;
  if (start) start.disabled = running;
  const undoRow = $('#cd-task-undo-row');
  if (undoRow) undoRow.hidden = !task.files || !task.files.length;
  const box = $('#cd-task-steps');
  if (!box) return;
  box.replaceChildren();
  for (const step of task.steps || []) {
    const row = el('div', { class: `cd-step ${step.state || ''}` });
    const head = el('div', { class: 'cd-step-head' });
    head.append(
      el('span', { class: 'cd-step-kind', text: step.kind || '?' }),
      el('span', { class: 'cd-step-target', text: step.path || (step.argv || []).join(' ') || '' }),
      el('span', { class: 'cd-step-kind', text: step.state || '' }),
    );
    row.append(head);
    if (step.diff) row.append(el('pre', { class: 'cd-pre', text: step.diff.slice(0, 1200) }));
    if (step.error) row.append(el('div', { class: 'cd-hint', text: step.error }));
    if (step.output) row.append(el('pre', { class: 'cd-pre', text: step.output.slice(0, 800) }));
    if (step.state === 'waiting') {
      const yes = el('button', { class: 'cd-btn', type: 'button', text: 'Run it' });
      const no = el('button', { class: 'cd-btn danger', type: 'button', text: 'No' });
      yes.addEventListener('click', () => void approve(step.index, true));
      no.addEventListener('click', () => void approve(step.index, false));
      const rowActions = el('div', { class: 'cd-ai-row' }, [yes, no]);
      row.append(rowActions);
    }
    box.append(row);
  }
}

async function approve(index, ok) {
  if (!S.taskId && S.task) {
    // The task id is cleared when it ends; the record still names it.
    S.taskId = S.task.id;
  }
  try {
    await api(`/code/tasks/${encodeURIComponent(S.taskId)}/approve`, {
      method: 'POST',
      body: { index, approve: ok },
    });
    toast(ok ? 'Command approved' : 'Command refused');
  } catch (err) {
    toast(err.message, 'bad');
  }
}

async function stopTask() {
  if (!S.taskId) return;
  try {
    await api(`/code/tasks/${encodeURIComponent(S.taskId)}/stop`, { method: 'POST' });
    toast('Stop sent');
  } catch (err) {
    toast(err.message, 'bad');
  }
}

async function undotask() {
  const id = (S.task && S.task.id) || S.taskId;
  if (!id) return;
  try {
    const result = await api(`/code/tasks/${encodeURIComponent(id)}/undo`, { method: 'POST' });
    const box = $('#cd-task-undo-result');
    if (box) {
      box.hidden = false;
      box.replaceChildren(
        el('p', {
          class: 'cd-hint',
          text: `Put back: ${(result.restored || []).join(', ') || 'nothing'}. Created and left in place: ${(result.created || []).join(', ') || 'none'}.`,
        }),
      );
    }
    void loadLog();
    if (S.doc.path) void openFile(S.doc.path);
  } catch (err) {
    toast(err.message, 'bad');
  }
}

/* ---------------------------------------------------------------- the picker */

async function openPicker() {
  $('#cd-picker').hidden = false;
  await browse(S.folder || '');
}

async function browse(path) {
  const error = $('#cd-picker-error');
  showError(error, '');
  try {
    const data = await api(`/code/folders?path=${encodeURIComponent(path)}`);
    S.picker = data;
    $('#cd-picker-path').textContent = data.path || '—';
    const up = $('#cd-picker-up');
    up.disabled = !data.parent;
    const roots = $('#cd-picker-roots');
    roots.replaceChildren(
      ...(data.roots || []).map((root) =>
        el('button', { class: 'cd-btn', type: 'button', text: root, onclick: () => void browse(root) }),
      ),
    );
    const list = $('#cd-picker-entries');
    list.replaceChildren(
      ...(data.entries || []).map((entry) =>
        el('button', {
          class: 'cd-picker-item',
          type: 'button',
          text: `${entry.name}/`,
          onclick: () => void browse(entry.path),
        }),
      ),
    );
    if (!data.entries || !data.entries.length) {
      list.replaceChildren(el('p', { class: 'cd-hint', text: 'No folders here.' }));
    }
  } catch (err) {
    showError(error, err.message);
  }
}

function closePicker() {
  $('#cd-picker').hidden = true;
}

/* ------------------------------------------------------------------ the tabs */

function setPane(name) {
  S.pane = name;
  for (const tab of $$('.cd-tab')) {
    const on = tab.dataset.cdPane === name;
    tab.classList.toggle('is-on', on);
    tab.setAttribute('aria-selected', on ? 'true' : 'false');
  }
  for (const [key, id] of [['tree', '#cd-pane-tree'], ['main', '#cd-pane-main'], ['ai', '#cd-pane-ai']]) {
    const pane = $(id);
    if (pane) pane.classList.toggle('is-on', key === name);
  }
  if (name === 'main') renderDoc();
}

/* --------------------------------------------------------------------- boot */

function bind() {
  if (S.booted) return;
  S.booted = true;

  $('#cd-theme').addEventListener('click', () => {
    const now = document.documentElement.dataset.theme;
    const next = now === 'dark' ? 'light' : now === 'light' ? 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches ? 'light' : 'dark';
    themeApply(next);
    renderDoc();
  });
  $('#cd-folder-btn').addEventListener('click', () => void openPicker());
  $('#cd-tree-refresh').addEventListener('click', () => void loadTree());
  $('#cd-edit').addEventListener('click', () => {
    if (S.editing) stopEdit();
    else void startEdit();
  });
  $('#cd-save').addEventListener('click', () => void saveFile());
  $('#cd-wrap').addEventListener('click', (event) => {
    S.wrap = !S.wrap;
    event.currentTarget.setAttribute('aria-pressed', S.wrap ? 'true' : 'false');
    const viewer = $('#cd-viewer');
    if (viewer) viewer.scrollTop = 0;
    renderDoc();
  });
  $('#cd-fold').addEventListener('click', () => {
    const bar = $('#cd-foldbar');
    const open = bar.hidden;
    bar.hidden = !open;
    $('#cd-fold').setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) {
      foldHint();
      const start = $('#cd-fold-start');
      if (!start.value) start.value = '1';
      const end = $('#cd-fold-end');
      if (!end.value) end.value = String(Math.min(20, S.doc.total || 20));
    }
  });
  $('#cd-fold-apply').addEventListener('click', () => {
    const start = Number($('#cd-fold-start').value);
    const end = Number($('#cd-fold-end').value);
    if (!start || !end || end <= start) {
      foldHint();
      setStatus('A fold needs a first line and a later last line.', 'warn');
      return;
    }
    S.folds.push({ start, end: Math.min(end, S.doc.total) });
    S.folds.sort((a, b) => a.start - b.start);
    renderDoc();
    foldHint();
    setStatus(`Folded lines ${start} to ${Math.min(end, S.doc.total)}.`);
  });
  $('#cd-fold-clear').addEventListener('click', () => {
    S.folds = [];
    renderDoc();
    foldHint();
  });

  const viewer = $('#cd-viewer');
  viewer.addEventListener('scroll', () => {
    if (S.wrap) {
      if (S.doc.more && !S.loading && viewer.scrollTop + viewer.clientHeight >= viewer.scrollHeight - 120) {
        void loadMore(S.doc.path, S.doc.lines.length).then(renderDoc);
      }
      return;
    }
    renderDoc();
    if (S.doc.more && !S.loading) {
      const near = viewer.scrollTop + viewer.clientHeight >= viewer.scrollHeight - ROW_H * 30;
      if (near) void loadMore(S.doc.path, S.doc.lines.length).then(renderDoc);
    }
  });

  const text = $('#cd-text');
  text.addEventListener('input', markDirty);
  text.addEventListener('scroll', syncGutter);
  text.addEventListener('keydown', (event) => {
    if (event.key === 'Tab') {
      event.preventDefault();
      const start = text.selectionStart;
      const end = text.selectionEnd;
      text.setRangeText('  ', start, end, 'end');
      markDirty();
    } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
      event.preventDefault();
      void saveFile();
    }
  });

  $('#cd-log-refresh').addEventListener('click', () => void loadLog());
  $('#cd-log-toggle').addEventListener('click', (event) => {
    const panel = $('#cd-log-panel');
    const shut = panel.classList.toggle('is-shut');
    event.currentTarget.textContent = shut ? '▸' : '▾';
    event.currentTarget.setAttribute('aria-expanded', shut ? 'false' : 'true');
  });
  $('#cd-confirm-no').addEventListener('click', closeRevert);
  $('#cd-confirm-yes').addEventListener('click', () => void doRevert());

  $('#cd-ai-propose').addEventListener('click', () => void propose());
  $('#cd-ai-apply').addEventListener('click', () => void applyProposal());
  $('#cd-ai-discard').addEventListener('click', discardProposal);
  $('#cd-ai-diff-close').addEventListener('click', discardProposal);
  $('#cd-task-start').addEventListener('click', () => void startTask());
  $('#cd-task-stop').addEventListener('click', () => void stopTask());
  $('#cd-task-undo').addEventListener('click', () => void undotask());

  for (const tab of $$('.cd-tab')) {
    tab.addEventListener('click', () => setPane(tab.dataset.cdPane));
  }
  $('#cd-tree-toggle').addEventListener('click', () => setPane('tree'));

  $('#cd-picker-up').addEventListener('click', () => {
    if (S.picker && S.picker.parent) void browse(S.picker.parent);
  });
  $('#cd-picker-cancel').addEventListener('click', closePicker);
  $('#cd-picker-use').addEventListener('click', () => {
    if (!S.picker || !S.picker.path) return;
    closePicker();
    void chooseFolder(S.picker.path);
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && $('#cd-picker') && !$('#cd-picker').hidden) closePicker();
  });
  window.addEventListener('resize', () => {
    if (!document.hidden) renderDoc();
  });
  window.addEventListener('beforeunload', (event) => {
    if (!S.dirty) return;
    event.preventDefault();
    event.returnValue = '';
  });
}

function show() {
  bind();
  // The AI panel names the model and warns about old weights, so it is read
  // even before a folder is picked.
  void loadServer();
  if (!S.folder) {
    const stored = storedFolder();
    if (stored) void chooseFolder(stored);
    else {
      void openPicker();
      setSub('No folder picked yet');
    }
  } else {
    void loadTree();
    void loadLog();
  }
  requestAnimationFrame(() => renderDoc());
}

function hide() {
  clearTimeout(S.taskTimer);
  S.taskTimer = null;
}

document.addEventListener('bubba:view', (event) => {
  if (event.detail === 'code') show();
  else hide();
});

document.addEventListener('DOMContentLoaded', () => {
  themeLoad();
  const hash = (location.hash || '').replace(/^#\/?/, '');
  if (hash === 'code') show();
});
