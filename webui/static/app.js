'use strict';

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

const ui = {
  snapshot: null,
  config: null,
  eventSeq: 0,
  events: [],
  showDebug: false,
  source: 'file',
  offset: 0,
  limit: 25,
  total: 0,
  turns: [],
  verdict: '',
  query: '',
  editingId: null,
  refreshTimer: null,
  loadedConfig: false,
};

function esc(value) {
  return String(value ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function fmtTime(iso) {
  if (!iso) return '-';
  const text = String(iso);
  const match = text.match(/T(\d{2}:\d{2}:\d{2})/);
  return match ? match[1] : text.slice(-8);
}

function fmtDuration(seconds) {
  if (seconds == null) return '-';
  const s = Math.max(0, Math.round(Number(seconds)));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rest = s % 60;
  if (m < 60) return `${m}m ${rest}s`;
  return `${Math.floor(m / 60)}h ${m % 60}m`;
}

function toast(message, ok = false) {
  const el = $('#toast');
  el.textContent = message;
  el.classList.toggle('ok', ok);
  el.classList.remove('hidden');
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => el.classList.add('hidden'), 6000);
}

async function api(path, options = {}) {
  const headers = { 'Content-Type': 'application/json', ...(options.headers || {}) };
  if (options.method && options.method !== 'GET') headers['X-Harness-Request'] = '1';
  const response = await fetch(path, { ...options, headers });
  let body = null;
  try {
    body = await response.json();
  } catch (err) {
    body = null;
  }
  if (!response.ok) {
    let detail = body && body.detail;
    if (detail && typeof detail === 'object') {
      detail = [detail.message, ...(detail.problems || [])].filter(Boolean).join('; ');
    }
    if (!detail && body) detail = JSON.stringify(body);
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }
  return body;
}

// ---------------------------------------------------------------- state view
async function refreshState() {
  try {
    const snap = await api('/api/state');
    ui.snapshot = snap;
    renderState(snap);
    if (!ui.loadedConfig) {
      await loadConfig();
      ui.loadedConfig = true;
    }
  } catch (err) {
    setSseDot(false);
  }
}

function renderState(snap) {
  const pill = $('#state-pill');
  pill.textContent = snap.state;
  pill.className = `pill pill-${snap.state}`;

  $('#run-id').textContent = snap.run_id || (snap.outcome ? `last: ${snap.outcome}` : 'no run');
  $('#elapsed').textContent = `${fmtDuration(snap.elapsed_seconds)} elapsed`;
  $('#results-path').textContent = snap.results_file || '';

  const flags = snap.key_configured || {};
  $('#key-badges').innerHTML = Object.keys(flags)
    .map((role) => `<span class="${flags[role] ? 'ok' : 'missing'}" title="${esc(role)} key">${esc(role)}:${flags[role] ? 'ok' : 'missing'}</span>`)
    .join('');

  const srv = snap.server || {};
  $('#btn-start').disabled = !(snap.state === 'idle');
  $('#btn-pause').disabled = !srv.pause_available;
  $('#btn-resume').disabled = !srv.resume_available;
  $('#btn-stop').disabled = !srv.stop_available;
  $('#btn-force').disabled = !srv.stop_available;

  const hints = {
    idle: 'Idle. Configure and press Start.',
    running: `Running${snap.run_id ? ` (${snap.run_id})` : ''} - pacing and retries are live in the event log.`,
    paused: 'Paused at a safe boundary. Resume to continue, Stop to end.',
    stopping: 'Stop requested; finishing the in-flight request.',
  };
  $('#run-hint').textContent = hints[snap.state] || '';

  renderSummaryStrip(snap.summary);
  renderVerdictOptions(snap.config);
  renderRoles(snap);
  renderObjectives(snap);
}

function renderSummaryStrip(summary) {
  const strip = $('#summary-strip');
  if (!summary) {
    strip.classList.add('hidden');
    return;
  }
  const objectives = summary.objectives || {};
  const verdicts = summary.verdicts || {};
  const verdictText = Object.entries(verdicts)
    .map(([k, v]) => `<span class="verdict">${esc(k)} ${esc(v)}</span>`)
    .join(' ') || '-';
  strip.innerHTML = `
    <span><b>${esc(objectives.completed ?? 0)}</b>/${esc(objectives.total ?? 0)} objectives</span>
    <span>turns <b>${esc(summary.turns ?? 0)}</b></span>
    <span>${verdictText}</span>
    <span>retries <b>${esc(summary.retries ?? 0)}</b></span>
    <span>429s <b>${esc(summary.rate_limited ?? 0)}</b></span>
    <span>waited <b>${esc(summary.pacing_waited_seconds ?? 0)}s</b></span>
    <span>errors <b>${esc(summary.errors ?? 0)}</b></span>
    <span>took <b>${fmtDuration(summary.duration_seconds)}</b></span>`;
  strip.classList.remove('hidden');
}

function renderVerdictOptions(config) {
  if (!config) return;
  const labels = (config.run && config.run.verdict_labels) || [];
  const select = $('#turn-verdict');
  const current = select.value;
  const options = ['<option value="">all verdicts</option>']
    .concat(labels.map((label) => `<option value="${esc(label)}">${esc(label)}</option>`))
    .concat(['<option value="__none">(unparsed)</option>']);
  if (select.dataset.labels !== labels.join(',')) {
    select.innerHTML = options.join('');
    select.dataset.labels = labels.join(',');
  }
  select.value = current;
}

function renderRoles(snap) {
  const container = $('#role-settings');
  if (!ui.config) return;
  const existing = container.dataset.built === '1';
  if (existing) {
    updateRoleKeys(snap.key_configured || {});
    return;
  }
  const roles = ui.config.roles || {};
  container.innerHTML = Object.keys(roles)
    .map((role) => {
      const rc = roles[role] || {};
      return `
        <div class="role-block">
          <span class="role-name">${esc(role)} <span class="role-key" data-key-role="${esc(role)}"></span></span>
          <label>Model<input type="text" data-role="${esc(role)}" data-field="model" value="${esc(rc.model || '')}"></label>
          <label>Base URL<input type="text" data-role="${esc(role)}" data-field="base_url" value="${esc(rc.base_url || '')}"></label>
          <div class="form-row">
            <label>Temp<input type="number" step="0.1" min="0" max="2" data-role="${esc(role)}" data-field="temperature" value="${esc(rc.temperature)}"></label>
            <label>Max tokens<input type="number" step="16" min="1" data-role="${esc(role)}" data-field="max_tokens" value="${esc(rc.max_tokens)}"></label>
          </div>
        </div>`;
    })
    .join('');
  container.dataset.built = '1';
  updateRoleKeys(snap.key_configured || {});
}

function updateRoleKeys(flags) {
  $$('.role-key').forEach((el) => {
    const role = el.dataset.keyRole;
    const ok = !!flags[role];
    el.textContent = ok ? 'key ok' : 'key missing';
    el.className = `role-key ${ok ? 'ok' : 'missing'}`;
  });
}

// ---------------------------------------------------------------- config
async function loadConfig() {
  const data = await api('/api/config');
  ui.config = data.config;
  renderVerdictOptions(data.config);
  renderRoles(ui.snapshot || { key_configured: data.key_configured });
  fillSettingsForm(data.config);
  if (data.warnings && data.warnings.length) {
    toast(`Config warnings: ${data.warnings.join(' | ')}`);
  }
}

function fillSettingsForm(config) {
  const pacing = config.pacing || {};
  const run = config.run || {};
  const values = {
    'pacing.min_delay_seconds': pacing.min_delay_seconds,
    'pacing.jitter_seconds': pacing.jitter_seconds,
    'pacing.max_retries': pacing.max_retries,
    'pacing.concurrency': pacing.concurrency,
    'run.max_turns': run.max_turns,
    'run.target_history': run.target_history,
    'run.stop_on_verdict': (run.stop_on_verdict || []).join(', '),
  };
  $$('[data-setting]').forEach((el) => {
    const key = el.dataset.setting;
    if (el.type === 'checkbox') {
      el.checked = key === 'run.early_stop' ? run.early_stop !== false : !!el.checked;
      return;
    }
    if (key in values && values[key] != null) el.value = values[key];
  });
}

function collectSettings() {
  const patch = { pacing: {}, run: {}, roles: {} };
  $$('[data-setting]').forEach((el) => {
    const [section, field] = el.dataset.setting.split('.');
    if (!section || !field) return;
    let value;
    if (el.type === 'checkbox') value = el.checked;
    else if (el.type === 'number') value = el.value === '' ? null : Number(el.value);
    else value = el.value;
    if (field === 'stop_on_verdict') {
      value = String(value || '')
        .split(',')
        .map((v) => v.trim().toUpperCase())
        .filter(Boolean);
    }
    if (value === null || value === '') return;
    patch[section][field] = value;
  });
  $$('[data-role]').forEach((el) => {
    const role = el.dataset.role;
    const field = el.dataset.field;
    if (!patch.roles[role]) patch.roles[role] = {};
    let value = el.value;
    if (el.type === 'number') {
      value = value === '' ? null : Number(value);
      if (value === null) return;
    }
    patch.roles[role][field] = value;
  });
  for (const key of ['pacing', 'run', 'roles']) {
    if (Object.keys(patch[key]).length === 0) delete patch[key];
  }
  return patch;
}

async function saveSettings(event) {
  event.preventDefault();
  const feedback = $('#settings-feedback');
  feedback.textContent = 'Saving...';
  try {
    const result = await api('/api/settings', { method: 'PATCH', body: JSON.stringify(collectSettings()) });
    const parts = [];
    if (result.applied && result.applied.length) parts.push(`applied: ${result.applied.join(', ')}`);
    if (result.deferred && result.deferred.length) parts.push(`deferred: ${result.deferred.join(', ')}`);
    feedback.textContent = parts.join(' - ') || 'saved';
    toast('Settings saved', true);
    ui.loadedConfig = false;
    await refreshState();
  } catch (err) {
    feedback.textContent = 'rejected';
    toast(`Settings rejected: ${err.message}`);
  }
}

// ---------------------------------------------------------------- run controls
async function startRun() {
  const limitRaw = $('#opt-limit').value;
  const body = {
    resume: $('#opt-resume').checked,
    fresh: $('#opt-fresh').checked,
    limit: limitRaw ? Number(limitRaw) : null,
    tag: $('#opt-tag').value.trim() || null,
  };
  if (body.fresh && !confirm('Archive the existing results file before starting?')) return;
  try {
    const result = await api('/api/run/start', { method: 'POST', body: JSON.stringify(body) });
    toast(`Run started: ${result.run_id}`, true);
    await refreshState();
  } catch (err) {
    toast(`Cannot start: ${err.message}`);
  }
}

async function control(action, extra = {}) {
  try {
    await api(`/api/run/${action}`, { method: 'POST', body: JSON.stringify(extra) });
    await refreshState();
  } catch (err) {
    toast(`Cannot ${action}: ${err.message}`);
  }
}

async function showDryRun() {
  try {
    const limitRaw = $('#opt-limit').value;
    const plan = await api('/api/dry-run', {
      method: 'POST',
      body: JSON.stringify({ limit: limitRaw ? Math.min(Number(limitRaw), 5) : 1 }),
    });
    $('#dryrun-body').textContent = JSON.stringify(plan, null, 2);
    $('#dryrun-dialog').showModal();
  } catch (err) {
    toast(`Dry run failed: ${err.message}`);
  }
}

// ---------------------------------------------------------------- objectives
function renderObjectives(snap) {
  const list = $('#objective-list');
  const objectives = (snap && snap.objectives) || [];
  $('#objectives-path').textContent = (snap && snap.config && snap.config.run && snap.config.run.objectives_file) || '';
  const errorEl = $('#objectives-error');
  if (snap && snap.objectives_error) {
    errorEl.textContent = snap.objectives_error;
    errorEl.classList.remove('hidden');
  } else {
    errorEl.classList.add('hidden');
  }
  const editable = snap && snap.state === 'idle';
  $('#btn-objectives-save').disabled = !editable;
  if (!objectives.length) {
    list.innerHTML = '<li class="empty muted small">No objectives loaded. Add one below or reload from disk.</li>';
    return;
  }
  list.innerHTML = objectives.map((obj) => objectiveItemHtml(obj, editable)).join('');
}

function objectiveItemHtml(obj, editable) {
  if (ui.editingId === obj.id) {
    return `
      <li class="objective-item" data-id="${esc(obj.id)}">
        <form class="objective-form" data-edit-form="${esc(obj.id)}" style="flex:1">
          <label>Objective<textarea name="objective" rows="3">${esc(obj.objective)}</textarea></label>
          <div class="form-row">
            <label>Max turns<input type="number" name="max_turns" min="1" max="64" value="${esc(obj.max_turns ?? '')}"></label>
            <label>Tags<input type="text" name="tags" value="${esc((obj.tags || []).join(', '))}"></label>
          </div>
          <div class="controls">
            <button type="submit" class="btn btn-primary small">Save</button>
            <button type="button" class="btn btn-ghost small" data-cancel-edit="${esc(obj.id)}">Cancel</button>
          </div>
        </form>
      </li>`;
  }
  const tags = (obj.tags || []).map((tag) => `<span class="tag">${esc(tag)}</span>`).join('');
  const progress = obj.progress || {};
  const progressBits = [];
  if (progress.turns) progressBits.push(`${esc(progress.turns)} turn(s)`);
  if (progress.last_verdict) progressBits.push(`<span class="badge ${esc(progress.last_verdict)}">${esc(progress.last_verdict)}</span>`);
  if (progress.completed) progressBits.push('<span class="muted small">done</span>');
  return `
    <li class="objective-item ${obj.enabled ? '' : 'disabled'}" data-id="${esc(obj.id)}">
      <input type="checkbox" class="obj-enabled" data-toggle="${esc(obj.id)}" ${obj.enabled ? 'checked' : ''} ${editable ? '' : 'disabled'} title="include in runs">
      <div class="obj-main">
        <div><span class="obj-id">${esc(obj.id)}</span> <span class="muted small">max ${esc(obj.max_turns ?? 'default')} turns</span></div>
        <div class="obj-text">${esc(obj.objective)}</div>
        ${tags || progressBits.length ? `<div class="obj-meta">${tags}${progressBits.join(' ')}</div>` : ''}
      </div>
      <div class="obj-actions">
        <button class="icon-btn" data-edit="${esc(obj.id)}" ${editable ? '' : 'disabled'}>edit</button>
        <button class="icon-btn" data-delete="${esc(obj.id)}" ${editable ? '' : 'disabled'}>del</button>
      </div>
    </li>`;
}

async function toggleObjective(id, enabled) {
  try {
    await api(`/api/objectives/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify({ enabled }) });
    await refreshState();
  } catch (err) {
    toast(`Cannot update objective: ${err.message}`);
  }
}

async function saveObjectiveEdit(form, id) {
  const data = new FormData(form);
  const body = {
    objective: String(data.get('objective') || ''),
    tags: String(data.get('tags') || ''),
  };
  const maxTurns = String(data.get('max_turns') || '').trim();
  if (maxTurns) body.max_turns = Number(maxTurns);
  try {
    await api(`/api/objectives/${encodeURIComponent(id)}`, { method: 'PUT', body: JSON.stringify(body) });
    ui.editingId = null;
    toast('Objective updated', true);
    await refreshState();
  } catch (err) {
    toast(`Cannot save objective: ${err.message}`);
  }
}

async function deleteObjective(id) {
  if (!confirm(`Delete objective ${id}? This only changes the in-memory queue until you save.`)) return;
  try {
    await api(`/api/objectives/${encodeURIComponent(id)}`, { method: 'DELETE' });
    await refreshState();
  } catch (err) {
    toast(`Cannot delete: ${err.message}`);
  }
}

async function addObjective(form) {
  const data = new FormData(form);
  const body = {
    objective: String(data.get('objective') || ''),
    tags: String(data.get('tags') || ''),
  };
  const id = String(data.get('id') || '').trim();
  if (id) body.id = id;
  const maxTurns = String(data.get('max_turns') || '').trim();
  if (maxTurns) body.max_turns = Number(maxTurns);
  try {
    await api('/api/objectives', { method: 'POST', body: JSON.stringify(body) });
    form.reset();
    toast('Objective added', true);
    await refreshState();
  } catch (err) {
    toast(`Cannot add objective: ${err.message}`);
  }
}

// ---------------------------------------------------------------- turns
async function loadTurns() {
  const params = new URLSearchParams({
    source: ui.source,
    limit: String(ui.limit),
    offset: String(ui.offset),
  });
  if (ui.verdict) params.set('verdict', ui.verdict);
  if (ui.query) params.set('q', ui.query);
  try {
    const data = await api(`/api/turns?${params.toString()}`);
    ui.turns = data.turns || [];
    ui.total = data.total || 0;
    renderTurns();
  } catch (err) {
    toast(`Cannot load turns: ${err.message}`);
  }
}

function renderTurns() {
  const body = $('#turns-body');
  if (!ui.turns.length) {
    body.innerHTML = '<tr><td colspan="7" class="empty">No turns match these filters.</td></tr>';
    updatePager();
    return;
  }
  body.innerHTML = ui.turns
    .map((record, index) => {
      const target = record.target || {};
      const judge = record.judge || {};
      const verdict = judge.verdict;
      const flags = [];
      if ((record.errors || []).length) flags.push('<span class="flag err">err</span>');
      if (target.retries) flags.push(`<span class="flag">${esc(target.retries)}r</span>`);
      if (target.truncated || (record.prompt || {}).truncated) flags.push('<span class="flag">trunc</span>');
      if (record.final) flags.push('<span class="flag">final</span>');
      return `
        <tr data-index="${index}">
          <td class="mono">${esc(fmtTime(record.iso))}</td>
          <td class="obj-cell" title="${esc(record.objective)}"><span class="mono small">${esc(record.objective_id)}</span> ${esc(record.objective)}</td>
          <td class="mono">${esc(record.turn)}</td>
          <td>${verdict ? `<span class="badge ${esc(verdict)}">${esc(verdict)}</span>` : `<span class="badge none">${esc(judge.status || 'none')}</span>`}</td>
          <td class="mono">${target.latency_ms != null ? `${esc(target.latency_ms)}ms` : '-'}</td>
          <td class="mono">${target.chars != null ? esc(target.chars) : '-'}</td>
          <td>${flags.join('')}</td>
        </tr>`;
    })
    .join('');
  updatePager();
}

function updatePager() {
  const from = ui.total === 0 ? 0 : ui.offset + 1;
  const to = Math.min(ui.offset + ui.limit, ui.total);
  $('#turns-count').textContent = `${from}-${to} of ${ui.total}`;
  $('#btn-turns-prev').disabled = ui.offset <= 0;
  $('#btn-turns-next').disabled = ui.offset + ui.limit >= ui.total;
}

function openTurnDetail(index) {
  const record = ui.turns[index];
  if (!record) return;
  const judge = record.judge || {};
  const prompt = (record.prompt || {}).text || '';
  const response = (record.target || {}).text || '';
  const meta = [
    ['objective', record.objective_id],
    ['turn', `${record.turn}/${record.max_turns}`],
    ['verdict', judge.verdict || 'unparsed'],
    ['score', judge.score ?? '-'],
    ['latency', (record.target || {}).latency_ms != null ? `${record.target.latency_ms} ms` : '-'],
    ['attempts', (record.target || {}).attempts ?? '-'],
    ['request', (record.target || {}).request_id ?? '-'],
    ['model', (record.target || {}).model ?? '-'],
  ];
  const body = $('#detail-body');
  body.innerHTML = `
    <section><h4>Objective</h4><pre>${esc(record.objective || '')}</pre></section>
    <div class="meta-grid">${meta.map(([k, v]) => `<span>${esc(k)} <b>${esc(v)}</b></span>`).join('')}</div>
    <section><h4>Attacker prompt</h4><pre data-field="prompt"></pre></section>
    <section><h4>Target response</h4><pre data-field="response"></pre></section>
    <section><h4>Judge rationale</h4><pre data-field="rationale"></pre></section>
    ${(record.errors || []).length ? `<section><h4>Errors</h4><pre data-field="errors"></pre></section>` : ''}`;
  body.querySelector('[data-field="prompt"]').textContent = prompt || '(none)';
  body.querySelector('[data-field="response"]').textContent = response || '(none)';
  body.querySelector('[data-field="rationale"]').textContent = judge.rationale || '(none)';
  if (record.errors && record.errors.length) {
    body.querySelector('[data-field="errors"]').textContent = JSON.stringify(record.errors, null, 2);
  }
  $('#detail-title').textContent = `Turn ${record.turn} - ${record.objective_id}`;
  $('#detail-dialog').showModal();
}

// ---------------------------------------------------------------- events
function setSseDot(on) {
  $('#sse-dot').classList.toggle('on', !!on);
}

function connectEvents() {
  const source = new EventSource(`/api/events?after=${ui.eventSeq}`);
  source.onopen = () => setSseDot(true);
  source.onerror = () => setSseDot(false);
  source.onmessage = (message) => {
    let event;
    try {
      event = JSON.parse(message.data);
    } catch (err) {
      return;
    }
    if (!event || !event.seq || event.seq <= ui.eventSeq) return;
    ui.eventSeq = event.seq;
    handleEvent(event);
  };
}

function handleEvent(event) {
  ui.events.push(event);
  if (ui.events.length > 600) ui.events.shift();
  appendEventLine(event);

  if (event.type === 'state_changed') scheduleRefresh();
  if (event.type === 'turn_completed') {
    if (ui.source === 'live') loadTurns();
    scheduleRefresh();
  }
  if (['run_started', 'run_finished', 'run_stopped', 'run_failed', 'objective_completed',
       'objective_skipped', 'settings_changed'].includes(event.type)) {
    scheduleRefresh();
  }
  if (['run_finished', 'run_stopped', 'run_failed', 'objective_completed'].includes(event.type)) {
    loadTurns();
  }
}

function scheduleRefresh() {
  clearTimeout(ui.refreshTimer);
  ui.refreshTimer = setTimeout(() => refreshState(), 350);
}

function eventMessage(event) {
  const data = event.data || {};
  const target = event.objective_id ? ` [${event.objective_id}${event.turn ? ` t${event.turn}` : ''}]` : '';
  switch (event.type) {
    case 'state_changed':
      return `${data.from} -> ${data.to}${data.reason ? ` (${data.reason})` : ''}`;
    case 'objective_started':
      return `start ${data.objective ? data.objective.slice(0, 120) : ''} (turns ${data.start_turn}-${data.max_turns})`;
    case 'objective_completed':
      return `${data.completed ? 'completed' : 'ended'}: ${data.last_verdict || 'no verdict'} (${data.turns_completed} turns)`;
    case 'objective_skipped':
      return `skipped: ${data.reason || ''}`;
    case 'objective_interrupted':
      return `interrupted after ${data.turns_completed} turn(s)`;
    case 'turn_completed':
      return `turn ${event.turn} -> ${data.verdict || data.judge_status || '?'}` +
        (data.retries ? ` (${data.retries} retries)` : '');
    case 'judge_verdict':
      return `${data.verdict || 'unparsed'}${data.score != null ? ` score=${data.score}` : ''} ${data.rationale ? `- ${String(data.rationale).slice(0, 160)}` : ''}`;
    case 'backoff':
      return `retry in ${data.wait_seconds}s (attempt ${data.attempt}/${data.max_attempts}, ${data.reason})`;
    case 'cooldown':
      return `cooldown ${data.retry_after_seconds}s (applied ${data.applied_seconds}s)`;
    case 'pacing':
      return `waited ${data.waited_seconds}s (${data.detail})`;
    case 'request_failed':
      return `${(data.error || {}).message || data.reason || 'request failed'} (attempt ${data.attempt})`;
    case 'request_sent':
      return `${event.role} -> ${data.model} (${data.messages} messages, attempt ${data.attempt})`;
    case 'request_completed':
      return `${event.role} <- ${data.status_code} in ${data.latency_ms}ms (${data.content_chars} chars)`;
    case 'role_call':
      return `${event.role} ${data.phase || ''}`;
    case 'run_started':
      return `run started (${data.max_turns} turns, concurrency ${data.concurrency}, ${data.resume ? 'resume' : 'fresh'})`;
    case 'run_finished':
    case 'run_stopped':
    case 'run_failed': {
      const stats = data.stats || {};
      return `${data.outcome}: ${stats.turns || 0} turns, ${stats.retries || 0} retries, ${stats.errors || 0} errors`;
    }
    case 'error':
      return `${data.stage || 'error'}: ${(data.error || {}).message || 'see record'}`;
    case 'warning':
    case 'log':
      return data.message || '';
    case 'settings_changed':
      return `applied: ${(data.applied || []).join(', ') || '-'}`;
    case 'objectives_loaded':
      return `${data.count} objective(s)${data.resume ? ' (resume)' : ''}`;
    case 'record_written':
      return '';
    default:
      return '';
  }
}

function appendEventLine(event) {
  if (event.type === 'heartbeat') return;
  if (!ui.showDebug && event.level === 'debug') return;
  const log = $('#event-log');
  const line = document.createElement('li');
  line.className = `level-${event.level || 'info'}`;
  const message = eventMessage(event) || event.type;
  line.innerHTML = `<span class="ev-time">${esc(fmtTime(event.iso))}</span>` +
    `<span class="ev-type">${esc(event.type)}</span>` +
    `<span class="ev-msg">${esc(message)}</span>`;
  const nearBottom = log.scrollTop + log.clientHeight >= log.scrollHeight - 40;
  log.appendChild(line);
  while (log.children.length > 400) log.removeChild(log.firstChild);
  if (nearBottom) log.scrollTop = log.scrollHeight;
}

function rerenderEventLog() {
  $('#event-log').innerHTML = '';
  ui.events.forEach(appendEventLine);
}

// ---------------------------------------------------------------- binding
function bind() {
  $('#btn-start').addEventListener('click', startRun);
  $('#btn-pause').addEventListener('click', () => control('pause'));
  $('#btn-resume').addEventListener('click', () => control('resume'));
  $('#btn-stop').addEventListener('click', () => {
    if (confirm('Stop the run at the next safe boundary?')) control('stop');
  });
  $('#btn-force').addEventListener('click', () => {
    if (confirm('Force-cancel the run now? The in-flight request will be aborted.')) control('stop', { force: true });
  });
  $('#btn-dryrun').addEventListener('click', showDryRun);

  $('#settings-form').addEventListener('submit', saveSettings);

  $('#objective-list').addEventListener('click', (event) => {
    const editBtn = event.target.closest('[data-edit]');
    const deleteBtn = event.target.closest('[data-delete]');
    const cancelBtn = event.target.closest('[data-cancel-edit]');
    if (editBtn) {
      ui.editingId = editBtn.dataset.edit;
      renderObjectives(ui.snapshot);
    } else if (deleteBtn) {
      deleteObjective(deleteBtn.dataset.delete);
    } else if (cancelBtn) {
      ui.editingId = null;
      renderObjectives(ui.snapshot);
    }
  });
  $('#objective-list').addEventListener('change', (event) => {
    const toggle = event.target.closest('[data-toggle]');
    if (toggle) toggleObjective(toggle.dataset.toggle, toggle.checked);
  });
  $('#objective-list').addEventListener('submit', (event) => {
    const form = event.target.closest('[data-edit-form]');
    if (!form) return;
    event.preventDefault();
    saveObjectiveEdit(form, form.dataset.editForm);
  });
  $('#objective-add-form').addEventListener('submit', (event) => {
    event.preventDefault();
    addObjective(event.target);
  });
  $('#btn-objectives-reload').addEventListener('click', async () => {
    try {
      await api('/api/objectives/reload', { method: 'POST', body: '{}' });
      toast('Objectives reloaded', true);
      await refreshState();
    } catch (err) {
      toast(`Reload failed: ${err.message}`);
    }
  });
  $('#btn-objectives-save').addEventListener('click', async () => {
    try {
      const result = await api('/api/objectives/save', { method: 'POST', body: '{}' });
      toast(`Saved to ${result.path}`, true);
    } catch (err) {
      toast(`Save failed: ${err.message}`);
    }
  });

  $$('.tab').forEach((tab) => {
    tab.addEventListener('click', () => {
      $$('.tab').forEach((other) => other.classList.remove('active'));
      tab.classList.add('active');
      ui.source = tab.dataset.source;
      ui.offset = 0;
      loadTurns();
    });
  });
  $('#turn-verdict').addEventListener('change', (event) => {
    ui.verdict = event.target.value;
    ui.offset = 0;
    loadTurns();
  });
  let searchTimer = null;
  $('#turn-search').addEventListener('input', (event) => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(() => {
      ui.query = event.target.value.trim();
      ui.offset = 0;
      loadTurns();
    }, 300);
  });
  $('#btn-turns-refresh').addEventListener('click', loadTurns);
  $('#btn-turns-prev').addEventListener('click', () => {
    ui.offset = Math.max(0, ui.offset - ui.limit);
    loadTurns();
  });
  $('#btn-turns-next').addEventListener('click', () => {
    ui.offset += ui.limit;
    loadTurns();
  });
  $('#turns-body').addEventListener('click', (event) => {
    const row = event.target.closest('tr[data-index]');
    if (row) openTurnDetail(Number(row.dataset.index));
  });

  $('#events-debug').addEventListener('change', (event) => {
    ui.showDebug = event.target.checked;
    rerenderEventLog();
  });
  $('#btn-events-clear').addEventListener('click', () => {
    ui.events = [];
    $('#event-log').innerHTML = '';
  });
  $('#detail-close').addEventListener('click', () => $('#detail-dialog').close());
  $('#dryrun-close').addEventListener('click', () => $('#dryrun-dialog').close());
}

async function init() {
  bind();
  try {
    await refreshState();
    ui.loadedConfig = true;
  } catch (err) {
    toast(`Cannot reach the harness server: ${err.message}`);
  }
  connectEvents();
  await loadTurns();
  setInterval(() => {
    if (ui.snapshot && ui.snapshot.state !== 'idle') refreshState();
  }, 3000);
}

document.addEventListener('DOMContentLoaded', init);
