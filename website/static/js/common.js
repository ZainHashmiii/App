/* Shared helpers for every page. No inline scripts anywhere (strict Content-Security-Policy). */
(function () {
  'use strict';
  const CSRF = (document.querySelector('meta[name="csrf-token"]') || {}).content || '';
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));

  function esc(s) {
    return String(s === null || s === undefined ? '' : s).replace(/[&<>"']/g, c =>
      ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function money(n) {
    if (n === null || n === undefined || isNaN(n)) return '–';
    const r = Math.round(n);
    return (r < 0 ? '−' : '') + 'PKR ' + Math.abs(r).toLocaleString('en-US');
  }
  function num(n, d) {
    if (n === null || n === undefined || isNaN(n)) return '–';
    return Number(n).toLocaleString('en-US', { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 });
  }
  function pct(n, d) {
    if (n === null || n === undefined || isNaN(n)) return '–';
    return (n * 100).toFixed(d || 0) + '%';
  }
  /* escape first, then allow **bold**, *italic* and "- " bullets */
  function md(s) {
    return esc(s).split('\n').map(l => l.replace(/^- /, '• ')).join('<br>')
      .replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>').replace(/(^|[^*])\*([^*]+?)\*/g, '$1<em>$2</em>');
  }
  function monthLabel(ym) {
    const [y, m] = String(ym).split('-').map(Number);
    return new Date(y, (m || 1) - 1, 1).toLocaleString('en-US', { month: 'short', year: 'numeric' });
  }
  const PALETTE = ['#0f766e', '#e76f51', '#2a9d8f', '#e9c46a', '#264653', '#f4a261', '#8ab17d', '#6d597a', '#b56576', '#457b9d', '#bc6c25', '#99d5cf'];

  function toast(msg, kind) {
    const box = $('#toasts');
    if (!box) return;
    const t = document.createElement('div');
    t.className = 'toast ' + (kind || '');
    t.textContent = msg;
    box.appendChild(t);
    setTimeout(() => t.remove(), 4500);
  }

  async function api(path, opts) {
    opts = opts || {};
    const o = { method: opts.method || 'GET', headers: { 'X-CSRF-Token': CSRF }, credentials: 'same-origin' };
    if (opts.json !== undefined) { o.headers['Content-Type'] = 'application/json'; o.body = JSON.stringify(opts.json); }
    if (opts.form) o.body = opts.form;
    let res;
    try { res = await fetch('/api' + path, o); }
    catch (e) { throw { status: 0, data: { error: 'network', message: 'Network error - is the server running?' } }; }
    let data = null;
    try { data = await res.json(); } catch (e) { /* non-JSON error page */ }
    if (res.status === 401) { location.href = '/login?next=' + encodeURIComponent(location.pathname); throw { status: 401, data: data }; }
    if (!res.ok) throw { status: res.status, data: data || { message: 'Request failed (' + res.status + ').' } };
    return data;
  }
  function errMsg(e) { return (e && e.data && e.data.message) || 'Something went wrong.'; }

  function showEmpty(e) {
    if (e && e.status === 409 && e.data && e.data.error === 'no_data') {
      const l = $('#loading'), c = $('#content'), em = $('#empty');
      if (l) l.classList.add('hidden');
      if (c) c.classList.add('hidden');
      if (em) em.classList.remove('hidden');
      return true;
    }
    return false;
  }
  async function boot(fn) {
    try {
      await fn();
      const l = $('#loading'), c = $('#content');
      if (l) l.classList.add('hidden');
      if (c) c.classList.remove('hidden');
    } catch (e) {
      if (!showEmpty(e)) {
        const l = $('#loading');
        if (l) { l.classList.remove('hidden'); l.innerHTML = '<div class="notice n-bad">' + esc(errMsg(e)) + '</div>'; }
        else toast(errMsg(e), 'err');
      }
    }
  }
  async function busy(btn, fn) {
    const label = btn.innerHTML;
    btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Working…';
    try { return await fn(); } finally { btn.disabled = false; btn.innerHTML = label; }
  }
  function debounce(fn, ms) { let t; return function () { const a = arguments; clearTimeout(t); t = setTimeout(() => fn.apply(null, a), ms || 250); }; }

  /* ---------- tables ---------- */
  const MONEY_COLS = /^(spend|spent|total|amount|forecast|lo|hi|current|previous|change|limit|projected|avg_monthly|suggested_limit|annual_cost|avg_amount|before|after|income|expense|net)$/i;
  function cell(col, v) {
    if (col.render) return col.render(v);
    if (v === null || v === undefined || v === '') return '–';
    switch (col.type) {
      case 'money': return esc(money(v));
      case 'num': return esc(num(v, col.d || 0));
      case 'pct': return esc(pct(v, col.d || 0));
      case 'date': return esc(String(v).slice(0, 10));
      default: return esc(v);
    }
  }
  const isNumCol = c => c.num || c.type === 'money' || c.type === 'num' || c.type === 'pct';
  function renderTable(cols, rows, emptyMsg) {
    if (!rows || !rows.length) return '<p class="muted small">' + esc(emptyMsg || 'Nothing to show yet.') + '</p>';
    const head = cols.map(c => '<th class="' + (isNumCol(c) ? 'num' : '') + '">' + esc(c.label) + '</th>').join('');
    const body = rows.map(r => '<tr>' + cols.map(c =>
      '<td class="' + (isNumCol(c) ? 'num' : '') + '">' + cell(c, c.get ? c.get(r) : r[c.k]) + '</td>').join('') + '</tr>').join('');
    return '<table class="data"><thead><tr>' + head + '</tr></thead><tbody>' + body + '</tbody></table>';
  }
  /* generic table for {columns, rows} payloads (assistant answers) */
  function autoTable(t) {
    if (!t) return '';
    const cols = t.columns.map((name, i) => ({
      label: name.replace(/_/g, ' '),
      type: t.rows.some(r => typeof r[i] === 'number') ? (MONEY_COLS.test(name) ? 'money' : 'num') : 'text', d: 2, get: r => r[i]
    }));
    cols.forEach(c => { if (c.type === 'num') c.d = (t.rows.every(r => Number.isInteger(r[cols.indexOf(c)])) ? 0 : 2); });
    return '<div class="table-wrap">' + renderTable(cols, t.rows) + '</div>';
  }
  function badge(text, cls) { return '<span class="badge ' + cls + '">' + esc(text) + '</span>'; }
  function levelBadge(l) { return badge(l, 'b-' + String(l).toLowerCase()); }
  function kpi(label, value, sub, subCls) {
    return '<div class="card kpi"><div class="label">' + esc(label) + '</div><div class="value">' + esc(value) + '</div>' +
      (sub ? '<div class="delta ' + (subCls || 'flat') + '">' + esc(sub) + '</div>' : '') + '</div>';
  }
  function metric(label, value) { return '<div class="metric"><div class="v">' + esc(value) + '</div><div class="k">' + esc(label) + '</div></div>'; }
  function progRow(label, right, frac, cls) {
    return '<div class="prog-row"><div class="top"><span>' + label + '</span><span class="muted">' + right + '</span></div>' +
      '<div class="bar ' + (cls || '') + '"><i style="width:' + Math.max(0, Math.min(100, frac * 100)).toFixed(1) + '%"></i></div></div>';
  }
  function deltaTxt(v, invert) {
    if (v === null || v === undefined) return ['', 'flat'];
    const good = invert ? v <= 0 : v >= 0;
    return [(v >= 0 ? '▲ ' : '▼ ') + money(Math.abs(v)) + ' vs last month', good ? 'up' : 'down'];
  }

  /* ---------- tabs ---------- */
  function initTabs(onChange) {
    const tabs = $$('.tab[data-tab]');
    function open(name) {
      tabs.forEach(t => t.classList.toggle('active', t.dataset.tab === name));
      $$('.panel').forEach(p => p.classList.toggle('active', p.id === 'panel-' + name));
      if (onChange) onChange(name);
    }
    tabs.forEach(t => t.addEventListener('click', () => { history.replaceState(null, '', '#' + t.dataset.tab); open(t.dataset.tab); }));
    const initial = (location.hash || '').slice(1);
    if (initial && tabs.some(t => t.dataset.tab === initial)) open(initial);
    return open;
  }

  /* ---------- charts ---------- */
  const charts = {};
  function chart(id, cfg) {
    if (!window.Chart) return null;
    if (charts[id]) charts[id].destroy();
    window.Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
    window.Chart.defaults.color = '#64748b';
    cfg.options = Object.assign({ responsive: true, maintainAspectRatio: false }, cfg.options || {});
    charts[id] = new window.Chart(document.getElementById(id), cfg);
    return charts[id];
  }

  document.addEventListener('DOMContentLoaded', () => {
    const menu = $('#menuBtn'), side = $('#side');
    if (menu && side) menu.addEventListener('click', () => side.classList.toggle('open'));
    if (side) side.addEventListener('click', e => { if (e.target === side) side.classList.remove('open'); });
    const demo = $('#loadDemo');
    if (demo) demo.addEventListener('click', () => busy(demo, async () => {
      try { await api('/demo/load', { method: 'POST' }); toast('Demo data loaded.', 'ok'); setTimeout(() => location.reload(), 400); }
      catch (e) { toast(errMsg(e), 'err'); }
    }));
  });

  window.FS = { $, $$, esc, money, num, pct, md, monthLabel, PALETTE, toast, api, errMsg, boot, busy, debounce, renderTable,
    autoTable, badge, levelBadge, kpi, metric, progRow, deltaTxt, initTabs, chart, showEmpty };
})();
