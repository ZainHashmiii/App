// Loads every page of the live website in jsdom, runs its real JavaScript, and checks the result.
const { JSDOM, ResourceLoader, VirtualConsole } = require('jsdom');
const BASE = 'http://127.0.0.1:5055';
let cookie = '';
const FILES = {};
const sleep = ms => new Promise(r => setTimeout(r, ms));

async function req(path, opts = {}) {
  const headers = Object.assign({}, opts.headers || {});
  if (cookie) headers.cookie = cookie;
  const res = await fetch(path.startsWith('http') ? path : BASE + path, Object.assign({}, opts, { headers, redirect: 'manual' }));
  const sc = res.headers.getSetCookie ? res.headers.getSetCookie() : [];
  if (sc.length) cookie = sc.map(c => c.split(';')[0]).join('; ');
  return res;
}
const tokenOf = html => /name="csrf-token" content="([^"]+)"/.exec(html)[1];

class Loader extends ResourceLoader {
  fetch(url) { return req(url).then(r => r.arrayBuffer()).then(b => Buffer.from(b)); }
}

function stubBrowserApis(window, errors) {
  const ctxs = new WeakMap();
  window.HTMLCanvasElement.prototype.getContext = function () {
    if (!ctxs.has(this)) {
      const el = this;
      ctxs.set(this, new Proxy({}, { get: (t, k) => k === 'measureText' ? () => ({ width: 10 }) : k === 'canvas' ? el : (k in t ? t[k] : () => ({ addColorStop() {} })), set: (t, k, v) => { t[k] = v; return true; } }));
    }
    return ctxs.get(this);
  };
  window.ResizeObserver = class { observe() {} unobserve() {} disconnect() {} };
  window.matchMedia = window.matchMedia || (() => ({ matches: false, addListener() {}, removeListener() {}, addEventListener() {}, removeEventListener() {} }));
  window.fetch = (u, o = {}) => {
    const url = String(u).startsWith('http') ? u : BASE + u;
    const body = o.body;
    if (body && typeof body.entries === 'function' && !(typeof body === 'string')) {   // jsdom FormData -> node FormData
      const fd = new FormData(); for (const [k, v] of body.entries()) { if (v && v.name && FILES[v.name] !== undefined) fd.append(k, new Blob([FILES[v.name]], { type: 'text/csv' }), v.name); else fd.append(k, String(v)); } o = Object.assign({}, o, { body: fd });
    }
    return req(url, o);
  };
  window.addEventListener('error', e => errors.push('window.onerror: ' + e.message));
  window.addEventListener('unhandledrejection', e => errors.push('unhandledrejection: ' + (e.reason && e.reason.message || e.reason)));
}

async function open(path) {
  const res = await req(path);
  if (res.status !== 200) throw new Error(path + ' -> HTTP ' + res.status);
  const html = await res.text();
  const errors = [];
  const vc = new VirtualConsole();
  vc.on('jsdomError', e => errors.push('jsdomError: ' + e.message));
  vc.on('error', (...a) => errors.push('console.error: ' + a.join(' ')));
  const dom = new JSDOM(html, { url: BASE + path, runScripts: 'dangerously', resources: new Loader(), pretendToBeVisual: true, virtualConsole: vc,
    beforeParse: w => stubBrowserApis(w, errors) });
  await new Promise(r => dom.window.addEventListener('load', r));
  return { dom, w: dom.window, d: dom.window.document, errors, html };
}
async function waitFor(fn, ms = 40000, step = 250) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { try { if (fn()) return true; } catch (e) {} await sleep(step); }
  return false;
}
let failed = 0;
function check(name, ok, extra) { console.log((ok ? 'PASS ' : 'FAIL ') + name + (ok || !extra ? '' : '  -> ' + extra)); if (!ok) failed++; }
const txt = (d, s) => ((d.querySelector(s) || {}).textContent || '').replace(/\s+/g, ' ').trim();
const count = (d, s) => d.querySelectorAll(s).length;

process.on('uncaughtException', e => { console.log('UNCAUGHT in page script:', e && e.message); });
(async () => {
  // ---- register + demo data via real HTTP
  let r = await req('/register'); const t0 = tokenOf(await r.text());
  r = await req('/register', { method: 'POST', headers: { 'content-type': 'application/x-www-form-urlencoded' },
    body: new URLSearchParams({ csrf_token: t0, username: 'harness', password: 'correct-horse-9', confirm: 'correct-horse-9' }).toString() });
  check('register redirects to dashboard', r.status === 302 && /dashboard/.test(r.headers.get('location')), r.status);

  // ---- empty state before demo data
  let p = await open('/dashboard');
  check('dashboard empty state shows load-demo card', await waitFor(() => !p.d.querySelector('#empty').classList.contains('hidden'), 15000), p.errors.join(' | '));
  check('dashboard: no JS errors (empty)', p.errors.length === 0, p.errors.join(' | '));
  const csrf = tokenOf(p.html);
  p.w.close();

  // ---- load demo data via the real button
  p = await open('/dashboard');
  await waitFor(() => !p.d.querySelector('#empty').classList.contains('hidden'), 15000);
  r = await req('/api/demo/load', { method: 'POST', headers: { 'X-CSRF-Token': csrf } });
  check('demo data loads', r.status === 200, r.status);
  p.w.close();

  // ---- dashboard
  p = await open('/dashboard');
  check('dashboard renders KPIs', await waitFor(() => count(p.d, '#kpis .kpi') === 4), p.errors.join(' | '));
  check('dashboard: content visible, loading hidden', !p.d.querySelector('#content').classList.contains('hidden') && p.d.querySelector('#loading').classList.contains('hidden'));
  check('dashboard: month select populated', count(p.d, '#month option') >= 17);
  check('dashboard: insights listed', count(p.d, '#insights li') >= 2, txt(p.d, '#insights'));
  check('dashboard: health bars', count(p.d, '#health .bar') === 4);
  check('dashboard: tables rendered', count(p.d, '#merchants tbody tr') >= 1 && count(p.d, '#recurring tbody tr') >= 3);
  check('dashboard: both charts created', !!(p.w.Chart.getChart('chart-monthly') && p.w.Chart.getChart('chart-cats')));
  p.d.querySelector('#month').value = p.d.querySelector('#month').options[5].value;
  p.d.querySelector('#month').dispatchEvent(new p.w.Event('change'));
  check('dashboard: month change re-renders', await waitFor(() => /Where .* went/.test(txt(p.d, '#catTitle')) && txt(p.d, '#catTitle').includes(p.d.querySelector('#month').selectedOptions[0].textContent)));
  check('dashboard: no JS errors', p.errors.length === 0, p.errors.join(' | '));
  p.w.close();

  // ---- ask
  p = await open('/ask');
  check('ask: example chips load', await waitFor(() => count(p.d, '#examples .chip') >= 6), p.errors.join(' | '));
  p.d.querySelector('#q').value = 'Why did my spending change last month?';
  p.d.querySelector('#askform').dispatchEvent(new p.w.Event('submit', { cancelable: true, bubbles: true }));
  check('ask: answer rendered with numbers + table', await waitFor(() => { const m = p.d.querySelectorAll('.msg.bot'); const last = m[m.length - 1]; return last && /PKR/.test(last.textContent) && last.querySelector('table'); }), txt(p.d, '#chat'));
  p.d.querySelector('#examples .chip').click();
  check('ask: clicking a chip asks it and gets an answer', await waitFor(() => count(p.d, '.msg.user') === 2 && count(p.d, '.msg.bot') === 3 && count(p.d, '.typing') === 0));
  check('ask: no JS errors', p.errors.length === 0, p.errors.join(' | '));
  p.w.close();

  // ---- transactions
  p = await open('/transactions');
  check('transactions: review queue loads', await waitFor(() => /\d/.test(txt(p.d, '#reviewCount')) && p.d.querySelector('#reviewBox').children.length > 0), p.errors.join(' | '));
  p.d.querySelector('[data-tab=all]').click();
  check('transactions: all tab lists rows + pager', await waitFor(() => count(p.d, '#txTable tbody tr') === 25 && /Page 1 of/.test(txt(p.d, '#pageInfo'))), txt(p.d, '#txTable'));
  p.d.querySelector('#next').click();
  check('transactions: next page', await waitFor(() => /Page 2 of/.test(txt(p.d, '#pageInfo'))));
  p.d.querySelector('#fcat').value = 'Dining'; p.d.querySelector('#fcat').dispatchEvent(new p.w.Event('change'));
  check('transactions: category filter', await waitFor(() => count(p.d, '#txTable tbody tr') > 0 && Array.from(p.d.querySelectorAll('#txTable tbody tr')).every(tr => tr.children[3].textContent === 'Dining')));
  p.d.querySelector('[data-tab=try]').click();
  p.d.querySelector('#tbtn').click();
  check('transactions: try-the-AI shows category + explanation', await waitFor(() => /Groceries|Dining/.test(txt(p.d, '#tresult')) && count(p.d, '#tresult .kw') >= 1), txt(p.d, '#tresult'));
  // import through the real upload path
  p.d.querySelector('[data-tab=import]').click();
  const csv = 'date,description,amount\n2026-10-18,POS KFC LAHORE,-1850\n2026-10-22,QWXZ TRADERS,-1500\n';
  FILES['s.csv'] = csv;
  Object.defineProperty(p.d.querySelector('#file'), 'files', { value: [new p.w.File([csv], 's.csv', { type: 'text/csv' })] });
  p.d.querySelector('#importBtn').click();
  check('transactions: import shows result + review badge', await waitFor(() => /Imported/.test(txt(p.d, '#importResult'))), txt(p.d, '#importResult') + ' | ' + p.errors.join(' | '));
  check('transactions: import explains how file was read', /Columns:/.test(txt(p.d, '#importResult')));
  check('transactions: no JS errors', p.errors.length === 0, p.errors.join(' | '));
  p.w.close();

  // ---- forecast
  p = await open('/forecast');
  check('forecast: cards + chart + tables', await waitFor(() => count(p.d, '#fcCards .kpi') === 4 && !!p.w.Chart.getChart('chart-forecast') && count(p.d, '#fcBoard tbody tr') === 7 && count(p.d, '#fcCats tbody tr') >= 8), p.errors.join(' | '));
  check('forecast: no JS errors', p.errors.length === 0, p.errors.join(' | '));
  p.w.close();

  // ---- anomalies
  p = await open('/anomalies');
  check('anomalies: kpis + chart + tables', await waitFor(() => count(p.d, '#anKpis .kpi') === 3 && !!p.w.Chart.getChart('chart-anom') && count(p.d, '#anTop tbody tr') >= 3), p.errors.join(' | '));
  check('anomalies: no JS errors', p.errors.length === 0, p.errors.join(' | '));
  p.w.close();

  // ---- budget, goals, what-if
  p = await open('/budget');
  check('budget: summary + editable table', await waitFor(() => count(p.d, '#bsum .kpi') === 4 && count(p.d, '#btable input.limit') >= 8), p.errors.join(' | '));
  p.d.querySelector('#btable input.limit').value = '12345';
  p.d.querySelector('#saveBudgets').click();
  check('budget: save then progress bars appear', await waitFor(() => count(p.d, '#bprogress .bar') >= 8), txt(p.d, '#bprogress'));
  p.d.querySelector('[data-tab=goals]').click();
  check('goals: plan metrics', await waitFor(() => count(p.d, '#gres .kpi') === 3), p.errors.join(' | '));
  p.d.querySelector('#gsave').click();
  check('goals: save then listed', await waitFor(() => /Laptop upgrade/.test(txt(p.d, '#goals'))));
  p.d.querySelector('.del-goal').click();
  check('goals: delete', await waitFor(() => /No goals saved yet/.test(txt(p.d, '#goals'))));
  p.d.querySelector('[data-tab=whatif]').click();
  check('what-if: sliders + results + chart', await waitFor(() => count(p.d, '#wiSliders input.cut') === 8 && count(p.d, '#wiRes .kpi') === 4 && !!p.w.Chart.getChart('chart-whatif')), p.errors.join(' | '));
  const before = txt(p.d, '#wiRes .kpi:nth-child(3) .value');
  const s = p.d.querySelector('#wiSliders input.cut'); s.value = '60'; s.dispatchEvent(new p.w.Event('input', { bubbles: true }));
  check('what-if: slider changes extra-saved-per-year', await waitFor(() => txt(p.d, '#wiRes .kpi:nth-child(3) .value') !== before));
  check('budget: no JS errors', p.errors.length === 0, p.errors.join(' | '));
  p.w.close();

  // ---- model lab
  p = await open('/model');
  check('model: tables, heatmap, stress test + calibration chart', await waitFor(() => count(p.d, '#mHold .metric') === 4 && count(p.d, '#mHeat table.heat') === 1 && count(p.d, '#mStress .metric') === 4 && !!p.w.Chart.getChart('chart-cal')), p.errors.join(' | '));
  p.d.querySelector('#xbtn').click();
  check('model: explain bars', await waitFor(() => count(p.d, '#xres .kw') >= 1), txt(p.d, '#xres'));
  check('model: no JS errors', p.errors.length === 0, p.errors.join(' | '));
  p.w.close();

  // ---- settings
  p = await open('/settings');
  check('settings: data summary', await waitFor(() => /transactions through/.test(txt(p.d, '#labels'))), p.errors.join(' | '));
  p.d.querySelector('#retrain').click();
  check('settings: retrain works', await waitFor(() => /Model retrained/.test(txt(p.d, '#toasts')), 60000), txt(p.d, '#toasts'));
  check('settings: no JS errors', p.errors.length === 0, p.errors.join(' | '));
  p.w.close();

  // ---- public pages
  for (const path of ['/login', '/register']) { const res = await fetch(BASE + path); check(path + ' renders', res.status === 200); }
  console.log(failed ? `\n${failed} CHECK(S) FAILED` : '\nALL CHECKS PASSED');
  process.exit(failed ? 1 : 0);
})().catch(e => { console.error('HARNESS ERROR', e); process.exit(2); });
