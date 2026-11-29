(function () {
  'use strict';
  const { $, $$, esc, money, pct, monthLabel, api, boot, busy, toast, errMsg, debounce, renderTable, kpi, metric, progRow, badge, initTabs, chart } = FS;
  let wiBuilt = false;

  /* ---------- smart budget ---------- */
  async function loadBudget() {
    const t = Number($('#target').value) / 100;
    $('#targetOut').textContent = Math.round(t * 100) + '%';
    const d = await api('/budget/suggest?target=' + t);
    const s = d.summary;
    $('#bsum').innerHTML = kpi('Avg monthly income', money(s.income), '', '') + kpi('Suggested total budget', money(s.total_budget), '', '') +
      kpi('Projected savings', money(s.projected_savings), pct(s.projected_savings_rate) + ' of income', s.projected_savings_rate >= t - 0.005 ? 'up' : 'down') +
      kpi('Wants trimmed by', s.wants_trim_pct.toFixed(0) + '%', '', '');
    const w = $('#bwarn'), hard = !s.feasible || s.projected_savings_rate < t - 0.005;
    w.classList.toggle('hidden', !hard);
    if (hard) w.textContent = 'Your essentials alone make this target hard to reach. Even with wants trimmed to the floor, closing the gap needs more income or lower fixed costs.';
    $('#btable').innerHTML = renderTable([
      { k: 'category', label: 'Category' },
      { k: 'group', label: 'Type', render: v => badge(v, v === 'Need' ? 'b-low' : v === 'Want' ? 'b-medium' : 'b-gray') },
      { k: 'avg_monthly', label: 'Avg / month', type: 'money' },
      { label: 'Monthly limit (PKR)', num: true, get: r => r, render: r => '<input type="number" min="0" step="100" class="limit" data-cat="' + esc(r.category) +
          '" value="' + Math.round(r.suggested_limit) + '" style="width:130px;text-align:right" aria-label="Limit for ' + esc(r.category) + '">' },
      { k: 'change_pct', label: 'Change', type: 'num', d: 0 }], d.rows);
    renderProgress(d);
  }
  function renderProgress(d) {
    $('#bprogTitle').textContent = 'This month so far (day ' + d.as_of_day + ')';
    const box = $('#bprogress');
    if (!d.progress || !d.progress.length) { box.className = 'muted'; box.textContent = 'Save budgets to track this month\'s progress.'; return; }
    box.className = '';
    box.innerHTML = d.progress.map(r => {
      const cls = r.status === 'Over budget' ? 'bad' : r.status === 'At risk' ? 'warn' : '';
      const icon = r.status === 'Over budget' ? '🔴' : r.status === 'At risk' ? '🟠' : '🟢';
      return progRow(icon + ' ' + esc(r.category), esc(money(r.spent)) + ' of ' + esc(money(r.limit)) + ' · projected ' + esc(money(r.projected)) + ' · ' + esc(r.status),
        r.limit ? r.spent / r.limit : 0, cls);
    }).join('');
  }
  async function saveBudgets(btn) {
    const b = {};
    $$('#btable input.limit').forEach(i => { b[i.dataset.cat] = Number(i.value) || 0; });
    try { const r = await api('/budget/save', { method: 'POST', json: { budgets: b } }); toast('Saved ' + r.saved + ' budgets.', 'ok'); await loadBudget(); }
    catch (e) { toast(errMsg(e), 'err'); }
  }

  /* ---------- goals ---------- */
  async function planGoal() {
    $('#gextraOut').textContent = money(Number($('#gextra').value));
    try {
      const p = await api('/goal/plan', { method: 'POST', json: { target: Number($('#gtarget').value), saved: Number($('#gsaved').value), months: Number($('#gmonths').value), extra: Number($('#gextra').value) } });
      $('#gres').innerHTML = kpi('Needed per month', money(p.required_monthly), '', '') + kpi('Your avg monthly surplus', money(p.avg_surplus), '', p.avg_surplus >= 0 ? 'up' : 'down') +
        kpi('Chance of success', Math.round(p.probability * 100) + '%', '', p.probability >= .7 ? 'up' : p.probability >= .4 ? 'flat' : 'down');
      const n = $('#gshort');
      n.classList.toggle('hidden', !(p.shortfall_per_month > 0));
      if (p.shortfall_per_month > 0) n.innerHTML = 'To reach this on time, find about <strong>' + esc(money(p.shortfall_per_month)) + ' more per month</strong>.';
    } catch (e) { /* ignore transient input errors */ }
  }
  async function loadGoals() {
    const r = await api('/goals');
    $('#goals').innerHTML = renderTable([{ k: 'name', label: 'Goal' }, { k: 'target', label: 'Target', type: 'money' }, { k: 'saved', label: 'Saved', type: 'money' },
      { k: 'deadline', label: 'Deadline', type: 'date' }, { k: 'id', label: '', render: v => '<button class="btn btn-sm btn-danger del-goal" data-id="' + esc(v) + '" type="button">Delete</button>' }],
      r.goals, 'No goals saved yet.');
  }

  /* ---------- what-if ---------- */
  async function buildWhatIf() {
    if (wiBuilt) return; wiBuilt = true;
    const b = await api('/whatif/base');
    $('#wiSliders').innerHTML = b.categories.map(c =>
      '<div class="slider-row"><div class="top"><span>' + esc(c.category) + ' <span class="muted small">(' + esc(money(c.before)) + '/mo)</span></span><output>0%</output></div>' +
      '<input type="range" class="cut" data-cat="' + esc(c.category) + '" min="-30" max="80" value="0" aria-label="Change ' + esc(c.category) + '"></div>').join('');
    runWhatIf();
  }
  async function runWhatIf() {
    const cuts = {};
    $$('#wiSliders input.cut').forEach(i => { cuts[i.dataset.cat] = Number(i.value); i.parentElement.querySelector('output').textContent = i.value + '%'; });
    $('#wiIncOut').textContent = $('#wiInc').value + '%';
    try {
      const r = await api('/whatif', { method: 'POST', json: { cuts: cuts, income_change: Number($('#wiInc').value), goal_target: Number($('#wiGoal').value), goal_saved: Number($('#wiSaved').value) } });
      const g = r.goal_months_after;
      $('#wiRes').innerHTML = kpi('Monthly savings', money(r.new_savings), (r.monthly_gain >= 0 ? '+' : '−') + money(Math.abs(r.monthly_gain)).replace('PKR ', '') + ' vs now', r.monthly_gain >= 0 ? 'up' : 'down') +
        kpi('Savings rate', pct(r.new_rate), ((r.new_rate - r.base_rate) * 100).toFixed(1) + ' pts', r.new_rate >= r.base_rate ? 'up' : 'down') +
        kpi('Extra saved per year', money(r.annual_gain), '', r.annual_gain >= 0 ? 'up' : 'down') +
        (r.goal_months_after !== undefined ? kpi('Months to goal', g === null ? 'never' : g.toFixed(1), r.goal_months_before ? 'was ' + r.goal_months_before.toFixed(1) : '', 'flat') : kpi('Months to goal', '–', 'set a goal', 'flat'));
      chart('chart-whatif', { type: 'bar', data: { labels: r.by_category.map(c => c.category), datasets: [
        { label: 'Before', data: r.by_category.map(c => c.before), backgroundColor: '#a8dadc' }, { label: 'After', data: r.by_category.map(c => c.after), backgroundColor: '#0f766e' }] },
        options: { plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: c => c.dataset.label + ': ' + money(c.parsed.y) } } }, scales: { y: { ticks: { callback: v => (v / 1000) + 'k' } } } } });
    } catch (e) { /* ignore */ }
  }

  document.addEventListener('DOMContentLoaded', () => {
    initTabs(name => { if (name === 'goals') { planGoal(); loadGoals().catch(() => {}); } if (name === 'whatif') buildWhatIf().catch(() => {}); });
    boot(async () => { await loadBudget(); });
    $('#target').addEventListener('input', debounce(() => loadBudget().catch(() => {}), 300));
    $('#saveBudgets').addEventListener('click', e => busy(e.currentTarget, () => saveBudgets()));
    ['gtarget', 'gsaved', 'gmonths', 'gextra'].forEach(id => $('#' + id).addEventListener('input', debounce(planGoal, 300)));
    $('#gsave').addEventListener('click', e => busy(e.currentTarget, async () => {
      try { await api('/goals', { method: 'POST', json: { name: $('#gname').value, target: Number($('#gtarget').value), saved: Number($('#gsaved').value), months: Number($('#gmonths').value) } }); toast('Goal saved.', 'ok'); loadGoals(); }
      catch (err) { toast(errMsg(err), 'err'); }
    }));
    $('#goals').addEventListener('click', async ev => {
      const b = ev.target.closest('.del-goal'); if (!b) return;
      try { await api('/goals/' + b.dataset.id, { method: 'DELETE' }); loadGoals(); } catch (err) { toast(errMsg(err), 'err'); }
    });
    $('#wiSliders').addEventListener('input', debounce(runWhatIf, 200));
    ['wiInc', 'wiGoal', 'wiSaved'].forEach(id => $('#' + id).addEventListener('input', debounce(runWhatIf, 250)));
  });
})();
