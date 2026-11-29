(function () {
  'use strict';
  const { $, esc, money, pct, md, monthLabel, PALETTE, api, boot, chart, renderTable, kpi, progRow, deltaTxt } = FS;

  async function load(month) {
    const d = await api('/overview' + (month ? '?month=' + encodeURIComponent(month) : ''));
    const sel = $('#month');
    if (!month) {
      sel.innerHTML = d.months.slice().reverse().map(m => '<option value="' + esc(m) + '">' + esc(monthLabel(m)) + '</option>').join('');
    }
    sel.value = d.selected;

    const k = d.kpi, inc = deltaTxt(k.income_delta, false), exp = deltaTxt(k.expense_delta, true);
    $('#kpis').innerHTML =
      kpi('Income', money(k.income), inc[0], inc[1]) +
      kpi('Spending', money(k.expense), exp[0], exp[1]) +
      kpi('Net savings', money(k.net), pct(k.savings_rate) + ' of income', k.net >= 0 ? 'up' : 'down') +
      kpi('Financial health', d.health.score + ' / 100', d.health.grade || '', d.health.score >= 65 ? 'up' : 'flat');

    const p = $('#partial');
    p.classList.toggle('hidden', !d.partial);
    if (d.partial) p.textContent = monthLabel(d.selected) + ' is still in progress (through day ' + d.as_of_day + ').';

    const m = d.monthly;
    chart('chart-monthly', {
      data: {
        labels: m.months.map(monthLabel),
        datasets: [
          { type: 'bar', label: 'Income', data: m.income, backgroundColor: '#2a9d8f' },
          { type: 'bar', label: 'Spending', data: m.expense, backgroundColor: '#e76f51' },
          { type: 'line', label: 'Net', data: m.net, borderColor: '#264653', backgroundColor: '#264653', tension: .3, pointRadius: 3 }
        ]
      },
      options: { plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: c => c.dataset.label + ': ' + money(c.parsed.y) } } },
        scales: { y: { ticks: { callback: v => (v / 1000) + 'k' } }, x: { ticks: { maxRotation: 60, autoSkip: true } } } }
    });
    $('#catTitle').textContent = 'Where ' + monthLabel(d.selected) + ' went';
    chart('chart-cats', {
      type: 'doughnut',
      data: { labels: d.categories.map(c => c.category), datasets: [{ data: d.categories.map(c => c.spent), backgroundColor: PALETTE, borderWidth: 1 }] },
      options: { cutout: '58%', plugins: { legend: { position: 'right', labels: { boxWidth: 12 } }, tooltip: { callbacks: { label: c => c.label + ': ' + money(c.parsed) } } } }
    });

    $('#insights').innerHTML = d.insights.length ? d.insights.map(t => '<li>' + md(t) + '</li>').join('') : '<li class="muted">Not enough history for insights yet.</li>';
    const comps = d.health.components || {};
    $('#health').innerHTML = Object.keys(comps).map(name => {
      const v = comps[name][0], mx = comps[name][1], f = v / mx;
      return progRow(esc(name), v.toFixed(0) + ' / ' + mx, f, f < .4 ? 'bad' : f < .7 ? 'warn' : '');
    }).join('') || '<p class="muted small">Not enough data.</p>';
    $('#merchants').innerHTML = renderTable([{ k: 'merchant', label: 'Merchant' }, { k: 'total', label: 'Spent', type: 'money' },
      { k: 'transactions', label: 'Txns', type: 'num' }], d.top_merchants, 'No spending in this month.');
    $('#recurring').innerHTML = renderTable([{ k: 'merchant', label: 'Payment' }, { k: 'avg_amount', label: 'Typical', type: 'money' },
      { k: 'annual_cost', label: 'Per year', type: 'money' }, { k: 'next_expected', label: 'Next', type: 'date' }], d.recurring, 'No recurring payments detected yet.');
  }

  document.addEventListener('DOMContentLoaded', () => {
    boot(() => load(null));
    $('#month').addEventListener('change', e => load(e.target.value).catch(() => {}));
  });
})();
