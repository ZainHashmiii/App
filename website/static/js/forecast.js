(function () {
  'use strict';
  const { $, esc, money, monthLabel, api, boot, chart, renderTable, kpi } = FS;

  document.addEventListener('DOMContentLoaded', () => boot(async () => {
    const d = await api('/forecast');
    if (!d.ready) { const n = $('#notReady'); n.textContent = d.message; n.classList.remove('hidden'); return; }
    $('#ready').classList.remove('hidden');
    const f = d.forecast;
    $('#fcCards').innerHTML = kpi('Winning model', d.best, 'picked by backtest', 'flat') + f.months.map((m, i) =>
      kpi(monthLabel(m) + ' forecast', money(f.forecast[i]), '80% range ' + Math.round(f.lo[i] / 1000) + 'k – ' + Math.round(f.hi[i] / 1000) + 'k', 'flat')).join('');

    const hm = d.history.months, n = hm.length, labels = hm.concat(f.months).map(monthLabel);
    const pad = k => new Array(k).fill(null);
    const last = d.history.values[n - 1];
    chart('chart-forecast', {
      type: 'line',
      data: {
        labels: labels,
        datasets: [
          { label: 'Actual (cleaned)', data: d.history.values.concat(pad(f.months.length)), borderColor: '#264653', backgroundColor: '#264653', tension: .25, pointRadius: 3 },
          { label: 'Forecast', data: pad(n - 1).concat([last], f.forecast), borderColor: '#e76f51', backgroundColor: '#e76f51', borderDash: [6, 4], tension: .25, pointRadius: 4 },
          { label: '80% upper', data: pad(n - 1).concat([last], f.hi), borderColor: 'rgba(231,111,81,0)', backgroundColor: 'rgba(231,111,81,0)', pointRadius: 0, fill: false },
          { label: '80% lower', data: pad(n - 1).concat([last], f.lo), borderColor: 'rgba(231,111,81,0)', backgroundColor: 'rgba(231,111,81,.16)', pointRadius: 0, fill: '-1' }
        ]
      },
      options: { plugins: { legend: { position: 'bottom', labels: { filter: i => i.text.indexOf('80%') !== 0 } },
          tooltip: { callbacks: { label: c => c.dataset.label + ': ' + money(c.parsed.y) } } },
        scales: { y: { ticks: { callback: v => (v / 1000) + 'k' } }, x: { ticks: { maxRotation: 60 } } } }
    });

    $('#nextTitle').textContent = monthLabel(d.next_month) + ' by category';
    $('#fcCats').innerHTML = renderTable([{ k: 'category', label: 'Category' }, { k: 'forecast', label: 'Forecast', type: 'money' },
      { k: 'lo', label: 'Low (80%)', type: 'money' }, { k: 'hi', label: 'High (80%)', type: 'money' }], d.categories);
    $('#fcBoard').innerHTML = renderTable([
      { k: 'Model', label: 'Model', render: v => v === d.best ? '<strong>' + esc(v) + ' ✓</strong>' : esc(v) },
      { k: 'wMAPE %', label: 'wMAPE %', type: 'num', d: 1 }, { k: 'MAE / category (PKR)', label: 'MAE / cat', type: 'num' },
      { k: 'Total-spend error %', label: 'Total err %', type: 'num', d: 1 }, { k: 'Bias %', label: 'Bias %', type: 'num', d: 1 }], d.leaderboard);
  }));
})();
