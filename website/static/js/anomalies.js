(function () {
  'use strict';
  const { $, esc, money, api, boot, chart, renderTable, kpi, levelBadge } = FS;

  const cols = [{ k: 'date', label: 'Date', type: 'date' }, { k: 'description', label: 'Description' },
    { k: 'amount', label: 'Amount', type: 'money', get: r => -r.amount }, { k: 'category', label: 'Category' },
    { k: 'anomaly_level', label: 'Level', render: levelBadge }, { k: 'anomaly_reason', label: 'Why it was flagged' }];

  document.addEventListener('DOMContentLoaded', () => boot(async () => {
    const d = await api('/anomalies');
    $('#anKpis').innerHTML = kpi('Flagged transactions', d.count, '', '') + kpi('High severity', d.high, '', d.high ? 'down' : 'up') + kpi('Value flagged', money(d.value), '', '');
    const toPt = p => ({ x: new Date(p.date).getTime(), y: Math.max(p.spend, 1), d: p });
    const normal = d.points.filter(p => !p.flagged).map(toPt), bad = d.points.filter(p => p.flagged).map(toPt);
    chart('chart-anom', {
      type: 'scatter',
      data: { datasets: [
        { label: 'Normal', data: normal, backgroundColor: 'rgba(15,118,110,.35)', pointRadius: 3 },
        { label: 'Flagged', data: bad, backgroundColor: '#dc2626', pointRadius: 6, pointStyle: 'triangle' }] },
      options: { plugins: { legend: { position: 'bottom' }, tooltip: { callbacks: { label: c => {
        const p = c.raw.d; return [p.description, money(p.spend) + ' · ' + p.date].concat(p.reason ? [p.reason] : []); } } } },
        scales: { y: { type: 'logarithmic', ticks: { callback: v => [10, 100, 1000, 10000, 100000].indexOf(v) >= 0 ? (v >= 1000 ? (v / 1000) + 'k' : v) : '' } },
          x: { type: 'linear', ticks: { maxTicksLimit: 9, callback: v => new Date(v).toISOString().slice(0, 7) } } } }
    });
    $('#anTop').innerHTML = renderTable(cols, d.top, 'No suspicious transactions found.');
    $('#anAll').innerHTML = renderTable(cols, d.all, 'No suspicious transactions found.');
  }));
})();
