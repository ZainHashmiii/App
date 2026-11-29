(function () {
  'use strict';
  const { $, esc, pct, num, api, boot, busy, errMsg, chart, renderTable, metric } = FS;

  function heat(labels, m) {
    const mx = Math.max.apply(null, [1].concat([].concat.apply([], m)));
    const ab = l => l.replace(/[^A-Za-z]/g, '').slice(0, 4);
    let h = '<table class="heat"><thead><tr><th></th>' + labels.map(l => '<th title="' + esc(l) + '">' + esc(ab(l)) + '</th>').join('') + '</tr></thead><tbody>';
    m.forEach((row, i) => {
      h += '<tr><th class="row-h" title="' + esc(labels[i]) + '">' + esc(labels[i]) + '</th>' + row.map((v, j) =>
        '<td title="Actual ' + esc(labels[i]) + ' → predicted ' + esc(labels[j]) + '" style="background:rgba(15,118,110,' + (v ? (0.12 + 0.88 * v / mx).toFixed(2) : 0) + ');color:' + (v / mx > .5 ? '#fff' : '#18232f') + '">' + (v || '') + '</td>').join('') + '</tr>';
    });
    return h + '</tbody></table><p class="small muted">Rows = actual category, columns = predicted. A bright diagonal is good.</p>';
  }

  async function explain() {
    const out = $('#xres');
    try {
      const r = await api('/predict', { method: 'POST', json: { description: $('#xdesc').value, amount: Number($('#xamt').value) || 0 } });
      const mx = Math.max.apply(null, r.explanation.map(x => x.influence).concat([0.0001]));
      out.innerHTML = '<p>Predicted <strong>' + esc(r.category) + '</strong> with <strong>' + esc(pct(r.confidence)) + '</strong> confidence.</p>' +
        r.explanation.map(x => '<div class="prog-row"><div class="top"><span class="kw">' + esc(x.word) + '</span><span class="muted">' + esc(pct(x.influence)) +
          '</span></div><div class="bar"><i style="width:' + Math.max(2, 100 * Math.max(x.influence, 0) / mx).toFixed(0) + '%"></i></div></div>').join('');
    } catch (e) { out.innerHTML = '<div class="notice n-bad">' + esc(errMsg(e)) + '</div>'; }
  }

  document.addEventListener('DOMContentLoaded', () => {
    $('#xbtn').addEventListener('click', e => busy(e.currentTarget, explain));
    boot(async () => {
      const d = await api('/model');
      $('#mCompare').innerHTML = d.comparison.length ? renderTable([{ k: 'Model', label: 'Model' }, { k: 'Accuracy', label: 'Accuracy', type: 'pct', d: 1 },
        { k: 'Macro F1', label: 'Macro F1', type: 'num', d: 3 }, { k: 'Weighted F1', label: 'Weighted F1', type: 'num', d: 3 }, { k: 'CV time (s)', label: 'CV time (s)', type: 'num', d: 2 }], d.comparison)
        : '<p class="muted small">Model comparison runs when you choose "Retrain & re-select best model" in Settings.</p>';
      $('#mSelected').innerHTML = 'Selected model: <strong>' + esc(d.model_name) + '</strong> (highest macro-F1). Your corrections remembered: <strong>' + d.memory_size + '</strong>.';
      const h = d.holdout || {};
      $('#mHold').innerHTML = metric('Accuracy', pct(h.accuracy, 1)) + metric('Macro F1', num(h.macro_f1, 3)) + metric('Auto-accepted', pct(h.auto_accept_coverage, 1)) + metric('Accuracy when auto-accepted', pct(h.auto_accept_accuracy, 1));
      $('#mHoldNote').textContent = 'Predictions with at least ' + Math.round(d.review_threshold * 100) + '% confidence are auto-accepted; the rest go to your review queue. Calibration error (ECE): ' + num(h.ece, 3) + ' (0 = confidence is perfectly honest).';
      $('#mHeat').innerHTML = d.confusion.length ? heat(d.labels, d.confusion) : '<p class="muted small">Not available yet.</p>';
      $('#mReport').innerHTML = renderTable([{ k: 'category', label: 'Category' }, { k: 'precision', label: 'Precision', type: 'num', d: 3 }, { k: 'recall', label: 'Recall', type: 'num', d: 3 },
        { k: 'f1-score', label: 'F1', type: 'num', d: 3 }, { k: 'support', label: 'Support', type: 'num' }], d.report);
      const s = d.stress;
      if (s && s.accuracy !== undefined) {
        $('#mStress').innerHTML = metric('Accuracy on unseen merchants', pct(s.accuracy, 1)) + metric('Auto-accepted', pct(s.auto_accept_coverage, 1)) +
          metric('Accuracy when auto-accepted', pct(s.auto_accept_accuracy, 1)) + metric('Sent to review', pct(s.review_queue_rate, 1));
        const cal = s.calibration || [];
        chart('chart-cal', { type: 'line', data: { datasets: [
          { label: 'Perfect calibration', data: [{ x: 0, y: 0 }, { x: 1, y: 1 }], borderColor: '#94a3b8', borderDash: [6, 4], pointRadius: 0 },
          { label: 'Model', data: cal.map(c => ({ x: c['mean confidence'], y: c['actual accuracy'] })), borderColor: '#e76f51', backgroundColor: '#e76f51', pointRadius: 5 }] },
          options: { plugins: { legend: { position: 'bottom' } }, scales: { x: { type: 'linear', min: 0, max: 1, title: { display: true, text: 'Stated confidence' } }, y: { min: 0, max: 1, title: { display: true, text: 'Actual accuracy' } } } } });
        $('#mEce').textContent = 'Expected calibration error on unseen merchants: ' + num(s.ece, 3) + '. Stress-test figures come from the built-in training set.';
      } else { $('#mStress').innerHTML = '<p class="muted small">Not available yet.</p>'; }
    });
  });
})();
