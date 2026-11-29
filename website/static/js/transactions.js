(function () {
  'use strict';
  const { $, esc, money, pct, md, api, boot, busy, toast, errMsg, renderTable, badge, initTabs, debounce } = FS;
  let categories = [], page = 1, pages = 1;

  const confCell = v => v === null || v === undefined ? '–' : esc(pct(v, 0));
  const amtCell = v => '<span class="' + (v < 0 ? '' : 'up') + '">' + esc(money(v)) + '</span>';

  /* ---------- import ---------- */
  async function doImport() {
    const f = $('#file').files[0];
    if (!f) { toast('Choose a CSV file first.', 'err'); return; }
    const form = new FormData();
    form.append('file', f);
    form.append('positive_means_expense', $('#pos').checked ? 'true' : 'false');
    const out = $('#importResult');
    try {
      const r = await api('/import', { method: 'POST', form: form });
      let html = '<div class="notice n-good">Imported <strong>' + r.imported + '</strong> new transactions · ' + r.duplicates_skipped +
        ' duplicates skipped · ' + r.dropped + ' unreadable rows dropped · <strong>' + r.needs_review + '</strong> need your review.</div>';
      (r.warnings || []).forEach(w => { html += '<div class="notice n-warn">' + esc(w) + '</div>'; });
      html += '<details class="mb"><summary class="small"><strong>How the file was understood</strong></summary><p class="small muted">Columns: ' +
        esc(Object.keys(r.mapping).map(k => k + ' ← ' + r.mapping[k]).join(' · ')) + '<br>Date format: ' + esc(r.date_format) +
        '<br>Dropped rows: ' + esc(Object.keys(r.dropped_reasons).length ? Object.keys(r.dropped_reasons).map(k => k + ' (' + r.dropped_reasons[k] + ')').join(', ') : 'none') + '</p></details>';
      html += renderTable([{ k: 'date', label: 'Date', type: 'date' }, { k: 'description', label: 'Description' },
        { k: 'amount', label: 'Amount', type: 'num', render: amtCell }, { k: 'category', label: 'Category' },
        { k: 'confidence', label: 'Confidence', render: confCell },
        { k: 'needs_review', label: '', render: v => v ? badge('review', 'b-medium') : '' }], r.rows, 'Nothing new was imported.');
      out.innerHTML = '<div class="table-wrap">' + html + '</div>';
      loadReview(); loadTx(1);
    } catch (e) { out.innerHTML = '<div class="notice n-bad">' + esc(errMsg(e)) + '</div>'; }
  }

  /* ---------- review queue ---------- */
  async function loadReview() {
    const box = $('#reviewBox');
    const r = await api('/review');
    $('#reviewCount').textContent = r.total;
    if (!r.rows.length) { box.innerHTML = '<div class="notice n-good">Nothing to review - the AI is confident about every transaction. 🎉</div>'; return; }
    const opts = c => r.categories.map(x => '<option' + (x === c ? ' selected' : '') + '>' + esc(x) + '</option>').join('');
    const rows = r.rows.map(x => '<tr data-id="' + x.id + '"><td class="nowrap">' + esc(String(x.date).slice(0, 10)) + '</td><td>' + esc(x.description) +
      '</td><td class="num">' + amtCell(x.amount) + '</td><td><select class="rv-cat" aria-label="Category">' + opts(x.category) +
      '</select></td><td class="num">' + confCell(x.confidence) + '</td></tr>').join('');
    box.innerHTML = '<div class="table-wrap"><table class="data"><thead><tr><th>Date</th><th>Description</th><th class="num">Amount</th><th>Category</th><th class="num">Confidence</th></tr></thead><tbody>' +
      rows + '</tbody></table></div><p class="small muted mt">Saving confirms every row shown with the category you picked, then retrains the AI.</p>' +
      '<button class="btn btn-primary" id="saveReview" type="button">Save corrections &amp; retrain AI</button>';
    $('#saveReview').addEventListener('click', ev => busy(ev.currentTarget, async () => {
      const corrections = Array.from(box.querySelectorAll('tbody tr')).map(tr => ({ id: Number(tr.dataset.id), category: tr.querySelector('.rv-cat').value }));
      try { const res = await api('/review', { method: 'POST', json: { corrections: corrections } }); toast('Saved ' + res.updated + ' corrections - the AI has retrained.', 'ok'); await loadReview(); loadTx(page); }
      catch (e) { toast(errMsg(e), 'err'); }
    }));
  }

  /* ---------- all transactions ---------- */
  async function loadTx(p) {
    page = p || 1;
    const q = new URLSearchParams({ page: page, per_page: 25, category: $('#fcat').value, q: $('#fq').value.trim() });
    const r = await api('/transactions?' + q.toString());
    pages = r.pages;
    $('#txTable').innerHTML = renderTable([{ k: 'date', label: 'Date', type: 'date' }, { k: 'description', label: 'Description' },
      { k: 'amount', label: 'Amount', type: 'num', render: amtCell }, { k: 'category', label: 'Category' },
      { k: 'confidence', label: 'Conf.', render: confCell },
      { k: 'label_source', label: 'Label', render: v => badge(v === 'user' ? 'you' : v, v === 'user' ? 'b-ok' : v === 'model' ? 'b-medium' : 'b-gray') }],
      r.rows, 'No transactions match.');
    $('#pageInfo').textContent = 'Page ' + r.page + ' of ' + r.pages + ' · ' + r.total + ' transactions';
    $('#prev').disabled = page <= 1; $('#next').disabled = page >= pages;
  }

  /* ---------- try the AI ---------- */
  async function tryAI() {
    const out = $('#tresult');
    try {
      const r = await api('/predict', { method: 'POST', json: { description: $('#tdesc').value, amount: Number($('#tamt').value) || 0 } });
      const mx = Math.max.apply(null, r.explanation.map(x => x.influence).concat([0.0001]));
      out.innerHTML = '<div class="card" style="background:#f8fafc;box-shadow:none"><div style="font-size:1.4rem;font-weight:800">' + esc(r.category) +
        ' <span class="muted" style="font-size:1rem;font-weight:600">· ' + esc(pct(r.confidence, 0)) + ' confident</span></div>' +
        '<p class="small muted">Top 3: ' + esc(r.top3) + '</p>' +
        (r.needs_review ? '<div class="notice n-warn">Below the confidence threshold - this would go to your review queue.</div>' : '') +
        (r.from_memory ? '<div class="notice n-info">Answered from something you corrected earlier.</div>' : '') +
        (r.explanation.length ? '<h3>Why? (confidence lost if the word is removed)</h3>' + r.explanation.map(x =>
          '<div class="prog-row"><div class="top"><span><span class="kw">' + esc(x.word) + '</span></span><span class="muted">' + esc(pct(x.influence, 0)) + '</span></div><div class="bar"><i style="width:' +
          Math.max(2, 100 * Math.max(x.influence, 0) / mx).toFixed(0) + '%"></i></div></div>').join('') : '') + '</div>';
    } catch (e) { out.innerHTML = '<div class="notice n-bad">' + esc(errMsg(e)) + '</div>'; }
  }

  document.addEventListener('DOMContentLoaded', () => {
    initTabs(name => { if (name === 'review') loadReview().catch(() => {}); if (name === 'all') loadTx(1).catch(() => {}); });
    boot(async () => {
      const st = await api('/status');
      categories = st.categories;
      $('#fcat').innerHTML += categories.map(c => '<option>' + esc(c) + '</option>').join('');
      loadReview().catch(() => {});
      if (location.hash === '#all') await loadTx(1);
    });
    $('#importBtn').addEventListener('click', e => busy(e.currentTarget, doImport));
    $('#tbtn').addEventListener('click', e => busy(e.currentTarget, tryAI));
    $('#fcat').addEventListener('change', () => loadTx(1));
    $('#fq').addEventListener('input', debounce(() => loadTx(1), 300));
    $('#prev').addEventListener('click', () => loadTx(page - 1));
    $('#next').addEventListener('click', () => loadTx(page + 1));
  });
})();
