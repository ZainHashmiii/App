(function () {
  'use strict';
  const { $, esc, api, boot, busy, toast, errMsg, num } = FS;

  async function load() {
    const [st, m] = await Promise.all([api('/status'), api('/model')]);
    const lc = m.label_counts || {}, keys = Object.keys(lc);
    $('#labels').innerHTML = st.has_data
      ? '<p><strong>' + num(st.n) + '</strong> transactions through ' + esc(st.as_of) + '.</p>' + (keys.length ? '<p class="small muted">Label sources: ' + keys.map(k => esc(k === 'user' ? 'verified by you' : k === 'demo' ? 'built-in demo labels' : 'predicted by the AI') + ' (' + lc[k] + ')').join(' · ') + '</p>' : '')
      : '<p class="muted">No transactions yet.</p>';
    $('#modelNote').innerHTML = 'Current model: <strong>' + esc(m.model_name) + '</strong> · corrections remembered: <strong>' + m.memory_size + '</strong>.';
  }
  document.addEventListener('DOMContentLoaded', () => {
    boot(load);
    $('#retrain').addEventListener('click', e => busy(e.currentTarget, async () => {
      try { await api('/retrain', { method: 'POST', json: {} }); toast('Model retrained.', 'ok'); load(); } catch (err) { toast(errMsg(err), 'err'); }
    }));
    $('#retrainFull').addEventListener('click', e => busy(e.currentTarget, async () => {
      try { await api('/retrain', { method: 'POST', json: { full: true } }); toast('Models compared and the best one retrained.', 'ok'); load(); } catch (err) { toast(errMsg(err), 'err'); }
    }));
    $('#clear').addEventListener('click', async () => {
      if (!confirm('Delete ALL of your transactions, budgets and goals? This cannot be undone.')) return;
      try { await api('/data/clear', { method: 'POST', json: {} }); toast('All your data was deleted.', 'ok'); load(); } catch (err) { toast(errMsg(err), 'err'); }
    });
  });
})();
