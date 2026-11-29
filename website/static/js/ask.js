(function () {
  'use strict';
  const { $, esc, md, api, boot, toast, errMsg, autoTable } = FS;

  function addMsg(role, html) {
    const box = $('#chat'), d = document.createElement('div');
    d.className = 'msg ' + role; d.innerHTML = html;
    box.appendChild(d); box.scrollTop = box.scrollHeight;
    return d;
  }
  async function ask(question) {
    question = (question || '').trim();
    if (!question) return;
    addMsg('user', esc(question));
    const wait = addMsg('bot', '<span class="typing"><span class="spinner"></span> Working it out…</span>');
    const btn = $('#askBtn'); btn.disabled = true;
    try {
      const llm = $('#llm');
      const r = await api('/ask', { method: 'POST', json: { question: question, use_llm: !!(llm && llm.checked) } });
      let html = md(r.text);
      if (r.phrased_by_ai) html += '<p class="small muted mt">Phrased by an AI model from the computed facts below.</p><p class="small">' + md(r.computed) + '</p>';
      wait.innerHTML = html + autoTable(r.table);
    } catch (e) {
      wait.innerHTML = '<span class="down">' + esc(errMsg(e)) + '</span>';
    } finally { btn.disabled = false; $('#chat').scrollTop = $('#chat').scrollHeight; }
  }

  document.addEventListener('DOMContentLoaded', () => {
    boot(async () => {
      const st = await api('/status');
      if (!st.has_data) throw { status: 409, data: { error: 'no_data' } };
      const ex = await api('/ask/examples');
      $('#examples').innerHTML = ex.examples.slice(0, 8).map(e => '<button type="button" class="chip">' + esc(e) + '</button>').join('');
      $('#examples').addEventListener('click', ev => { if (ev.target.classList.contains('chip')) ask(ev.target.textContent); });
    });
    $('#askform').addEventListener('submit', ev => {
      ev.preventDefault();
      const q = $('#q'); const v = q.value; q.value = ''; ask(v);
    });
  });
})();
