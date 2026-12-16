const D = window.REPORT_DATA;
const REF_K = D.refK, FIT_K = D.k;

function logScale(min, max, padL, padR, w, v){
  return padL + (Math.log(v) - Math.log(min)) / (Math.log(max) - Math.log(min)) * (w - padL - padR);
}

function setupCanvas(canvas){
  const rect = canvas.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(300, Math.round(rect.width * dpr));
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w: rect.width, h: rect.height };
}

const CLASS_COLOR = {broad:'#2f9070', medium:'#b8741f', narrow:'#39649e'};
function arClass(ar){ return ar < 2 ? 'broad' : (ar < 4 ? 'medium' : 'narrow'); }

/* ================= Chart 1: k vs aspect ratio ================= */
(function(){
  const canvas = document.getElementById('c1');
  const tip = document.getElementById('tt1');
  let pts = [];
  let hoverIdx = -1;
  const padL = 58, padR = 22, padT = 22, padB = 46;
  const yMin = 0, yMax = 1, xMin = 1, xMax = 40;

  function visible(c){ return document.getElementById('flt-' + c).checked; }

  function draw(){
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '12px -apple-system, "Microsoft YaHei", sans-serif';

    // grid & axes
    ctx.strokeStyle = '#e1ece4'; ctx.lineWidth = 1;
    for (let y = 0; y <= 1.0001; y += 0.2){
      const yp = padT + (1 - (y - yMin) / (yMax - yMin)) * (h - padT - padB);
      ctx.beginPath(); ctx.moveTo(padL, yp); ctx.lineTo(w - padR, yp); ctx.stroke();
      ctx.fillStyle = '#6a7c72'; ctx.textAlign = 'right'; ctx.fillText(y.toFixed(1), padL - 8, yp + 4);
    }
    const xticks = [1, 2, 5, 10, 20, 40];
    xticks.forEach(t => {
      const xp = logScale(xMin, xMax, padL, padR, w, t);
      ctx.beginPath(); ctx.moveTo(xp, padT); ctx.lineTo(xp, h - padB); ctx.stroke();
      ctx.fillStyle = '#6a7c72'; ctx.textAlign = 'center'; ctx.fillText(String(t), xp, h - padB + 18);
    });
    ctx.fillStyle = '#4f6358'; ctx.textAlign = 'center';
    ctx.fillText('长宽比 AR = L / W（对数刻度）', padL + (w - padL - padR) / 2, h - 8);
    ctx.save(); ctx.translate(16, padT + (h - padT - padB) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText('k = A / (L · W)', 0, 0); ctx.restore();

    // reference lines
    const yRef = padT + (1 - REF_K) * (h - padT - padB);
    ctx.setLineDash([7, 5]); ctx.strokeStyle = '#b54a45'; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(padL, yRef); ctx.lineTo(w - padR, yRef); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#b54a45'; ctx.textAlign = 'right'; ctx.font = '11.5px sans-serif';
    ctx.fillText('经典 k = 0.75', w - padR - 6, yRef - 6);

    const yFit = padT + (1 - FIT_K) * (h - padT - padB);
    ctx.strokeStyle = '#1f6f54'; ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(padL, yFit); ctx.lineTo(w - padR, yFit); ctx.stroke();
    ctx.fillStyle = '#1f6f54'; ctx.textAlign = 'right';
    ctx.fillText('拟合 k = ' + FIT_K.toFixed(3), w - padR - 6, yFit + 15);

    // points
    pts.forEach((p, i) => {
      if (!visible(p.c)) return;
      const xp = logScale(xMin, xMax, padL, padR, w, Math.min(Math.max(p.ar, xMin), xMax));
      const yp = padT + (1 - Math.min(Math.max(p.k, yMin), yMax)) * (h - padT - padB);
      ctx.beginPath();
      ctx.arc(xp, yp, i === hoverIdx ? 5.5 : 2.6, 0, Math.PI * 2);
      ctx.fillStyle = CLASS_COLOR[p.c];
      ctx.globalAlpha = i === hoverIdx ? 1 : 0.55;
      ctx.fill(); ctx.globalAlpha = 1;
      if (i === hoverIdx){
        ctx.strokeStyle = '#102b22'; ctx.lineWidth = 1.5; ctx.stroke();
      }
    });
  }

  function findNearest(x, y){
    const rect = canvas.getBoundingClientRect();
    const w = rect.width, h = rect.height;
    const padL = 58, padR = 22, padT = 22, padB = 46;
    let best = -1, bd = 14 * 14;
    pts.forEach((p, i) => {
      if (!visible(p.c)) return;
      const xp = logScale(xMin, xMax, padL, padR, w, Math.min(Math.max(p.ar, xMin), xMax));
      const yp = padT + (1 - Math.min(Math.max(p.k, yMin), yMax)) * (h - padT - padB);
      const d = (xp - x) ** 2 + (yp - y) ** 2;
      if (d < bd){ bd = d; best = i; }
    });
    return best;
  }

  canvas.addEventListener('mousemove', e => {
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const idx = findNearest(x, y);
    if (idx !== hoverIdx){ hoverIdx = idx; draw(); }
    if (idx >= 0){
      const p = pts[idx];
      tip.innerHTML = `<b>AR</b> ${p.ar.toFixed(2)}　<b>k</b> ${p.k.toFixed(3)}<br><b>A</b> ${Math.round(p.a).toLocaleString()} px²　<b>L</b> ${p.l.toFixed(1)} px　<b>W</b> ${p.w.toFixed(1)} px`;
      const wrap = document.getElementById('wrap1');
      let tx = e.clientX - wrap.getBoundingClientRect().left + 14;
      let ty = y - 10;
      if (tx + 220 > rect.width) tx = tx - 240;
      tip.style.transform = `translate(${Math.max(4, tx)}px, ${Math.max(0, ty)}px)`;
      tip.style.opacity = 1;
    } else { tip.style.opacity = 0; }
  });
  canvas.addEventListener('mouseleave', () => { hoverIdx = -1; tip.style.opacity = 0; draw(); });

  ['flt-broad','flt-medium','flt-narrow'].forEach(id => {
    document.getElementById(id).addEventListener('change', draw);
  });

  window.__initChart1 = function(){
    pts = D.points.map(r => ({ar: r[0], k: r[1], a: r[2], l: r[4], w: r[5], c: arClass(r[0])}));
    draw();
  };
  window.__resizeChart1 = draw;
})();

/* ================= Chart 2: predicted vs actual ================= */
(function(){
  const canvas = document.getElementById('c2');
  const tip = document.getElementById('tt2');
  const MODEL_COL = {
    'fixed_k_0.75': 6, fitted_k: 7, power_law: 8,
    shape_class_k: 9, random_forest: 10, gradient_boosting: 11
  };
  let model = 'fitted_k';
  let hoverIdx = -1;
  const padL = 62, padR = 24, padT = 22, padB = 48;
  const minV = 1000, maxV = 600000;

  function draw(){
    const { ctx, w, h } = setupCanvas(canvas);
    ctx.clearRect(0, 0, w, h);
    ctx.font = '12px -apple-system, "Microsoft YaHei", sans-serif';
    const col = MODEL_COL[model];

    // grid
    ctx.strokeStyle = '#e1ece4'; ctx.lineWidth = 1;
    const ticks = [1000, 3000, 10000, 30000, 100000, 300000];
    ticks.forEach(t => {
      const xp = logScale(minV, maxV, padL, padR, w, t);
      const yp = padT + (1 - (Math.log(t) - Math.log(minV)) / (Math.log(maxV) - Math.log(minV))) * (h - padT - padB);
      ctx.beginPath(); ctx.moveTo(xp, padT); ctx.lineTo(xp, h - padB); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(padL, yp); ctx.lineTo(w - padR, yp); ctx.stroke();
      const label = t >= 100000 ? (t / 1000) + 'k' : (t >= 1000 ? (t / 1000) + 'k' : t);
      ctx.fillStyle = '#6a7c72'; ctx.textAlign = 'center';
      ctx.fillText(label, xp, h - padB + 17);
      ctx.textAlign = 'right';
      ctx.fillText(label, padL - 8, yp + 4);
    });
    ctx.fillStyle = '#4f6358'; ctx.textAlign = 'center';
    ctx.fillText('真实面积 A（px²，对数刻度）', padL + (w - padL - padR) / 2, h - 8);
    ctx.save(); ctx.translate(16, padT + (h - padT - padB) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText('预测面积（px²，对数刻度）', 0, 0); ctx.restore();

    // y = x line
    ctx.strokeStyle = '#9bb3a5'; ctx.lineWidth = 1.4; ctx.setLineDash([6, 5]);
    ctx.beginPath();
    ctx.moveTo(logScale(minV, maxV, padL, padR, w, minV), padT + (h - padT - padB));
    ctx.lineTo(logScale(minV, maxV, padL, padR, w, maxV), padT);
    ctx.stroke(); ctx.setLineDash([]);

    // points
    D.points.forEach((r, i) => {
      const a = r[2], p = Math.max(r[col], 1);
      const xp = logScale(minV, maxV, padL, padR, w, Math.min(Math.max(a, minV), maxV));
      const yp = padT + (1 - (Math.log(Math.min(Math.max(p, minV), maxV)) - Math.log(minV)) / (Math.log(maxV) - Math.log(minV))) * (h - padT - padB);
      const ok = Math.abs(p - a) / a <= 0.2;
      ctx.beginPath();
      ctx.arc(xp, yp, i === hoverIdx ? 5.5 : 2.4, 0, Math.PI * 2);
      ctx.fillStyle = ok ? '#2f9070' : '#d29a45';
      ctx.globalAlpha = i === hoverIdx ? 1 : 0.55;
      ctx.fill(); ctx.globalAlpha = 1;
      if (i === hoverIdx){ ctx.strokeStyle = '#102b22'; ctx.lineWidth = 1.5; ctx.stroke(); }
    });
  }

  function findNearest(x, y){
    const rect = canvas.getBoundingClientRect();
    const w = rect.width, h = rect.height;
    const padL = 62, padR = 24, padT = 22, padB = 48;
    const col = MODEL_COL[model];
    let best = -1, bd = 14 * 14;
    D.points.forEach((r, i) => {
      const a = r[2], p = Math.max(r[col], 1);
      const xp = logScale(minV, maxV, padL, padR, w, Math.min(Math.max(a, minV), maxV));
      const yp = padT + (1 - (Math.log(Math.min(Math.max(p, minV), maxV)) - Math.log(minV)) / (Math.log(maxV) - Math.log(minV))) * (h - padT - padB);
      const d = (xp - x) ** 2 + (yp - y) ** 2;
      if (d < bd){ bd = d; best = i; }
    });
    return best;
  }

  function updateMetrics(){
    const m = D.comp[model.replace('.', '_')];
    document.getElementById('model-metrics').innerHTML =
      `<span class="chip">R²<b>${m.r2.toFixed(3)}</b></span>` +
      `<span class="chip">MdAPE<b>${m.mdape.toFixed(1)}%</b></span>` +
      `<span class="chip">MAPE<b>${m.mape.toFixed(1)}%</b></span>` +
      `<span class="chip">±20% 命中率<b>${m.within20.toFixed(1)}%</b></span>` +
      `<span class="chip">偏差<b>${(m.bias >= 0 ? '+' : '') + m.bias.toFixed(1)}%</b></span>`;
  }

  document.querySelectorAll('#model-btns .btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#model-btns .btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      model = btn.dataset.model;
      hoverIdx = -1; tip.style.opacity = 0;
      updateMetrics(); draw();
    });
  });

  canvas.addEventListener('mousemove', e => {
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left, y = e.clientY - rect.top;
    const idx = findNearest(x, y);
    if (idx !== hoverIdx){ hoverIdx = idx; draw(); }
    if (idx >= 0){
      const r = D.points[idx];
      const a = r[2], p = r[MODEL_COL[model]];
      const pe = (p - a) / a * 100;
      tip.innerHTML = `<b>真实</b> ${Math.round(a).toLocaleString()} px²　<b>预测</b> ${Math.round(p).toLocaleString()} px²<br><b>相对误差</b> ${(pe >= 0 ? '+' : '') + pe.toFixed(1)}%　<b>AR</b> ${r[0].toFixed(2)}<br><b>L</b> ${r[4].toFixed(1)}　<b>W</b> ${r[5].toFixed(1)} px`;
      const wrap = document.getElementById('wrap2');
      let tx = x + 14, ty = y - 10;
      if (tx + 240 > rect.width) tx = tx - 260;
      tip.style.transform = `translate(${Math.max(4, tx)}px, ${Math.max(0, ty)}px)`;
      tip.style.opacity = 1;
    } else { tip.style.opacity = 0; }
  });
  canvas.addEventListener('mouseleave', () => { hoverIdx = -1; tip.style.opacity = 0; draw(); });

  window.__initChart2 = function(){ updateMetrics(); draw(); };
  window.__resizeChart2 = draw;
})();

function initAll(){
  window.__initChart1();
  window.__initChart2();
}
let resizeTimer = null;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { window.__resizeChart1(); window.__resizeChart2(); }, 150);
});
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', initAll);
else initAll();
