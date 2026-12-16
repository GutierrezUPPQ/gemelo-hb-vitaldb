// Compara el motor JS con los pronósticos exactos calculados en Python (modelo v0.2) para 30 pacientes de validación.
const fs = require('fs');
const M = require('../motor_gemelo_hb.js');
M.cargar(JSON.parse(fs.readFileSync(__dirname + '/../parametros_gemelo_hb_v02.json', 'utf8')));
const R = JSON.parse(fs.readFileSync(__dirname + '/app_referencia.json', 'utf8'));
const max = { X: 0, media: 0, p8: 0, q: 0, estado: 0, ess: 0, banda: 0 };
let nObj = 0, t0 = Date.now();
for (const caso of R.casos) {
  const x = M.construirX(caso.entrada);
  for (const k of Object.keys(caso.X)) max.X = Math.max(max.X, Math.abs(x[k] - caso.X[k]) / Math.max(1, Math.abs(caso.X[k])));
  const obsAll = caso.obs_t.map((t, i) => ({ t, hb: caso.obs_y[i] }));
  for (const c of caso.cortes) {
    const obs = obsAll.filter(o => o.t <= c.t_corte);
    if (obs.length !== c.n) throw new Error('n distinto');
    const tg = c.objetivos.map(o => o.t);
    const m = M.mezcla(x, obs, tg);
    c.objetivos.forEach((o, g) => {
      const r = M.resumen(m, g, 8);
      max.media = Math.max(max.media, Math.abs(r.media - o.media));
      max.p8 = Math.max(max.p8, Math.abs(r.pMenor - o.p8));
      r.q.forEach((v, j) => { max.q = Math.max(max.q, Math.abs(v - o.q[j])); });
      nObj++;
    });
    const e = M.estado(x, m), re = c.estado;
    const pares = [[e.perdidaReal.media, re.perdida_real], [e.perdidaOcultaMlH.media, re.oculta_ml_h], [e.perdidaOcultaTotal.media, re.oculta_total],
                   [e.retencionCristaloide.media, re.fc], [e.semividaRecuperacionDias.media, re.semivida_rec_d]];
    for (const [a, b] of pares) max.estado = Math.max(max.estado, Math.abs(a - b) / Math.max(1, Math.abs(b)));
    max.ess = Math.max(max.ess, Math.abs(e.ess - re.ess) / re.ess);
  }
}
// bandas simuladas frente a cuantiles exactos (error de Monte Carlo)
const caso = R.casos[3], x = M.construirX(caso.entrada);
const obs = caso.obs_t.map((t, i) => ({ t, hb: caso.obs_y[i] })).filter(o => o.t <= caso.cortes[2].t_corte);
const tg = caso.cortes[2].objetivos.map(o => o.t), m = M.mezcla(x, obs, tg), Q = M.bandas(m, { simulaciones: 6000 });
caso.cortes[2].objetivos.forEach((o, g) => Q.forEach((qq, j) => { max.banda = Math.max(max.banda, Math.abs(qq[g] - o.q[j])); }));
console.log('objetivos comparados:', nObj, '| tiempo', Date.now() - t0, 'ms');
console.log('máx. diferencia relativa en covariables X:', max.X.toExponential(2));
console.log('máx. diferencia absoluta: media', max.media.toExponential(2), 'g/dL | P(Hb<8)', max.p8.toExponential(2),
            '| cuantiles exactos', max.q.toExponential(2), 'g/dL | estado (rel.)', max.estado.toExponential(2), '| ESS (rel.)', max.ess.toExponential(2));
console.log('bandas simuladas (6000) frente a cuantiles exactos: máx.', max.banda.toFixed(3), 'g/dL');
