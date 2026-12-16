// Ejemplo: pronóstico de la Hb a las 70 h para un paciente inventado.
const fs = require('fs');
const G = require('./motor_gemelo_hb.js');
G.cargar(JSON.parse(fs.readFileSync(__dirname + '/parametros_gemelo_hb_v02.json', 'utf8')));

const x = G.construirX({
  sexo: 'F', talla: 156, peso: 58, hb0: 11.6, ane_h: 6, sangrado: 1800,
  especialidad: 'General surgery', abordaje: 'Open',
  cristaloide: 4000, coloide: 500, gr: 2, pfc: 0, pcr72_mg_dL: 18
});
const obs = [{ t: -0.5, hb: 9.7 }, { t: 4, hb: 9.9 }, { t: 22, hb: 8.9 }, { t: 46, hb: 8.5 }];

const m = G.mezcla(x, obs, [70]);   // distribución predictiva de una nueva medición a las 70 h
const r = G.resumen(m, 0, 8);       // media, cuantiles (2,5 / 10 / 25 / 50 / 75 / 90 / 97,5 %) y P(Hb < 8)
const e = G.estado(x, m);           // estado latente del paciente

console.log('Mediana a las 70 h:', r.q[3].toFixed(2), 'g/dL');
console.log('Intervalo del 95 %:', r.q[0].toFixed(2), 'a', r.q[6].toFixed(2), 'g/dL');
console.log('P(Hb < 8): sin recalibrar', (100 * r.pMenor).toFixed(1), '%; recalibrada', (100 * G.recalibrar(r.pMenor)).toFixed(1), '%');
console.log('Pérdida intraoperatoria estimada:', Math.round(e.perdidaReal.mediana), 'mL; tamaño muestral efectivo:', Math.round(e.ess));
