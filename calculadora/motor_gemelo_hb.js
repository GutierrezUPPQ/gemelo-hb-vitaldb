/*!
 * Gemelo digital de la hemoglobina perioperatoria · motor v0.2
 *
 * Reproduce el modelo semimecanístico y la actualización bayesiana secuencial del manuscrito
 * «Gemelo digital de la hemoglobina perioperatoria con actualización bayesiana secuencial:
 * desarrollo y validación en una base de datos quirúrgica abierta» (parámetros estimados en la
 * cohorte de desarrollo de VitalDB). Uso en investigación: no está validado para decisiones clínicas.
 *
 * Unidades: volúmenes en mL, masas de Hb en g, Hb en g/dL; tiempo en horas desde el término de la
 * anestesia (negativo durante ella). PCR en mg/dL (unidad de VitalDB).
 *
 * Funciona en el navegador (window.GemeloHb) y en Node (require). Sin dependencias.
 */
(function (raiz, fabrica) {
  if (typeof module === 'object' && module.exports) module.exports = fabrica();
  else raiz.GemeloHb = fabrica();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  var CUANTILES = [0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975];
  var P = null, Z = null, K = 0, T = null, E = null;

  function sig(x) { return 1 / (1 + Math.exp(-x)); }

  function b64aFloat64(b64) {
    var bin = typeof atob === 'function' ? atob(b64) : Buffer.from(b64, 'base64').toString('binary');
    var n = bin.length, u8 = new Uint8Array(n);
    for (var i = 0; i < n; i++) u8[i] = bin.charCodeAt(i);
    var dv = new DataView(u8.buffer), out = new Float64Array(n / 8);
    for (var j = 0; j < out.length; j++) out[j] = dv.getFloat64(8 * j, true);
    return out;
  }

  /** Carga los parámetros (objeto del archivo parametros_gemelo_hb_v02.json). */
  function cargar(parametros) {
    P = parametros; K = P.K;
    Z = b64aFloat64(P.Z_f64_b64);
    if (Z.length !== 4 * K) throw new Error('Puntos de Sobol incompletos');
    T = {};
    P.nombres.forEach(function (n, i) { T[n] = P.theta[i]; });
    E = {
      omL: Math.exp(T.log_omL), omLm: Math.exp(T.log_omLm), a0: Math.exp(T.log_a0), omfc: Math.exp(T.log_omfc),
      fk: sig(T.logit_fk), hu: Math.exp(T.log_hu), ke: Math.exp(T.log_ke), kr: Math.exp(T.log_kr),
      omR: Math.exp(T.log_omR), tau: Math.exp(T.log_tau), omp: Math.exp(T.log_omp),
      sn: Math.exp(T.log_sigma), sd: Math.exp(T.log_sd), ell: Math.exp(T.log_ell)
    };
    return { version: P.version, K: K, fuente: P.fuente };
  }

  /** Volumen sanguíneo (mL) por las ecuaciones de Nadler. sexo: 'M' (hombre) o 'F' (mujer). */
  function volumenNadler(sexo, tallaCm, pesoKg) {
    var h = tallaCm / 100;
    return (sexo === 'M' ? 0.3669 * h * h * h + 0.03219 * pesoKg + 0.6041
                         : 0.3561 * h * h * h + 0.03308 * pesoKg + 0.1833) * 1000;
  }

  /** Centro del sangrado no anotado: mediana de especialidad y abordaje en desarrollo (si no, del abordaje; si no, global). */
  function centroSangrado(especialidad, abordaje) {
    var c = P.ebl_centro, k = especialidad + '|' + abordaje;
    if (Object.prototype.hasOwnProperty.call(c.dep_abordaje, k)) return c.dep_abordaje[k];
    if (Object.prototype.hasOwnProperty.call(c.abordaje, abordaje)) return c.abordaje[abordaje];
    return c.total;
  }

  function finito(v) { return v !== null && v !== undefined && v !== '' && isFinite(v); }

  /**
   * Covariables del paciente al terminar la anestesia.
   * e = {sexo, talla (cm), peso (kg), hb0 (g/dL), ane_h (h), cristaloide (mL), coloide (mL), gr (U), pfc (U),
   *      sangrado (mL o null si no está anotado), especialidad, abordaje, pcr72_mg_dL (o null)}
   */
  function construirX(e) {
    var bv0 = volumenNadler(e.sexo, +e.talla, +e.peso);
    var miss = finito(e.sangrado) ? 0 : 1;
    var lcrp = finito(e.pcr72_mg_dL) ? Math.log(Math.max(+e.pcr72_mg_dL, 0.05)) - Math.log(P.crp_med_mg_dL) : 0;
    return {
      bv0: bv0, hb0: +e.hb0, D: +e.ane_h, C: +e.cristaloide || 0, K: +e.coloide || 0, rbc: +e.gr || 0, ffp: +e.pfc || 0,
      ebl: miss ? centroSangrado(e.especialidad, e.abordaje) : +e.sangrado, miss: miss, lcrp: lcrp
    };
  }

  /** Efectos individuales de cada punto k: pérdida intraoperatoria, pérdida postoperatoria aparente, retención de cristaloide y recuperación. */
  function efectos(x, k) {
    var z0 = Z[4 * k], z1 = Z[4 * k + 1], z2 = Z[4 * k + 2], z3 = Z[4 * k + 3];
    var omL = x.miss > 0 ? E.omLm : E.omL;
    return {
      Lt: (x.ebl + E.a0) * Math.exp(T.muL + omL * z0),
      R: Math.exp(T.muR + E.omR * z1),
      fc: sig(T.logit_fc + E.omfc * z2),
      kp: Math.exp(T.mu_p + T.beta_crp * x.lcrp + E.omp * z3)
    };
  }

  /** Hb del modelo semimecanístico (g/dL) para los K puntos y los tiempos ts: arreglo K × G (fila k). */
  function predecir(x, ts) {
    var G = ts.length, out = new Float64Array(K * G);
    var M0 = x.hb0 * x.bv0 / 100, huR = E.hu * x.rbc;
    var fijo = E.fk * x.K + P.V_U * x.rbc + P.V_FFP * x.ffp;
    for (var k = 0; k < K; k++) {
      var f = efectos(x, k);
      var Ex = Math.max(f.fc * x.C + fijo - f.Lt, -0.35 * x.bv0);
      var Mend = M0 * Math.exp(-f.Lt / x.bv0) + huR;
      var kk = Ex > 0 ? E.ke : E.kr;
      for (var g = 0; g < G; g++) {
        var t = ts[g], hb;
        if (t > 0) {
          var BVpo = x.bv0 + Ex * Math.exp(-kk * t);
          var Lp = f.R * E.tau * (1 - Math.exp(-t / E.tau));
          var Mp = Mend * Math.exp(-Lp / x.bv0);
          var rec = Math.exp(-f.kp * Math.max(t - P.LAG, 0) / 24);
          hb = 100 * (M0 - (M0 - Mp) * rec) / BVpo;
        } else {
          var fr = Math.min(Math.max((t + x.D) / x.D, 0), 1);
          hb = 100 * (M0 * Math.exp(-fr * f.Lt / x.bv0) + fr * huR) / (x.bv0 + fr * Ex);
        }
        out[k * G + g] = hb;
      }
    }
    return out;
  }

  function cholesky(A, n) {
    var L = new Float64Array(n * n);
    for (var i = 0; i < n; i++) {
      for (var j = 0; j <= i; j++) {
        var s = A[i * n + j];
        for (var m = 0; m < j; m++) s -= L[i * n + m] * L[j * n + m];
        if (i === j) {
          if (s <= 0) throw new Error('Matriz de covarianza no definida positiva');
          L[i * n + i] = Math.sqrt(s);
        } else L[i * n + j] = s / L[j * n + j];
      }
    }
    return L;
  }

  function cholResolver(L, n, b) {
    var y = new Float64Array(n), x = new Float64Array(n), i, m, s;
    for (i = 0; i < n; i++) { s = b[i]; for (m = 0; m < i; m++) s -= L[i * n + m] * y[m]; y[i] = s / L[i * n + i]; }
    for (i = n - 1; i >= 0; i--) { s = y[i]; for (m = i + 1; m < n; m++) s -= L[m * n + i] * x[m]; x[i] = s / L[i * n + i]; }
    return x;
  }

  /**
   * Distribución predictiva de una nueva medición de Hb en cada tiempo de tg, condicionada a las mediciones obs
   * (arreglo de {t, hb}). Es una mezcla de K distribuciones t de Student: pesos W, centros C y escalas S (K × G),
   * con gl grados de libertad. Equivale a pronostico.trayectoria del código de análisis.
   */
  function mezcla(x, obs, tg) {
    var n = obs.length, G = tg.length, nu = P.NU, i, j, g, k;
    var tt = new Float64Array(n + G);
    for (i = 0; i < n; i++) tt[i] = obs[i].t;
    for (g = 0; g < G; g++) tt[n + g] = tg[g];
    var mu = predecir(x, tt), J = n + G;
    var sd2 = E.sd * E.sd, sn2 = E.sn * E.sn, Sgg = sd2 + sn2;
    var W = new Float64Array(K), C = new Float64Array(K * G), S = new Float64Array(K * G);
    if (n === 0) {
      var s0 = Math.sqrt(Sgg);
      for (k = 0; k < K; k++) { W[k] = 1 / K; for (g = 0; g < G; g++) { C[k * G + g] = mu[k * J + g]; S[k * G + g] = s0; } }
      return { W: W, C: C, S: S, G: G, gl: nu, n: 0, ess: K };
    }
    var Soo = new Float64Array(n * n);
    for (i = 0; i < n; i++) for (j = 0; j < n; j++)
      Soo[i * n + j] = sd2 * Math.exp(-Math.abs(obs[i].t - obs[j].t) / E.ell) + (i === j ? sn2 : 0);
    var L = cholesky(Soo, n);
    var A = new Float64Array(n * G), base = new Float64Array(G);
    for (g = 0; g < G; g++) {
      var col = new Float64Array(n);
      for (i = 0; i < n; i++) col[i] = sd2 * Math.exp(-Math.abs(obs[i].t - tg[g]) / E.ell);
      var a = cholResolver(L, n, col), b = Sgg;
      for (i = 0; i < n; i++) { A[i * G + g] = a[i]; b -= col[i] * a[i]; }
      base[g] = b;
    }
    var lw = new Float64Array(K), lmax = -Infinity, r = new Float64Array(n);
    for (k = 0; k < K; k++) {
      for (i = 0; i < n; i++) r[i] = obs[i].hb - mu[k * J + i];
      var al = cholResolver(L, n, r), q = 0;
      for (i = 0; i < n; i++) q += r[i] * al[i];
      var fac = (nu + q) / (nu + n);
      for (g = 0; g < G; g++) {
        var c = mu[k * J + n + g];
        for (i = 0; i < n; i++) c += r[i] * A[i * G + g];
        C[k * G + g] = c;
        S[k * G + g] = Math.sqrt(fac * base[g]);
      }
      lw[k] = -((nu + n) / 2) * Math.log1p(q / nu);
      if (lw[k] > lmax) lmax = lw[k];
    }
    var suma = 0, s2 = 0;
    for (k = 0; k < K; k++) { W[k] = Math.exp(lw[k] - lmax); suma += W[k]; }
    for (k = 0; k < K; k++) { W[k] /= suma; s2 += W[k] * W[k]; }
    return { W: W, C: C, S: S, G: G, gl: nu + n, n: n, ess: 1 / s2 };
  }

  /* ----------------------------------------------------------- t de Student */
  function lgamma(z) {
    var c = [676.5203681218851, -1259.1392167224028, 771.32342877765313, -176.61503916999185,
             12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];
    if (z < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * z))) - lgamma(1 - z);
    z -= 1;
    var a = 0.99999999999980993, t = z + 7.5;
    for (var i = 0; i < 8; i++) a += c[i] / (z + i + 1);
    return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(a);
  }

  function betaRegularizada(x, a, b) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    var bt = Math.exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * Math.log(x) + b * Math.log(1 - x));
    if (x < (a + 1) / (a + b + 2)) return bt * fraccionBeta(x, a, b) / a;
    return 1 - bt * fraccionBeta(1 - x, b, a) / b;
  }

  function fraccionBeta(x, a, b) {
    var qab = a + b, qap = a + 1, qam = a - 1, c = 1, d = 1 - qab * x / qap;
    if (Math.abs(d) < 1e-300) d = 1e-300;
    d = 1 / d; var h = d;
    for (var m = 1; m <= 300; m++) {
      var m2 = 2 * m, aa = m * (b - m) * x / ((qam + m2) * (a + m2));
      d = 1 + aa * d; if (Math.abs(d) < 1e-300) d = 1e-300; c = 1 + aa / c; if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d; h *= d * c;
      aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
      d = 1 + aa * d; if (Math.abs(d) < 1e-300) d = 1e-300; c = 1 + aa / c; if (Math.abs(c) < 1e-300) c = 1e-300;
      d = 1 / d; var del = d * c; h *= del;
      if (Math.abs(del - 1) < 1e-15) break;
    }
    return h;
  }

  /** Función de distribución de la t de Student con gl grados de libertad (forma cerrada si gl es entero). */
  function tFDA(t, gl) {
    if (gl === Math.round(gl) && gl >= 1 && gl <= 400) {
      var x = t / Math.sqrt(gl), c2 = 1 / (1 + x * x), s = x * Math.sqrt(c2), A, term, suma, j;
      if (gl % 2 === 0) {
        term = 1; suma = 1;
        for (j = 1; j <= (gl - 2) / 2; j++) { term *= (2 * j - 1) / (2 * j) * c2; suma += term; }
        A = s * suma;
      } else {
        suma = 0;
        if (gl > 1) { var c = Math.sqrt(c2); term = c; suma = c; for (j = 1; j <= (gl - 3) / 2; j++) { term *= (2 * j) / (2 * j + 1) * c2; suma += term; } }
        A = (2 / Math.PI) * (Math.atan(x) + s * suma);
      }
      return 0.5 + 0.5 * A;
    }
    var ib = betaRegularizada(gl / (gl + t * t), gl / 2, 0.5);
    return t > 0 ? 1 - 0.5 * ib : 0.5 * ib;
  }

  function tLogConst(gl) { return lgamma((gl + 1) / 2) - lgamma(gl / 2) - 0.5 * Math.log(gl * Math.PI); }

  /* ----------------------------------------------------------- resúmenes de la mezcla */
  function componentes(m, tol) {
    // índices ordenados por peso, sin la cola cuya masa total es < tol
    var idx = Array.from({ length: K }, function (_, i) { return i; });
    idx.sort(function (a, b) { return m.W[b] - m.W[a]; });
    var acum = 0, fin = K;
    for (var i = 0; i < K; i++) { acum += m.W[idx[i]]; if (1 - acum < tol) { fin = i + 1; break; } }
    return idx.slice(0, fin);
  }

  /** P(Hb < umbral) exacta en el tiempo g de la mezcla. */
  function probMenor(m, g, umbral) {
    var p = 0, G = m.G;
    for (var k = 0; k < K; k++) if (m.W[k] > 0) p += m.W[k] * tFDA((umbral - m.C[k * G + g]) / m.S[k * G + g], m.gl);
    return Math.min(Math.max(p, 0), 1);
  }

  /** Cuantil exacto de la mezcla en el tiempo g (Newton con salvaguarda de bisección). */
  function cuantil(m, g, p, idx) {
    idx = idx || componentes(m, 1e-9);
    var G = m.G, lc = tLogConst(m.gl), lo = Infinity, hi = -Infinity, wsum = 0, i, k;
    for (i = 0; i < idx.length; i++) {
      k = idx[i]; wsum += m.W[k];
      lo = Math.min(lo, m.C[k * G + g] - 30 * m.S[k * G + g]); hi = Math.max(hi, m.C[k * G + g] + 30 * m.S[k * G + g]);
    }
    function F(y) {
      var f = 0, d = 0;
      for (var j = 0; j < idx.length; j++) {
        var kk = idx[j], s = m.S[kk * G + g], z = (y - m.C[kk * G + g]) / s, w = m.W[kk] / wsum;
        f += w * tFDA(z, m.gl);
        d += w * Math.exp(lc - (m.gl + 1) / 2 * Math.log1p(z * z / m.gl)) / s;
      }
      return [f - p, d];
    }
    var y = 0, sw = 0;
    for (i = 0; i < idx.length; i++) { k = idx[i]; y += m.W[k] * m.C[k * G + g]; sw += m.W[k]; }
    y /= sw;
    for (var it = 0; it < 100; it++) {
      var fd = F(y);
      if (fd[0] > 0) hi = y; else lo = y;
      if (Math.abs(fd[0]) < 1e-12 || hi - lo < 1e-10) break;
      var yn = fd[1] > 0 ? y - fd[0] / fd[1] : NaN;
      y = (yn > lo && yn < hi) ? yn : 0.5 * (lo + hi);
    }
    return y;
  }

  /** Resumen exacto en el tiempo g: media, cuantiles CUANTILES, P(Hb < umbral). */
  function resumen(m, g, umbral) {
    var idx = componentes(m, 1e-9), media = 0;
    for (var k = 0; k < K; k++) media += m.W[k] * m.C[k * m.G + g];
    return {
      media: media,
      q: CUANTILES.map(function (p) { return cuantil(m, g, p, idx); }),
      pMenor: probMenor(m, g, umbral === undefined ? 8 : umbral)
    };
  }

  /** Probabilidad recalibrada (logística estimada en la cohorte de desarrollo para Hb < 8 g/dL en la siguiente medición). */
  function recalibrar(p) {
    var q = Math.min(Math.max(p, 1e-6), 1 - 1e-6), r = P.recalibracion;
    return sig(r.a + r.b * Math.log(q / (1 - q)));
  }

  /* ----------------------------------------------------------- bandas por simulación con números comunes */
  function generador(semilla) {
    var s = semilla >>> 0;
    return function () {
      s = (s + 0x6D2B79F5) >>> 0;
      var t = Math.imul(s ^ (s >>> 15), 1 | s);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** Cuantiles por simulación en todos los tiempos de la mezcla (mismas extracciones para todos los tiempos: bandas suaves). */
  function bandas(m, opciones) {
    opciones = opciones || {};
    var nS = opciones.simulaciones || 6000, rnd = generador(opciones.semilla || 20261209), G = m.G;
    var acum = new Float64Array(K), a = 0, k, s, g;
    for (k = 0; k < K; k++) { a += m.W[k]; acum[k] = a; }
    var ks = new Int32Array(nS), tv = new Float64Array(nS);
    function normal() { var u = rnd() || 1e-12, v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }
    for (s = 0; s < nS; s++) {
      var u = rnd() * a, lo = 0, hi = K - 1;
      while (lo < hi) { var mid = (lo + hi) >> 1; if (acum[mid] < u) lo = mid + 1; else hi = mid; }
      ks[s] = lo;
      var chi = 0;
      if (m.gl === Math.round(m.gl) && m.gl <= 60) { for (var j = 0; j < m.gl; j++) { var e = normal(); chi += e * e; } }
      else { var zz = normal(), h = m.gl; chi = h * Math.pow(1 - 2 / (9 * h) + zz * Math.sqrt(2 / (9 * h)), 3); }
      tv[s] = normal() / Math.sqrt(chi / m.gl);
    }
    var Q = CUANTILES.map(function () { return new Float64Array(G); }), vals = new Float64Array(nS);
    for (g = 0; g < G; g++) {
      for (s = 0; s < nS; s++) vals[s] = m.C[ks[s] * G + g] + m.S[ks[s] * G + g] * tv[s];
      vals.sort();
      for (var c = 0; c < CUANTILES.length; c++) {
        var pos = CUANTILES[c] * (nS - 1), i0 = Math.floor(pos), fr = pos - i0;
        Q[c][g] = vals[i0] + (i0 + 1 < nS ? fr * (vals[i0 + 1] - vals[i0]) : 0);
      }
    }
    return Q;
  }

  /* ----------------------------------------------------------- estado del paciente */
  function cuantilPonderado(v, w, p) {
    var idx = Array.from({ length: v.length }, function (_, i) { return i; }).sort(function (a, b) { return v[a] - v[b]; });
    var a = 0;
    for (var i = 0; i < idx.length; i++) { a += w[idx[i]]; if (a >= p) return v[idx[i]]; }
    return v[idx[idx.length - 1]];
  }

  /** Estado latente a posteriori: mediana e intervalo del 80 % (y media) de cada efecto individual. */
  function estado(x, m) {
    var L = new Float64Array(K), Oc = new Float64Array(K), Rh = new Float64Array(K), Fc = new Float64Array(K), Hv = new Float64Array(K);
    for (var k = 0; k < K; k++) {
      var f = efectos(x, k);
      L[k] = f.Lt; Rh[k] = f.R; Oc[k] = f.R * E.tau; Fc[k] = f.fc; Hv[k] = Math.LN2 / f.kp;
    }
    function res(v) {
      var media = 0;
      for (var k = 0; k < K; k++) media += m.W[k] * v[k];
      return { mediana: cuantilPonderado(v, m.W, 0.5), p10: cuantilPonderado(v, m.W, 0.1), p90: cuantilPonderado(v, m.W, 0.9), media: media };
    }
    return { perdidaReal: res(L), perdidaOcultaTotal: res(Oc), perdidaOcultaMlH: res(Rh), retencionCristaloide: res(Fc),
             semividaRecuperacionDias: res(Hv), ess: m.ess };
  }

  return {
    CUANTILES: CUANTILES, cargar: cargar, volumenNadler: volumenNadler, centroSangrado: centroSangrado, construirX: construirX,
    predecir: predecir, mezcla: mezcla, resumen: resumen, cuantil: cuantil, probMenor: probMenor, recalibrar: recalibrar,
    bandas: bandas, estado: estado, tFDA: tFDA,
    parametros: function () { return P; }, efectosPoblacionales: function () { return E; }
  };
});
