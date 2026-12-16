"""Pronósticos secuenciales (un paso adelante) del gemelo y del modelo poblacional sin actualización.

Para cada Hb postoperatoria de un paciente, el pronóstico usa solo las mediciones anteriores
(intraoperatorias y postoperatorias) y las covariables disponibles al terminar la anestesia.
"""
import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
from scipy.linalg import cho_factor, cho_solve
from scipy.special import stdtr

from . import modelo as M

CUANT = np.array([0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975])
_pred = jax.jit(M.predecir)
_perd = jax.jit(M.perdida_latente)


def _resumen_mezcla(rng, w, centro, escala, gl, y, S):
    """Media, cuantiles, PIT, P(Hb < 8), CRPS y tamaño muestral efectivo de una mezcla de t de Student."""
    idx = np.minimum(np.searchsorted(np.cumsum(w), rng.random(S)), len(w) - 1)
    smp = centro[idx] + escala[idx] * rng.standard_t(gl, S)
    crps = np.mean(np.abs(smp - y)) - 0.5 * np.mean(np.abs(smp - rng.permutation(smp)))
    out = dict(media=float(np.sum(w * centro)), pit=float(np.sum(w * stdtr(gl, (y - centro) / escala))),
               p8=float(np.sum(w * stdtr(gl, (8 - centro) / escala))), crps=float(crps),
               ess=float(1 / np.sum(w ** 2)))
    out.update({f"q{c}": float(v) for c, v in zip(CUANT, np.quantile(smp, CUANT))})
    return out


def cuantiles_mezcla(w, c, esc, gl, probs=CUANT, tol=1e-9, iteraciones=50):
    """Cuantiles exactos (bisección) de mezclas de t de Student. w: (K,) pesos; c y esc: (K, G) centros y escalas
    para G mezclas que comparten pesos; gl: grados de libertad. Devuelve (len(probs), G)."""
    orden = np.argsort(-w)
    k = int(np.searchsorted(np.cumsum(w[orden]), 1 - tol)) + 1          # descarta la cola de peso total < tol
    idx = orden[:k]
    w_, c_, e_ = w[idx] / w[idx].sum(), c[idx], esc[idx]
    p = np.asarray(probs, dtype=float)[:, None]
    lo = np.tile((c_ - 40 * e_).min(axis=0), (len(p), 1))
    hi = np.tile((c_ + 40 * e_).max(axis=0), (len(p), 1))
    for _ in range(iteraciones):
        mid = 0.5 * (lo + hi)
        Fm = np.einsum("k,kpg->pg", w_, stdtr(gl, (mid[None] - c_[:, None, :]) / e_[:, None, :]))
        hi = np.where(Fm >= p, mid, hi); lo = np.where(Fm < p, mid, lo)
    return 0.5 * (lo + hi)


def trayectoria(theta, X1, T1, Y1, Mk1, t_corte, t_malla, K=4096, semilla_z=23, nu=M.NU, probs=CUANT, umbral=8.0):
    """Distribución predictiva (gemelo v0.2) de una nueva medición de Hb en cada tiempo de t_malla, condicionada
    a las mediciones del paciente con t <= t_corte. X1, T1, Y1, Mk1: arreglos de un solo paciente (primera fila).
    Cálculo exacto (sin simulación). Devuelve dict(Q: cuantiles probs x malla, p8: P(Hb < umbral) en la malla,
    to/yo: mediciones usadas, ess: tamaño muestral efectivo, mezcla: pesos, centros, escalas y grados de libertad)."""
    th = np.asarray(theta, dtype=float)
    p = dict(zip(M.NOMBRES2, th))
    sd, ell, sn = (float(np.exp(p[k])) for k in ("log_sd", "log_ell", "log_sigma"))
    Z = M.extracciones_normales(K, semilla_z)
    T_, Y_, Mk_ = (np.asarray(a)[0] for a in (T1, Y1, Mk1))
    val = np.where((Mk_ > 0) & (T_ <= t_corte))[0]
    to, yo = T_[val], Y_[val]
    t_malla = np.asarray(t_malla, dtype=float)
    tt = np.concatenate([to, t_malla])
    mu = np.asarray(_pred(jnp.asarray(th[:len(M.NOMBRES)]), X1, Z, jnp.asarray(tt[None, :])))[0]   # (K, n + G)
    mo, mg = mu[:, :len(to)], mu[:, len(to):]
    n = len(to)
    Sgg = sd ** 2 + sn ** 2
    if n == 0:
        c, esc, gl, w = mg, np.full(mg.shape, np.sqrt(Sgg)), nu, np.full(K, 1 / K)
    else:
        Soo = sd ** 2 * np.exp(-np.abs(to[:, None] - to[None, :]) / ell) + sn ** 2 * np.eye(n)
        Sog = sd ** 2 * np.exp(-np.abs(to[:, None] - t_malla[None, :]) / ell)
        cf = cho_factor(Soo, lower=True)
        A = cho_solve(cf, Sog)                                   # (n, G)
        R = yo[None, :] - mo
        c = mg + R @ A
        q = np.einsum("kn,kn->k", R, cho_solve(cf, R.T).T)
        base = Sgg - np.sum(Sog * A, axis=0)
        gl = nu + n
        esc = np.sqrt(((nu + q) / (nu + n))[:, None] * base[None, :])
        lw = -((nu + n) / 2) * np.log1p(q / nu)
        w = np.exp(lw - lw.max()); w /= w.sum()
    return dict(Q=cuantiles_mezcla(w, c, esc, gl, probs), p8=np.sum(w[:, None] * stdtr(gl, (umbral - c) / esc), axis=0),
                to=to, yo=yo, ess=float(1 / np.sum(w ** 2)), mezcla=dict(w=w, c=c, esc=esc, gl=float(gl)))


def pronosticar(theta, version, df, X, T, Y, Mk, K=4096, semilla_z=23, semilla=8, S=2000, nu=M.NU, lote=50):
    """Pronósticos un paso adelante. version: 'v1' (error independiente) o 'v2' (con discrepancia).

    Devuelve (pronósticos por medición, pérdida intraoperatoria real a posteriori por paciente).
    """
    th = np.asarray(theta, dtype=float)
    th_mec = jnp.asarray(th[:len(M.NOMBRES)])
    Z = M.extracciones_normales(K, semilla_z)
    rng = np.random.default_rng(semilla)
    if version == "v2":
        p = dict(zip(M.NOMBRES2, th))
        sd, ell, sn = (float(np.exp(p[k])) for k in ("log_sd", "log_ell", "log_sigma"))
    else:
        sig = float(np.exp(th[M.NOMBRES.index("log_sigma")]))
    T_, Y_, Mk_ = (np.asarray(a) for a in (T, Y, Mk))
    unif = np.full(K, 1 / K)
    filas, perdidas = [], []
    for b0 in range(0, len(df), lote):
        sl = slice(b0, b0 + lote)
        Xb = {k: v[sl] for k, v in X.items()}
        mu = np.asarray(_pred(th_mec, Xb, Z, jnp.asarray(T_[sl])))
        Lb = np.asarray(_perd(th_mec, Xb, Z))
        for i in range(mu.shape[0]):
            g = b0 + i
            fila = df.iloc[g]
            val = np.where(Mk_[g] > 0)[0]
            tv, yv, mv = T_[g, val], Y_[g, val], mu[i][:, val]
            R = yv[None, :] - mv
            e = np.where(tv <= 168)[0]
            if version == "v2":
                Sf = sd ** 2 * np.exp(-np.abs(tv[:, None] - tv[None, :]) / ell) + sn ** 2 * np.eye(len(val))
                cf = cho_factor(Sf[np.ix_(e, e)], lower=True)
                qe = np.einsum("kn,kn->k", R[:, e], cho_solve(cf, R[:, e].T).T)
                lw = -((nu + len(e)) / 2) * np.log1p(qe / nu)
            else:
                lw = np.sum(-(nu + 1) / 2 * np.log1p((R[:, e] / sig) ** 2 / nu), axis=1)
            w = np.exp(lw - lw.max()); w /= w.sum()
            perdidas.append(dict(caseid=int(fila.caseid), perdida_post=float(np.sum(w * Lb[i])),
                                 perdida_prior=float(np.mean(Lb[i]))))
            for jj in range(len(val)):
                if tv[jj] <= 0:
                    continue
                m = mv[:, jj]; y = float(yv[jj]); nP = jj
                if version == "v2":
                    s0 = float(np.sqrt(Sf[jj, jj]))
                    if nP == 0:
                        c, esc, gl, w = m, np.full(K, s0), nu, unif
                    else:
                        P_ = np.arange(nP)
                        cf = cho_factor(Sf[np.ix_(P_, P_)], lower=True)
                        SjP = Sf[jj, P_]; A = cho_solve(cf, SjP); RP = R[:, P_]
                        c = m + RP @ A
                        q = np.einsum("kn,kn->k", RP, cho_solve(cf, RP.T).T)
                        gl = nu + nP
                        esc = np.sqrt((nu + q) / (nu + nP) * (Sf[jj, jj] - SjP @ A))
                        lw = -((nu + nP) / 2) * np.log1p(q / nu)
                        w = np.exp(lw - lw.max()); w /= w.sum()
                    pob = _resumen_mezcla(rng, unif, m, np.full(K, s0), nu, y, S)
                else:
                    if nP:
                        lw = np.sum(-(nu + 1) / 2 * np.log1p((R[:, :nP] / sig) ** 2 / nu), axis=1)
                        w = np.exp(lw - lw.max()); w /= w.sum()
                    else:
                        w = unif
                    c, esc, gl = m, np.full(K, sig), nu
                    pob = _resumen_mezcla(rng, unif, m, esc, nu, y, S)
                gem = _resumen_mezcla(rng, w, c, esc, gl, y, S)
                fila_out = dict(caseid=int(fila.caseid), j=int(val[jj]), t=float(tv[jj]), y=y,
                                paso=int(np.sum(tv[:jj] > 0)), tardia=bool(tv[jj] > 168),
                                locf=float(yv[jj - 1]) if jj > 0 else float(fila.hb0),
                                t_ultima=float(tv[jj - 1]) if jj > 0 else -float(fila.ane_h))
                fila_out.update({f"gem_{k}": v for k, v in gem.items()})
                fila_out.update({f"pob_{k}": v for k, v in pob.items() if k != "ess"})
                filas.append(fila_out)
    return pd.DataFrame(filas), pd.DataFrame(perdidas)
