"""Modelo mecanístico de la hemoglobina perioperatoria, verosimilitud marginal simulada y ajuste.

Unidades: volúmenes en mL, masas de Hb en g, Hb en g/dL, tiempo en horas desde el fin de la
anestesia (negativo durante ella).
"""
import functools

import numpy as np
import pandas as pd
import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsl
from jax.scipy.special import gammaln, logsumexp
from scipy.optimize import minimize
from scipy.stats import norm, qmc

jax.config.update("jax_enable_x64", True)

NOMBRES = ["muL", "log_omL", "log_omLm", "log_a0", "logit_fc", "log_omfc", "logit_fk", "log_hu",
           "log_ke", "log_kr", "muR", "log_omR", "log_tau", "mu_p", "log_omp", "log_sigma", "beta_crp"]
NOMBRES2 = NOMBRES + ["log_sd", "log_ell"]
_logit = lambda p: np.log(p / (1 - p))
PRIOR_MU = np.array([np.log(1.3), np.log(0.5), np.log(0.8), np.log(100), _logit(0.3), np.log(0.5), _logit(0.8),
                     np.log(50), np.log(np.log(2) / 24), np.log(np.log(2) / 12), np.log(10), np.log(1.0),
                     np.log(12), np.log(0.03), np.log(0.5), np.log(0.5), 0.0])
PRIOR_SD = np.array([0.7, 0.7, 0.7, 1.0, 1.0, 0.7, 1.0, 0.2, 1.0, 1.0, 1.0, 0.7, 0.7, 1.0, 0.7, 0.5, 0.5])
PRIOR_MU2 = np.concatenate([PRIOR_MU, [np.log(0.6), np.log(24.0)]])
PRIOR_SD2 = np.concatenate([PRIOR_SD, [0.5, 1.0]])
PRIOR_MU2[NOMBRES.index("log_sigma")] = np.log(0.3)      # en v0.2, log_sigma es la variabilidad residual independiente (medición y variación a corto plazo)
PRIOR_SD2[NOMBRES.index("log_sigma")] = 0.5
V_U, V_FFP, LAG, NU = 300.0, 250.0, 72.0, 4.0
JMAX = 15
LN2 = np.log(2)
_sig = lambda x: 1 / (1 + np.exp(-x))

# Parámetros en escala interpretable: nombre, etiqueta, transformación, unidad
ESPEC = [
    ("muL", "Pérdida intraoperatoria / (sangrado anotado + pérdida basal), mediana", np.exp, "×"),
    ("log_omL", "Variabilidad de la pérdida intraoperatoria (sangrado anotado)", np.exp, "DE log"),
    ("log_omLm", "Variabilidad de la pérdida intraoperatoria (sangrado no anotado)", np.exp, "DE log"),
    ("log_a0", "Pérdida basal no anotada", np.exp, "mL"),
    ("logit_fc", "Fracción del cristaloide intravascular al final, mediana", _sig, "fracción"),
    ("log_omfc", "Variabilidad de la retención del cristaloide", np.exp, "DE logit"),
    ("logit_fk", "Fracción del coloide intravascular al final", _sig, "fracción"),
    ("log_hu", "Hb aportada por unidad de glóbulos rojos", np.exp, "g"),
    ("log_ke", "Semivida de eliminación del exceso de volumen", lambda x: LN2 / np.exp(x), "h"),
    ("log_kr", "Semivida de corrección de un déficit de volumen", lambda x: LN2 / np.exp(x), "h"),
    ("muR", "Pérdida postoperatoria aparente inicial, mediana", np.exp, "mL/h"),
    ("log_omR", "Variabilidad de la pérdida postoperatoria aparente", np.exp, "DE log"),
    ("log_tau", "Constante de tiempo de la pérdida postoperatoria aparente", np.exp, "h"),
    ("mu_p", "Semivida de la recuperación aparente de la masa de Hb, mediana", lambda x: LN2 / np.exp(x), "días"),
    ("log_omp", "Variabilidad de la recuperación aparente", np.exp, "DE log"),
    ("beta_crp", "Efecto del log(PCR) sobre la velocidad de recuperación aparente", lambda x: x, "log-razón"),
    ("log_sigma", "Variabilidad residual independiente", np.exp, "g/dL"),
    ("log_sd", "Discrepancia del modelo: desviación estándar", np.exp, "g/dL"),
    ("log_ell", "Discrepancia del modelo: longitud de correlación", np.exp, "h"),
]


def extracciones_normales(K, semilla):
    """Extracciones cuasi-aleatorias (Sobol aleatorizado) de 4 efectos aleatorios N(0, 1)."""
    u = qmc.Sobol(d=4, scramble=True, seed=semilla).random(K)
    return jnp.asarray(norm.ppf(np.clip(u, 1e-9, 1 - 1e-9)))


def empaquetar(df, O, tardias, crp_med, incluir_tardias=True, jmax=JMAX):
    """Arreglos por paciente: covariables X y observaciones de Hb (tiempos T, valores Y, máscara Mk)."""
    ids = df["caseid"].values
    ob = O[O["caseid"].isin(ids)][["caseid", "t_h", "result"]]
    if incluir_tardias:
        ob = pd.concat([ob, tardias[tardias["caseid"].isin(ids)][["caseid", "t_h", "result"]]])
    ob = ob.sort_values(["caseid", "t_h"])
    ob = ob.assign(j=ob.groupby("caseid").cumcount())
    ob = ob[ob["j"] < jmax]
    pos = pd.Series(np.arange(len(ids)), index=ids)
    T = np.zeros((len(ids), jmax)); Y = np.zeros((len(ids), jmax)); Mk = np.zeros((len(ids), jmax))
    r = pos[ob["caseid"].values].values; j = ob["j"].values
    T[r, j] = ob["t_h"].values; Y[r, j] = ob["result"].values; Mk[r, j] = 1.0
    crp = df["crp72"].values.astype(float)
    lcrp = np.where(np.isfinite(crp), np.log(np.clip(crp, 0.05, None)) - np.log(crp_med), 0.0)
    X = dict(bv0=df["bv0"].values, hb0=df["hb0"].values, D=df["ane_h"].values, C=df["cryst"].values,
             K=df["coll"].values, rbc=df["rbc"].values, ffp=df["ffp"].values, ebl=df["ebl_center"].values,
             miss=df["ebl_miss"].values.astype(float), lcrp=lcrp)
    return ({k: jnp.asarray(np.asarray(v, dtype=float)) for k, v in X.items()},
            jnp.asarray(T), jnp.asarray(Y), jnp.asarray(Mk))


def predecir(th, X, Z, T):
    """Hb (g/dL) para N pacientes x K extracciones de efectos aleatorios x J tiempos."""
    p = dict(zip(NOMBRES, th))
    sig = jax.nn.sigmoid
    omL = jnp.where(X["miss"][:, None] > 0, jnp.exp(p["log_omLm"]), jnp.exp(p["log_omL"]))
    Lt = (X["ebl"][:, None] + jnp.exp(p["log_a0"])) * jnp.exp(p["muL"] + omL * Z[None, :, 0])
    R = jnp.exp(p["muR"] + jnp.exp(p["log_omR"]) * Z[None, :, 1])
    fc = sig(p["logit_fc"] + jnp.exp(p["log_omfc"]) * Z[None, :, 2])
    kp = jnp.exp(p["mu_p"] + p["beta_crp"] * X["lcrp"][:, None] + jnp.exp(p["log_omp"]) * Z[None, :, 3])
    bv0 = X["bv0"][:, None]
    M0 = X["hb0"][:, None] * bv0 / 100
    Ex = (fc * X["C"][:, None] + sig(p["logit_fk"]) * X["K"][:, None] + V_U * X["rbc"][:, None]
          + V_FFP * X["ffp"][:, None] - Lt)
    Ex = jnp.maximum(Ex, -0.35 * bv0)
    Mend = M0 * jnp.exp(-Lt / bv0) + jnp.exp(p["log_hu"]) * X["rbc"][:, None]
    t = T[:, None, :]
    frac = jnp.clip((t + X["D"][:, None, None]) / X["D"][:, None, None], 0.0, 1.0)
    M_in = (M0[..., None] * jnp.exp(-frac * Lt[..., None] / bv0[..., None])
            + frac * jnp.exp(p["log_hu"]) * X["rbc"][:, None, None])
    BV_in = bv0[..., None] + frac * Ex[..., None]
    tp = jnp.maximum(t, 0.0)
    k = jnp.where(Ex > 0, jnp.exp(p["log_ke"]), jnp.exp(p["log_kr"]))[..., None]
    BV_po = bv0[..., None] + Ex[..., None] * jnp.exp(-k * tp)
    tau = jnp.exp(p["log_tau"])
    Lp = R[..., None] * tau * (1 - jnp.exp(-tp / tau))
    Mp = Mend[..., None] * jnp.exp(-Lp / bv0[..., None])
    rec = jnp.exp(-kp[..., None] * jnp.maximum(tp - LAG, 0.0) / 24.0)
    M_po = M0[..., None] - (M0[..., None] - Mp) * rec
    return jnp.where(t > 0, 100 * M_po / BV_po, 100 * M_in / BV_in)


def perdida_latente(th, X, Z):
    """Pérdida intraoperatoria real (mL) por paciente y extracción."""
    p = dict(zip(NOMBRES, th))
    omL = jnp.where(X["miss"][:, None] > 0, jnp.exp(p["log_omLm"]), jnp.exp(p["log_omL"]))
    return (X["ebl"][:, None] + jnp.exp(p["log_a0"])) * jnp.exp(p["muL"] + omL * Z[None, :, 0])


def _t_logpdf(r, s, nu):
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * jnp.log(nu * jnp.pi) - jnp.log(s)
            - (nu + 1) / 2 * jnp.log1p((r / s) ** 2 / nu))


def nlp_v1(th, X, Z, T, Y, Mk, nu=NU, prior_mu=PRIOR_MU, prior_sd=PRIOR_SD):
    """-log posterior de v0.1: error t univariado e independiente, sin discrepancia."""
    hbp = predecir(th, X, Z, T)
    s = jnp.exp(th[NOMBRES.index("log_sigma")])
    ll = jnp.sum(Mk[:, None, :] * _t_logpdf(Y[:, None, :] - hbp, s, nu), axis=2)
    marg = logsumexp(ll, axis=1) - jnp.log(Z.shape[0])
    return -(jnp.sum(marg) - 0.5 * jnp.sum(((th - prior_mu) / prior_sd) ** 2))


def ll_mvt(th, X, Z, T, Y, Mk, nu=NU):
    """log-verosimilitud t multivariada con discrepancia de correlación exponencial (v0.2): (N, K)."""
    p = dict(zip(NOMBRES2, th))
    mu = predecir(th[:len(NOMBRES)], X, Z, T)
    sd, ell, sn = jnp.exp(p["log_sd"]), jnp.exp(p["log_ell"]), jnp.exp(p["log_sigma"])
    J = T.shape[1]
    mm = Mk[:, :, None] * Mk[:, None, :]
    S = (mm * sd ** 2 * jnp.exp(-jnp.abs(T[:, :, None] - T[:, None, :]) / ell)
         + jnp.eye(J)[None] * (Mk[:, :, None] * sn ** 2 + (1 - Mk[:, :, None])))
    Lc = jnp.linalg.cholesky(S)
    r = (Y[:, None, :] - mu) * Mk[:, None, :]
    z = jsl.solve_triangular(Lc, jnp.swapaxes(r, 1, 2), lower=True)
    q = jnp.sum(z ** 2, axis=1)
    logdet = 2 * jnp.sum(jnp.log(jnp.diagonal(Lc, axis1=1, axis2=2)), axis=1)
    n = jnp.sum(Mk, axis=1)
    c0 = gammaln((nu + n) / 2) - gammaln(nu / 2) - n / 2 * jnp.log(nu * jnp.pi) - 0.5 * logdet
    return c0[:, None] - ((nu + n) / 2)[:, None] * jnp.log1p(q / nu)


def nlp_v2(th, X, Z, T, Y, Mk, nu=NU, prior_mu=PRIOR_MU2, prior_sd=PRIOR_SD2, pesos=None):
    """-log posterior de v0.2. pesos: ponderación por paciente (remuestreo bootstrap)."""
    ll = ll_mvt(th, X, Z, T, Y, Mk, nu)
    marg = logsumexp(ll, axis=1) - jnp.log(Z.shape[0])
    if pesos is not None:
        marg = marg * pesos
    return -(jnp.sum(marg) - 0.5 * jnp.sum(((th - prior_mu) / prior_sd) ** 2))


def ajustar(nlp, x0, datos, Z, fijos=None, maxiter=400, **kw):
    """L-BFGS-B sobre los parámetros libres. fijos: {índice: valor} que no se estiman; kw: argumentos de nlp."""
    X, T, Y, Mk = datos
    base = np.asarray(x0, dtype=float).copy()
    fijos = fijos or {}
    for i, v in fijos.items():
        base[i] = v
    libres = np.array([i for i in range(len(base)) if i not in fijos])
    base_j = jnp.asarray(base)
    objetivo = functools.partial(nlp, **kw)
    f = jax.jit(jax.value_and_grad(lambda xl: objetivo(base_j.at[libres].set(xl), X, Z, T, Y, Mk)))

    def fun(xl):
        v, g = f(jnp.asarray(xl))
        return float(v), np.asarray(g, dtype=float)

    res = minimize(fun, base[libres], jac=True, method="L-BFGS-B",
                   options=dict(maxiter=maxiter, maxfun=int(maxiter * 1.5)))
    th = base.copy()
    th[libres] = res.x
    return th, res


def bootstrap(theta, datos, Z, B, semilla=2027, maxiter=150, nlp=nlp_v2):
    """Bootstrap no paramétrico por paciente: cada réplica repondera a los pacientes con conteos
    multinomiales y reoptimiza desde la estimación original."""
    X, T, Y, Mk = datos
    N = int(X["bv0"].shape[0])
    f = jax.jit(jax.value_and_grad(lambda th, w: nlp(th, X, Z, T, Y, Mk, pesos=w)))
    rng = np.random.default_rng(semilla)
    replicas = []
    for _ in range(B):
        w = jnp.asarray(rng.multinomial(N, np.full(N, 1 / N)).astype(float))

        def fun(x, w=w):
            v, g = f(jnp.asarray(x), w)
            return float(v), np.asarray(g, dtype=float)
        res = minimize(fun, np.asarray(theta, dtype=float), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter, maxfun=int(maxiter * 1.5)))
        replicas.append(res.x)
    return np.array(replicas)


def resumen_bootstrap(theta, replicas, nombres=NOMBRES2):
    """Estimación puntual e intervalo percentil 95 % en la escala interpretable."""
    filas = []
    for n, etiqueta, fn, unidad in ESPEC:
        if n not in nombres:
            continue
        i = nombres.index(n)
        v = fn(replicas[:, i])
        filas.append(dict(parametro=n, etiqueta=etiqueta, unidad=unidad, estimacion=float(fn(theta[i])),
                          li=float(np.percentile(v, 2.5)), ls=float(np.percentile(v, 97.5)), B=int(len(replicas))))
    return filas


def tabla_parametros(theta, nombres):
    filas = []
    for n, etiqueta, fn, unidad in ESPEC:
        if n in nombres:
            filas.append(dict(parametro=n, etiqueta=etiqueta, unidad=unidad,
                              estimacion=float(fn(theta[nombres.index(n)]))))
    return pd.DataFrame(filas)
