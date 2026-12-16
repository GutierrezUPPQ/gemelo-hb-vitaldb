"""Métricas de validación: exactitud, calibración probabilística, decisión (Hb < 8 g/dL) y bootstrap por paciente."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from .pronostico import CUANT


def perdida_cuantil(y, Q):
    """Pérdida de cuantiles promedio (escala comparable al CRPS) por medición; Q: (n, 7)."""
    tau = CUANT[None, :]
    return np.mean(2 * ((y[:, None] < Q) - tau) * (Q - y[:, None]), axis=1)


def _cuantiles(E, m):
    return np.column_stack([E[f"{m}_q{c}"].values for c in CUANT])


def resumen(E, m):
    """Resumen de un método m (prefijo de columnas) sobre las mediciones de E."""
    y = E["y"].values
    e = y - E[f"{m}_media"].values
    out = dict(metodo=m, n=int(len(E)), pacientes=int(E["caseid"].nunique()), mae=float(np.mean(np.abs(e))),
               rmse=float(np.sqrt(np.mean(e ** 2))), sesgo=float(np.mean(-e)))
    if f"{m}_q0.5" in E:
        Q = _cuantiles(E, m)
        out.update(cob50=float(np.mean((y >= Q[:, 2]) & (y <= Q[:, 4]))), cob80=float(np.mean((y >= Q[:, 1]) & (y <= Q[:, 5]))),
                   cob95=float(np.mean((y >= Q[:, 0]) & (y <= Q[:, 6]))), ancho80=float(np.median(Q[:, 5] - Q[:, 1])),
                   ancho95=float(np.median(Q[:, 6] - Q[:, 0])), pc=float(np.mean(perdida_cuantil(y, Q))))
    if f"{m}_pit" in E:          # cobertura exacta desde la función de distribución predictiva
        pit = E[f"{m}_pit"].values
        for nivel, k in [(0.5, "cob50"), (0.8, "cob80"), (0.95, "cob95")]:
            a = (1 - nivel) / 2
            out[k] = float(np.mean((pit >= a) & (pit <= 1 - a)))
    if f"{m}_crps" in E:
        out["crps"] = float(E[f"{m}_crps"].mean())
    return out


def bootstrap_diferencias(E, ref, comparadores, B=2000, semilla=99):
    """Diferencias (ref − comparador) en EAM y pérdida de cuantiles, con IC 95 % por remuestreo de pacientes."""
    y = E["y"].values
    err = {m: np.abs(y - E[f"{m}_media"].values) for m in [ref, *comparadores]}
    pc = {m: perdida_cuantil(y, _cuantiles(E, m)) for m in [ref, *comparadores] if f"{m}_q0.5" in E}
    idx = E.groupby("caseid").indices
    pats = np.array(list(idx.keys()))
    rng = np.random.default_rng(semilla)
    muestras = [np.concatenate([idx[p] for p in rng.choice(pats, len(pats), replace=True)]) for _ in range(B)]
    filas = []
    for m in comparadores:
        for nombre, d in [("mae", err), ("pc", pc)]:
            if m not in d or ref not in d:
                continue
            dif = d[ref] - d[m]
            bs = np.array([dif[s].mean() for s in muestras])
            filas.append(dict(comparador=m, metrica=nombre, dif=float(dif.mean()),
                              li=float(np.percentile(bs, 2.5)), ls=float(np.percentile(bs, 97.5))))
    return pd.DataFrame(filas)


def _logistica(x, y, offset=None, solo_intercepto=False):
    """Regresión logística por máxima verosimilitud (para la calibración)."""
    off = np.zeros_like(x) if offset is None else offset

    def nll(b):
        eta = b[0] + (0 if solo_intercepto else b[1] * x) + off
        return np.sum(np.logaddexp(0, eta) - y * eta)
    res = minimize(nll, np.zeros(1 if solo_intercepto else 2), method="BFGS")
    return res.x


def calibracion(p, y):
    """Calibración en el promedio (intercepto con offset logit p) y pendiente de calibración."""
    lp = logit(np.clip(p, 1e-6, 1 - 1e-6))
    a = _logistica(lp, y, offset=lp, solo_intercepto=True)[0]
    b = _logistica(lp, y)[1]
    return float(a), float(b)


def recalibrador(p_dev, y_dev):
    """Recalibración logística (intercepto y pendiente) estimada en la cohorte de desarrollo."""
    lp = logit(np.clip(p_dev, 1e-6, 1 - 1e-6))
    a, b = _logistica(lp, y_dev)
    return lambda p: expit(a + b * logit(np.clip(p, 1e-6, 1 - 1e-6))), (float(a), float(b))


def decision(E, columnas, umbral=8.0, B=1000, semilla=5):
    """AUROC (IC 95 % por paciente), Brier, calibración en el promedio y pendiente para P(Hb < umbral)."""
    y = (E["y"].values < umbral).astype(int)
    idx = E.groupby("caseid").indices
    pats = np.array(list(idx.keys()))
    rng = np.random.default_rng(semilla)
    muestras = [np.concatenate([idx[p] for p in rng.choice(pats, len(pats), replace=True)]) for _ in range(B)]
    filas = []
    for nombre, col, es_prob in columnas:
        s = E[col].values
        auc = roc_auc_score(y, s)
        bs = [roc_auc_score(y[m], s[m]) for m in muestras if y[m].min() < y[m].max()]
        f = dict(metodo=nombre, n=int(len(y)), eventos=int(y.sum()), auroc=float(auc),
                 auroc_li=float(np.percentile(bs, 2.5)), auroc_ls=float(np.percentile(bs, 97.5)))
        if es_prob:
            a, b = calibracion(s, y)
            f.update(brier=float(np.mean((s - y) ** 2)), p_media=float(s.mean()), cal_intercepto=a, cal_pendiente=b)
        filas.append(f)
    return pd.DataFrame(filas)


def curva_calibracion(p, y, grupos=10):
    q = pd.qcut(p, grupos, labels=False, duplicates="drop")
    d = pd.DataFrame(dict(p=p, y=y, g=q)).groupby("g").agg(p=("p", "mean"), obs=("y", "mean"), n=("y", "size"))
    return d.reset_index(drop=True)


def beneficio_neto(p, y, umbrales):
    """Análisis de curva de decisión: beneficio neto del modelo, de 'todos' y de 'ninguno'."""
    n = len(y); prev = y.mean(); filas = []
    for u in umbrales:
        pos = p >= u
        vp = np.sum(pos & (y == 1)); fp = np.sum(pos & (y == 0))
        filas.append(dict(umbral=u, modelo=vp / n - fp / n * u / (1 - u), todos=prev - (1 - prev) * u / (1 - u), ninguno=0.0))
    return pd.DataFrame(filas)


def por_subgrupo(E, metodos, columna):
    filas = []
    for g, sub in E.groupby(columna, observed=True):
        for m in metodos:
            r = resumen(sub, m); r[columna] = g
            filas.append(r)
    return pd.DataFrame(filas)


def indicadores(E, m):
    """Por medición: error absoluto e indicadores de cobertura (50, 80 y 95 %) del método m."""
    y = E["y"].values
    out = {"mae": np.abs(y - E[f"{m}_media"].values)}
    if f"{m}_pit" in E:
        pit = E[f"{m}_pit"].values
        for nivel, k in [(0.5, "cob50"), (0.8, "cob80"), (0.95, "cob95")]:
            a = (1 - nivel) / 2
            out[k] = ((pit >= a) & (pit <= 1 - a)).astype(float)
    elif f"{m}_q0.5" in E:
        Q = _cuantiles(E, m)
        for k, (i, j) in {"cob50": (2, 4), "cob80": (1, 5), "cob95": (0, 6)}.items():
            out[k] = ((y >= Q[:, i]) & (y <= Q[:, j])).astype(float)
    return out


def ic_por_paciente(E, metodos, pares=(), B=2000, semilla=7):
    """Estimación e IC 95 % (remuestreo de pacientes) del EAM y de las coberturas de cada método, y de
    las diferencias a − b de cada par. Devuelve {"<método>_<métrica>": [valor, li, ls], "<a>-<b>_<métrica>": [...]}."""
    g = pd.factorize(E["caseid"].values)[0]
    n = int(g.max()) + 1
    cuenta = np.bincount(g, minlength=n).astype(float)
    idx = np.random.default_rng(semilla).integers(0, n, size=(B, n))
    den = cuenta[idx].sum(axis=1)
    out, rep, val = {}, {}, {}
    for m in metodos:
        for k, v in indicadores(E, m).items():
            rep[(m, k)] = np.bincount(g, weights=v, minlength=n)[idx].sum(axis=1) / den
            val[(m, k)] = float(v.mean())
            out[f"{m}_{k}"] = [val[(m, k)], float(np.percentile(rep[(m, k)], 2.5)), float(np.percentile(rep[(m, k)], 97.5))]
    for a, b in pares:
        for k in ("mae", "cob50", "cob80", "cob95"):
            if (a, k) in rep and (b, k) in rep:
                dif = rep[(a, k)] - rep[(b, k)]
                out[f"{a}-{b}_{k}"] = [val[(a, k)] - val[(b, k)], float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))]
    return out
