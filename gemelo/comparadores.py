"""Comparadores: último valor observado y gradient boosting (punto, cuantiles y clasificador Hb < 8).

El gradient boosting se regulariza igual en todos los análisis: el tamaño de los árboles y el número de
iteraciones se eligen por validación cruzada agrupada por paciente dentro del conjunto de ajuste, y los
intervalos predictivos se calibran por regresión de cuantiles conformalizada (Romano et al., 2019) con
pacientes de ajuste reservados para ello.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

from .pronostico import CUANT

APPR = {"Open": 0, "Videoscopic": 1, "Robotic": 2}
DEP = {"General surgery": 0, "Thoracic surgery": 1, "Gynecology": 2, "Urology": 3}
VARIABLES = ["hb0", "locf", "t_last", "dt", "t", "n_prev_post", "n_prev", "min_prev", "slope", "ebl", "ebl_miss",
             "cryst", "coll", "rbc", "ffp", "bv0", "sex_m", "age", "ane_h", "appr", "dep"]
TASA, MAX_ITER, HOJAS, PLIEGUES_CV, FRAC_CALIBRACION = 0.05, 800, (7, 15, 31), 5, 0.2
NIVELES = {0.5: (0.25, 0.75), 0.8: (0.1, 0.9), 0.95: (0.025, 0.975)}     # intervalo central: cuantiles extremos


def construir_objetivos(df, T, Y, Mk):
    """Una fila por Hb postoperatoria de los primeros 7 días, con predictores conocidos antes de medirla."""
    T, Y, Mk = (np.asarray(a) for a in (T, Y, Mk))
    out = []
    for i, r in enumerate(df.itertuples(index=False)):
        valid = np.where(Mk[i] > 0)[0]
        for jj, j in enumerate(valid):
            if T[i, j] <= 0 or T[i, j] > 168:
                continue
            prev = valid[:jj]; pv = Y[i, prev]; pt = T[i, prev]
            t_last = pt[-1] if len(prev) else -r.ane_h
            locf = pv[-1] if len(prev) else r.hb0
            slope = (pv[-1] - pv[-2]) / max(pt[-1] - pt[-2], 0.5) if len(prev) >= 2 else 0.0
            out.append(dict(caseid=r.caseid, j=int(j), t=T[i, j], y=Y[i, j], hb0=r.hb0, locf=locf, t_last=t_last,
                            dt=T[i, j] - t_last, n_prev_post=int(np.sum(pt > 0)), n_prev=len(prev),
                            min_prev=float(min([r.hb0, *pv])), slope=slope, ebl=r.ebl_center,
                            ebl_miss=float(r.ebl_miss), cryst=r.cryst, coll=r.coll, rbc=r.rbc, ffp=r.ffp, bv0=r.bv0,
                            sex_m=float(r.sex == "M"), age=r.age, ane_h=r.ane_h, appr=APPR.get(r.approach, -1),
                            dep=DEP.get(r.department, -1)))
    return pd.DataFrame(out)


def _modelo(tipo, n_iter, hojas, semilla=0, cuantil=None):
    kw = dict(max_iter=int(n_iter), learning_rate=TASA, max_leaf_nodes=int(hojas), early_stopping=False,
              random_state=semilla)
    if tipo == "p8":
        return HistGradientBoostingClassifier(**kw)
    if tipo == "cuantil":
        return HistGradientBoostingRegressor(loss="quantile", quantile=float(cuantil), **kw)
    return HistGradientBoostingRegressor(**kw)


def _perdida_por_iteracion(mod, tipo, X, y, cuantil=None):
    """Pérdida media del modelo en cada iteración sobre pacientes que no participaron en su ajuste."""
    if tipo == "p8":
        P = (np.clip(p[:, 1], 1e-9, 1 - 1e-9) for p in mod.staged_predict_proba(X))
        return np.array([-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)) for p in P])
    if tipo == "cuantil":
        return np.array([np.mean(np.maximum(cuantil * (y - p), (cuantil - 1) * (y - p))) for p in mod.staged_predict(X)])
    return np.array([np.mean((y - p) ** 2) for p in mod.staged_predict(X)])


def elegir_complejidad(TR, tipo, hojas, cuantil=None, semilla=0):
    """Tamaño de árbol (entre los candidatos) y número de iteraciones con menor pérdida en validación
    cruzada de PLIEGUES_CV pliegues agrupada por paciente. Devuelve (hojas, iteraciones, pérdida)."""
    y = (TR["y"].values < 8).astype(float) if tipo == "p8" else TR["y"].values
    X, g = TR[VARIABLES].values, TR["caseid"].values
    mejor = None
    for h in hojas:
        curva, n = np.zeros(MAX_ITER), 0
        for tr, te in GroupKFold(n_splits=PLIEGUES_CV).split(X, y, g):
            mod = _modelo(tipo, MAX_ITER, h, semilla, cuantil).fit(X[tr], y[tr])
            curva += _perdida_por_iteracion(mod, tipo, X[te], y[te], cuantil) * len(te); n += len(te)
        curva /= n
        k = int(np.argmin(curva))
        if mejor is None or curva[k] < mejor[2]:
            mejor = (int(h), k + 1, float(curva[k]))
    return mejor


def dividir_pacientes(TR, fraccion=FRAC_CALIBRACION, semilla=0):
    """Reserva al azar una fracción de los pacientes de ajuste para la calibración conformal."""
    ids = np.unique(TR["caseid"].values)
    cal = np.random.default_rng(semilla).choice(ids, int(round(fraccion * len(ids))), replace=False)
    m = TR["caseid"].isin(cal).values
    return TR[~m], TR[m]


def _cuantiles_crudos(mods, T):
    return np.sort(np.column_stack([mods[c].predict(T[VARIABLES].values) for c in CUANT]), axis=1)


def _conformalizar(Q, correccion):
    """Ensancha (o estrecha) cada intervalo central con su corrección conformal y reordena los cuantiles."""
    Q = Q.copy()
    for nivel, (a, b) in NIVELES.items():
        ia, ib = int(np.argmin(np.abs(CUANT - a))), int(np.argmin(np.abs(CUANT - b)))
        Q[:, ia] -= correccion[nivel]; Q[:, ib] += correccion[nivel]
    return np.sort(Q, axis=1)


def ajustar_gb(TR, semilla=0):
    """Gradient boosting ajustado solo con el conjunto de ajuste TR (una fila por Hb; columna caseid).

    Media y clasificador: todos los pacientes de TR. Cuantiles: el 80 % de los pacientes; el 20 % restante
    calibra los intervalos (regresión de cuantiles conformalizada). Devuelve (modelos, información)."""
    X = TR[VARIABLES].values
    hojas, it_media, _ = elegir_complejidad(TR, "media", HOJAS, semilla=semilla)
    mods = {"media": _modelo("media", it_media, hojas, semilla).fit(X, TR["y"].values)}
    hojas_p8, it_p8, _ = elegir_complejidad(TR, "p8", HOJAS, semilla=semilla)
    mods["p8"] = _modelo("p8", it_p8, hojas_p8, semilla).fit(X, (TR["y"].values < 8).astype(int))
    ent, cal = dividir_pacientes(TR, semilla=semilla)
    it_q, hojas_q = {}, {}
    for c in CUANT:
        hojas_q[float(c)], it_q[float(c)], _ = elegir_complejidad(ent, "cuantil", HOJAS, cuantil=float(c), semilla=semilla)
        mods[c] = _modelo("cuantil", it_q[float(c)], hojas_q[float(c)], semilla, c).fit(ent[VARIABLES].values, ent["y"].values)
    Qc, yc, n = _cuantiles_crudos(mods, cal), cal["y"].values, len(cal)
    correccion = {}
    for nivel, (a, b) in NIVELES.items():
        ia, ib = int(np.argmin(np.abs(CUANT - a))), int(np.argmin(np.abs(CUANT - b)))
        s = np.maximum(Qc[:, ia] - yc, yc - Qc[:, ib])                       # puntuación de conformidad
        k = min(int(np.ceil((n + 1) * nivel)), n)                            # cuantil conformal de muestra finita
        correccion[nivel] = float(np.sort(s)[k - 1])
    mods["correccion"] = correccion
    info = dict(mediciones=int(len(TR)), pacientes=int(TR["caseid"].nunique()), hojas_media=hojas, iter_media=it_media,
                hojas_p8=hojas_p8, iter_p8=it_p8, hojas_cuantiles=hojas_q, iter_cuantiles=it_q,
                pacientes_cuantiles=int(ent["caseid"].nunique()), mediciones_cuantiles=int(len(ent)),
                pacientes_calibracion=int(cal["caseid"].nunique()),
                mediciones_calibracion=int(n), correccion_conformal={str(k): v for k, v in correccion.items()})
    return mods, info


def predecir_gb(mods, TV):
    """Pronósticos: media, cuantiles conformalizados (gb_q*), cuantiles sin calibrar (gbc_q*) y P(Hb < 8)."""
    X = TV[VARIABLES].values
    out = pd.DataFrame({"caseid": TV["caseid"].values, "j": TV["j"].values, "gb_media": mods["media"].predict(X)})
    Qc = _cuantiles_crudos(mods, TV)
    Q = _conformalizar(Qc, mods["correccion"])
    for k, c in enumerate(CUANT):
        out[f"gb_q{c}"] = Q[:, k]
        out[f"gbc_q{c}"] = Qc[:, k]
    out["gbc_media"] = out["gb_media"]
    out["gb_p8"] = mods["p8"].predict_proba(X)[:, 1]
    return out
