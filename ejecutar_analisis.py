#!/usr/bin/env python
"""Flujo completo del artículo: cohorte, ajuste, pronósticos secuenciales, comparadores (gradient boosting calibrado y
referencias sencillas), métricas, análisis de sensibilidad, validación interna-externa, bootstrap de parámetros y figuras.

Uso: python ejecutar_analisis.py --salida resultados --bootstrap 100
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gemelo import comparadores as CP
from gemelo import datos
from gemelo import metricas as MT
from gemelo import modelo as M
from gemelo import pronostico as PR

METODOS = ["gem2", "gem1", "pob2", "gb", "locf"]
ETIQUETAS = {"gem2": "Gemelo v0.2 (modelo + discrepancia)", "gem1": "Gemelo v0.1 (sin discrepancia)",
             "pob2": "Modelo poblacional sin actualización", "gb": "Gradient boosting",
             "gbc": "Gradient boosting sin calibración conformal", "locf": "Último valor observado",
             "locfq": "Último valor corregido"}
RBC_IMPLAUSIBLE = 100          # unidades de glóbulos rojos a partir de las cuales el registro se considera un error (¿mL?)
JMAX_SIN_TOPE = 45             # mediciones por paciente en el análisis de sensibilidad sin el tope de 15
LOG_KE_FISIO, LOG_KR_FISIO = np.log(np.log(2) / 24), np.log(np.log(2) / 12)   # vidas medias de 24 h y 12 h


# ----------------------------------------------------------------------------- datos y particiones
def cohorte(dir_datos):
    rutas = datos.descargar(dir_datos)
    return datos.construir_cohorte(datos.leer(rutas["cases"]), datos.leer(rutas["labs"]))


def particion(d, O, tard, m_ajuste, m_eval, jmax_eval=M.JMAX):
    """Arreglos para ajustar en un subconjunto y evaluar en otro. El centro a priori del sangrado no
    anotado y la mediana de PCR se calculan solo con el subconjunto de ajuste."""
    d = d.copy()
    d["ebl_center"] = datos.centro_ebl(d, m_ajuste)
    da, de = d[m_ajuste].reset_index(drop=True), d[m_eval].reset_index(drop=True)
    crp_med = float(np.nanmedian(da["crp72"]))
    return da, de, M.empaquetar(da, O, tard, crp_med), M.empaquetar(de, O, tard, crp_med, jmax=jmax_eval)


def sospecha_transfusion_postop(O, umbral=1.5, ventana_h=72):
    """Pacientes con un alza de Hb >= umbral entre mediciones postoperatorias consecutivas (<= ventana)."""
    P = O[O["t_h"] > 0].sort_values(["caseid", "t_h"])
    dy, dt = P.groupby("caseid")["result"].diff(), P.groupby("caseid")["t_h"].diff()
    return set(P.loc[(dy >= umbral) & (dt <= ventana_h), "caseid"])


# ----------------------------------------------------------------------------- ajuste y pronósticos
def ajustar_modelos(Da, K=512, semilla=11, nu=M.NU, fijos=None, x0_v2=None):
    """Ajuste completo (v0.1 desde los priors y v0.2 desde v0.1). Con x0_v2 solo se reajusta v0.2 desde
    ese punto (análisis de sensibilidad sobre la misma cohorte de desarrollo)."""
    Z = M.extracciones_normales(K, semilla)
    t0 = time.time()
    info = {}
    if x0_v2 is None:
        th1, r1 = M.ajustar(M.nlp_v1, M.PRIOR_MU, Da, Z, nu=nu)
        info["v1"] = dict(iter=int(r1.nit), nlp=float(r1.fun), ok=bool(r1.success), mensaje=str(r1.message), s=time.time() - t0)
        x0 = np.concatenate([th1, [np.log(0.6), np.log(24.0)]])
        x0[M.NOMBRES.index("log_sigma")] = np.log(0.3)
    else:
        th1, x0 = None, np.asarray(x0_v2, dtype=float)
    t1 = time.time()
    th2, r2 = M.ajustar(M.nlp_v2, x0, Da, Z, fijos=fijos, nu=nu)
    info["v2"] = dict(iter=int(r2.nit), nlp=float(r2.fun), ok=bool(r2.success), mensaje=str(r2.message), s=time.time() - t1)
    return th1, th2, info


def _renombrar(F, a, b):
    return F.rename(columns={c: b + c[len(a):] for c in F.columns if c.startswith(a)})


def pronosticos(th1, th2, de, De, nu=M.NU, con_v1=True, semilla=8):
    F2, L2 = PR.pronosticar(th2, "v2", de, *De, nu=nu, semilla=semilla)
    F = _renombrar(_renombrar(F2, "gem_", "gem2_"), "pob_", "pob2_")
    if con_v1:
        F1, _ = PR.pronosticar(th1, "v1", de, *De, nu=nu, semilla=semilla + 1)
        F1 = _renombrar(F1, "gem_", "gem1_")
        F = F.merge(F1[["caseid", "j"] + [c for c in F1.columns if c.startswith("gem1_")]], on=["caseid", "j"])
        assert len(F) == len(F2) == len(F1)
    F["locf_media"] = F["locf"]
    return F, L2


def gradient_boosting(da, Da, de, De):
    """Gradient boosting ajustado y calibrado solo con el grupo de ajuste. Devuelve (pronósticos, información, modelos)."""
    TRa, TRe = CP.construir_objetivos(da, *Da[1:]), CP.construir_objetivos(de, *De[1:])
    mods, info = CP.ajustar_gb(TRa)
    return CP.predecir_gb(mods, TRe), info, mods


def unir(F, PG):
    """Mediciones de los primeros 7 días con todos los métodos; estrato según Hb postoperatorias previas."""
    E = F[~F["tardia"]].merge(PG, on=["caseid", "j"], how="inner")
    assert len(E) == len(PG) == int((~F["tardia"]).sum())
    E["estrato"] = np.select([E["paso"] == 0, E["paso"] == 1], ["1.ª Hb postoperatoria", "2.ª Hb postoperatoria"],
                             "3.ª o posterior")
    return E


def resumen_metodos(E, metodos=METODOS):
    return pd.DataFrame([MT.resumen(E, m) for m in metodos if f"{m}_media" in E])


# ----------------------------------------------------------------------------- descriptivos
def _med_ric(x):
    x = pd.Series(x).dropna()
    return [float(x.median()), float(x.quantile(0.25)), float(x.quantile(0.75))]


def caracteristicas(d, O, tard):
    post = O[(O["t_h"] > 0) & (O["t_h"] <= 168)]
    nadir = post.groupby("caseid")["result"].min()
    npost = post.groupby("caseid").size()
    out = {}
    for nombre, sub in [("total", d), ("desarrollo", d[d["split"] == "dev"]), ("validacion", d[d["split"] == "val"])]:
        ids = sub["caseid"]
        out[nombre] = dict(
            n=int(len(sub)), edad=_med_ric(sub["age"]), mujeres=float((sub["sex"] == "F").mean()),
            imc=_med_ric(sub["bmi"]), asa3=float((pd.to_numeric(sub["asa"], errors="coerce") >= 3).mean()),
            urgencia=float((sub["emop"] == 1).mean()),
            departamento={k: int(v) for k, v in sub["department"].value_counts().items()},
            abordaje={k: int(v) for k, v in sub["approach"].value_counts().items()},
            anestesia_h=_med_ric(sub["ane_h"]), ebl_anotado=_med_ric(sub.loc[~sub["ebl_miss"], "intraop_ebl"]),
            ebl_faltante=float(sub["ebl_miss"].mean()), cristaloide=_med_ric(sub["cryst"]),
            cristaloide_registrado=_med_ric(sub["intraop_crystalloid"]),          # sin los faltantes, que el modelo toma como 0 mL
            cristaloide_faltante=float(sub["intraop_crystalloid"].isna().mean()), hb0_laboratorio=float(sub["hb0_lab"].notna().mean()),
            asa_faltante=float(pd.to_numeric(sub["asa"], errors="coerce").isna().mean()),
            coloide=float((sub["coll"] > 0).mean()), gr=float((sub["rbc"] > 0).mean()), pfc=float((sub["ffp"] > 0).mean()),
            hb0=[float(sub["hb0"].mean()), float(sub["hb0"].std())], hb0_dias=_med_ric(sub["hb0_dias"]),
            hb_post_n=_med_ric(npost.reindex(ids)), nadir=[float(nadir.reindex(ids).mean()), float(nadir.reindex(ids).std())],
            hb_menor8=float((nadir.reindex(ids) < 8).mean()), pcr=_med_ric(sub["crp72"]),
            pcr_faltante=float(sub["crp72"].isna().mean()),
            tardias=float(ids.isin(tard["caseid"]).mean()))
    return out


# ----------------------------------------------------------------------------- análisis principal
def evaluar(d, O, tard, th1, th2, dd, dv, Dd, Dv, F, L2, PG, Fd2):
    R = {}
    E = unir(F, PG)
    R["global"] = resumen_metodos(E).to_dict("records")
    R["gb_sin_conformal"] = MT.resumen(E, "gbc")
    # La cobertura del gemelo se informa con la distribución predictiva exacta (PIT); esta es la de sus cuantiles simulados
    R["cobertura_cuantiles_simulados"] = {m: [float(np.mean((E["y"] >= E[f"{m}_q{a}"]) & (E["y"] <= E[f"{m}_q{b}"])))
                                              for a, b in (("0.25", "0.75"), ("0.1", "0.9"), ("0.025", "0.975"))]
                                          for m in ("gem2", "gem1", "pob2")}
    R["ic"] = MT.ic_por_paciente(E, ["gem2", "gem1", "pob2", "gb", "gbc", "locf"], pares=[("gem2", "gb"), ("gem2", "locf")])
    R["diferencias"] = MT.bootstrap_diferencias(E, "gem2", ["gem1", "pob2", "gb", "locf"]).to_dict("records")
    R["estratos"] = MT.por_subgrupo(E, METODOS, "estrato").to_dict("records")
    T = F[F["tardia"]]
    tv = tard[tard["caseid"].isin(dv["caseid"])]        # todas las Hb tardías; solo se evalúan las que caben entre las 15 primeras mediciones
    R["tardias"] = dict(n=int(len(T)), pacientes=int(T["caseid"].nunique()), dias_mediana=float(T["t"].median() / 24),
                        hb_total=int(len(tv)), pacientes_total=int(tv["caseid"].nunique()), pronosticos_totales=int(len(F)),
                        metodos=resumen_metodos(T, ["gem2", "gem1", "pob2", "locf"]).to_dict("records"))
    # decisión: Hb < 8 g/dL en la siguiente medición; recalibración estimada en desarrollo
    Ed = Fd2[~Fd2["tardia"]]
    recal, ab = MT.recalibrador(Ed["gem_p8"].values, (Ed["y"].values < 8).astype(int))
    E["gem2_p8r"] = recal(E["gem2_p8"].values)
    E["locf_neg"] = -E["locf"]
    E["gb_neg"] = -E["gb_media"]
    R["recalibracion"] = dict(intercepto=ab[0], pendiente=ab[1], n_desarrollo=int(len(Ed)),
                             eventos_desarrollo=int((Ed["y"] < 8).sum()))
    R["decision"] = MT.decision(E, [("Gemelo v0.2", "gem2_p8", True), ("Gemelo v0.2 recalibrado", "gem2_p8r", True),
                                    ("Gemelo v0.1", "gem1_p8", True), ("Gradient boosting (clasificador)", "gb_p8", True),
                                    ("Gradient boosting (valor predicho)", "gb_neg", False),
                                    ("Último valor observado", "locf_neg", False)]).to_dict("records")
    y8 = (E["y"].values < 8).astype(int)
    R["curvas_calibracion"] = {k: MT.curva_calibracion(E[k].values, y8).to_dict("records")
                               for k in ["gem2_p8", "gem2_p8r", "gb_p8"]}
    u = np.round(np.arange(0.02, 0.51, 0.01), 2)
    R["dca"] = {k: MT.beneficio_neto(E[k].values, y8, u).to_dict("records") for k in ["gem2_p8r", "gb_p8"]}
    # subgrupos (equidad y heterogeneidad)
    G = E.merge(dv[["caseid", "sex", "age", "department", "approach", "emop", "ebl_miss", "rbc"]], on="caseid")
    G["edad_g"] = np.where(G["age"] >= 65, "≥ 65 años", "< 65 años")
    G["sexo"] = G["sex"].map({"F": "Mujeres", "M": "Hombres"})
    G["urg"] = np.where(G["emop"] == 1, "Urgencia", "Electiva")
    G["ebl"] = np.where(G["ebl_miss"], "Sangrado no anotado", "Sangrado anotado")
    G["tx"] = np.where(G["rbc"] > 0, "Transfusión intraoperatoria", "Sin transfusión intraoperatoria")
    R["subgrupos"] = {c: MT.por_subgrupo(G, ["gem2", "gb", "locf"], c).to_dict("records")
                      for c in ["sexo", "edad_g", "department", "approach", "urg", "ebl", "tx"]}
    # pérdida intraoperatoria estimada a posteriori frente al sangrado anotado (exploratorio)
    Lr = L2.merge(dv[["caseid", "intraop_ebl", "ebl_miss"]], on="caseid")
    rec = Lr[~Lr["ebl_miss"] & (Lr["intraop_ebl"] > 0)].copy()
    rec["cociente"] = rec["perdida_post"] / rec["intraop_ebl"]
    R["perdida"] = dict(n=int(len(rec)), cociente=_med_ric(rec["cociente"]),
                        spearman=float(spearmanr(rec["perdida_post"], rec["intraop_ebl"]).statistic),
                        no_anotado_n=int(Lr["ebl_miss"].sum()),
                        no_anotado_mediana=float(Lr.loc[Lr["ebl_miss"], "perdida_post"].median()))
    R["ess"] = {m: _med_ric(F[f"{m}_ess"]) + [float(F[f"{m}_ess"].quantile(0.1))] for m in ["gem2", "gem1"]}
    R["pit"] = {m: np.histogram(E[f"{m}_pit"], bins=10, range=(0, 1))[0].tolist() for m in ["gem2", "gem1", "pob2"]}
    return R, E


def evaluar_rapido(E, metodos=("gem2", "pob2", "gb", "gbc", "locf")):
    return resumen_metodos(E, list(metodos)).to_dict("records")


# ----------------------------------------------------------------------------- sensibilidad e IECV
def sensibilidad(d, O, tard, E, dd, dv, Dd, Dv, PG, th2_principal, mods_gb):
    S = {}
    # (1) cinética de volumen fija en valores fisiológicos y (2) nu = 10: reajuste de v0.2 en desarrollo
    for nombre, kw in [("cinetica_fija", dict(fijos={M.NOMBRES.index("log_ke"): LOG_KE_FISIO,
                                                     M.NOMBRES.index("log_kr"): LOG_KR_FISIO})),
                       ("nu10", dict(nu=10.0))]:
        th1, th2, info = ajustar_modelos(Dd, x0_v2=th2_principal, **kw)
        F, _ = pronosticos(th1, th2, dv, Dv, nu=kw.get("nu", M.NU), con_v1=False)
        Es = unir(F, PG)
        S[nombre] = dict(ajuste=info, metodos=evaluar_rapido(Es),
                         parametros=M.tabla_parametros(th2, M.NOMBRES2).to_dict("records"))
    # (3) a (6): subconjuntos de la validación, sin reajuste
    sosp = sospecha_transfusion_postop(O[O["caseid"].isin(dv["caseid"])])
    implausibles = dv.loc[dv["rbc"] >= RBC_IMPLAUSIBLE, ["caseid", "rbc"]]
    subconj = {"solo_sangrado_anotado": dv.loc[~dv["ebl_miss"], "caseid"],
               "sin_sospecha_tx_postop": dv.loc[~dv["caseid"].isin(sosp), "caseid"],
               "sin_tx_intraop": dv.loc[dv["rbc"] == 0, "caseid"],
               "sin_gr_implausibles": dv.loc[dv["rbc"] < RBC_IMPLAUSIBLE, "caseid"],
               "tx_intraop_sin_gr_implausibles": dv.loc[(dv["rbc"] > 0) & (dv["rbc"] < RBC_IMPLAUSIBLE), "caseid"]}
    for nombre, ids in subconj.items():
        sub = E[E["caseid"].isin(ids)]
        S[nombre] = dict(pacientes=int(len(ids)), metodos=evaluar_rapido(sub),
                         ic=MT.ic_por_paciente(sub, ["gem2", "gb", "locf"], pares=[("gem2", "gb"), ("gem2", "locf")]))
    S["sospecha_tx_postop_pacientes"] = int(len(sosp))
    S["gr_implausibles"] = dict(umbral=RBC_IMPLAUSIBLE, validacion=implausibles["rbc"].astype(float).tolist(),
                                desarrollo=dd.loc[dd["rbc"] >= RBC_IMPLAUSIBLE, "rbc"].astype(float).tolist())
    # (7) sin la PCR (que puede incluir valores posteriores al momento del pronóstico): mediana para todos
    import jax.numpy as jnp
    Dv0 = ({**Dv[0], "lcrp": jnp.zeros_like(Dv[0]["lcrp"])}, *Dv[1:])
    F0, _ = pronosticos(None, th2_principal, dv, Dv0, con_v1=False)
    E0 = unir(F0, PG)
    S["sin_pcr"] = dict(metodos=evaluar_rapido(E0, ("gem2",)),
                        despues_72h=dict(n=int((E0["t"] > 72).sum()), sin_pcr=MT.resumen(E0[E0["t"] > 72], "gem2"),
                                         con_pcr=MT.resumen(E[E["t"] > 72], "gem2")),
                        tardias=dict(sin_pcr=MT.resumen(F0[F0["tardia"]], "gem2")))
    # (8) sin el tope de 15 mediciones por paciente en la validación (los modelos no se reajustan)
    crp_med = float(np.nanmedian(dd["crp72"]))
    DvT = M.empaquetar(dv, O, tard, crp_med, jmax=JMAX_SIN_TOPE)
    FT, _ = pronosticos(None, th2_principal, dv, DvT, con_v1=False)
    ET = unir(FT, CP.predecir_gb(mods_gb, CP.construir_objetivos(dv, *DvT[1:])))
    S["sin_tope"] = dict(jmax=JMAX_SIN_TOPE, mediciones=int(len(ET)), pacientes=int(ET["caseid"].nunique()),
                         metodos=evaluar_rapido(ET), mediciones_principal=int(len(E)))
    return S


PLIEGUES = {
    "abierta_a_minima_invasion": ("approach", ["Open"], ["Videoscopic", "Robotic"]),
    "minima_invasion_a_abierta": ("approach", ["Videoscopic", "Robotic"], ["Open"]),
    "no_toracica_a_toracica": ("department", ["General surgery", "Urology", "Gynecology"], ["Thoracic surgery"]),
    "no_general_a_general": ("department", ["Thoracic surgery", "Urology", "Gynecology"], ["General surgery"]),
}


def validacion_interna_externa(d, O, tard, pliegues=PLIEGUES, guardar=None):
    """Ajuste completo (gemelo y gradient boosting) en un grupo de pacientes (desarrollo + validación) y
    evaluación en el grupo excluido. guardar: carpeta donde dejar los pronósticos y parámetros de cada pliegue."""
    out = {}
    for nombre, (col, a, b) in pliegues.items():
        ma, me = d[col].isin(a), d[col].isin(b)
        da, de, Da, De = particion(d, O, tard, ma, me)
        th1, th2, info = ajustar_modelos(Da)
        F, _ = pronosticos(th1, th2, de, De, con_v1=False)
        PG, info_gb, _ = gradient_boosting(da, Da, de, De)
        Ei = unir(F, PG)
        out[nombre] = dict(n_ajuste=int(len(da)), n_eval=int(len(de)), mediciones=int(len(Ei)), ajuste=info, gb=info_gb,
                           metodos=evaluar_rapido(Ei),
                           ic=MT.ic_por_paciente(Ei, ["gem2", "pob2", "gb", "gbc", "locf"],
                                                 pares=[("gem2", "gb"), ("gem2", "locf")]),
                           parametros=M.tabla_parametros(th2, M.NOMBRES2).to_dict("records"))
        if guardar:
            Ei.to_pickle(os.path.join(guardar, f"iecv_{nombre}.pkl"))
            np.save(os.path.join(guardar, f"iecv_theta_{nombre}.npy"), th2)
    return out


# ----------------------------------------------------------------------------- comparadores sencillos
def locf_empirico(paso_ajuste, y_ajuste, locf_ajuste, Ei):
    """Último valor corregido (locfq): último valor más los cuantiles empíricos de (Hb − último valor) del grupo de
    ajuste, por paso (primera, segunda y tercera o posterior Hb postoperatoria). Devuelve (Ei con locfq, cuantiles)."""
    res = np.asarray(y_ajuste, dtype=float) - np.asarray(locf_ajuste, dtype=float)
    pa, pe = np.minimum(np.asarray(paso_ajuste), 2), np.minimum(Ei["paso"].values, 2)
    qr = {k: np.quantile(res[pa == k], list(PR.CUANT)) for k in (0, 1, 2)}
    Ei = Ei.copy()
    for i, c in enumerate(PR.CUANT):
        Ei[f"locfq_q{c}"] = Ei["locf"].values + np.array([qr[k][i] for k in pe])
    Ei["locfq_media"] = Ei["locf"].values + np.array([np.median(res[pa == k]) for k in pe])
    return Ei, qr


def comparadores_sencillos(E, dd, Dd):
    """Dos referencias estimadas solo en desarrollo: el último valor corregido (locfq) y una regresión logística con
    el último valor para P(Hb < 8 g/dL) (locf_p8). Devuelve (E con las columnas nuevas, resultados)."""
    from scipy.special import expit
    TRd = CP.construir_objetivos(dd, *Dd[1:])
    a, b = MT._logistica(TRd["locf"].values - 8.0, (TRd["y"].values < 8).astype(float))      # logit P = a + b (último valor − 8)
    E, qr = locf_empirico(TRd["n_prev_post"].values, TRd["y"].values, TRd["locf"].values, E)
    E["locf_p8"] = expit(a + b * (E["locf"].values - 8.0))
    y8 = (E["y"].values < 8).astype(int)
    u = np.round(np.arange(0.02, 0.51, 0.01), 2)
    extra = dict(
        locf_logistica=dict(a=float(a), b=float(b),
                            decision=MT.decision(E, [("Último valor (regresión logística)", "locf_p8", True)]).to_dict("records"),
                            dca=MT.beneficio_neto(E["locf_p8"].values, y8, u).to_dict("records"),
                            curva=MT.curva_calibracion(E["locf_p8"].values, y8).to_dict("records")),
        locf_empirico=dict(global_=MT.resumen(E, "locfq"), estratos=MT.por_subgrupo(E, ["locfq"], "estrato").to_dict("records"),
                           residuos_desarrollo={str(k): [float(x) for x in v] for k, v in qr.items()}),
        ic_extra=MT.ic_por_paciente(E, ["gem2", "gb", "locfq"], pares=[("gem2", "locfq"), ("gb", "locfq")]),
        dif_extra=MT.bootstrap_diferencias(E, "gem2", ["locfq", "gbc"]).to_dict("records"))
    return E, extra


def analisis_adicionales(E, B=1000, semilla=5):
    """Error según el tiempo desde la Hb anterior; Hb < 8 g/dL incidente (último valor conocido >= 8 g/dL), con la
    diferencia de AUROC entre métodos por bootstrap de pacientes; y recuento de Hb < 7 g/dL."""
    from sklearn.metrics import roc_auc_score
    E = E.copy()
    E["dt_g"] = pd.cut(E["t"] - np.maximum(E["t_ultima"], 0), [-1e-9, 12, 24, 48, 1e9], labels=["≤ 12 h", "12-24 h", "24-48 h", "> 48 h"])
    out = dict(por_dt=MT.por_subgrupo(E, ["gem2", "gb", "locf", "locfq"], "dt_g").to_dict("records"))
    inc = E[E["locf"] >= 8].copy()
    inc["locf_neg"] = -inc["locf"]
    y = (inc["y"].values < 8).astype(int)
    D = MT.decision(inc, [("Gemelo v0.2 recalibrado", "gem2_p8r", True), ("Gradient boosting (clasificador)", "gb_p8", True),
                          ("Regresión logística con el último valor", "locf_p8", True)])
    idx = inc.groupby("caseid").indices
    pats = np.array(list(idx.keys()))
    rng = np.random.default_rng(semilla)
    dl, dg = [], []
    for _ in range(B):
        m = np.concatenate([idx[p] for p in rng.choice(pats, len(pats), replace=True)])
        if y[m].min() < y[m].max():
            a = roc_auc_score(y[m], inc["gem2_p8r"].values[m])
            dl.append(a - roc_auc_score(y[m], inc["locf_neg"].values[m]))
            dg.append(a - roc_auc_score(y[m], inc["gb_p8"].values[m]))
    a0 = roc_auc_score(y, inc["gem2_p8r"])
    ic = lambda v0, v: [float(v0), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    out["incidentes"] = dict(n=int(len(inc)), eventos=int(y.sum()), pacientes_evento=int(inc.loc[y == 1, "caseid"].nunique()),
                             decision=D.to_dict("records"),
                             dif_auroc_gem_locf=ic(a0 - roc_auc_score(y, inc["locf_neg"]), dl),
                             dif_auroc_gem_gb=ic(a0 - roc_auc_score(y, inc["gb_p8"]), dg))
    out["eventos_menor7"] = dict(n=int((E["y"] < 7).sum()), pacientes=int(E.loc[E["y"] < 7, "caseid"].nunique()))
    return out


def perdida_frente_a_prior(L2, dv):
    """Cuánto cambia la pérdida intraoperatoria estimada al asimilar las Hb del paciente (a posteriori / a priori)."""
    Lr = L2.merge(dv[["caseid", "intraop_ebl", "ebl_miss"]], on="caseid")
    rec = Lr[~Lr["ebl_miss"] & (Lr["intraop_ebl"] > 0)]
    coc = (Lr["perdida_post"] / Lr["perdida_prior"]).values
    return dict(n_todos=int(len(Lr)), cociente_post_prior=[float(np.median(coc)), float(np.percentile(coc, 25)), float(np.percentile(coc, 75))],
                n_anotado=int(len(rec)), spearman_post_prior_anotado=float(spearmanr(rec["perdida_post"], rec["perdida_prior"]).statistic))


def iecv_sencillos(d, O, tard, carpeta, pliegues=PLIEGUES):
    """Último valor corregido en cada pliegue de la validación interna-externa (descenso estimado en el grupo de
    ajuste), a partir de los pronósticos guardados por validacion_interna_externa()."""
    X = {}
    for nombre, (col, a, b) in pliegues.items():
        da, de, Da, De = particion(d, O, tard, d[col].isin(a), d[col].isin(b))
        TRa = CP.construir_objetivos(da, *Da[1:])
        Ei, _ = locf_empirico(TRa["n_prev_post"].values, TRa["y"].values, TRa["locf"].values,
                              pd.read_pickle(os.path.join(carpeta, f"iecv_{nombre}.pkl")))
        X[nombre] = dict(locfq=MT.resumen(Ei, "locfq"),
                         ic=MT.ic_por_paciente(Ei, ["gem2", "gb", "locfq", "locf"], pares=[("gem2", "locfq"), ("gb", "locfq"), ("gem2", "gb")]))
    return X


# ----------------------------------------------------------------------------- figura 1: dos pacientes de validación
def paneles_figura1(dv, Dv, th2, semilla=2026):
    """Trayectorias predictivas exactas hasta el día 7, sin usar la PCR, de dos pacientes de validación elegidos al azar
    entre los que tenían al menos cinco Hb postoperatorias (A: sangrado anotado >= 500 mL; B: cirugía mínimamente
    invasiva con sangrado anotado < 300 mL), en tres momentos, con la distribución de sus efectos individuales."""
    import jax.numpy as jnp
    Tv, Yv, Mkv = (np.asarray(a) for a in Dv[1:])
    dvx = dv.assign(npost=((Tv > 0) & (Tv <= 168) & (Mkv > 0)).sum(axis=1))
    rng = np.random.default_rng(semilla)
    ca = dvx[(dvx.npost >= 5) & (~dvx.ebl_miss) & (dvx.intraop_ebl >= 500)]
    cb = dvx[(dvx.npost >= 5) & (~dvx.ebl_miss) & (dvx.intraop_ebl < 300) & dvx.approach.isin(["Videoscopic", "Robotic"])]
    elegidos = [("A", ca.iloc[rng.integers(len(ca))], len(ca)), ("B", cb.iloc[rng.integers(len(cb))], len(cb))]
    malla = np.linspace(0, 168, 169)
    p2 = dict(zip(M.NOMBRES2, th2))
    sig = lambda x: 1 / (1 + np.exp(-x))
    Z = np.asarray(M.extracciones_normales(4096, 23))

    def cuantil_p(v, w, p):
        o = np.argsort(v)
        return float(v[o][np.searchsorted(np.cumsum(w[o]), p)])
    paneles, info = [], []
    for etq, p, ncand in elegidos:
        i = int(np.where(dv.caseid.values == p.caseid)[0][0])
        X1 = {k: v[i:i + 1] for k, v in Dv[0].items()}
        X1 = {**X1, "lcrp": jnp.zeros_like(X1["lcrp"])}                      # sin PCR: aún no se conoce antes de las 72 h
        tv, yv = Tv[i][Mkv[i] > 0], Yv[i][Mkv[i] > 0]
        tpost = tv[(tv > 0) & (tv <= 168)]
        omL = np.exp(p2["log_omLm"] if bool(p.ebl_miss) else p2["log_omL"])
        est = dict(perdida=(float(p.ebl_center) + np.exp(p2["log_a0"])) * np.exp(p2["muL"] + omL * Z[:, 0]),
                   oculta=np.exp(p2["muR"] + np.exp(p2["log_omR"]) * Z[:, 1]) * np.exp(p2["log_tau"]),
                   fc=sig(p2["logit_fc"] + np.exp(p2["log_omfc"]) * Z[:, 2]))
        r0 = PR.trayectoria(th2, X1, Dv[1][i:i + 1], Dv[2][i:i + 1], Dv[3][i:i + 1], -1e9, malla)
        fila = []
        for tc in (0.0, float(tpost[0]), float(tpost[2])):
            r = PR.trayectoria(th2, X1, Dv[1][i:i + 1], Dv[2][i:i + 1], Dv[3][i:i + 1], tc, malla)
            fut = (tv > tc) & (tv <= 168)
            w = r["mezcla"]["w"]
            fila.append(dict(t=malla, Q=r["Q"], t_corte=tc, to=r["to"], yo=r["yo"], tf=tv[fut], yf=yv[fut], hb0=float(p.hb0),
                             pob=r0["Q"][3], ess=r["ess"],
                             estado={k: [cuantil_p(v, w, q) for q in (0.05, 0.25, 0.5, 0.75, 0.95)] for k, v in est.items()}))
        paneles.append(fila)
        info.append(dict(etq=etq, caseid=int(p.caseid), dep=p.department, abordaje=p.approach, ebl=float(p.intraop_ebl),
                         rbc=float(p.rbc), hb0=float(p.hb0), n_candidatos=int(ncand)))
    return dict(paneles=paneles, info=info)


# ----------------------------------------------------------------------------- figuras
def filas_sensibilidad(R):
    """Filas (etiqueta, {método: EAM}) de la figura S2."""
    met3 = ("gem2", "gb", "locf")
    S = R["sensibilidad"]
    fs = lambda k: {m["metodo"]: m["mae"] for m in S[k]["metodos"] if m["metodo"] in met3}
    tx = {r["metodo"]: r["mae"] for r in R["subgrupos"]["tx"] if r["tx"] == "Transfusión intraoperatoria" and r["metodo"] in met3}
    return [("Análisis principal", {m["metodo"]: m["mae"] for m in R["global"] if m["metodo"] in met3}),
            ("10 grados de libertad", fs("nu10")), ("Cinética de volumen fija", fs("cinetica_fija")), ("Sin la PCR", fs("sin_pcr")),
            ("Sin el límite de 15 mediciones", fs("sin_tope")),
            ("Sin dos registros inverosímiles de glóbulos rojos", fs("sin_gr_implausibles")),
            ("Solo sangrado anotado", fs("solo_sangrado_anotado")), ("Sin transfusión intraoperatoria", fs("sin_tx_intraop")),
            ("Con transfusión intraoperatoria", tx), ("Sin sospecha de transfusión postoperatoria", fs("sin_sospecha_tx_postop"))]


def figuras_articulo(R, E, L2, dv, P1, salida):
    """Figuras 1-3 (1000 ppp) y S1-S3 (600 ppp) en TIFF RGB con compresión LZW, trazadas desde los resultados."""
    import io
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    from gemelo import figuras as FG
    Image.MAX_IMAGE_PIXELS = None
    FG.estilo()
    dep = {"General surgery": "cirugía general", "Thoracic surgery": "cirugía torácica", "Urology": "cirugía urológica",
           "Gynecology": "cirugía ginecológica"}
    abo = {"Open": "abierta", "Videoscopic": "videoscópica", "Robotic": "robótica"}
    titulos = [f"Paciente {i['etq']}: {dep[i['dep']]} {abo[i['abordaje']]}, sangrado anotado {FG._n(i['ebl'])} mL, "
               + (f"{i['rbc']:.0f} U de glóbulos rojos" if i["rbc"] > 0 else "sin transfusión") for i in P1["info"]]
    columnas = ["Al terminar la anestesia", "Tras la 1.ª Hb postoperatoria", "Tras la 3.ª Hb postoperatoria"]
    figs = {"Figura_1": FG.fig_gemelo(P1["paneles"], titulos, columnas), "Figura_2": FG.fig_desempeno(R, E),
            "Figura_3": FG.fig_transporte(R, R["iecv"], R["iecv_extra"]), "Figura_S1": FG.fig_pit(R),
            "Figura_S2": FG.fig_sensibilidad(filas_sensibilidad(R)), "Figura_S3": FG.fig_perdida(L2, dv)}
    for nombre, fig in figs.items():
        ppp = 600 if "_S" in nombre else 1000
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=ppp)
        buf.seek(0)
        Image.open(buf).convert("RGB").save(os.path.join(salida, nombre + ".tif"), compression="tiff_lzw", dpi=(ppp, ppp))
        plt.close(fig)


# ----------------------------------------------------------------------------- programa principal
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--bootstrap", type=int, default=100, help="réplicas del bootstrap de parámetros (0 para omitirlo)")
    args = ap.parse_args()
    os.makedirs(args.salida, exist_ok=True)
    d, O, tard, flujo = cohorte(os.path.join(args.salida, "datos"))
    dd, dv, Dd, Dv = particion(d, O, tard, d["split"] == "dev", d["split"] == "val")
    th1, th2, info = ajustar_modelos(Dd)
    F, L2 = pronosticos(th1, th2, dv, Dv)
    Fd2, _ = PR.pronosticar(th2, "v2", dd, *Dd, semilla=9)
    PG, info_gb, mods_gb = gradient_boosting(dd, Dd, dv, Dv)
    R, E = evaluar(d, O, tard, th1, th2, dd, dv, Dd, Dv, F, L2, PG, Fd2)
    E, R["extra"] = comparadores_sencillos(E, dd, Dd)
    todos = ["gem2", "gem1", "pob2", "gb", "gbc", "locf", "locfq"]
    R["ic_estratos"] = {e: MT.ic_por_paciente(sub, todos) for e, sub in E.groupby("estrato")}
    R["estratos_gbc"] = MT.por_subgrupo(E, ["gbc", "locfq"], "estrato").to_dict("records")
    R.update(flujo=flujo, caracteristicas=caracteristicas(d, O, tard), ajuste=info, gb=info_gb,
             n_gb_entrenamiento=info_gb["mediciones"], adicionales=analisis_adicionales(E),
             perdida_prior=perdida_frente_a_prior(L2, dv),
             parametros=dict(v1=M.tabla_parametros(th1, M.NOMBRES).to_dict("records"),
                             v2=M.tabla_parametros(th2, M.NOMBRES2).to_dict("records")))
    R["sensibilidad"] = sensibilidad(d, O, tard, E, dd, dv, Dd, Dv, PG, th2, mods_gb)
    R["iecv"] = validacion_interna_externa(d, O, tard, guardar=args.salida)
    R["iecv_extra"] = iecv_sencillos(d, O, tard, args.salida)
    if args.bootstrap:
        B = M.bootstrap(th2, Dd, M.extracciones_normales(512, 11), args.bootstrap, semilla=2027)
        R["bootstrap"] = M.resumen_bootstrap(th2, B)
    P1 = paneles_figura1(dv, Dv, th2)
    R["figura1"] = dict(info=P1["info"], estados=[[p["estado"] for p in fila] for fila in P1["paneles"]],
                        ess=[[p["ess"] for p in fila] for fila in P1["paneles"]])
    figuras_articulo(R, E, L2, dv, P1, args.salida)
    with open(os.path.join(args.salida, "resultados_manuscrito.json"), "w") as f:
        json.dump(R, f, ensure_ascii=False, indent=1, default=float)
    E.to_pickle(os.path.join(args.salida, "pronosticos_validacion.pkl"))


if __name__ == "__main__":
    main()
