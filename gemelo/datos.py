"""Descarga de VitalDB y construcción de la cohorte del gemelo digital de hemoglobina."""
import os
import urllib.request

import numpy as np
import pandas as pd

API = {"cases": "https://api.vitaldb.net/cases", "labs": "https://api.vitaldb.net/labs"}
NUMERICAS = ["age", "height", "weight", "bmi", "preop_hb", "intraop_ebl", "intraop_crystalloid",
             "intraop_colloid", "intraop_rbc", "intraop_ffp", "intraop_uo", "anestart", "aneend",
             "opstart", "opend", "casestart", "caseend", "dis", "adm", "emop", "icu_days"]


def descargar(carpeta):
    """Descarga los datos clínicos (cases) y de laboratorio (labs) de la API pública de VitalDB."""
    os.makedirs(carpeta, exist_ok=True)
    rutas = {}
    for nombre, url in API.items():
        ruta = os.path.join(carpeta, f"vitaldb_{nombre}.csv.gz")
        if not os.path.exists(ruta):
            req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
            with urllib.request.urlopen(req, timeout=300) as r:
                datos = r.read()
            with open(ruta, "wb") as f:
                f.write(datos)
        rutas[nombre] = ruta
    return rutas


def leer(ruta):
    with open(ruta, "rb") as f:
        comprimido = f.read(2) == b"\x1f\x8b"
    return pd.read_csv(ruta, compression="gzip" if comprimido else None)


def centro_ebl(d, mascara_ref):
    """Centro a priori del sangrado no anotado: mediana del departamento y abordaje en la referencia
    (si no existe, mediana del abordaje; si no, mediana global)."""
    ref = d[mascara_ref & ~d["ebl_miss"]]
    g2 = ref.groupby(["department", "approach"])["intraop_ebl"].median()
    g1 = ref.groupby("approach")["intraop_ebl"].median()
    glob = ref["intraop_ebl"].median()
    centro = d["intraop_ebl"].astype(float).values.copy()
    for k, (dep, app, miss) in enumerate(zip(d["department"], d["approach"], d["ebl_miss"])):
        if miss:
            centro[k] = g2.get((dep, app), g1.get(app, glob))
    return centro


def construir_cohorte(cases, labs, semilla=2026):
    c = cases.copy()
    for col in NUMERICAS:
        if col in c.columns:
            c[col] = pd.to_numeric(c[col], errors="coerce")
    c["ane_h"] = (c["aneend"] - c["anestart"]) / 3600
    L = labs.merge(c[["caseid", "anestart", "aneend"]], on="caseid", how="left")
    L["t_h"] = (L["dt"] - L["aneend"]) / 3600
    L["period"] = np.where(L["dt"] < L["anestart"], "pre", np.where(L["dt"] <= L["aneend"], "intra", "post"))
    hb = L[L["name"] == "hb"].copy()

    flujo = []
    d = c.copy()
    flujo.append(("Cirugías en VitalDB", len(d)))
    d = d[d["age"] >= 18]
    flujo.append(("Adultos (≥ 18 años)", len(d)))
    d = d.sort_values("caseid").drop_duplicates("subjectid", keep="first")   # fila completa del primer caso
    flujo.append(("Primer caso de cada paciente", len(d)))
    d = d[(d["ane_h"] > 0) & (d["ane_h"] <= 24)]
    flujo.append(("Duración de la anestesia entre 0 y 24 h", len(d)))
    pre = (hb[(hb["period"] == "pre") & (hb["dt"] > hb["anestart"] - 90 * 86400)]
           .sort_values("dt").groupby("caseid").last())
    d["hb0_lab"] = d["caseid"].map(pre["result"])
    d["hb0_dias"] = d["caseid"].map((pre["anestart"] - pre["dt"]) / 86400)
    d["hb0"] = d["hb0_lab"].fillna(d["preop_hb"])
    d = d[d["hb0"].between(5, 20)]
    flujo.append(("Hb preoperatoria disponible", len(d)))
    obs = hb[(hb["dt"] >= hb["anestart"]) & (hb["t_h"] <= 168) & hb["result"].between(3, 22)]
    npost = obs[obs["t_h"] > 0].groupby("caseid").size()
    d["n_post7"] = d["caseid"].map(npost).fillna(0).astype(int)
    d = d[d["n_post7"] >= 2]
    flujo.append(("≥ 2 Hb postoperatorias en los primeros 7 días", len(d)))

    h = d["height"] / 100
    hombre = d["sex"] == "M"
    d["bv0"] = np.where(hombre, 0.3669 * h ** 3 + 0.03219 * d["weight"] + 0.6041,
                        0.3561 * h ** 3 + 0.03308 * d["weight"] + 0.1833) * 1000          # Nadler, mL
    d["cryst"] = d["intraop_crystalloid"].fillna(0)
    d["coll"] = d["intraop_colloid"].fillna(0)
    d["rbc"] = d["intraop_rbc"].fillna(0)
    d["ffp"] = d["intraop_ffp"].fillna(0)
    d["ebl_miss"] = d["intraop_ebl"].isna()
    d = d.sort_values("subjectid").reset_index(drop=True)     # asignación aleatoria en orden de subjectid
    rng = np.random.default_rng(semilla)
    d["split"] = np.where(rng.random(len(d)) < 0.7, "dev", "val")
    d["ebl_center"] = centro_ebl(d, d["split"] == "dev")
    O = obs[obs["caseid"].isin(d["caseid"])].sort_values(["caseid", "dt"])
    tardias = hb[(hb["t_h"] > 168) & (hb["t_h"] <= 2160) & hb["caseid"].isin(d["caseid"])
                 & hb["result"].between(3, 22)]
    crp72 = L[(L["name"] == "crp") & (L["t_h"] > 0) & (L["t_h"] <= 72)].groupby("caseid")["result"].max()
    d["crp72"] = d["caseid"].map(crp72)
    return d, O, tardias, flujo
