"""Figuras del artículo (matplotlib). Tamaño final: ancho de página de 183 mm (7,2 pulgadas); texto mínimo 7 pt.

Colores fijos por método en todas las figuras: gemelo azul, gradient boosting naranja, último valor gris oscuro,
modelo sin actualización gris claro; el rojo se reserva para el umbral de 8 g/dL.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from matplotlib.ticker import FuncFormatter

AZUL, AZUL_OSC, NARANJA, GRIS, GRIS_OSC, CELESTE, NEGRO, ROJO = ("#1f5fa8", "#123c6e", "#c96a2b", "#b5b5b5", "#6f6f6f",
                                                               "#5b8fc7", "#222222", "#b03a2e")
GRIS_MED = "#8a8a8a"                              # modelo sin actualización: gris con contraste suficiente sobre blanco
FONDO_AZ, FONDO_GR = "#eaf1fa", "#f1f1f1"
BANDA80, BANDA95 = "#a9c3e2", "#dbe6f3"           # bandas opacas del gemelo (mismo azul, dos luminosidades)
BASE, NOTA, MARCA = 9, 8, 7                       # tamaños: títulos y ejes, anotaciones y leyendas, marcas de eje
COMA = FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",").replace("-", "−"))
COMA1 = FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",").replace("-", "−"))
PCT = FuncFormatter(lambda x, _: f"{100 * x:g}".replace(".", ","))
ANCHO = 7.2


def estilo():
    """Estilo común (tipografía Arial o equivalente, marco abierto, leyendas sin recuadro)."""
    plt.rcParams.update({
        "font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": BASE, "axes.titlesize": BASE,
        "axes.labelsize": BASE, "xtick.labelsize": MARCA, "ytick.labelsize": MARCA, "legend.fontsize": NOTA,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
        "ytick.major.width": 0.6, "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out",
        "ytick.direction": "out", "legend.frameon": False, "axes.titlelocation": "left", "axes.titleweight": "normal",
        "axes.titlepad": 5, "savefig.dpi": 600, "savefig.bbox": "standard", "pdf.fonttype": 42, "ps.fonttype": 42,
        "lines.solid_capstyle": "round", "figure.facecolor": "white", "axes.facecolor": "white"})


def _letra(fig, x, y, letra):
    """Letra de panel en coordenadas de figura (negrita, un punto mayor que el tamaño base)."""
    fig.text(x, y, letra, fontweight="bold", fontsize=BASE + 1, va="bottom", ha="left")


def _n(x, d=0):
    """Número con formato español (coma decimal y punto de millares)."""
    return f"{x:,.{d}f}".replace(",", "§").replace(".", ",").replace("§", ".")


# ============================================================================= figura 1: qué es y qué hace el gemelo
def _caja(ax, x, y, w, h, fc="white", ec=GRIS_OSC, lw=0.8, r=0.05):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=2))


def _flecha(ax, p0, p1, color=GRIS_OSC, lw=1.0, rad=0.0, ms=8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=4))


def _esquema(ax, alto):
    """Esquema del gemelo. El eje usa pulgadas como unidad (ANCHO × alto)."""
    ax.set_xlim(0, ANCHO); ax.set_ylim(0, alto); ax.axis("off"); ax.set_autoscale_on(False)
    yt = alto - 0.14
    for x, n, t in [(0.26, "1", "Datos al terminar la anestesia"), (2.36, "2", "Modelo semimecanístico"),
                    (5.02, "3", "Gemelo del paciente")]:
        ax.text(x, yt, f"{n}  {t}", fontsize=BASE, fontweight="bold", va="center", ha="left", color=NEGRO)
    # 1. datos de entrada
    datos = ["Hb preoperatoria", "Sexo, talla y peso", "Sangrado anotado (o ausente)", "Cristaloides y coloides",
             "Glóbulos rojos y plasma", "Duración de la anestesia"]
    h, sep, y = 0.225, 0.055, alto - 0.33
    for t in datos:
        _caja(ax, 0.08, y - h, 1.92, h, fc=FONDO_GR, ec="none", r=0.03)
        ax.text(0.16, y - h / 2, t, fontsize=NOTA, va="center", ha="left", color=NEGRO)
        y -= h + sep
    ym = (alto - 0.33 + y + sep) / 2
    _flecha(ax, (2.05, ym), (2.3, ym), lw=1.2)
    # 2. modelo semimecanístico: Hb = masa / volumen
    x0, w = 2.86, 2.0
    masa = ["− pérdida intraoperatoria", "− pérdida postoperatoria aparente", "+ transfusión de glóbulos rojos",
            "+ recuperación aparente (desde 72 h)"]
    vol = ["+ fluidos retenidos", "+ hemoderivados − sangre perdida", "→ retorno al volumen basal"]
    paso = 0.145
    hm, hv = 0.2 + paso * len(masa) + 0.05, 0.2 + paso * len(vol) + 0.05
    y_m = alto - 0.33 - hm
    y_bar = y_m - 0.09
    y_v = y_bar - 0.09 - hv
    for (yb, hb, titulo, lineas) in [(y_m, hm, "Masa de Hb (g)", masa), (y_v, hv, "Volumen intravascular (mL)", vol)]:
        _caja(ax, x0, yb, w, hb, fc=FONDO_AZ, ec=AZUL, lw=1.0)
        ax.text(x0 + 0.09, yb + hb - 0.13, titulo, fontsize=NOTA, fontweight="bold", color=AZUL_OSC, va="center", ha="left")
        for k, t in enumerate(lineas):
            ax.text(x0 + 0.09, yb + hb - 0.13 - paso * (k + 1) - 0.02, t, fontsize=NOTA, color=NEGRO, va="center", ha="left")
    ax.plot([x0, x0 + w], [y_bar, y_bar], color=AZUL_OSC, lw=1.4, solid_capstyle="butt", zorder=3)
    ax.text(x0 - 0.07, y_bar, "Hb =", fontsize=BASE, fontweight="bold", color=AZUL_OSC, va="center", ha="right")
    _flecha(ax, (x0 + w + 0.05, y_bar), (5.0, y_bar), color=AZUL, lw=1.2)
    # 3. ciclo del gemelo
    xa, wa = 5.06, 2.06
    ya, ha_ = alto - 0.33 - 0.42, 0.42
    _caja(ax, xa, ya, wa, ha_, fc=FONDO_AZ, ec=AZUL, lw=1.0)
    ax.text(xa + wa / 2, ya + ha_ / 2, "Pronóstico de la siguiente Hb\ncon su incertidumbre", fontsize=NOTA, color=AZUL_OSC,
            ha="center", va="center", linespacing=1.15)
    yc, hc = y_v, 0.42
    _caja(ax, xa, yc, wa, hc, fc=FONDO_AZ, ec=AZUL, lw=1.0)
    ax.text(xa + wa / 2, yc + hc / 2, "Actualización bayesiana:\nrepondera los pacientes virtuales", fontsize=NOTA,
            color=AZUL_OSC, ha="center", va="center", linespacing=1.15)
    ymid = (ya + yc + hc) / 2
    hd, hb_ = 0.56, 0.4
    _caja(ax, xa, ymid - hd / 2, 1.08, hd, fc=FONDO_GR, ec=GRIS_OSC)
    ax.text(xa + 0.54, ymid, "Estado del\npaciente\n(4 efectos)", fontsize=NOTA, ha="center", va="center", linespacing=1.12)
    xb, wb = xa + wa - 0.72, 0.72
    _caja(ax, xb, ymid - hb_ / 2, wb, hb_, fc="white", ec=NEGRO, lw=1.0)
    ax.text(xb + wb / 2, ymid, "Nueva Hb\nmedida", fontsize=NOTA, fontweight="bold", ha="center", va="center", linespacing=1.12)
    _flecha(ax, (xa + 0.54, ymid + hd / 2 + 0.02), (xa + 0.54, ya - 0.02), color=AZUL, lw=1.2)                # estado → pronóstico
    _flecha(ax, (xb + wb / 2, ya - 0.02), (xb + wb / 2, ymid + hb_ / 2 + 0.02), color=NEGRO, lw=1.0)           # pronóstico → medición
    _flecha(ax, (xb + wb / 2, ymid - hb_ / 2 - 0.02), (xb + wb / 2, yc + hc + 0.02), color=NEGRO, lw=1.0)      # medición → actualización
    _flecha(ax, (xa + 0.54, yc + hc + 0.02), (xa + 0.54, ymid - hd / 2 - 0.02), color=AZUL, lw=1.2)            # actualización → estado


def fig_gemelo(paneles, filas_titulo, columnas_titulo):
    """Figura 1. Arriba, esquema del gemelo; abajo, el gemelo en dos pacientes de validación.

    paneles[i][j] = dict(t=malla (h), Q=cuantiles 7 x malla, t_corte, to, yo (Hb usadas), tf, yf (Hb posteriores),
    hb0, pob=mediana del modelo sin actualización en la malla). Q[0] y Q[6]: límites del intervalo del 95 %; Q[1] y Q[5]: del 80 %."""
    nf, nc = len(paneles), len(paneles[0])
    alto_esq, alto_fila, alto_ley = 2.12, 2.02, 0.62
    alto = alto_esq + 0.12 + nf * (alto_fila + 0.5) + alto_ley
    fig = plt.figure(figsize=(ANCHO, alto))
    f = lambda pulg: pulg / alto                                         # pulgadas → fracción de la altura
    ax0 = fig.add_axes([0, 1 - f(alto_esq), 1, f(alto_esq)])
    _esquema(ax0, alto_esq)
    izq, der, sep = 0.085, 0.99, 0.018
    wp = (der - izq - sep * (nc - 1)) / nc
    axes = np.empty((nf, nc), dtype=object)
    for i in range(nf):
        y_sup = 1 - f(alto_esq + 0.12 + i * (alto_fila + 0.5) + 0.5)
        for j in range(nc):
            axes[i, j] = fig.add_axes([izq + j * (wp + sep), y_sup - f(alto_fila) + f(0.3), wp, f(alto_fila) - f(0.3)],
                                      sharex=axes[0, 0] if (i or j) else None, sharey=axes[i, 0] if j else None)
        fig.text(izq, y_sup + f(0.27), filas_titulo[i], fontsize=BASE, fontweight="bold", color=AZUL_OSC, ha="left", va="bottom")
        _letra(fig, 0.004, y_sup + f(0.25), "bcdefg"[i])
    _letra(fig, 0.004, 1 - f(0.235), "a")
    for i in range(nf):
        for j in range(nc):
            ax, p = axes[i, j], paneles[i][j]
            x = p["t"] / 24
            m = p["t"] >= p["t_corte"] - 1e-9
            for (a, b), tono in zip([(0, 6), (1, 5)], [BANDA95, BANDA80]):
                ax.fill_between(x[m], p["Q"][a][m], p["Q"][b][m], color=tono, lw=0, zorder=1)
            if p.get("pob") is not None and p["t_corte"] > 0:
                ax.plot(x[m], p["pob"][m], color=GRIS_OSC, lw=0.9, ls=(0, (4, 2)), zorder=3)
            ax.plot(x[m], p["Q"][3][m], color=AZUL_OSC, lw=1.5, zorder=4)
            ax.axhline(8, color=ROJO, lw=0.9, zorder=2)
            if p["t_corte"] > 0:
                ax.axvspan(0, p["t_corte"] / 24, color=FONDO_GR, lw=0, zorder=0)
            ax.plot(p["tf"] / 24, p["yf"], "o", mfc="white", mec=NEGRO, mew=0.9, ms=4.2, zorder=6, clip_on=False)
            ax.plot(p["to"] / 24, p["yo"], "o", color=NEGRO, ms=4.4, zorder=7, clip_on=False)
            ax.text(0.97, 0.96, f"Ancho del intervalo del 80 % al día 7: {_n(p['Q'][5][-1] - p['Q'][1][-1], 1)} g/dL",
                    transform=ax.transAxes, ha="right", va="top", fontsize=MARCA, color=NEGRO, zorder=8)
            ax.set_xlim(-0.12, 7.12); ax.set_xticks(range(8))
            ax.yaxis.set_major_formatter(COMA)
            ax.tick_params(labelbottom=(i == nf - 1), labelleft=(j == 0))
            if j == 0:
                ax.set_ylabel("Hb (g/dL)")
            ax.set_title(columnas_titulo[j], loc="left", fontsize=NOTA, color=NEGRO)
        lo = min(min(p["Q"][0].min() for p in paneles[i]), 8, min(np.min(np.r_[p["yf"], p["yo"]]) for p in paneles[i]))
        hi = max(max(p["Q"][6][p["t"] >= p["t_corte"]].max() for p in paneles[i]), max(np.max(np.r_[p["yf"], p["yo"]]) for p in paneles[i]))
        axes[i, 0].set_ylim(np.floor(lo - 0.3), np.ceil(hi + 0.9))
    axes[nf - 1, nc // 2].set_xlabel("Días desde el fin de la anestesia")
    h = [Line2D([], [], color=AZUL_OSC, lw=1.5), Patch(fc=BANDA80, lw=0), Patch(fc=BANDA95, lw=0),
         Line2D([], [], color=GRIS_OSC, lw=0.9, ls=(0, (4, 2))),
         Line2D([], [], marker="o", color=NEGRO, ls="none", ms=4.4), Line2D([], [], marker="o", mfc="white", mec=NEGRO, ls="none", ms=4.2),
         Line2D([], [], color=ROJO, lw=0.9)]
    l = ["Mediana del gemelo", "Intervalo predictivo del 80 %", "Intervalo predictivo del 95 %", "Mediana sin actualización",
         "Hb ya conocida", "Hb aún no medida", "Umbral de 8 g/dL"]
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6, handlelength=1.8, labelspacing=0.35)
    return fig


# ============================================================================= figura 2: desempeño en la validación
ORDEN_ESTRATOS = ["1.ª Hb postoperatoria", "2.ª Hb postoperatoria", "3.ª o posterior"]
# método: (etiqueta, color, marcador, relleno, estilo de línea)
ESTILO = {"gem2": ("Gemelo", AZUL, "o", True, "-"), "gb": ("Gradient boosting", NARANJA, "s", True, "-"),
          "gbc": ("Gradient boosting sin calibrar", NARANJA, "s", False, "-"), "locf": ("Último valor", GRIS_OSC, "^", True, "-"),
          "locfq": ("Último valor corregido", GRIS_OSC, "^", False, (0, (4, 2))),
          "pob2": ("Modelo sin actualización", GRIS_MED, "D", False, (0, (1.5, 1.5)))}


def _marca(ax, x, y, m, li=None, ls=None, horizontal=False, ms=5.2, z=5):
    """Punto de un método con su intervalo de confianza (li, ls)."""
    _, c, mk, lleno, _ = ESTILO[m]
    if li is not None:
        (ax.plot([li, ls], [y, y], color=c, lw=1.0, zorder=z - 1, solid_capstyle="butt") if horizontal
         else ax.plot([x, x], [li, ls], color=c, lw=1.0, zorder=z - 1, solid_capstyle="butt"))
    ax.plot([x], [y], marker=mk, ms=ms, mfc=c if lleno else "white", mec=c, mew=1.1, ls="none", zorder=z)


def _leyenda(fig, metodos, y=0.0, ncol=3, extra=()):
    h = [Line2D([], [], color=ESTILO[m][1], marker=ESTILO[m][2], ms=5.2, mfc=ESTILO[m][1] if ESTILO[m][3] else "white",
                mec=ESTILO[m][1], mew=1.1, lw=1.3, ls=ESTILO[m][4]) for m in metodos] + [e[0] for e in extra]
    fig.legend(h, [ESTILO[m][0] for m in metodos] + [e[1] for e in extra], loc="lower center", bbox_to_anchor=(0.5, y), ncol=ncol,
               columnspacing=1.6, handlelength=2.2, labelspacing=0.4)


def _wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fig_desempeno(R, E):
    """Figura 2. a) EAM según las Hb postoperatorias ya conocidas; b) cobertura observada menos nominal;
    c) calibración de P(Hb < 8 g/dL); d) curva de decisión. Intervalos de confianza del 95 % por paciente."""
    fig, axs = plt.subplots(2, 2, figsize=(ANCHO, 6.0))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.94, bottom=0.2, wspace=0.3, hspace=0.52)
    (a, b), (c, d) = axs
    # a) error por estrato
    ICE = R["ic_estratos"]
    for m, dx in [("pob2", -0.09), ("locf", -0.03), ("gem2", 0.03), ("gb", 0.09)]:
        v = np.array([ICE[e][f"{m}_mae"] for e in ORDEN_ESTRATOS])
        x = np.arange(3) + dx
        a.plot(x, v[:, 0], color=ESTILO[m][1], lw=1.6 if m == "gem2" else 1.1, ls=ESTILO[m][4], zorder=3)
        for k in range(3):
            _marca(a, x[k], v[k, 0], m, v[k, 1], v[k, 2])
    a.set_xticks(range(3)); a.set_xticklabels(["1.ª", "2.ª", "3.ª o posterior"]); a.set_xlim(-0.35, 2.35)
    a.set_xlabel("Hb postoperatoria pronosticada"); a.set_ylabel("Error absoluto medio (g/dL)")
    a.set_ylim(0.5, 1.36); a.yaxis.set_major_formatter(COMA1)
    a.set_title("Exactitud según las mediciones ya conocidas")
    # b) cobertura observada − nominal
    IC, ICX = R["ic"], R["extra"]["ic_extra"]
    for g, (niv, k) in enumerate([(50, "cob50"), (80, "cob80"), (95, "cob95")]):
        for m, dx in [("gem2", -0.24), ("gb", -0.08), ("gbc", 0.08), ("locfq", 0.24)]:
            v = (ICX if m == "locfq" else IC)[f"{m}_{k}"]
            _marca(b, g + dx, 100 * v[0] - niv, m, 100 * v[1] - niv, 100 * v[2] - niv)
    b.axhline(0, color=NEGRO, lw=0.7, zorder=1)
    b.set_xticks(range(3)); b.set_xticklabels(["50 %", "80 %", "95 %"]); b.set_xlim(-0.5, 2.5); b.set_ylim(-6, 4.5)
    b.set_xlabel("Nivel nominal del intervalo predictivo"); b.set_ylabel("Cobertura observada − nominal\n(puntos porcentuales)")
    b.yaxis.set_major_formatter(COMA)
    b.text(2.47, -0.25, "nominal", fontsize=NOTA, color=NEGRO, ha="right", va="top")
    b.set_title("Calibración de los intervalos predictivos")
    # c) calibración de la probabilidad de Hb < 8 g/dL
    y8 = (E["y"].values < 8).astype(int)
    bordes = np.array([0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0])
    c.set_xscale("function", functions=(np.sqrt, np.square)); c.set_yscale("function", functions=(np.sqrt, np.square))
    c.plot([0, 1], [0, 1], color=NEGRO, lw=0.7, zorder=1)
    for m, col in [("locfq", "locf_p8"), ("gb", "gb_p8"), ("gem2", "gem2_p8r")]:
        p = E[col].values; g = np.digitize(p, bordes[1:-1])
        px, py, lo, hi = [], [], [], []
        for k in range(len(bordes) - 1):
            mk = g == k
            if mk.sum() >= 20:
                l, h = _wilson(y8[mk].sum(), mk.sum())
                px.append(p[mk].mean()); py.append(y8[mk].mean()); lo.append(l); hi.append(h)
        c.plot(px, py, color=ESTILO[m][1], lw=1.6 if m == "gem2" else 1.1, ls=ESTILO[m][4], zorder=3)
        for x_, y_, l_, h_ in zip(px, py, lo, hi):
            _marca(c, x_, y_, m, l_, h_)
    c.set_xlim(0, 1.0); c.set_ylim(0, 1.0); c.set_box_aspect(1)
    marcas = [0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    c.set_xticks(marcas); c.set_yticks(marcas); c.xaxis.set_major_formatter(PCT); c.yaxis.set_major_formatter(PCT)
    c.set_xlabel("Probabilidad pronosticada de Hb < 8 g/dL (%)"); c.set_ylabel("Frecuencia observada (%)")
    c.text(0.975, 0.035, "diagonal: calibración ideal", transform=c.transAxes, fontsize=NOTA, color=NEGRO, ha="right", va="bottom")
    c.set_title("Hb < 8 g/dL: calibración de la probabilidad")
    # d) curva de decisión
    u = np.array([r["umbral"] for r in R["dca"]["gem2_p8r"]])
    todos = 100 * np.array([r["todos"] for r in R["dca"]["gem2_p8r"]])
    d.plot(100 * u, todos, color=GRIS, lw=1.0, zorder=2); d.axhline(0, color=NEGRO, lw=0.7, zorder=1)
    for m, datos in [("locfq", R["extra"]["locf_logistica"]["dca"]), ("gb", R["dca"]["gb_p8"]), ("gem2", R["dca"]["gem2_p8r"])]:
        v = 100 * np.array([r["modelo"] for r in datos])
        d.plot(100 * u, v, color=ESTILO[m][1], lw=1.6 if m == "gem2" else 1.1, ls=ESTILO[m][4], zorder=3)
        k = np.arange(3, len(u), 9)
        d.plot(100 * u[k], v[k], marker=ESTILO[m][2], ms=5.2, mfc=ESTILO[m][1] if ESTILO[m][3] else "white", mec=ESTILO[m][1],
               mew=1.1, ls="none", zorder=4)
    d.set_xlim(1, 51); d.set_ylim(-0.6, 3.4); d.yaxis.set_major_formatter(COMA)
    d.set_xlabel("Umbral de probabilidad para actuar (%)"); d.set_ylabel("Beneficio neto\n(por 100 mediciones)")
    d.text(6.3, -0.42, "actuar en todos", fontsize=NOTA, color=GRIS_OSC, ha="left", va="center")
    d.text(50.5, 0.08, "actuar en nadie", fontsize=NOTA, color=NEGRO, ha="right", va="bottom")
    d.set_title("Hb < 8 g/dL: curva de decisión")
    for ax, letra, x_ in zip([a, b, c, d], "abcd", [0.004, 0.512, 0.004, 0.512]):
        _letra(fig, x_, ax.get_position().y1 + 0.012, letra)
    _leyenda(fig, ["gem2", "gb", "gbc", "locf", "locfq", "pob2"], ncol=3)
    return fig


# ============================================================================= figura 3: traslado entre tipos de cirugía
PLIEGUES_ETQ = [("abierta_a_minima_invasion", "Abierta → mínimamente invasiva"), ("minima_invasion_a_abierta", "Mínimamente invasiva → abierta"),
                ("no_toracica_a_toracica", "No torácica → torácica"), ("no_general_a_general", "No general → general")]


def fig_transporte(R, IE, IX):
    """Figura 3. EAM y cobertura de los intervalos del 80 y 95 % en la partición aleatoria y en los cuatro pliegues
    de la validación interna-externa (ajuste en un grupo → evaluación en el excluido), con IC del 95 % por paciente."""
    filas = [("Partición aleatoria", f"{_n(R['global'][0]['pacientes'])} pacientes de validación",
              {**R["ic"], **{k: v for k, v in R["extra"]["ic_extra"].items() if k.startswith("locfq")}})]
    for k, etq in PLIEGUES_ETQ:
        filas.append((etq, f"ajuste en {_n(IE[k]['n_ajuste'])} → evaluación en {_n(IE[k]['n_eval'])} pacientes",
                      {**IE[k]["ic"], **{a: b for a, b in IX[k]["ic"].items() if a.startswith("locfq")}}))
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 3.75), sharey=True)
    fig.subplots_adjust(left=0.335, right=0.985, top=0.885, bottom=0.275, wspace=0.12)
    y0 = np.arange(len(filas))[::-1].astype(float)
    conf = [("mae", ["locf", "locfq", "gem2", "gb"], None, "EAM (g/dL)", "Error absoluto medio", 1),
            ("cob80", ["locfq", "gem2", "gb"], 80, "Cobertura observada (%)", "Intervalo del 80 %", 100),
            ("cob95", ["locfq", "gem2", "gb"], 95, "Cobertura observada (%)", "Intervalo del 95 %", 100)]
    for ax, (k, mets, nominal, xlabel, titulo, esc) in zip(axs, conf):
        if nominal:
            ax.axvline(nominal, color=NEGRO, lw=0.7, zorder=1)
        dy = np.linspace(0.27, -0.27, len(mets))
        for i, (_, _, ic) in enumerate(filas):
            for m, d_ in zip(mets, dy):
                v = ic[f"{m}_{k}"]
                _marca(ax, None, y0[i] + d_, m, esc * v[1], esc * v[2], horizontal=True)
                ax.plot([esc * v[0]], [y0[i] + d_], marker=ESTILO[m][2], ms=5.2, mfc=ESTILO[m][1] if ESTILO[m][3] else "white",
                        mec=ESTILO[m][1], mew=1.1, ls="none", zorder=5)
        for yy in y0[:-1] - 0.5:
            ax.axhline(yy, color=FONDO_GR, lw=0.8, zorder=0)
        ax.axhspan(y0[0] - 0.5, y0[0] + 0.5, color=FONDO_GR, lw=0, zorder=0)
        ax.set_xlabel(xlabel); ax.xaxis.set_major_formatter(COMA)
        bb = ax.get_position(); fig.text(bb.x0 + 0.024, bb.y1 + 0.03, titulo, fontsize=BASE, ha="left", va="bottom", color=NEGRO)
        ax.set_ylim(-0.55, len(filas) - 0.45); ax.tick_params(left=False)
    axs[0].set_xlim(0.5, 0.9); axs[1].set_xlim(66, 94); axs[2].set_xlim(86, 100)
    axs[1].set_xticks([70, 80, 90]); axs[2].set_xticks([88, 92, 95, 100][:4])
    axs[0].set_yticks(y0); axs[0].set_yticklabels(["" for _ in filas])
    tr = axs[0].get_yaxis_transform()
    for i, (etq, sub, _) in enumerate(filas):
        axs[0].text(-0.06, y0[i] + 0.13, etq, transform=tr, ha="right", va="center", fontsize=BASE, color=NEGRO)
        axs[0].text(-0.06, y0[i] - 0.2, sub, transform=tr, ha="right", va="center", fontsize=MARCA, color=GRIS_OSC)
    for ax, letra in zip(axs, "abc"):
        bb = ax.get_position()
        _letra(fig, bb.x0 - 0.004, bb.y1 + 0.027, letra)
    _leyenda(fig, ["gem2", "gb", "locf", "locfq"], ncol=5, extra=[(Line2D([], [], color=NEGRO, lw=0.7), "Cobertura nominal")])
    return fig


# ============================================================================= figuras suplementarias
def fig_pit(R):
    """Figura S1. Histogramas de los valores PIT en la validación."""
    fig, axs = plt.subplots(1, 3, figsize=(ANCHO, 2.5), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.2, wspace=0.16)
    for ax, (m, etq, col), letra in zip(axs, [("gem2", "Gemelo v0.2", AZUL), ("gem1", "Gemelo v0.1", CELESTE),
                                             ("pob2", "Modelo sin actualización", GRIS_MED)], "abc"):
        h = np.array(R["pit"][m], dtype=float)
        ax.bar(np.arange(10) / 10 + 0.05, h / h.sum() * 10, width=0.092, color=col)
        ax.axhline(1, color=NEGRO, lw=0.7, ls=(0, (3, 2)))
        ax.set_title(etq); ax.set_xlabel("Valor PIT"); ax.xaxis.set_major_formatter(COMA); ax.set_xlim(0, 1)
        bb = ax.get_position(); _letra(fig, bb.x0 - 0.03 if letra != "a" else 0.004, bb.y1 + 0.03, letra)
    axs[0].set_ylabel("Densidad relativa"); axs[0].yaxis.set_major_formatter(COMA)
    return fig


def fig_perdida(L2, dv):
    """Figura S3. Pérdida intraoperatoria estimada por el gemelo (a posteriori) frente al sangrado anotado, con la
    estimación a priori (antes de usar las Hb del paciente) como referencia."""
    Lr = L2.merge(dv[["caseid", "intraop_ebl", "ebl_miss"]], on="caseid")
    rec = Lr[~Lr["ebl_miss"] & (Lr["intraop_ebl"] > 0)].sort_values("intraop_ebl")
    x, y, y0 = rec["intraop_ebl"].values, rec["perdida_post"].values, rec["perdida_prior"].values
    fig, ax = plt.subplots(figsize=(3.5, 3.6))
    fig.subplots_adjust(left=0.2, right=0.96, top=0.9, bottom=0.27)
    ax.scatter(x, y, s=7, color=AZUL, alpha=0.35, lw=0, zorder=3)
    ax.plot(x, y0, color=NARANJA, lw=1.4, zorder=4)
    x0, x1 = 6, max(x.max(), y.max()) * 1.6
    ax.plot([x0, x1], [x0, x1], color=NEGRO, lw=0.7, ls=(0, (3, 2)), zorder=2)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(x0, x1); ax.set_ylim(20, x1)
    ax.set_xticks([10, 100, 1000, 10000]); ax.set_xticklabels(["10", "100", "1.000", "10.000"])
    ax.set_yticks([100, 1000, 10000]); ax.set_yticklabels(["100", "1.000", "10.000"])
    ax.set_xlabel("Sangrado anotado (mL)"); ax.set_ylabel("Pérdida intraoperatoria estimada (mL)")
    h = [Line2D([], [], marker="o", color=AZUL, alpha=0.6, ls="none", ms=3.5), Line2D([], [], color=NARANJA, lw=1.4),
         Line2D([], [], color=NEGRO, lw=0.7, ls=(0, (3, 2)))]
    fig.legend(h, ["A posteriori (con las Hb del paciente)", "A priori (sin ellas)", "Igualdad"], loc="lower center",
               bbox_to_anchor=(0.5, 0.0), ncol=2, columnspacing=1.2, handlelength=1.8, labelspacing=0.3)
    return fig


def fig_sensibilidad(filas):
    """Figura S2. EAM del gemelo, del gradient boosting y del último valor en los análisis de sensibilidad.
    filas: [(etiqueta, {método: EAM})]."""
    fig, ax = plt.subplots(figsize=(ANCHO, 0.36 * len(filas) + 1.25))
    fig.subplots_adjust(left=0.47, right=0.97, top=0.97, bottom=(0.95) / (0.36 * len(filas) + 1.25))
    y = np.arange(len(filas))[::-1]
    for yy, (etq, v) in zip(y, filas):
        vals = [v[m] for m in ("gem2", "gb", "locf") if m in v]
        ax.plot([min(vals), max(vals)], [yy, yy], color=GRIS, lw=0.8, zorder=1)
        for m in ("locf", "gb", "gem2"):
            if m in v:
                _marca(ax, v[m], yy, m)
    ax.set_yticks(y); ax.set_yticklabels([e for e, _ in filas], fontsize=NOTA); ax.tick_params(left=False)
    ax.set_xlabel("Error absoluto medio (g/dL)"); ax.xaxis.set_major_formatter(COMA); ax.set_ylim(-0.6, len(filas) - 0.4)
    xs = [x for _, v in filas for x in v.values()]
    ax.set_xlim(np.floor(min(xs) * 20) / 20 - 0.02, np.ceil(max(xs) * 20) / 20 + 0.02)
    _leyenda(fig, ["gem2", "gb", "locf"], ncol=3)
    return fig
