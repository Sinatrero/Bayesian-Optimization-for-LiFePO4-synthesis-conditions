"""Paso 2: gráficas a partir de resultados/ (correr después de ejecutar_validacion.py).

Genera en resultados/figuras/:
  1_comparacion_kernels.png   2_curva_aprendizaje.png   3_predicho_vs_real.png
  4_relevancia_variables.png  5_efectos_parciales.png   6_modos_laboratorio.png
"""
import json
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datos.carga import RAIZ, Transformador, cargar_config
from lab_virtual.laboratorio import crear_laboratorio
from modelo.gp import ModeloGP

warnings.filterwarnings("ignore")
RES = RAIZ / "resultados"
FIG = RES / "figuras"
FIG.mkdir(parents=True, exist_ok=True)

# Paleta (categórica en orden fijo) y tinta
AZUL, NARANJA, AQUA, AMARILLO, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
TINTA, TINTA2, GRIS, FONDO = "#0b0b0b", "#52514e", "#b8b7b2", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
    "axes.edgecolor": GRIS, "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "legend.frameon": False, "lines.linewidth": 2,
})

cfg = cargar_config()
tr = Transformador(cfg)
tab = pd.read_csv(RES / "comparacion_kernels.csv")
res = json.load(open(RES / "resumen.json", encoding="utf-8"))
datos = pd.read_csv(RES / "datos_usados.csv")
elegido = res["kernel_elegido"]
BASE = "Constante (línea base)"


def guardar(fig, nombre, abajo=0.0):
    fig.tight_layout(rect=(0, abajo, 1, 1))
    fig.savefig(FIG / nombre, dpi=200)
    plt.close(fig)
    print("  ", nombre)


# 1) Comparación de kernels -----------------------------------------------------
t = tab.sort_values("NLPD", ascending=False).reset_index(drop=True)
fig, axs = plt.subplots(1, 3, figsize=(14, 5.6), sharey=True, gridspec_kw=dict(wspace=0.08))
ypos = np.arange(len(t))
col = [NARANJA if n == elegido else (GRIS if n == BASE else AZUL) for n in t["nombre"]]
for ax, m, de, titulo, xl in [
        (axs[0], "NLPD", "NLPD_de", "NLPD (agrupada) — criterio principal", "NLPD (menor es mejor)"),
        (axs[1], "RMSE", "RMSE_de", "RMSE (agrupada)", "RMSE (mAh/g)"),
        (axs[2], "R2", "R2_de", "R²: agrupada vs aleatoria", "R²")]:
    ax.barh(ypos, t[m], xerr=t[de], color=col, height=0.6, error_kw=dict(ecolor=TINTA2, lw=1))
    ax.set_title(titulo, loc="left")
    ax.set_xlabel(xl)
    if m == "R2":
        ax.scatter(t["R2_aleatorio"], ypos, marker="D", s=36, color=AQUA, zorder=3,
                   edgecolor=FONDO, linewidth=1.5, label="5-fold aleatorio (como Ortner)")
        ax.axvline(0, color=TINTA2, lw=1)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.legend(loc="lower left", fontsize=8)
    else:
        lo = t[m].min() - 3 * t[de].max()
        ax.set_xlim(lo, t[m].max() + 2 * t[de].max())
axs[0].set_yticks(ypos, t["nombre"])
fig.text(0.01, 0.01, "Naranja = kernel elegido · gris = línea base (predecir la media) · barras de error = ±1 DE entre repeticiones",
         fontsize=8, color=TINTA2)
guardar(fig, "1_comparacion_kernels.png", abajo=0.07)

# 2) Curva de aprendizaje --------------------------------------------------------
cu = pd.read_csv(RES / "curvas_aprendizaje.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.8))
mostrar = [elegido] + [k for k in ["Matérn 5/2 ARD", "RBF ARD + RQ"] if k != elegido]
for k, c in zip(mostrar, [NARANJA, AZUL, AQUA]):
    g = cu[cu["kernel"] == k].groupby("n")["RMSE"].agg(["mean", "std"])
    ax.plot(g.index, g["mean"], marker="o", ms=6, color=c, label=k)
    ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=c, alpha=0.12, lw=0)
gb = cu[cu["kernel"] == elegido].groupby("n")["RMSE_media"].mean()
ax.plot(gb.index, gb.values, ls="--", color=TINTA2, lw=1.5, label="Predecir la media")
ax.set_xlabel("Filas de entrenamiento")
ax.set_ylabel("RMSE en artículos no vistos (mAh/g)")
ax.set_title("Curva de aprendizaje (validación agrupada por artículo)", loc="left")
ax.legend(fontsize=9)
guardar(fig, "2_curva_aprendizaje.png")

# 3) Predicho vs real (validación anidada) --------------------------------------
pa = pd.read_csv(RES / "predicciones_anidada.csv")
g = pa.groupby("idx").agg(y=("y", "first"), mu=("mu", "mean"), sd=("sd", "mean")).reset_index()
g["articulo"] = datos.loc[g["idx"], "grupo"].to_numpy()
fig, ax = plt.subplots(figsize=(6.2, 6))
ax.errorbar(g["y"], g["mu"], yerr=1.96 * g["sd"], fmt="o", ms=6, color=AZUL, ecolor=GRIS,
            elinewidth=1, mec=FONDO, mew=1.2)
lim = [min(g["y"].min(), (g["mu"] - 1.96 * g["sd"]).min()) - 5, max(175, (g["mu"] + 1.96 * g["sd"]).max() + 5)]
ax.plot(lim, lim, color=TINTA2, lw=1)
ax.axhline(g["y"].mean(), color=NARANJA, lw=1.2, ls="--")
ax.text(lim[0] + 2, g["y"].mean() + 1.5, "media de los datos", color=TINTA2, fontsize=8)
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Q real (mAh/g)")
ax.set_ylabel("Q predicha (mAh/g), IC95")
an = res["anidada"]
ax.set_title("Predicción de artículos no vistos (validación anidada)", loc="left")
ax.text(0.02, 0.97, f"RMSE {an['RMSE']:.1f} mAh/g · R² {an['R2']:.2f} · cobertura IC95 {an['cobertura95']:.0%}",
        transform=ax.transAxes, va="top", fontsize=9, color=TINTA)
for _, r in g.iterrows():
    if abs(r["y"] - r["mu"]) > 30:
        ax.annotate(r["articulo"], (r["y"], r["mu"]), xytext=(5, -10), textcoords="offset points",
                    fontsize=7.5, color=TINTA2)
guardar(fig, "3_predicho_vs_real.png")

# 4) Relevancia de variables (1 / escala de longitud) ----------------------------
from sklearn.utils import check_random_state  # noqa: F401  (solo para fijar import)
X = tr.a_modelo(datos)
y = datos["Q"].to_numpy()
fig, ax = plt.subplots(figsize=(7.5, 4.8))
kers = [elegido] + [k for k in ["Matérn 5/2 ARD", "RBF ARD"] if k != elegido]
w = 0.8 / len(kers)
etiquetas = ["log t", "Fracción agua", "Li:Fe", "P:Fe", "log [Li]"]
for i, (k, c) in enumerate(zip(kers, [NARANJA, AZUL, AQUA])):
    m = ModeloGP(k, 10).ajustar(X, y)
    ls = np.array(m.escalas_longitud()["valores"], float)
    ax.bar(np.arange(5) + (i - (len(kers) - 1) / 2) * w, 1 / ls, width=w * 0.92, color=c, label=k)
ax.set_xticks(np.arange(5), etiquetas)
ax.set_ylabel("Relevancia = 1 / escala de longitud")
ax.set_title("¿Qué variables usa el modelo?", loc="left")
fig.text(0.01, 0.01, "Escala en el tope (20) ⇒ relevancia ≈ 0.05: el modelo no encuentra efecto de esa variable. "
        "Kernels 'iso' usan una sola escala para todas.", fontsize=8, color=TINTA2)
ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
guardar(fig, "4_relevancia_variables.png", abajo=0.05)

# 5) Efectos parciales (media ± IC95 de una medición) -----------------------------
lab = crear_laboratorio("media", 0, ruido=False)
ref = {"t_h": 4, "agua": 0.25, "Li_Fe": 3, "P_Fe": 1, "Li_M": 0.6}
rangos = {"t_h": np.logspace(np.log10(1 / 60), np.log10(24), 60), "agua": np.linspace(0, 1, 60),
          "Li_Fe": np.linspace(1, 3.2, 60), "P_Fe": np.linspace(1, 1.5, 60),
          "Li_M": np.logspace(np.log10(0.05), np.log10(3), 60)}
nombres = dict(zip(tr.alias, ["t síntesis (h)", "Fracción agua (v/v)", "Li:Fe", "P:Fe", "[Li] (mol/L)"]))
fig, axs = plt.subplots(1, 5, figsize=(16, 3.8), sharey=True)
for ax, (a, grid) in zip(axs, rangos.items()):
    conds = [dict(ref, **{a: v}) for v in grid]
    p = lab.predecir(conds)
    ax.fill_between(grid, p["IC95_inf"], p["IC95_sup"], color=AZUL, alpha=0.15, lw=0)
    ax.plot(grid, p["Q_media"], color=AZUL)
    ext = p["extrapolacion"].to_numpy()
    if ext.any():
        ax.plot(grid[ext], p["Q_media"][ext], color=AZUL, ls=":", lw=2.5)
    j = tr.alias.index(a)
    ax.scatter(datos[tr.nombres[j]], datos["Q"], s=10, color=GRIS, zorder=0)
    if a in ("t_h", "Li_M"):
        ax.set_xscale("log")
    ax.axvline(ref[a], color=NARANJA, lw=1, ls="--")
    ax.set_xlabel(nombres[a])
    ax.set_ylim(40, 200)
axs[0].set_ylabel("Q (mAh/g)")
axs[0].set_title("Efecto de cada variable", loc="left")
fig.text(0.01, 0.01, "Las demás variables fijas en el punto de referencia (línea naranja): t = 4 h, agua = 0.25, Li:Fe = 3, "
         "P:Fe = 1, [Li] = 0.6 M. Banda = IC95 de una medición; línea punteada = extrapolación. "
         "Puntos grises = todos los datos (no condicionados).", fontsize=8, color=TINTA2)
guardar(fig, "5_efectos_parciales.png", abajo=0.08)

# 6) Modos del laboratorio: media vs muestras --------------------------------------
grid = np.linspace(0, 1, 50)
conds = [dict(ref, agua=v) for v in grid]
p = lab.predecir(conds)
fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.fill_between(grid, p["Q_media"] - 1.96 * (p["IC95_sup"] - p["Q_media"]) / 1.96,
                p["IC95_sup"], color=GRIS, alpha=0.25, lw=0, label="IC95 de una medición")
for s, c in zip(range(1, 5), [AZUL, AQUA, AMARILLO, MAGENTA]):
    lm = crear_laboratorio("muestra", s, ruido=False)
    q = [r.Q_funcion for r in lm.ensayar(conds)]
    ax.plot(grid, q, color=c, lw=1.6, label=f"modo muestra, semilla {s}")
ax.plot(grid, p["Q_media"], color=TINTA, lw=2.5, label="modo media")
ax.set_xlabel("Fracción de agua (v/v)")
ax.set_ylabel("Q (mAh/g)")
ax.set_title("Un laboratorio 'media' y cuatro LFP virtuales ('muestra')", loc="left")
ax.legend(fontsize=8, ncol=2, loc="lower left")
guardar(fig, "6_modos_laboratorio.png")
print("Figuras en", FIG)
