"""Figuras del BO (lee resultados/bo/<modo>/...). Uso: python ejecutar_graficos_bo.py [--modo media]

  bo_1_seleccion_xi_beta.png   ensayos hasta la meta y Q final frente a xi / beta, por kernel
  bo_2_convergencia.png        mejor Q verdadera encontrada frente al n.º de ensayos
  bo_3_comparacion_final.png   ensayos hasta la meta por estrategia y nivel de ruido
  bo_4_recomendacion.png       regret final con cada regla de recomendación (mejor medido / media del GP)
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datos.carga import RAIZ, cargar_config

AZUL, NARANJA, AQUA, AMARILLO, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
TINTA, TINTA2, GRIS, FONDO = "#0b0b0b", "#52514e", "#b8b7b2", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
    "axes.edgecolor": GRIS, "axes.labelcolor": TINTA, "xtick.color": TINTA2, "ytick.color": TINTA2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e6e5e0", "grid.linewidth": 0.6, "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
})
COLOR_ADQ = {"EI_KB": AZUL, "qLogEI": NARANJA, "qUCB": AQUA, "sobol": GRIS}
ESTILO_KER = {"Matérn 5/2 iso": "-", "Matérn 5/2 ARD": "--"}
COLOR_KER = {"Matérn 5/2 iso": AZUL, "Matérn 5/2 ARD": NARANJA}
NOMBRE_CRIT = {"n_95": "ensayos hasta el 95 % del máximo",
               "n_95_rango": "ensayos hasta el 95 % del rango",
               "n_meta": "ensayos hasta la meta"}


def nombre(adq, ker, val=None):
    k = "iso" if ker.endswith("iso") else "ARD"
    if adq == "sobol":
        return "Sobol (sin modelo)"
    p = "β" if adq == "qUCB" else "ξ"
    return f"{adq} · {k}" + (f" ({p}={val:g})" if val is not None else "")


def fig_seleccion(carpeta, cfg, out):
    res = pd.read_csv(carpeta / "resumen.csv")
    eleg = json.load(open(carpeta / "elegidos.json", encoding="utf-8"))
    crit = cfg["bo"]["metas"]["criterio"]
    tope = cfg["bo"]["presupuesto"]["tam_lote"] * (cfg["bo"]["presupuesto"]["lotes_iniciales"]
                                                   + cfg["bo"]["presupuesto"]["lotes_bo"])
    adqs = list(cfg["bo"]["adquisiciones"])
    fig, ax = plt.subplots(2, len(adqs), figsize=(4.2 * len(adqs), 6.6), sharey="row")
    for j, adq in enumerate(adqs):
        par = "β" if cfg["bo"]["adquisiciones"][adq]["parametro"] == "beta" else "ξ (mAh/g)"
        for ker in cfg["bo"]["kernels"]:
            g = res[(res.adquisicion == adq) & (res.kernel == ker)].sort_values("valor")
            x = np.arange(len(g))
            qcol = ("Q_final_recomendado_media_gp_media" if cfg["bo"].get("recomendacion") == "media_gp"
                    else "Q_final_recomendado_media")
            for i, (col, lab) in enumerate([(f"{crit}_media", NOMBRE_CRIT[crit]),
                                            (qcol, "Q final recomendada")]):
                ee = g[col[: -len("_media")] + "_ee"]       # "..._media" -> "..._ee"
                ax[i, j].errorbar(x, g[col], yerr=ee, color=COLOR_KER[ker], lw=2, marker="o",
                                  ms=6, capsize=3, label=ker)
                e = [e for e in eleg if e["adquisicion"] == adq and e["kernel"] == ker]
                if e and i == 0:
                    k = list(g["valor"]).index(e[0]["valor"])
                    ax[i, j].scatter(x[k], g[col].iloc[k], s=170, facecolor="none",
                                     edgecolor=COLOR_KER[ker], lw=2, zorder=5)
            for i in range(2):
                ax[i, j].set_xticks(x, [f"{v:g}" for v in g["valor"]])
        ax[0, j].set_title(adq)
        ax[1, j].set_xlabel(par)
    ax[0, 0].set_ylabel(f"{NOMBRE_CRIT[crit]}\n(no alcanzó = {tope + 1})")
    regla = "media del GP" if cfg["bo"].get("recomendacion") == "media_gp" else "mejor medido"
    ax[1, 0].set_ylabel(f"Q verdadera del punto\nrecomendado ({regla}, mAh/g)")
    ax[0, 0].legend(loc="upper left")
    fig.suptitle("Selección de ξ y β (media ± error estándar; círculo = valor elegido)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "bo_1_seleccion_xi_beta.png", dpi=200)
    plt.close(fig)


def fig_convergencia(carpeta, cfg, out):
    ens = pd.read_csv(carpeta / "ensayos.csv")
    sigmas = sorted(ens.sigma.unique())
    n0 = cfg["bo"]["presupuesto"]["tam_lote"] * cfg["bo"]["presupuesto"]["lotes_iniciales"]
    fig, ax = plt.subplots(1, len(sigmas), figsize=(4.6 * len(sigmas), 4.2), sharey=True,
                           squeeze=False)
    for j, sig in enumerate(sigmas):
        e = ens[ens.sigma == sig].copy()
        e["regret"] = e["Q_max_oraculo"] - e["Q_verdadera_recomendado"]
        for (adq, val, ker), g in e.groupby(["adquisicion", "valor", "kernel"], sort=False):
            m = g.groupby("n")["regret"].agg(["mean", "sem"])
            ax[0, j].plot(m.index, m["mean"], color=COLOR_ADQ.get(adq, MAGENTA),
                          ls=ESTILO_KER.get(ker, "-") if adq != "sobol" else ":", lw=2,
                          label=nombre(adq, ker, val))
            ax[0, j].fill_between(m.index, m["mean"] - m["sem"], m["mean"] + m["sem"],
                                  color=COLOR_ADQ.get(adq, MAGENTA), alpha=0.10, lw=0)
        ax[0, j].axvline(n0 + 0.5, color=GRIS, lw=1)
        ax[0, j].text(n0 + 0.8, 0.02, "empieza el BO", color=TINTA2, fontsize=8, va="bottom",
                      transform=ax[0, j].get_xaxis_transform())
        ax[0, j].set_title(f"Ruido σ = {sig:g} mAh/g")
        ax[0, j].set_xlabel("n.º de ensayos")
    ax[0, 0].set_ylabel("Q máx. del LFP virtual − Q del punto\nrecomendado (mAh/g, menor es mejor)")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), fontsize=8, loc="center left",
               bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(out / "bo_2_convergencia.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_final(carpeta, cfg, out):
    res = pd.read_csv(carpeta / "resumen.csv")
    crit = cfg["bo"]["metas"]["criterio"]
    p = cfg["bo"]["presupuesto"]
    tope = p["tam_lote"] * (p["lotes_iniciales"] + p["lotes_bo"]) + 1
    sigmas = sorted(res.sigma.unique())
    estr = res.drop_duplicates(["adquisicion", "valor", "kernel"])[["adquisicion", "valor", "kernel"]]
    fig, ax = plt.subplots(1, len(sigmas), figsize=(4.4 * len(sigmas), 0.5 * len(estr) + 1.6),
                           sharey=True, squeeze=False)
    etiquetas = [nombre(a, k, v) for a, v, k in estr.itertuples(index=False)]
    y = np.arange(len(estr))
    for j, sig in enumerate(sigmas):
        for i, (a, v, k) in enumerate(estr.itertuples(index=False)):
            r = res[(res.adquisicion == a) & (res.valor == v) & (res.kernel == k) & (res.sigma == sig)]
            if r.empty:
                continue
            r = r.iloc[0]
            ee = 0.0 if pd.isna(r[f"{crit}_ee"]) else r[f"{crit}_ee"]
            ax[0, j].errorbar(r[f"{crit}_media"], i, xerr=ee, fmt="o", ms=8,
                              color=COLOR_ADQ.get(a, MAGENTA), capsize=3)
            ax[0, j].text(r[f"{crit}_media"] + ee + 0.3, i,
                          f"{r[f'{crit}_pct_alcanza']:.0f} %", va="center", fontsize=8, color=TINTA2)
        ax[0, j].set_title(f"Ruido σ = {sig:g} mAh/g")
        ax[0, j].set_xlabel(NOMBRE_CRIT[crit])
        ax[0, j].set_xlim(0, tope + 4)
    ax[0, 0].set_yticks(y, etiquetas)
    ax[0, 0].invert_yaxis()
    fig.text(0.01, 0.005, "Media ± error estándar; % = corridas que alcanzaron la meta dentro del "
             "presupuesto (las que no, cuentan como presupuesto + 1).", fontsize=8, color=TINTA2)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "bo_3_comparacion_final.png", dpi=200)
    plt.close(fig)


def fig_recomendacion(carpeta, cfg, out):
    res = pd.read_csv(carpeta / "resumen.csv")
    if "regret_final_media_gp_media" not in res:
        return False
    sigmas = sorted(res.sigma.unique())
    estr = res.drop_duplicates(["adquisicion", "valor", "kernel"])[["adquisicion", "valor", "kernel"]]
    y = np.arange(len(estr))
    fig, ax = plt.subplots(1, len(sigmas), figsize=(4.4 * len(sigmas), 0.5 * len(estr) + 1.8),
                           sharey=True, sharex=True, squeeze=False)
    reglas = [("regret_final", "mejor Q medida", GRIS, "o"),
              ("regret_final_media_gp", "mayor media del GP", AZUL, "D")]
    for j, sig in enumerate(sigmas):
        for i, (a, v, k) in enumerate(estr.itertuples(index=False)):
            r = res[(res.adquisicion == a) & (res.valor == v) & (res.kernel == k) & (res.sigma == sig)]
            if r.empty:
                continue
            r = r.iloc[0]
            for d, (col, lab, colr, mk) in zip((-0.15, 0.15), reglas):
                ee = 0.0 if pd.isna(r[f"{col}_ee"]) else r[f"{col}_ee"]
                ax[0, j].errorbar(r[f"{col}_media"], i + d, xerr=ee, fmt=mk, ms=7, color=colr,
                                  capsize=3, label=lab if (i == 0 and j == 0) else None)
        ax[0, j].set_title(f"Ruido σ = {sig:g} mAh/g")
        ax[0, j].set_xlabel("Q máx. − Q verdadera recomendada (mAh/g)")
    ax[0, 0].set_yticks(y, [nombre(a, k, v) for a, v, k in estr.itertuples(index=False)])
    ax[0, 0].invert_yaxis()
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02), title="Regla de recomendación")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out / "bo_4_recomendacion.png", dpi=200)
    plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["muestra", "media"], default=None)
    a = ap.parse_args()
    cfg = cargar_config()
    modo = a.modo or cfg["bo"]["oraculo"]["modo"]
    p = cfg["bo"]["presupuesto"]
    base = RAIZ / cfg["bo"]["salida"] / modo / f"ini{p['lotes_iniciales']}_bo{p['lotes_bo']}"
    out = base / "figuras"
    out.mkdir(parents=True, exist_ok=True)
    hechas = []
    if (base / "seleccion" / "elegidos.json").exists():
        fig_seleccion(base / "seleccion", cfg, out)
        hechas.append("bo_1_seleccion_xi_beta.png")
    if (base / "evaluacion" / "ensayos.csv").exists():
        fig_convergencia(base / "evaluacion", cfg, out)
        fig_final(base / "evaluacion", cfg, out)
        hechas += ["bo_2_convergencia.png", "bo_3_comparacion_final.png"]
        if fig_recomendacion(base / "evaluacion", cfg, out):
            hechas.append("bo_4_recomendacion.png")
    print("Figuras en", out, ":", ", ".join(hechas) or "ninguna (faltan resultados)")


if __name__ == "__main__":
    main()
