"""Factor de aceleración (AF) y factor de mejora (EF) del BO frente a la línea base Sobol.

Solo LEE resultados (resultados/bo/<modo>/<diseño>/evaluacion/ensayos.csv); no corre el BO.
Requiere haber corrido la evaluación con --con-sobol.

Uso:  python analisis_af_ef.py            (opcional: --modo media, --umbrales 0.9 0.95 0.99)

Definiciones (Liang et al., 2021, npj Comput. Mater. 7:188; Adesiji et al., 2026, Digital Discovery):
  - Desempeño normalizado de una campaña tras n ensayos:
        y(n) = (mejor Q verdadera encontrada hasta n − Q_min) / (Q_max − Q_min)
    con Q_min y Q_max del LFP virtual de esa semilla. Se normaliza porque la capacidad varía poco
    (contraste C = Q_max / mediana(Q) ≈ 1.15) y un EF sobre Q no podría pasar de C.
  - EF(n) = y_BO(n) / y_Sobol(n), sobre la curva MEDIANA de las semillas (también sobre Q sin
    normalizar, solo como referencia).
  - AF(umbral) = n_Sobol / n_BO, ensayos que necesita cada estrategia para que y(n) >= umbral:
      * sobre la curva mediana (como en la literatura), y
      * semilla por semilla (comparación pareada). Las campañas que no llegan en el presupuesto
        cuentan como presupuesto + 1 (censuradas): el AF por semilla es entonces una cota.

Salidas en .../evaluacion/af_ef/:  af_ef_resumen.csv, ef_por_n.csv, af_por_semilla.csv
Figura:  .../figuras/bo_5_af_ef.png
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datos.carga import RAIZ, cargar_config
from ejecutar_graficos_bo import COLOR_ADQ, ESTILO_KER, GRIS, MAGENTA, nombre  # mismo estilo

CLAVE = ["adquisicion", "valor", "kernel"]


def primer_n(curva: pd.Series, umbral: float, tope: int) -> float:
    """Primer n en que la curva llega al umbral; tope + 1 si no llega (censurado)."""
    ok = curva.index[curva.values >= umbral - 1e-12]
    return float(ok.min()) if len(ok) else float(tope + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["muestra", "media"], default=None)
    ap.add_argument("--umbrales", type=float, nargs="+", default=[0.90, 0.95, 0.99])
    a = ap.parse_args()
    cfg = cargar_config()
    modo = a.modo or cfg["bo"]["oraculo"]["modo"]
    p = cfg["bo"]["presupuesto"]
    tope = p["tam_lote"] * (p["lotes_iniciales"] + p["lotes_bo"])
    n0 = p["tam_lote"] * p["lotes_iniciales"]
    base = RAIZ / cfg["bo"]["salida"] / modo / f"ini{p['lotes_iniciales']}_bo{p['lotes_bo']}"
    ens = pd.read_csv(base / "evaluacion" / "ensayos.csv")
    if not (ens.adquisicion == "sobol").any():
        raise SystemExit("No hay línea base Sobol: corre  python ejecutar_bo.py evaluacion --con-sobol")
    out = base / "evaluacion" / "af_ef"
    out.mkdir(parents=True, exist_ok=True)

    ens["y"] = ((ens["mejor_Q_verdadera"] - ens["Q_min_oraculo"])
                / (ens["Q_max_oraculo"] - ens["Q_min_oraculo"]))
    # contraste C de cada LFP virtual: Q_max / mediana de Q (la campaña Sobol muestrea el dominio)
    sob = ens[ens.adquisicion == "sobol"]
    C = (sob.groupby(["semilla", "sigma"]).apply(
        lambda g: g["Q_max_oraculo"].iloc[0] / g["Q_verdadera"].median(), include_groups=False))
    print(f"Contraste C = Q_max / mediana(Q): {C.mean():.3f} (mín {C.min():.3f}, máx {C.max():.3f})")

    resumen, ef_filas, af_filas = [], [], []
    for sig, es in ens.groupby("sigma"):
        cur = lambda g, col: g.groupby("n")[col].median()
        ref = es[es.adquisicion == "sobol"]
        ref_y, ref_q = cur(ref, "y"), cur(ref, "mejor_Q_verdadera")
        ref_semilla = {s: g.set_index("n")["y"] for s, g in ref.groupby("semilla")}
        for k, g in es[es.adquisicion != "sobol"].groupby(CLAVE, sort=False):
            adq, val, ker = k
            y_med, q_med = cur(g, "y"), cur(g, "mejor_Q_verdadera")
            ef = (y_med / ref_y).replace([np.inf], np.nan)
            for n in y_med.index:
                ef_filas.append({"sigma": sig, "adquisicion": adq, "valor": val, "kernel": ker, "n": n,
                                 "y_BO_mediana": y_med[n], "y_Sobol_mediana": ref_y[n],
                                 "EF_normalizado": ef[n], "EF_Q": q_med[n] / ref_q[n]})
            fila = {"sigma": sig, "adquisicion": adq, "valor": val, "kernel": ker,
                    "EF_max_normalizado": ef.max(), "n_EF_max": int(ef.idxmax()),
                    "EF_final_normalizado": ef.iloc[-1], "EF_max_Q": (q_med / ref_q).max()}
            for u in a.umbrales:
                nb, nr = primer_n(y_med, u, tope), primer_n(ref_y, u, tope)
                fila[f"AF_mediana_{u:g}"] = nr / nb
                fila[f"n_BO_mediana_{u:g}"], fila[f"n_Sobol_mediana_{u:g}"] = nb, nr
                afs = []
                for s, gs in g.groupby("semilla"):
                    nb_s = primer_n(gs.set_index("n")["y"], u, tope)
                    nr_s = primer_n(ref_semilla[s], u, tope)
                    afs.append(nr_s / nb_s)
                    af_filas.append({"sigma": sig, "adquisicion": adq, "valor": val, "kernel": ker,
                                     "umbral": u, "semilla": s, "n_BO": nb_s, "n_Sobol": nr_s,
                                     "AF": nr_s / nb_s, "BO_censurado": nb_s > tope,
                                     "Sobol_censurado": nr_s > tope})
                afs = np.array(afs)
                fila[f"AF_semillas_mediana_{u:g}"] = float(np.median(afs))
                fila[f"AF_semillas_media_geom_{u:g}"] = float(np.exp(np.mean(np.log(afs))))
                fila[f"pct_BO_mas_rapido_{u:g}"] = 100 * float((afs > 1).mean())
                fila[f"pct_empate_{u:g}"] = 100 * float((afs == 1).mean())
                fila[f"pct_Sobol_mas_rapido_{u:g}"] = 100 * float((afs < 1).mean())
            resumen.append(fila)

    res = pd.DataFrame(resumen)
    res.to_csv(out / "af_ef_resumen.csv", index=False)
    pd.DataFrame(ef_filas).to_csv(out / "ef_por_n.csv", index=False)
    pd.DataFrame(af_filas).to_csv(out / "af_por_semilla.csv", index=False)

    u = 0.95 if 0.95 in a.umbrales else a.umbrales[0]
    cols = ["sigma", "adquisicion", "valor", "kernel", "EF_max_normalizado", "n_EF_max",
            f"AF_mediana_{u:g}", f"AF_semillas_media_geom_{u:g}", f"pct_BO_mas_rapido_{u:g}",
            f"pct_empate_{u:g}", f"pct_Sobol_mas_rapido_{u:g}"]
    print(f"\nResumen (umbral {u:g} del rango; AF > 1 = el BO llega antes que Sobol):")
    print(res[cols].round(2).to_string(index=False))

    # --- figura: carrera (curvas medianas) y EF(n) ---------------------------------------
    sigmas = sorted(ens.sigma.unique())
    fig, ax = plt.subplots(2, len(sigmas), figsize=(4.6 * len(sigmas), 7.4), sharex=True,
                           squeeze=False)
    ef = pd.DataFrame(ef_filas)
    for j, sig in enumerate(sigmas):
        es = ens[ens.sigma == sig]
        for k, g in es.groupby(CLAVE, sort=False):
            adq, val, ker = k
            m = g.groupby("n")["y"].median()
            ax[0, j].plot(m.index, m.values, color=COLOR_ADQ.get(adq, MAGENTA), lw=2,
                          ls=":" if adq == "sobol" else ESTILO_KER.get(ker, "-"),
                          label=nombre(adq, ker, val))
            if adq != "sobol":
                e = ef[(ef.sigma == sig) & (ef.adquisicion == adq) & (ef.valor == val) & (ef.kernel == ker)]
                ax[1, j].plot(e.n, e.EF_normalizado, color=COLOR_ADQ.get(adq, MAGENTA), lw=2,
                              ls=ESTILO_KER.get(ker, "-"))
        for uu in a.umbrales:
            ax[0, j].axhline(uu, color=GRIS, lw=0.8, ls="--")
        ax[1, j].axhline(1, color=GRIS, lw=1)
        for i in range(2):
            ax[i, j].axvline(n0 + 0.5, color=GRIS, lw=1)
        ax[0, j].set_title(f"Ruido σ = {sig:g} mAh/g")
        ax[1, j].set_xlabel("n.º de ensayos")
    ax[0, 0].set_ylabel("Mejor Q encontrada, normalizada\n(mediana de las semillas)")
    ax[1, 0].set_ylabel("EF(n) = y_BO / y_Sobol\n(> 1: el BO va adelante)")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), fontsize=8, loc="center left",
               bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    ruta = base / "figuras" / "bo_5_af_ef.png"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nTablas en {out}\nFigura: {ruta}")


if __name__ == "__main__":
    main()
