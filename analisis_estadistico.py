"""Pruebas estadísticas pareadas: estrategias BO frente a la línea base Sobol y entre sí.

Solo LEE resultados; no corre el BO. Uso:  python analisis_estadistico.py

Datos de entrada:  resultados/bo/<modo>/<diseño>/evaluacion/metricas.csv
  - una fila por campaña: estrategia (adquisicion, valor, kernel) x semilla x sigma
  - las campañas son PAREADAS: con la misma semilla y sigma, todas las estrategias enfrentan el
    mismo LFP virtual, el mismo ruido y el mismo diseño inicial de 8 ensayos.

Estrategias comparadas: bo.estrategia_final y bo.estrategia_alternativa de config.yaml, contra la
línea base Sobol y entre ellas.

Métricas (menor es mejor):
  - n_95_rango: ensayos hasta que un punto ensayado alcanza Q >= Q_min + 0.95 (Q_max - Q_min).
                Las campañas que no llegan en 24 ensayos se cuentan como 25 (censuradas).
  - regret_final_media_gp: Q_max del LFP virtual - Q verdadera del punto recomendado por la
                media del GP (mAh/g).

Prueba: Wilcoxon de rangos con signo, pareada, bilateral (scipy.stats.wilcoxon,
zero_method="wilcox": los pares con diferencia 0 se excluyen, se informa cuántos quedan).
  - Por nivel de ruido (sigma = 0, 2, 5): 30 pares cada una. Es el análisis principal.
  - Global: promedio de las 3 sigmas por semilla (30 pares). NO se juntan las 90 campañas,
    porque las 3 sigmas de una misma semilla comparten el LFP virtual y no son independientes.
Corrección por comparaciones múltiples (Holm), por familias definidas de antemano, dentro de
cada métrica:
  - "principal":    BO vs Sobol, global (2 pruebas: estrategia final y alternativa)
  - "por_ruido":    BO vs Sobol, en cada sigma (6 pruebas)
  - "entre_BO":     estrategia final vs alternativa (4 pruebas: 3 sigmas + global)
Tamaño del efecto: correlación rango-biserial r = (W+ - W-) / (W+ + W-), en [-1, 1];
r < 0 indica que la primera estrategia es mejor (necesita menos ensayos o tiene menor regret).

Salidas en .../evaluacion/estadistica/:
  pruebas_wilcoxon.csv   tabla de resultados (para la tesis)
  pares_<metrica>.csv    los pares usados en cada prueba (para verificar en Excel, SPSS, R...)
  pruebas_wilcoxon.xlsx  ambas cosas en un libro de Excel
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from datos.carga import RAIZ, cargar_config

METRICAS = {"n_95_rango": "Ensayos hasta el 95 % del rango",
            "regret_final_media_gp": "Regret final, recomendación por media del GP (mAh/g)"}


def etiqueta(adq, ker, val):
    if adq == "sobol":
        return "Sobol"
    k = "ARD" if ker.endswith("ARD") else "iso"
    p = "beta" if adq == "qUCB" else "xi"
    return f"{adq} {k} ({p}={val:g})"


def holm(p):
    p = np.asarray(p, float)
    orden = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acum = 0.0
    for i, j in enumerate(orden):
        acum = max(acum, (m - i) * p[j])
        ajust[j] = min(1.0, acum)
    return ajust


def prueba(d):
    """Wilcoxon pareado bilateral + rango-biserial sobre las diferencias d."""
    d = np.asarray(d, float)
    nz = d[d != 0]
    out = {"n_pares": len(d), "n_pares_no_nulos": len(nz), "dif_media": d.mean(),
           "dif_mediana": np.median(d), "W": np.nan, "p": 1.0, "r_rango_biserial": 0.0}
    if len(nz) == 0:
        return out
    rk = rankdata(np.abs(nz))
    wp, wm = rk[nz > 0].sum(), rk[nz < 0].sum()
    res = wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
    out.update(W=float(res.statistic), p=float(res.pvalue),
               r_rango_biserial=float((wp - wm) / (wp + wm)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modo", choices=["muestra", "media"], default=None)
    a = ap.parse_args()
    cfg = cargar_config()
    b = cfg["bo"]
    modo = a.modo or b["oraculo"]["modo"]
    p = b["presupuesto"]
    tope = p["tam_lote"] * (p["lotes_iniciales"] + p["lotes_bo"])
    base = RAIZ / b["salida"] / modo / f"ini{p['lotes_iniciales']}_bo{p['lotes_bo']}" / "evaluacion"
    met = pd.read_csv(base / "metricas.csv")
    met["n_95_rango"] = met["n_95_rango"].fillna(tope + 1)
    met["estrategia"] = [etiqueta(r.adquisicion, r.kernel, r.valor) for r in met.itertuples()]

    ests = []
    for clave in ("estrategia_final", "estrategia_alternativa"):
        e = b.get(clave)
        if e:
            ests.append(etiqueta(e["adquisicion"], e["kernel"], float(e["valor"])))
    faltan = [e for e in ests + ["Sobol"] if e not in set(met["estrategia"])]
    if faltan:
        raise SystemExit(f"No están en metricas.csv: {faltan}. Revisa config.yaml y que la "
                         "evaluación se haya corrido con --con-sobol.")
    comparaciones = [(e, "Sobol") for e in ests] + ([(ests[0], ests[1])] if len(ests) > 1 else [])

    out = base / "estadistica"
    out.mkdir(exist_ok=True)
    filas, hojas_pares = [], {}
    for col, nombre_met in METRICAS.items():
        ancho = met.pivot_table(index=["semilla", "sigma"], columns="estrategia", values=col)
        global_ = ancho.groupby(level="semilla").mean()          # promedio de las 3 sigmas
        pares = ancho[sorted({x for c in comparaciones for x in c})].reset_index()
        pares.to_csv(out / f"pares_{col}.csv", index=False)
        hojas_pares[f"pares_{col}"] = pares
        bloque = []
        for e1, e2 in comparaciones:
            for sig in sorted(ancho.index.get_level_values("sigma").unique()):
                s = ancho.xs(sig, level="sigma")
                bloque.append({"metrica": nombre_met, "comparacion": f"{e1} vs {e2}",
                               "familia": "por_ruido" if e2 == "Sobol" else "entre_BO",
                               "sigma_mAh_g": f"{sig:g}", "media_1": s[e1].mean(),
                               "media_2": s[e2].mean(), **prueba(s[e1] - s[e2])})
            bloque.append({"metrica": nombre_met, "comparacion": f"{e1} vs {e2}",
                           "familia": "principal" if e2 == "Sobol" else "entre_BO",
                           "sigma_mAh_g": "global (promedio de sigmas)",
                           "media_1": global_[e1].mean(), "media_2": global_[e2].mean(),
                           **prueba(global_[e1] - global_[e2])})
        for fam in ("principal", "por_ruido", "entre_BO"):
            sub = [f for f in bloque if f["familia"] == fam]
            for f, q in zip(sub, holm([f["p"] for f in sub])):
                f["p_Holm"] = q
                f["significativo_0.05_Holm"] = "sí" if q < 0.05 else "no"
        filas += bloque

    res = pd.DataFrame(filas)
    res.to_csv(out / "pruebas_wilcoxon.csv", index=False)
    with pd.ExcelWriter(out / "pruebas_wilcoxon.xlsx") as xw:
        res.round(4).to_excel(xw, sheet_name="pruebas", index=False)
        for k, v in hojas_pares.items():
            v.to_excel(xw, sheet_name=k[:31], index=False)
    pd.set_option("display.width", 220)
    res = res.sort_values(["metrica", "familia"], kind="stable")
    res.to_csv(out / "pruebas_wilcoxon.csv", index=False)
    print(res[["metrica", "familia", "comparacion", "sigma_mAh_g", "media_1", "media_2", "dif_media",
               "n_pares_no_nulos", "W", "p", "p_Holm", "r_rango_biserial"]]
          .round(4).to_string(index=False))
    print(f"\nTablas en {out}")


if __name__ == "__main__":
    main()
