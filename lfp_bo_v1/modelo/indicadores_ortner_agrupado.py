"""Los tres indicadores de Ortner con validación 5-fold AGRUPADA por artículo.

Diferencias con modelo/indicadores_ortner.py (división aleatoria, como Ortner):
  - En cada partición, los artículos de prueba (~1/5) quedan fuera y no cambian.
  - Tasa de aprendizaje: el entrenamiento crece de 15 a 29 filas tomando filas al azar de los
    artículos de entrenamiento; el MAE se mide siempre sobre los MISMOS artículos de prueba.
    (En el protocolo de Ortner el conjunto de prueba cambia en cada paso.)
  - NLML: del GP ajustado con todas las filas de entrenamiento de cada partición (media), y con
    las 37 filas.
  - Ruido: cada kernel con y sin WhiteKernel.

Uso:  python -m modelo.indicadores_ortner_agrupado [--rep 6]
Salida: resultados/indicadores_ortner_agrupado.xlsx
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

from datos.carga import RAIZ, Transformador, cargar_config, cargar_datos
from modelo.gp import CANDIDATOS
from modelo.indicadores_ortner import ajustar, ruido_mAh
from validacion.cv import particiones_agrupadas

warnings.filterwarnings("ignore")
TAMANOS = (15, 17, 19, 21, 23, 25, 27, 29)


def main(rep=6, semilla=0):
    cfg = cargar_config()
    df = cargar_datos(cfg)
    X, y, g = Transformador(cfg).a_modelo(df), df["Q"].to_numpy(), df["grupo"].to_numpy()
    rng = np.random.default_rng(semilla)
    parts = [(r, tr, te, rng.permutation(tr))
             for r, tr, te in particiones_agrupadas(g, 5, rep, cfg["validacion"]["semilla"])]
    curva, nlml = [], []
    for c in CANDIDATOS:
        for con_ruido in (True, False):
            et = "con ruido" if con_ruido else "sin ruido"
            for k, (r, tr, te, orden) in enumerate(parts):
                for n in TAMANOS:
                    sub = orden[:n]
                    gp = ajustar(c, con_ruido, X[sub], y[sub], semilla=semilla)
                    mae = float(np.mean(np.abs(y[te] - gp.predict(X[te]))))
                    base = float(np.mean(np.abs(y[te] - y[sub].mean())))
                    curva.append((c.nombre, et, k, n, mae, base))
                gp = ajustar(c, con_ruido, X[tr], y[tr], semilla=semilla)
                nlml.append((c.nombre, et, k, -gp.log_marginal_likelihood_value_, ruido_mAh(gp)))
            print(f"  {c.nombre} ({et}) listo", flush=True)
    curva = pd.DataFrame(curva, columns=["kernel", "ruido", "particion", "n", "MAE", "MAE_media"])
    curva["mejora"] = curva["MAE_media"] - curva["MAE"]
    nl = pd.DataFrame(nlml, columns=["kernel", "ruido", "particion", "NLML", "ruido_DE"])

    filas = []
    for (k, ru), gk in curva.groupby(["kernel", "ruido"], sort=False):
        mae = gk.groupby("n")["MAE"].mean()
        mej = gk.groupby("n")["mejora"].mean()
        cand = next(c for c in CANDIDATOS if c.nombre == k)
        gp_all = ajustar(cand, ru == "con ruido", X, y, reinicios=10, semilla=semilla)
        n_k = nl[(nl.kernel == k) & (nl.ruido == ru)]
        filas.append({
            "Kernel": k, "Ruido": ru,
            "Mejora vs línea base, media (mAh/g)": mej.mean(),
            "Mejora vs línea base n=15-19": mej.loc[15:19].mean(),
            "Mejora vs línea base n=25-29": mej.loc[25:29].mean(),
            "MAE n=15 (mAh/g)": mae.loc[15], "MAE n=29 (mAh/g)": mae.loc[29],
            "Tasa de aprendizaje: cambio de MAE por 10 filas (negativo = mejora)":
                np.polyfit(mae.index.to_numpy(float), mae.to_numpy(), 1)[0] * 10,
            "NLML entrenamiento ~30 filas (media)": n_k["NLML"].mean(),
            "NLML todas las filas": -gp_all.log_marginal_likelihood_value_,
            "Ruido estimado DE (mAh/g), todas las filas": ruido_mAh(gp_all),
        })
    res = pd.DataFrame(filas)
    out = RAIZ / "resultados"
    curva.to_csv(out / "indicadores_ortner_agrupado_curvas.csv", index=False)
    orden_k = [c.nombre for c in CANDIDATOS]
    with pd.ExcelWriter(out / "indicadores_ortner_agrupado.xlsx") as w:
        res.round(3).to_excel(w, sheet_name="Resumen 3 indicadores", index=False)
        for ru in ("con ruido", "sin ruido"):
            curva[curva.ruido == ru].pivot_table(index="n", columns="kernel", values="MAE")[orden_k] \
                .round(2).to_excel(w, sheet_name=f"MAE vs n ({ru})")
    pd.set_option("display.width", 250)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, default=6)
    main(ap.parse_args().rep)
