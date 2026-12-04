"""Segundo paso de selección de kernel de Ortner (2023), con sus tres indicadores:

  1. Tasa de aprendizaje: se entrena con 20 filas y el resto queda de prueba; en cada paso una
     fila de prueba pasa al entrenamiento y se mide el error absoluto medio (MAE, mAh/g) en las
     que quedan (su Tabla A.2). Se repite con varias divisiones aleatorias y se promedia.
  2. Log-verosimilitud marginal negativa (NLML) del GP entrenado con 20 filas (como Ortner) y
     con todas las filas. Menor = mejor.
  3. Nivel de ruido: cada kernel se evalúa CON WhiteKernel (ruido como hiperparámetro) y SIN él
     (ruido casi nulo), comparando los dos indicadores anteriores; además se reporta el ruido
     estimado (DE en mAh/g).

Uso:  python -m modelo.indicadores_ortner [--rep 20]
Salida: resultados/indicadores_ortner.xlsx
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor

from datos.carga import RAIZ, Transformador, cargar_config, cargar_datos
from modelo.gp import CANDIDATOS

warnings.filterwarnings("ignore")
ALPHA_SIN_RUIDO = 1e-6     # solo estabilidad numérica (Ortner: "kernels sin ruido")


def construir(candidato, con_ruido: bool):
    k = candidato.construir()
    return k if con_ruido else k.k1      # k = latente + WhiteKernel


def ajustar(candidato, con_ruido, X, y, reinicios=3, semilla=0):
    gp = GaussianProcessRegressor(construir(candidato, con_ruido), normalize_y=True,
                                  alpha=1e-10 if con_ruido else ALPHA_SIN_RUIDO,
                                  n_restarts_optimizer=reinicios, random_state=semilla)
    return gp.fit(X, y)


def ruido_mAh(gp) -> float:
    k = gp.kernel_
    if hasattr(k, "k2") and type(k.k2).__name__ == "WhiteKernel":
        return float(np.sqrt(k.k2.noise_level) * np.atleast_1d(gp._y_train_std)[0])
    return 0.0


def main(rep=20, n0=20, semilla=0):
    cfg = cargar_config()
    df = cargar_datos(cfg)
    X, y = Transformador(cfg).a_modelo(df), df["Q"].to_numpy()
    rng = np.random.default_rng(semilla)
    ordenes = [rng.permutation(len(y)) for _ in range(rep)]
    curva, nlml20 = [], []
    for c in CANDIDATOS:
        for con_ruido in (True, False):
            etiqueta = "con ruido" if con_ruido else "sin ruido"
            for r, orden in enumerate(ordenes):
                for n in range(n0, len(y)):
                    tr, te = orden[:n], orden[n:]
                    gp = ajustar(c, con_ruido, X[tr], y[tr], semilla=semilla)
                    mae = float(np.mean(np.abs(y[te] - gp.predict(X[te]))))
                    curva.append((c.nombre, etiqueta, r, n, len(te), mae))
                    if n == n0:
                        nlml20.append((c.nombre, etiqueta, r, -gp.log_marginal_likelihood_value_,
                                       ruido_mAh(gp)))
            print(f"  {c.nombre} ({etiqueta}) listo", flush=True)
    curva = pd.DataFrame(curva, columns=["kernel", "ruido", "rep", "n_entrenamiento", "n_prueba", "MAE"])
    nl = pd.DataFrame(nlml20, columns=["kernel", "ruido", "rep", "NLML_20", "ruido_DE_20"])

    filas = []
    for (k, ru), g in curva.groupby(["kernel", "ruido"], sort=False):
        m = g.groupby("n_entrenamiento")["MAE"].mean()
        pend = np.polyfit(m.index.to_numpy(float), m.to_numpy(), 1)[0] * 10
        cand = next(c for c in CANDIDATOS if c.nombre == k)
        gp_all = ajustar(cand, ru == "con ruido", X, y, reinicios=10, semilla=semilla)
        n20 = nl[(nl.kernel == k) & (nl.ruido == ru)]
        filas.append({
            "Kernel": k, "Ruido": ru,
            "MAE n=20 (mAh/g)": m.loc[n0], "MAE n=30 (mAh/g)": m.loc[30],
            "MAE promedio de la curva": m.mean(),
            "Tasa de aprendizaje (mAh/g por 10 filas)": pend,
            "NLML n=20 (media)": n20["NLML_20"].mean(),
            "NLML todas las filas": -gp_all.log_marginal_likelihood_value_,
            "Ruido estimado DE (mAh/g), todas las filas": ruido_mAh(gp_all),
        })
    res = pd.DataFrame(filas)
    tabla_lr = {ru: curva[curva.ruido == ru].pivot_table(index=["n_entrenamiento", "n_prueba"],
                                                       columns="kernel", values="MAE", aggfunc="mean")
                [[c.nombre for c in CANDIDATOS]] for ru in ("con ruido", "sin ruido")}
    out = RAIZ / "resultados"
    curva.to_csv(out / "indicadores_ortner_curvas.csv", index=False)
    with pd.ExcelWriter(out / "indicadores_ortner.xlsx") as w:
        res.round(3).to_excel(w, sheet_name="Resumen 3 indicadores", index=False)
        tabla_lr["con ruido"].round(2).to_excel(w, sheet_name="Tasa aprendizaje (con ruido)")
        tabla_lr["sin ruido"].round(2).to_excel(w, sheet_name="Tasa aprendizaje (sin ruido)")
    pd.set_option("display.width", 250)
    print(res.round(2).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, default=20)
    main(ap.parse_args().rep)
