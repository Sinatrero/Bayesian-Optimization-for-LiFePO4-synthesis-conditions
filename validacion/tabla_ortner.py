"""Tabla tipo A.2 de Ortner (2023): error medio |Q real − Q predicha| al pasar puntos
de prueba al entrenamiento, uno a la vez.

Protocolo de Ortner: se separan n0 filas de entrenamiento y el resto de prueba; en cada paso
una fila de prueba pasa al entrenamiento, se reajusta el GP y se calcula el error absoluto
medio en las filas de prueba que quedan. Ortner lo hizo con UNA sola división; aquí se repite
con varias divisiones aleatorias y se promedia (la columna "1 división" reproduce su caso).

Uso:  python -m validacion.tabla_ortner
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from datos.carga import RAIZ, Transformador, cargar_config, cargar_datos
from modelo.gp import ModeloGP

warnings.filterwarnings("ignore")

KERNELS = ["RQ iso", "RBF iso", "Matérn 5/2 ARD", "Matérn 1/2 ARD", "Constante (línea base)"]


def tabla(X, y, kernels=KERNELS, n0=20, repeticiones=50, reinicios=3, semilla=0):
    rng = np.random.default_rng(semilla)
    filas = []
    for rep in range(repeticiones):
        orden = rng.permutation(len(y))
        for n in range(n0, len(y)):
            tr, te = orden[:n], orden[n:]
            for k in kernels:
                mu, _ = ModeloGP(k, reinicios, semilla).ajustar(X[tr], y[tr]).predecir(X[te])
                filas.append((rep, n, len(te), k, float(np.mean(np.abs(y[te] - mu)))))
    return pd.DataFrame(filas, columns=["rep", "n_entrenamiento", "n_prueba", "kernel", "MAE"])


def main():
    cfg = cargar_config()
    df = cargar_datos(cfg)
    X, y = Transformador(cfg).a_modelo(df), df["Q"].to_numpy()
    t = tabla(X, y)
    out = RAIZ / "resultados"
    t.to_csv(out / "tabla_ortner_detalle.csv", index=False)
    media = t.pivot_table(index=["n_entrenamiento", "n_prueba"], columns="kernel", values="MAE",
                          aggfunc="mean")[KERNELS]
    de = t.pivot_table(index=["n_entrenamiento", "n_prueba"], columns="kernel", values="MAE",
                       aggfunc="std")[KERNELS]
    una = t[t["rep"] == 0].pivot_table(index=["n_entrenamiento", "n_prueba"], columns="kernel",
                                       values="MAE")[KERNELS]
    media.round(2).to_csv(out / "tabla_ortner_media.csv")
    de.round(2).to_csv(out / "tabla_ortner_de.csv")
    una.round(2).to_csv(out / "tabla_ortner_una_division.csv")
    with pd.ExcelWriter(out / "tabla_ortner.xlsx") as w:
        media.round(2).to_excel(w, sheet_name="Media (50 divisiones)")
        de.round(2).to_excel(w, sheet_name="DE (50 divisiones)")
        una.round(2).to_excel(w, sheet_name="1 división (como Ortner)")
    print(media.round(1).to_string())
    print(una.round(1).to_string())


if __name__ == "__main__":
    main()
