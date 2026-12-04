"""Curva de aprendizaje: error de predicción frente al número de filas de entrenamiento.

Para cada partición agrupada (artículos de prueba nunca vistos), se entrena con un
subconjunto aleatorio de n filas del resto y se mide el RMSE en los artículos de prueba.
La "tasa de aprendizaje" es la pendiente de RMSE vs n (mAh/g por cada 10 filas):
negativa = el modelo mejora al recibir más datos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modelo.gp import ModeloGP
from validacion.cv import particiones_agrupadas


def curva(candidato, X, y, grupos, tamanos=(10, 15, 20, 25, 30), repeticiones=10,
          reinicios=3, semilla=0) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    filas = []
    for rep, tr, te in particiones_agrupadas(grupos, 5, repeticiones, semilla):
        for n in tamanos:
            if n > len(tr):
                continue
            sub = rng.choice(tr, n, replace=False)
            m = ModeloGP(candidato, reinicios, semilla).ajustar(X[sub], y[sub])
            mu, _ = m.predecir(X[te])
            base = y[sub].mean()
            for i, a in zip(te, mu):
                filas.append((rep, n, y[i] - a, y[i] - base))
    df = pd.DataFrame(filas, columns=["rep", "n", "error", "error_media"])
    return (df.groupby(["n", "rep"])
              .agg(RMSE=("error", lambda e: np.sqrt(np.mean(e ** 2))),
                   RMSE_media=("error_media", lambda e: np.sqrt(np.mean(e ** 2))))
              .reset_index())


def tasa(curva_df: pd.DataFrame) -> float:
    """Pendiente de RMSE medio vs n, en mAh/g por cada 10 filas."""
    g = curva_df.groupby("n")["RMSE"].mean()
    pendiente = np.polyfit(g.index.to_numpy(float), g.to_numpy(), 1)[0]
    return float(pendiente * 10)
