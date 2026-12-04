"""Validación cruzada: 5-fold agrupado por artículo (repetido) y 5-fold aleatorio.

Métricas por repetición (se juntan las predicciones de los 5 folds y se calcula una vez):
  RMSE (mAh/g), R² (frente a predecir la media), NLPD (log-verosimilitud negativa
  predictiva: castiga errores grandes y también intervalos mal calibrados),
  cobertura del IC95 y fracción de fallas graves (|error| > umbral).
Luego se reporta la media y la desviación estándar entre repeticiones.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from modelo.gp import ModeloGP


def particiones_agrupadas(grupos, k=5, repeticiones=20, semilla=0):
    """Reparte artículos completos en k folds de tamaño (en filas) parecido.

    En cada repetición se baraja el orden de los artículos y se asignan uno a uno
    al fold con menos filas (reparto codicioso).
    """
    grupos = np.asarray(grupos)
    unicos = np.unique(grupos)
    n_por = {g: int((grupos == g).sum()) for g in unicos}
    rng = np.random.default_rng(semilla)
    for rep in range(repeticiones):
        orden = rng.permutation(unicos)
        orden = sorted(orden, key=lambda g: -n_por[g] + rng.random() * 0.5)  # grandes primero
        folds = [[] for _ in range(k)]
        tam = np.zeros(k)
        for g in orden:
            j = int(np.argmin(tam + rng.random(k) * 1e-3))
            folds[j].append(g)
            tam[j] += n_por[g]
        for f in folds:
            te = np.isin(grupos, f)
            if te.any():
                yield rep, np.where(~te)[0], np.where(te)[0]


def particiones_aleatorias(n, k=5, repeticiones=20, semilla=0):
    for rep in range(repeticiones):
        kf = KFold(k, shuffle=True, random_state=semilla + rep)
        for tr, te in kf.split(np.arange(n)):
            yield rep, tr, te


def predicciones_cv(candidato, X, y, particiones, reinicios=5, semilla=0) -> pd.DataFrame:
    filas = []
    for rep, tr, te in particiones:
        m = ModeloGP(candidato, reinicios, semilla).ajustar(X[tr], y[tr])
        mu, sd = m.predecir(X[te])
        for i, a, b in zip(te, mu, sd):
            filas.append((rep, int(i), y[i], a, b))
    return pd.DataFrame(filas, columns=["rep", "idx", "y", "mu", "sd"])


def metricas(pred: pd.DataFrame, umbral_falla=30.0) -> pd.DataFrame:
    """Métricas por repetición."""
    out = []
    for rep, g in pred.groupby("rep"):
        e = g["y"] - g["mu"]
        sd = np.maximum(g["sd"], 1e-6)
        ss_tot = ((g["y"] - g["y"].mean()) ** 2).sum()
        out.append({
            "rep": rep,
            "RMSE": float(np.sqrt((e ** 2).mean())),
            "R2": float(1 - (e ** 2).sum() / ss_tot),
            "NLPD": float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * (e / sd) ** 2)),
            "cobertura95": float(np.mean(np.abs(e) <= 1.96 * sd)),
            "fallas": float(np.mean(np.abs(e) > umbral_falla)),
        })
    return pd.DataFrame(out)


def resumen(met: pd.DataFrame) -> dict:
    d = {}
    for c in ["RMSE", "R2", "NLPD", "cobertura95", "fallas"]:
        d[c] = float(met[c].mean())
        d[c + "_de"] = float(met[c].std(ddof=1)) if len(met) > 1 else 0.0
    return d


def linea_base_rmse(y, particiones) -> float:
    """RMSE de predecir la media del entrenamiento (referencia)."""
    errs = []
    for _, tr, te in particiones:
        errs.extend(y[te] - y[tr].mean())
    return float(np.sqrt(np.mean(np.square(errs))))
