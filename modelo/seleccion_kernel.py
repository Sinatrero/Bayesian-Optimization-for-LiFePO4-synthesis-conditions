"""Selección de kernel con tres criterios y validación anidada.

Regla de elección (se aplica a los candidatos GP; la línea base solo se reporta):
  1. Criterio principal: NLPD medio en 5-fold agrupado por artículo (menor es mejor).
  2. Se consideran "empatados" los kernels a menos de 1 error estándar del mejor.
  3. Entre los empatados se descartan los que no aprenden (tasa >= 0) o tienen
     más fallas graves que el mínimo + 5 puntos porcentuales.
  4. De los que quedan, gana el más simple (menos hiperparámetros); si hay empate, el de menor NLPD.

La validación anidada repite TODA la regla dentro de cada partición externa, para que
el error reportado del procedimiento completo no use los mismos datos con que se eligió.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from modelo.gp import CANDIDATOS, ModeloGP
from validacion.cv import (metricas, particiones_agrupadas, predicciones_cv,
                           resumen)


def elegir(tabla: pd.DataFrame, con_tasa: bool = True) -> str:
    """Aplica la regla sobre una tabla con columnas nombre, complejidad, NLPD, NLPD_se, fallas[, tasa]."""
    t = tabla[tabla["nombre"] != "Constante (línea base)"].copy()
    mejor = t.loc[t["NLPD"].idxmin()]
    emp = t[t["NLPD"] <= mejor["NLPD"] + mejor["NLPD_se"]]
    if con_tasa and "tasa" in emp:
        ok = emp[emp["tasa"] < 0]
        emp = ok if len(ok) else emp
    ok = emp[emp["fallas"] <= emp["fallas"].min() + 0.05]
    emp = ok if len(ok) else emp
    return emp.sort_values(["complejidad", "NLPD"]).iloc[0]["nombre"]


def comparar(X, y, grupos, repeticiones=20, reinicios=5, semilla=0, umbral_falla=30.0,
             candidatos=CANDIDATOS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evalúa cada candidato con validación agrupada. Devuelve (resumen, predicciones)."""
    filas, preds = [], []
    for c in candidatos:
        part = particiones_agrupadas(grupos, 5, repeticiones, semilla)
        p = predicciones_cv(c, X, y, part, reinicios, semilla)
        met = metricas(p, umbral_falla)
        r = resumen(met)
        r["NLPD_se"] = r["NLPD_de"] / np.sqrt(len(met))
        r.update(nombre=c.nombre, complejidad=c.complejidad, justificacion=c.justificacion)
        filas.append(r)
        p["kernel"] = c.nombre
        preds.append(p)
    return pd.DataFrame(filas), pd.concat(preds, ignore_index=True)


def anidada(X, y, grupos, rep_ext=10, rep_int=3, reinicios_int=2, reinicios_ext=5,
            semilla=0, umbral_falla=30.0, candidatos=CANDIDATOS, progreso=None):
    """Validación anidada: externa 5-fold agrupada; interna 4-fold agrupada.

    Devuelve (predicciones externas, kernels elegidos en cada partición externa).
    """
    grupos = np.asarray(grupos)
    preds, elegidos = [], []
    for k, (rep, tr, te) in enumerate(particiones_agrupadas(grupos, 5, rep_ext, semilla)):
        Xt, yt, gt = X[tr], y[tr], grupos[tr]
        filas = []
        for c in candidatos:
            part = particiones_agrupadas(gt, 4, rep_int, semilla + 100 + k)
            p = predicciones_cv(c, Xt, yt, part, reinicios_int, semilla)
            met = metricas(p, umbral_falla)
            r = resumen(met)
            r["NLPD_se"] = r["NLPD_de"] / np.sqrt(len(met))
            r.update(nombre=c.nombre, complejidad=c.complejidad)
            filas.append(r)
        nombre = elegir(pd.DataFrame(filas), con_tasa=False)
        m = ModeloGP(nombre, reinicios_ext, semilla).ajustar(Xt, yt)
        mu, sd = m.predecir(X[te])
        for i, a, b in zip(te, mu, sd):
            preds.append((rep, int(i), y[i], a, b))
        elegidos.append({"rep": rep, "fold": k, "kernel": nombre,
                         "articulos_prueba": ", ".join(sorted(set(grupos[te])))})
        if progreso:
            progreso(k, nombre)
    return (pd.DataFrame(preds, columns=["rep", "idx", "y", "mu", "sd"]),
            pd.DataFrame(elegidos))
