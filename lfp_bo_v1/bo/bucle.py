"""Una corrida de BO = una estrategia (adquisición + parámetro + kernel) frente a un LFP virtual
(semilla del escenario) con un nivel de ruido. Registra cada ensayo y el GP de cada lote.

Semillas de una corrida con semilla de escenario s:
  - LFP virtual y ruido del oráculo: derivadas de s (oraculo.py)
  - entrenamiento (diseño Sobol inicial, ajuste del GP, Monte Carlo, optimizador):
        base + s, más un desplazamiento por lote
Todas las estrategias con la misma s comparten LFP virtual, ruido y diseño inicial.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pandas as pd
import torch
from scipy.stats import qmc

from .adquisicion import proponer_lote
from .espacio import EspacioBO
from .modelo_bo import ajustar, hiperparametros
from .oraculo import OraculoLFP


def diseno_inicial(esp: EspacioBO, n: int, semilla: int) -> np.ndarray:
    """n puntos Sobol redondeados a la resolución, sin repetidos."""
    sob = qmc.Sobol(esp.d, scramble=True, seed=semilla)
    X, claves = [], set()
    while len(X) < n:
        for x in esp.redondear(esp.a_original(sob.random(8))):
            c = esp.clave(x)
            if c not in claves and len(X) < n:
                X.append(x)
                claves.add(c)
    return np.array(X)


def correr(cfg: dict, esp: EspacioBO, modelo_lab, adquisicion: str, valor: float, kernel: str,
           semilla: int, sigma: float, etapa: str = "") -> tuple[pd.DataFrame, pd.DataFrame]:
    p = cfg["bo"]["presupuesto"]
    q, n_ini, n_bo = p["tam_lote"], p["lotes_iniciales"], p["lotes_bo"]
    s_ent = int(cfg["bo"]["semillas"]["entrenamiento_base"]) + int(semilla)
    orac = OraculoLFP(cfg, esp, modelo_lab, semilla, sigma)

    X0 = diseno_inicial(esp, q * n_ini, s_ent)
    lotes_X = [X0[i * q:(i + 1) * q] for i in range(n_ini)]
    X_obs = np.empty((0, esp.d))
    y_obs, f_obs, lote_obs = np.empty(0), np.empty(0), []
    filas_gp = []

    def medir(Xl, lote):
        nonlocal X_obs, y_obs, f_obs
        qm, qf = orac.ensayar(Xl)
        X_obs = np.vstack([X_obs, Xl])
        y_obs = np.concatenate([y_obs, qm])
        f_obs = np.concatenate([f_obs, qf])
        lote_obs.extend([lote] * len(Xl))

    for i, Xl in enumerate(lotes_X):
        medir(Xl, i + 1)

    for b in range(n_bo):
        lote = n_ini + b + 1
        t0 = time.time()
        if adquisicion == "sobol":
            Xl = diseno_inicial(esp, q, s_ent + 7 + lote)
            info, hp = {"reemplazos": 0}, {}
        else:
            U = esp.a_unitario(X_obs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                modelo, est = ajustar(U, y_obs, kernel, s_ent + 1000 * lote)
                hp = hiperparametros(modelo, est, esp.alias)
                Xl, info = proponer_lote(modelo, est, y_obs, esp, adquisicion, valor, q,
                                         cfg["bo"]["optimizacion"], s_ent + 1000 * lote + 1)
        filas_gp.append({"lote": lote, "n_datos_ajuste": len(y_obs), **hp,
                         "reemplazos_por_repetido": info["reemplazos"],
                         "segundos": round(time.time() - t0, 2)})
        medir(Xl, lote)

    # Recomendación por la media del GP-BO ajustado con TODOS los ensayos: el ensayo con mayor
    # capacidad predicha (solo entre puntos ya ensayados, para no recomendar algo no probado).
    ker_rec = kernel if adquisicion != "sobol" else cfg["bo"].get("kernel_recomendacion_sobol", kernel)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mod_f, est_f = ajustar(esp.a_unitario(X_obs), y_obs, ker_rec, s_ent + 99991)
        with torch.no_grad():
            U = torch.as_tensor(esp.a_unitario(X_obs), dtype=torch.float64)
            mu_f = est_f.desde(mod_f.posterior(U).mean.numpy().ravel())
    i_rec = int(np.argmax(mu_f))

    previas = set()
    repetido = []
    for x in X_obs:
        c = esp.clave(x)
        repetido.append(c in previas)
        previas.add(c)

    ens = esp.a_df(X_obs)
    ens.insert(0, "n", np.arange(1, len(y_obs) + 1))
    ens.insert(1, "lote", lote_obs)
    ens["Q_medida"] = y_obs
    ens["Q_verdadera"] = f_obs
    ens["repite_punto_anterior"] = repetido
    ens["mejor_Q_medida"] = np.maximum.accumulate(y_obs)
    # lo que el experimentador recomendaría: el punto con mejor Q medida hasta ahora
    idx_rec = [int(np.argmax(y_obs[:k + 1])) for k in range(len(y_obs))]
    ens["Q_verdadera_recomendado"] = f_obs[idx_rec]
    ens["mejor_Q_verdadera"] = np.maximum.accumulate(f_obs)
    ens["Q_media_gp_final"] = mu_f                       # predicción del GP final en cada ensayo
    ens["recomendado_media_gp"] = np.arange(len(y_obs)) == i_rec
    ens["Q_max_oraculo"] = orac.q_max_funcion
    ens["Q_min_oraculo"] = orac.q_min_funcion
    meta = {"etapa": etapa, "adquisicion": adquisicion, "valor": valor, "kernel": kernel,
            "semilla": int(semilla), "sigma": float(sigma)}
    for k, v in reversed(list(meta.items())):
        ens.insert(0, k, v)
    gp = pd.DataFrame(filas_gp)
    for k, v in reversed(list(meta.items())):
        gp.insert(0, k, v)
    return ens, gp


def metricas(ens: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Una fila por corrida.

    n.º de ensayos hasta que un punto ensayado alcanza (con su valor VERDADERO):
      n_95       : el 95 % del máximo del LFP virtual (Q >= 0.95 * Q_max)
      n_95_rango : el 95 % del RANGO del LFP virtual (Q >= Q_min + 0.95 (Q_max - Q_min)),
                   más exigente cuando la capacidad varía poco dentro del dominio
      n_meta     : la meta operativa (Q >= q_meta_mAh_g)
    NaN = no lo alcanzó dentro del presupuesto.
    Recomendación final, con dos reglas (valor VERDADERO del punto recomendado):
      Q_final_recomendado          : el ensayo con mayor Q medida
      Q_final_recomendado_media_gp : el ensayo con mayor media del GP-BO final
    regret = Q_max del LFP virtual - ese valor. sesgo_informado = Q que se informaría
    (la medida, o la media del GP) - Q verdadera.
    """
    fr = cfg["bo"]["metas"]["fraccion_maximo"]
    q_meta = cfg["bo"]["metas"]["q_meta_mAh_g"]
    claves = ["etapa", "adquisicion", "valor", "kernel", "semilla", "sigma"]
    filas = []
    for k, g in ens.groupby(claves, sort=False):
        g = g.sort_values("n")
        qmax, qmin = g["Q_max_oraculo"].iloc[0], g["Q_min_oraculo"].iloc[0]
        a95 = g.loc[g["Q_verdadera"] >= fr * qmax, "n"]
        a95r = g.loc[g["Q_verdadera"] >= qmin + fr * (qmax - qmin), "n"]
        ame = g.loc[g["Q_verdadera"] >= q_meta, "n"]
        filas.append(dict(zip(claves, k)) | {
            "Q_max_oraculo": qmax,
            "Q_min_oraculo": qmin,
            "n_95": a95.min() if len(a95) else np.nan,
            "n_95_rango": a95r.min() if len(a95r) else np.nan,
            "n_meta": ame.min() if len(ame) else np.nan,
            "Q_final_recomendado": g["Q_verdadera_recomendado"].iloc[-1],
            "Q_final_recomendado_media_gp": g.loc[g["recomendado_media_gp"].astype(bool),
                                                  "Q_verdadera"].iloc[0],
            "mejor_Q_verdadera": g["mejor_Q_verdadera"].iloc[-1],
            "regret_final": qmax - g["Q_verdadera_recomendado"].iloc[-1],
            "regret_final_media_gp": qmax - g.loc[g["recomendado_media_gp"].astype(bool),
                                                  "Q_verdadera"].iloc[0],
            # cuánto se sobreestima la capacidad informada con cada regla (medida - verdadera)
            "sesgo_informado_mejor_medido": g["Q_medida"].max()
                                            - g["Q_verdadera_recomendado"].iloc[-1],
            "sesgo_informado_media_gp": g.loc[g["recomendado_media_gp"].astype(bool),
                                              "Q_media_gp_final"].iloc[0]
                                        - g.loc[g["recomendado_media_gp"].astype(bool),
                                                "Q_verdadera"].iloc[0],
            "ensayos_repetidos": int(g["repite_punto_anterior"].sum()),
        })
    return pd.DataFrame(filas)
