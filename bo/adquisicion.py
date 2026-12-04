"""Funciones de adquisición para lotes de q ensayos y control de propuestas repetidas.

  EI_KB  : EI analítica + Kriging believer. Se elige un punto; se "cree" que su resultado
           será la media del GP; se añade al GP (sin reajustar) y se elige el siguiente.
           Se usa la forma logarítmica de EI (LogEI): tiene el MISMO máximo que EI, pero es
           numéricamente estable cuando la mejora esperada es casi cero.
  qLogEI : EI de Monte Carlo para el lote completo (BoTorch, forma logarítmica).
  qUCB   : UCB de Monte Carlo para el lote completo: media + sqrt(beta) * desviación.
  sobol  : línea base sin modelo (siguientes puntos de una secuencia Sobol).

xi va en mAh/g: el umbral de mejora es (mejor Q observada + xi).

Cada propuesta se redondea a la resolución del laboratorio. Si al redondear dos propuestas
del mismo lote quedan iguales, la repetida se reemplaza por el mejor candidato de un conjunto
Sobol redondeado que no esté ya en el lote, evaluado con la misma adquisición teniendo en
cuenta los puntos ya aceptados (X_pending o Kriging believer).
"""
from __future__ import annotations

import numpy as np
import torch
from botorch.acquisition import (LogExpectedImprovement, qLogExpectedImprovement,
                                 qUpperConfidenceBound)
from botorch.optim import optimize_acqf
from botorch.sampling import SobolQMCNormalSampler
from scipy.stats import qmc

from .espacio import EspacioBO
from .modelo_bo import Estandar, con_fantasia

ADQUISICIONES = ("EI_KB", "qLogEI", "qUCB", "sobol")


def _limites(d):
    return torch.stack([torch.zeros(d), torch.ones(d)]).to(torch.float64)


def _pool(esp: EspacioBO, n: int, semilla: int) -> np.ndarray:
    """Candidatos Sobol ya redondeados (en el cubo unitario), sin repetidos."""
    U = qmc.Sobol(esp.d, scramble=True, seed=semilla).random(n)
    X = np.unique(esp.redondear(esp.a_original(U)), axis=0)
    return esp.a_unitario(X)


def _redondear_u(esp: EspacioBO, u) -> np.ndarray:
    return esp.a_unitario(esp.redondear(esp.a_original(u)))


def _mejor_del_pool(acq, pool_u, esp, excluir: set) -> np.ndarray:
    claves = [esp.clave(esp.a_original(u)) for u in pool_u]
    libres = np.array([c not in excluir for c in claves])
    if not libres.any():
        raise RuntimeError("No quedan candidatos sin repetir en el conjunto de reemplazo")
    P = torch.as_tensor(pool_u[libres], dtype=torch.float64).unsqueeze(1)   # n x 1 x d
    with torch.no_grad():
        vals = torch.cat([acq(P[i:i + 512]) for i in range(0, len(P), 512)]).numpy()
    return pool_u[libres][int(np.argmax(vals))]


def proponer_lote(modelo, est: Estandar, y_obs: np.ndarray, esp: EspacioBO, adquisicion: str,
                  valor: float, q: int, opt: dict, semilla: int) -> tuple[np.ndarray, dict]:
    """Propone q puntos (unidades originales, ya redondeados y sin repetir dentro del lote).

    Devuelve (X_lote, info) con info = {"reemplazos": n.º de propuestas reemplazadas}."""
    d = esp.d
    lim = _limites(d)
    torch.manual_seed(semilla)
    kw = dict(bounds=lim, num_restarts=opt["num_restarts"], raw_samples=opt["raw_samples"],
              options={"seed": int(semilla) % (2**31)})
    sampler = SobolQMCNormalSampler(torch.Size([opt["mc_muestras"]]), seed=int(semilla) % (2**31))
    pool = _pool(esp, opt["tam_pool_reemplazo"], int(semilla) % (2**31))
    aceptados, claves, reemplazos = [], set(), 0

    if adquisicion == "EI_KB":
        m = modelo
        y_std = list(est.a(y_obs))
        U_f, y_f = [], []
        for _ in range(q):
            mejor = max(y_std + y_f) + valor / est.de      # (mejor Q + xi) en unidades estándar
            acq = LogExpectedImprovement(m, best_f=mejor)
            cand, _ = optimize_acqf(acq, q=1, **kw)
            u = _redondear_u(esp, cand.detach().numpy())[0]
            if esp.clave(esp.a_original(u)) in claves:
                u = _mejor_del_pool(acq, pool, esp, claves)
                reemplazos += 1
            aceptados.append(u)
            claves.add(esp.clave(esp.a_original(u)))
            with torch.no_grad():
                mu = m.posterior(torch.as_tensor(u[None], dtype=torch.float64)).mean.item()
            U_f.append(u)
            y_f.append(mu)
            m = con_fantasia(modelo, np.array(U_f), np.array(y_f))
    elif adquisicion in ("qLogEI", "qUCB"):
        if adquisicion == "qLogEI":
            mejor = float(est.a(np.max(y_obs) + valor))
            acq = qLogExpectedImprovement(modelo, best_f=mejor, sampler=sampler)
        else:
            acq = qUpperConfidenceBound(modelo, beta=float(valor), sampler=sampler)
        cand, _ = optimize_acqf(acq, q=q, **kw)
        for u in _redondear_u(esp, cand.detach().numpy()):
            if esp.clave(esp.a_original(u)) in claves:
                acq.set_X_pending(torch.as_tensor(np.array(aceptados), dtype=torch.float64))
                u = _mejor_del_pool(acq, pool, esp, claves)
                acq.set_X_pending(None)
                reemplazos += 1
            aceptados.append(u)
            claves.add(esp.clave(esp.a_original(u)))
    else:
        raise ValueError(f"adquisición desconocida: {adquisicion}")
    return esp.redondear(esp.a_original(np.array(aceptados))), {"reemplazos": reemplazos}
