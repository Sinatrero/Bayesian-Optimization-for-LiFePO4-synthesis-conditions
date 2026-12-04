"""Dominio del BO: unidades originales <-> cubo unitario [0, 1]^d, redondeo a la resolución
práctica del laboratorio y detección de propuestas repetidas.

El GP del BO trabaja en el cubo unitario del DOMINIO DEL BO (no del GP-lab). La escala de cada
variable sigue la misma transformación que el GP-lab (log10 para t y [Li]).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class EspacioBO:
    def __init__(self, cfg: dict):
        transf = {v["alias"]: v["transformacion"] for v in cfg["variables"]}
        rango_lab = {v["alias"]: (v["min"], v["max"]) for v in cfg["variables"]}
        self.alias = [d["alias"] for d in cfg["bo"]["dominio"]]
        orden_lab = [v["alias"] for v in cfg["variables"]]
        if self.alias != orden_lab:
            raise ValueError(f"bo.dominio debe tener las variables en el orden {orden_lab}")
        self.min = np.array([d["min"] for d in cfg["bo"]["dominio"]], float)
        self.max = np.array([d["max"] for d in cfg["bo"]["dominio"]], float)
        self.paso = np.array([d["paso"] for d in cfg["bo"]["dominio"]], float)
        self.log = np.array([transf[a] == "log10" for a in self.alias])
        for a, lo, hi in zip(self.alias, self.min, self.max):
            llo, lhi = rango_lab[a]
            if lo < llo or hi > lhi:
                raise ValueError(f"{a}: el dominio del BO [{lo}, {hi}] sale del dominio del "
                                 f"GP-lab [{llo}, {lhi}]")
        self.d = len(self.alias)
        self._lo = np.where(self.log, np.log10(self.min), self.min)
        self._hi = np.where(self.log, np.log10(self.max), self.max)
        # número de niveles de cada variable en la rejilla de resolución
        self.niveles = np.round((self.max - self.min) / self.paso).astype(int) + 1

    # --- transformaciones -------------------------------------------------------------
    def a_unitario(self, X) -> np.ndarray:
        Xt = np.array(np.atleast_2d(X), float, copy=True)
        Xt[:, self.log] = np.log10(Xt[:, self.log])
        return (Xt - self._lo) / (self._hi - self._lo)

    def a_original(self, U) -> np.ndarray:
        U = np.clip(np.atleast_2d(np.asarray(U, float)), 0, 1)
        Xt = U * (self._hi - self._lo) + self._lo
        return np.where(self.log, 10 ** Xt, Xt)

    # --- resolución práctica ----------------------------------------------------------
    def redondear(self, X) -> np.ndarray:
        """Redondea al paso de cada variable (contando desde el mínimo) y recorta al dominio."""
        X = np.atleast_2d(np.asarray(X, float))
        k = np.clip(np.round((X - self.min) / self.paso), 0, self.niveles - 1)
        return np.round(self.min + k * self.paso, 6)

    def indices(self, X) -> np.ndarray:
        """Índice entero de cada variable en la rejilla (para comparar puntos sin errores
        de coma flotante)."""
        X = np.atleast_2d(np.asarray(X, float))
        return np.round((X - self.min) / self.paso).astype(int)

    def clave(self, x) -> tuple:
        return tuple(self.indices(x)[0].tolist())

    def desde_indices(self, K) -> np.ndarray:
        K = np.atleast_2d(np.asarray(K, int))
        return np.round(self.min + K * self.paso, 6)

    def tamano_rejilla(self) -> int:
        return int(np.prod(self.niveles))

    def a_df(self, X) -> pd.DataFrame:
        return pd.DataFrame(np.atleast_2d(X), columns=self.alias)
