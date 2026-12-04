"""Kernels candidatos y envoltorio del proceso gaussiano (scikit-learn).

Todos los kernels tienen la forma  [parte latente] + WhiteKernel,
de modo que modelo.kernel_.k1 es la función "verdadera" y k2 el ruido.
El laboratorio virtual usa esa separación para muestrear funciones sin ruido.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (RBF, ConstantKernel, DotProduct,
                                              Matern, RationalQuadratic,
                                              WhiteKernel)

D = 5                       # número de variables de entrada
LS = (0.05, 20.0)           # límites de escalas de longitud (espacio [0, 1])
AMP = (1e-2, 1e2)           # límites de la amplitud (y estandarizada)
RUIDO = (1e-3, 2.0)         # límites del ruido (varianza, y estandarizada)


def _amp():
    return ConstantKernel(1.0, AMP)


def _ruido():
    return WhiteKernel(0.1, RUIDO)


def _mat(nu, ard):
    return Matern(length_scale=[0.5] * D if ard else 0.5, length_scale_bounds=LS, nu=nu)


def _rbf(ard):
    return RBF(length_scale=[0.5] * D if ard else 0.5, length_scale_bounds=LS)


def _rq():
    return RationalQuadratic(length_scale=0.5, alpha=1.0, length_scale_bounds=LS,
                             alpha_bounds=(1e-2, 1e3))


@dataclass
class Candidato:
    nombre: str
    construir: Callable
    justificacion: str
    complejidad: int        # n.º de hiperparámetros (para desempatar: el más simple gana)


CANDIDATOS: list[Candidato] = [
    Candidato("Constante (línea base)", lambda: _amp() * ConstantKernel(1.0, "fixed") + _ruido(),
              "Equivale a predecir la media: referencia mínima que cualquier kernel debe superar.", 2),
    Candidato("RBF iso", lambda: _amp() * _rbf(False) + _ruido(),
              "Kernel por defecto; función muy suave, misma escala en todas las variables.", 3),
    Candidato("RBF ARD", lambda: _amp() * _rbf(True) + _ruido(),
              "Función muy suave con una escala por variable (relevancia automática).", 7),
    Candidato("Matérn 1/2 ARD", lambda: _amp() * _mat(0.5, True) + _ruido(),
              "Función rugosa (no derivable): cambios bruscos entre condiciones cercanas.", 7),
    Candidato("Matérn 3/2 iso", lambda: _amp() * _mat(1.5, False) + _ruido(),
              "Suavidad intermedia, una sola escala.", 3),
    Candidato("Matérn 3/2 ARD", lambda: _amp() * _mat(1.5, True) + _ruido(),
              "Suavidad intermedia, una escala por variable.", 7),
    Candidato("Matérn 5/2 iso", lambda: _amp() * _mat(2.5, False) + _ruido(),
              "Estándar en optimización bayesiana, una sola escala.", 3),
    Candidato("Matérn 5/2 ARD", lambda: _amp() * _mat(2.5, True) + _ruido(),
              "Estándar en optimización bayesiana con relevancia por variable.", 7),
    Candidato("RQ iso", lambda: _amp() * _rq() + _ruido(),
              "Mezcla de escalas (variaciones grandes y pequeñas a la vez).", 4),
    Candidato("Matérn 5/2 ARD + lineal",
              lambda: _amp() * _mat(2.5, True) + _amp() * DotProduct(1.0, (1e-2, 1e2)) + _ruido(),
              "Tendencia lineal global (p. ej. más EG -> más capacidad) + variación local.", 9),
    Candidato("RBF ARD + RQ", lambda: _amp() * _rbf(True) + _amp() * _rq() + _ruido(),
              "Familia del kernel final de Ortner (2023): tendencia suave + irregularidades.", 10),
    Candidato("Matérn 5/2 ARD + RQ", lambda: _amp() * _mat(2.5, True) + _amp() * _rq() + _ruido(),
              "Variante con Matérn en lugar de RBF.", 10),
]

POR_NOMBRE = {c.nombre: c for c in CANDIDATOS}


def _latente_y_ruido(kernel):
    """Separa el kernel ajustado en (parte latente, varianza de ruido)."""
    return kernel.k1, kernel.k2.noise_level


class ModeloGP:
    """GP con salida estandarizada. Predice en mAh/g."""

    def __init__(self, candidato: Candidato | str, reinicios: int = 5, semilla: int = 0):
        self.candidato = POR_NOMBRE[candidato] if isinstance(candidato, str) else candidato
        self.reinicios, self.semilla = reinicios, semilla
        self.gp: GaussianProcessRegressor | None = None

    def ajustar(self, X: np.ndarray, y: np.ndarray) -> "ModeloGP":
        self.gp = GaussianProcessRegressor(self.candidato.construir(), normalize_y=True,
                                           n_restarts_optimizer=self.reinicios,
                                           random_state=self.semilla)
        self.gp.fit(X, y)
        return self

    def predecir(self, X: np.ndarray, incluir_ruido: bool = True):
        """Media y desviación estándar en mAh/g.

        incluir_ruido=True: incertidumbre de una medición nueva (para validar).
        incluir_ruido=False: incertidumbre de la función "verdadera".
        """
        mu, sd = self.gp.predict(X, return_std=True)
        if not incluir_ruido:
            var_ruido = self.varianza_ruido()
            sd = np.sqrt(np.maximum(sd ** 2 - var_ruido, 1e-12))
        return mu, sd

    # --- información del ajuste -------------------------------------------------
    @property
    def escala_y(self) -> float:
        return float(np.atleast_1d(self.gp._y_train_std)[0])

    @property
    def media_y(self) -> float:
        return float(np.atleast_1d(self.gp._y_train_mean)[0])

    def varianza_ruido(self) -> float:
        """Varianza del ruido en (mAh/g)^2."""
        _, r = _latente_y_ruido(self.gp.kernel_)
        return float(r) * self.escala_y ** 2

    def escalas_longitud(self) -> dict:
        """Escalas de longitud de la primera componente Matérn/RBF/RQ encontrada."""
        lat, _ = _latente_y_ruido(self.gp.kernel_)
        for k in _recorrer(lat):
            if hasattr(k, "length_scale"):
                ls = np.atleast_1d(k.length_scale)
                return {"tipo": type(k).__name__,
                        "valores": (ls if ls.size == D else np.repeat(ls, D)).tolist()}
        return {"tipo": None, "valores": [np.nan] * D}

    def log_verosimilitud(self) -> float:
        return float(self.gp.log_marginal_likelihood_value_)

    def guardar(self, ruta: str | Path):
        joblib.dump({"candidato": self.candidato.nombre, "gp": self.gp,
                     "reinicios": self.reinicios, "semilla": self.semilla}, ruta)

    @classmethod
    def cargar(cls, ruta: str | Path) -> "ModeloGP":
        d = joblib.load(ruta)
        m = cls(d["candidato"], d["reinicios"], d["semilla"])
        m.gp = d["gp"]
        return m


def _recorrer(k):
    yield k
    for nombre in ("k1", "k2"):
        if hasattr(k, nombre):
            yield from _recorrer(getattr(k, nombre))
