"""Oráculo del BO: un "LFP virtual" FIJO por semilla, que no depende del orden de los ensayos.

Por qué no se usa directamente LaboratorioVirtual.ensayar():
en modo "muestra" el laboratorio sortea la función punto a punto, condicionando en lo ya
sorteado. Es correcto, pero el valor en un punto depende de qué se ensayó antes, así que dos
estrategias con la misma semilla no enfrentarían exactamente la misma función, y no se puede
conocer el máximo de antemano (necesario para la métrica del 95 %).

Solución: se sortea la función del GP-lab, de forma conjunta, en n_anclas puntos Sobol del
dominio del BO. La función del LFP virtual es la media del GP-lab condicionada en los datos de
literatura y en esos valores sorteados (interpolación exacta en las anclas). Así:
  - misma semilla  -> misma función, para todas las estrategias (comparación justa);
  - el máximo dentro del dominio del BO se calcula una vez y se guarda.
Con 4096 anclas en 5 dimensiones la función interpolada es algo más suave que una muestra
exacta del GP; es la aproximación habitual para muestrear funciones de un GP.

El ruido de cada ensayo es N(0, sigma) en mAh/g, con su propio generador (semilla derivada).
La capacidad "medida" se recorta a [q_min, q_max] como en el laboratorio virtual.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import qmc

from datos.carga import RAIZ
from lab_virtual.laboratorio import LaboratorioVirtual
from modelo.gp import ModeloGP

from .espacio import EspacioBO

JITTER_ANCLAS = 1e-6


def _semillas(semilla: int) -> tuple[int, int]:
    """(semilla del sorteo de la función, semilla del ruido), derivadas de la del escenario."""
    a, b = np.random.SeedSequence([int(semilla), 20261119]).spawn(2)
    return int(a.generate_state(1)[0]), int(b.generate_state(1)[0])


class OraculoLFP:
    def __init__(self, cfg: dict, espacio: EspacioBO, modelo: ModeloGP, semilla: int,
                 sigma_mAh_g: float, modo: str | None = None, n_anclas: int | None = None,
                 cache: str | Path | None = "auto"):
        ocfg = cfg["bo"]["oraculo"]
        self.cfg, self.esp, self.semilla = cfg, espacio, int(semilla)
        self.modo = modo or ocfg["modo"]
        self.n_anclas = int(n_anclas or ocfg["n_anclas"])
        self.sigma = float(sigma_mAh_g)
        lab = LaboratorioVirtual(modelo, cfg, "media", None, ruido=False)
        self._lab = lab
        self.tr = lab.tr
        self.q_min, self.q_max = lab.q_min, lab.q_max
        s_fun, s_ruido = _semillas(self.semilla)
        self.rng_ruido = np.random.default_rng(s_ruido)

        if cache == "auto":
            cache = RAIZ / cfg["bo"]["salida"] / "oraculos" / f"{self.modo}_semilla_{self.semilla}.npz"
        datos = None
        if cache is not None and Path(cache).exists():
            datos = np.load(cache)
            if self.modo == "muestra" and len(datos["Z_anclas"]) != self.n_anclas:
                datos = None
        if self.modo == "muestra":
            if datos is None:
                Z_a, f_a = self._sortear_anclas(s_fun)
            else:
                Z_a, f_a = datos["Z_anclas"], datos["f_anclas"]
            Xa = np.vstack([lab._X, Z_a])
            ya = np.concatenate([lab._y, f_a])
            diag = np.concatenate([np.full(len(lab._X), lab._var_ruido),
                                   np.full(len(Z_a), JITTER_ANCLAS)])
            self.Z_anclas, self.f_anclas = Z_a, f_a
        elif self.modo == "media":
            Xa, ya = lab._X, lab._y
            diag = np.full(len(Xa), lab._var_ruido)
            self.Z_anclas = self.f_anclas = None
        else:
            raise ValueError("modo debe ser 'muestra' o 'media'")
        K = lab._k(Xa) + np.diag(diag)
        self._Xa = Xa
        self._alpha = cho_solve(cho_factor(K, lower=True), ya)

        if datos is not None and "q_min_funcion" in datos.files:
            self.x_max, self.q_max_funcion = datos["x_max"], float(datos["q_max_funcion"])
            self.q_min_funcion = float(datos["q_min_funcion"])
        else:
            self.x_max, self.q_max_funcion, self.q_min_funcion = self._buscar_maximo(s_fun)
            datos = None
        if cache is not None and datos is None:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            extra = {} if self.modo == "media" else {"Z_anclas": self.Z_anclas,
                                                     "f_anclas": self.f_anclas}
            np.savez_compressed(cache, x_max=self.x_max, q_max_funcion=self.q_max_funcion,
                                q_min_funcion=self.q_min_funcion, **extra)

    # ------------------------------------------------------------------ función
    def _sortear_anclas(self, s_fun: int):
        sob = qmc.Sobol(self.esp.d, scramble=True, seed=s_fun)
        U = sob.random(self.n_anclas)
        Z = self.tr.a_modelo(self.esp.a_original(U))
        mu, cov = self._lab._posterior(Z, con_sorteados=False)
        cov = 0.5 * (cov + cov.T)
        rng = np.random.default_rng(s_fun)
        try:
            L = np.linalg.cholesky(cov + JITTER_ANCLAS * np.eye(len(Z)))
            f = mu + L @ rng.standard_normal(len(Z))
        except np.linalg.LinAlgError:          # respaldo: descomposición espectral
            w, V = np.linalg.eigh(cov)
            f = mu + V @ (np.sqrt(np.clip(w, 0, None)) * rng.standard_normal(len(Z)))
        return Z, f

    def funcion(self, X) -> np.ndarray:
        """Capacidad "verdadera" (sin ruido) en mAh/g, recortada a [q_min, q_max]."""
        X = np.atleast_2d(np.asarray(X, float))
        Z = self.tr.a_modelo(X)
        out = np.empty(len(Z))
        for i in range(0, len(Z), 4096):
            out[i:i + 4096] = self._lab._k(Z[i:i + 4096], self._Xa) @ self._alpha
        q = out * self._lab._sd_y + self._lab._mu_y
        return np.clip(q, self.q_min, self.q_max)

    def ensayar(self, X) -> tuple[np.ndarray, np.ndarray]:
        """Lote de ensayos: (Q medida con ruido, Q verdadera)."""
        q_f = self.funcion(X)
        q = q_f + (self.rng_ruido.normal(0, self.sigma, len(q_f)) if self.sigma > 0 else 0.0)
        return np.clip(q, self.q_min, self.q_max), q_f

    # ------------------------------------------------------------------ máximo
    def _buscar_maximo(self, s_fun: int, n_inicial: int = 16384, n_escaladores: int = 25):
        """Máximo de la función en la REJILLA de resolución del dominio del BO.

        Sobol denso + ascenso por vecinos de la rejilla (±1 paso en cada variable) desde los
        mejores puntos. Devuelve (x_max en unidades originales, Q_max, Q_min aproximado del
        conjunto Sobol, en mAh/g)."""
        esp = self.esp
        U = qmc.Sobol(esp.d, scramble=True, seed=s_fun + 1).random(n_inicial)
        K = np.unique(esp.indices(esp.redondear(esp.a_original(U))), axis=0)
        q = self.funcion(esp.desde_indices(K))
        orden = np.argsort(-q)[:n_escaladores]
        mejor_k, mejor_q = K[orden[0]], q[orden[0]]
        movs = np.vstack([np.eye(esp.d, dtype=int), -np.eye(esp.d, dtype=int)])
        for i in orden:
            k, qk = K[i].copy(), q[i]
            while True:
                vec = k + movs
                vec = vec[((vec >= 0) & (vec < esp.niveles)).all(axis=1)]
                qv = self.funcion(esp.desde_indices(vec))
                j = int(np.argmax(qv))
                if qv[j] <= qk + 1e-9:
                    break
                k, qk = vec[j], qv[j]
            if qk > mejor_q:
                mejor_k, mejor_q = k, qk
        return esp.desde_indices(mejor_k)[0], float(mejor_q), float(q.min())
