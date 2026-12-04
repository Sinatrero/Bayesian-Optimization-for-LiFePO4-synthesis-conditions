"""Laboratorio virtual: recibe condiciones de síntesis y devuelve una capacidad de descarga.

Dos modos (ver README):
  - "media":   devuelve la mejor estimación del GP (un único "mundo" suave).
  - "muestra": sortea UNA función plausible del GP y la mantiene fija mientras dure
               el laboratorio (misma semilla = mismo "LFP virtual"). Cada semilla es
               un escenario distinto, compatible con los datos de literatura.
En ambos modos se puede sumar ruido experimental: por defecto el estimado por el GP (~11 mAh/g),
o el que se indique con sigma_ruido (mAh/g) o laboratorio.sigma_ruido_mAh_g en config.yaml.

Uso mínimo:
    from lab_virtual.laboratorio import crear_laboratorio
    lab = crear_laboratorio(modo="muestra", semilla=1)
    r = lab.ensayar({"t_h": 4, "agua": 0.25, "Li_Fe": 3, "P_Fe": 1, "Li_M": 0.6})
    print(r.Q, r.avisos)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from datos.carga import RAIZ, Transformador, cargar_config
from modelo.gp import ModeloGP

JITTER = 1e-8


@dataclass
class ResultadoEnsayo:
    condiciones: dict
    Q: float                    # capacidad "medida" (mAh/g), ya con recorte/penalización
    Q_funcion: float            # valor de la función sin ruido (mAh/g)
    Q_media: float              # mejor estimación del GP (mAh/g)
    Q_de: float                 # desviación estándar de la función en ese punto (mAh/g)
    incertidumbre_relativa: float   # de posterior / de a priori (0 = conocido, 1 = sin datos)
    fase_impura: bool = False
    extrapolacion: bool = False
    avisos: list = field(default_factory=list)

    def como_dict(self) -> dict:
        d = dict(self.condiciones)
        d.update(Q=self.Q, Q_funcion=self.Q_funcion, Q_media=self.Q_media, Q_de=self.Q_de,
                 incertidumbre_relativa=self.incertidumbre_relativa,
                 fase_impura=self.fase_impura, extrapolacion=self.extrapolacion,
                 avisos="; ".join(self.avisos))
        return d


class LaboratorioVirtual:
    def __init__(self, modelo: ModeloGP, cfg: dict | None = None, modo: str = "muestra",
                 semilla: int | None = None, ruido: bool = True,
                 sigma_ruido: float | None = None):
        if modo not in ("media", "muestra"):
            raise ValueError("modo debe ser 'media' o 'muestra'")
        self.cfg = cfg or cargar_config()
        self.tr = Transformador(self.cfg)
        self.modelo, self.modo, self.ruido = modelo, modo, ruido
        gp = modelo.gp
        self._k = gp.kernel_.k1                       # parte latente
        self._var_ruido = float(gp.kernel_.k2.noise_level)   # en unidades estandarizadas
        self._X = gp.X_train_
        self._y = np.ravel(gp.y_train_)               # y estandarizada
        self._mu_y, self._sd_y = modelo.media_y, modelo.escala_y
        lab = self.cfg["laboratorio"]
        # Ruido de cada ensayo: sigma_ruido (mAh/g) > config > ruido aprendido por el GP.
        if sigma_ruido is None:
            sigma_ruido = lab.get("sigma_ruido_mAh_g")
        self.sigma_ruido = (float(np.sqrt(self._var_ruido)) * self._sd_y if sigma_ruido is None
                            else float(sigma_ruido))
        self._var_ensayo = (self.sigma_ruido / self._sd_y) ** 2
        self.q_min, self.q_max = lab["q_min"], lab["q_max"]
        self.restricciones = lab.get("restricciones", [])
        self.umbral_extrap = lab["umbral_extrapolacion"]
        self.reiniciar(semilla)

    # ------------------------------------------------------------------ estado
    def reiniciar(self, semilla: int | None = None):
        """Borra la función sorteada y el historial (nuevo "LFP virtual")."""
        self.semilla = semilla
        self.rng = np.random.default_rng(semilla)
        self._P = np.empty((0, self._X.shape[1]))   # puntos ya sorteados (modo muestra)
        self._fP = np.empty(0)
        self.historial: list[dict] = []

    # ------------------------------------------------------------- posterior
    def _posterior(self, Z: np.ndarray, con_sorteados: bool):
        """Media y covarianza de la función latente (y estandarizada) en Z."""
        if con_sorteados and len(self._P):
            Xa = np.vstack([self._X, self._P])
            ya = np.concatenate([self._y, self._fP])
            ruido = np.concatenate([np.full(len(self._X), self._var_ruido),
                                    np.full(len(self._P), JITTER)])
        else:
            Xa, ya, ruido = self._X, self._y, np.full(len(self._X), self._var_ruido)
        K = self._k(Xa) + np.diag(ruido)
        L = cho_factor(K, lower=True)
        Ks = self._k(Z, Xa)
        mu = Ks @ cho_solve(L, ya)
        cov = self._k(Z) - Ks @ cho_solve(L, Ks.T)
        return mu, cov

    # ----------------------------------------------------------------- API
    def _a_array(self, condiciones) -> np.ndarray:
        if isinstance(condiciones, dict):
            return self.tr.desde_dict(condiciones)
        if isinstance(condiciones, pd.DataFrame):
            return condiciones[self.tr.nombres].to_numpy(float)
        if isinstance(condiciones, (list, tuple)) and condiciones and isinstance(condiciones[0], dict):
            return np.vstack([self.tr.desde_dict(c) for c in condiciones])
        return np.atleast_2d(np.asarray(condiciones, float))

    def predecir(self, condiciones) -> pd.DataFrame:
        """Respuesta probable (media ± IC95 de una medición) sin sortear ni guardar nada."""
        Xo = self._a_array(condiciones)
        Z = self.tr.a_modelo(Xo)
        mu, cov = self._posterior(Z, con_sorteados=False)
        sd_f = np.sqrt(np.clip(np.diag(cov), 0, None))
        sd_obs = np.sqrt(sd_f ** 2 + self._var_ruido)
        prior = np.sqrt(np.diag(self._k(Z)))
        out = pd.DataFrame(Xo, columns=self.tr.alias)
        out["Q_media"] = mu * self._sd_y + self._mu_y
        out["IC95_inf"] = out["Q_media"] - 1.96 * sd_obs * self._sd_y
        out["IC95_sup"] = out["Q_media"] + 1.96 * sd_obs * self._sd_y
        out["incertidumbre_relativa"] = sd_f / prior
        out["extrapolacion"] = out["incertidumbre_relativa"] > self.umbral_extrap
        return out

    def ensayar(self, condiciones) -> ResultadoEnsayo | list[ResultadoEnsayo]:
        """Realiza uno o varios "experimentos". Un lote se sortea de forma conjunta."""
        Xo = self._a_array(condiciones)
        Z = self.tr.a_modelo(Xo)
        mu0, cov0 = self._posterior(Z, con_sorteados=False)
        prior = np.sqrt(np.diag(self._k(Z)))
        if self.modo == "muestra":
            mu, cov = self._posterior(Z, con_sorteados=True)
            cov = 0.5 * (cov + cov.T) + JITTER * np.eye(len(Z))
            f = self.rng.multivariate_normal(mu, cov, method="cholesky")
            self._P = np.vstack([self._P, Z])
            self._fP = np.concatenate([self._fP, f])
        else:
            f = mu0
        eps = self.rng.normal(0, np.sqrt(self._var_ensayo), len(Z)) if self.ruido else 0.0
        q_fun = f * self._sd_y + self._mu_y
        q = (f + eps) * self._sd_y + self._mu_y
        sd_f = np.sqrt(np.clip(np.diag(cov0), 0, None))
        resultados = []
        for i in range(len(Z)):
            cond = dict(zip(self.tr.alias, Xo[i].tolist()))
            avisos = self.tr.fuera_de_rango(Xo[i])
            qi = float(q[i])
            impura = False
            for rst in self.restricciones:
                j = self.tr.nombres.index(rst["variable"])
                if Xo[i, j] > rst["maximo"]:
                    impura = True
                    avisos.append(f"{rst['variable']} > {rst['maximo']}: probable fase impura "
                                  f"({rst['motivo']})")
                    if rst.get("accion") == "penalizar":
                        qi = float(rst["valor_penalizado"])
            if qi > self.q_max or qi < self.q_min:
                avisos.append(f"Q recortada a [{self.q_min}, {self.q_max}] (valor bruto {qi:.1f})")
                qi = float(np.clip(qi, self.q_min, self.q_max))
            rel = float(sd_f[i] / prior[i])
            extrap = rel > self.umbral_extrap or bool(self.tr.fuera_de_rango(Xo[i]))
            if extrap:
                avisos.append(f"Extrapolación: incertidumbre relativa {rel:.2f} "
                              f"(> {self.umbral_extrap}); predicción poco respaldada por datos")
            r = ResultadoEnsayo(cond, qi, float(q_fun[i]), float(mu0[i] * self._sd_y + self._mu_y),
                                float(sd_f[i] * self._sd_y), rel, impura, extrap, avisos)
            resultados.append(r)
            self.historial.append(r.como_dict())
        return resultados[0] if isinstance(condiciones, dict) else resultados

    def historial_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.historial)


def crear_laboratorio(modo="muestra", semilla=None, ruido=True,
                      ruta_modelo: str | Path = RAIZ / "resultados" / "modelo_final.joblib",
                      sigma_ruido: float | None = None):
    """sigma_ruido: DE del ruido de cada ensayo en mAh/g (None = config o ruido del GP)."""
    cfg = cargar_config()
    return LaboratorioVirtual(ModeloGP.cargar(ruta_modelo), cfg, modo, semilla, ruido, sigma_ruido)
