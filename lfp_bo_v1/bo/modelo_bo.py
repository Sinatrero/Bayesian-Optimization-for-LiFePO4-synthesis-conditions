"""GP del BO (BoTorch): Matérn 5/2 isotrópico o ARD, con priors.

- Entradas en el cubo unitario del dominio del BO.
- Salida estandarizada aquí (media y DE de las Q observadas); las adquisiciones convierten
  xi (mAh/g) a esas unidades, así que xi y beta se fijan en unidades del problema.
- Priors (los clásicos de BoTorch para BO de baja dimensión): escala de longitud Gamma(3, 6)
  (moda ~0.33 del cubo), amplitud Gamma(2, 0.15), ruido Gamma(1.1, 0.05). Evitan que el ARD
  se dispare con pocos datos.
- Los hiperparámetros se reajustan por máxima verosimilitud a posteriori (MAP) cada vez que
  se llama a ajustar(), es decir, al final de cada lote (como Ortner, 2023).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.constraints import GreaterThan
from gpytorch.kernels import MaternKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.priors import GammaPrior

torch.set_default_dtype(torch.float64)
KERNELS = ("Matérn 5/2 iso", "Matérn 5/2 ARD")


@dataclass
class Estandar:
    media: float
    de: float

    def a(self, y):            # mAh/g -> estandarizado
        return (np.asarray(y, float) - self.media) / self.de

    def desde(self, z):        # estandarizado -> mAh/g
        return np.asarray(z, float) * self.de + self.media


def _covar(kernel: str, d: int) -> ScaleKernel:
    if kernel not in KERNELS:
        raise ValueError(f"kernel del BO desconocido: {kernel}. Opciones: {KERNELS}")
    ard = kernel.endswith("ARD")
    base = MaternKernel(nu=2.5, ard_num_dims=d if ard else None,
                        lengthscale_prior=GammaPrior(3.0, 6.0))
    return ScaleKernel(base, outputscale_prior=GammaPrior(2.0, 0.15))


def _verosimilitud() -> GaussianLikelihood:
    return GaussianLikelihood(noise_prior=GammaPrior(1.1, 0.05),
                              noise_constraint=GreaterThan(1e-4))


def ajustar(U: np.ndarray, y_mAh_g: np.ndarray, kernel: str, semilla: int):
    """Ajusta el GP del BO. Devuelve (modelo en modo evaluación, Estandar)."""
    y = np.asarray(y_mAh_g, float)
    est = Estandar(float(y.mean()), float(y.std()) if y.std() > 1e-9 else 1.0)
    torch.manual_seed(semilla)
    X = torch.as_tensor(U, dtype=torch.float64)
    Y = torch.as_tensor(est.a(y), dtype=torch.float64).unsqueeze(-1)
    modelo = SingleTaskGP(X, Y, covar_module=_covar(kernel, X.shape[-1]),
                          likelihood=_verosimilitud(), outcome_transform=None,
                          input_transform=None)
    mll = ExactMarginalLogLikelihood(modelo.likelihood, modelo)
    fit_gpytorch_mll(mll)
    modelo.eval()
    return modelo, est


def con_fantasia(modelo: SingleTaskGP, U_extra: np.ndarray, y_extra_std: np.ndarray):
    """Mismo GP (mismos hiperparámetros, sin reajustar) con puntos "creídos" añadidos.
    Se usa en Kriging believer."""
    X = torch.cat([modelo.train_inputs[0], torch.as_tensor(U_extra, dtype=torch.float64)])
    Y = torch.cat([modelo.train_targets,
                   torch.as_tensor(y_extra_std, dtype=torch.float64).reshape(-1)]).unsqueeze(-1)
    nuevo = SingleTaskGP(X, Y, covar_module=copy.deepcopy(modelo.covar_module),
                         likelihood=copy.deepcopy(modelo.likelihood), outcome_transform=None,
                         input_transform=None)
    nuevo.eval()
    return nuevo


def hiperparametros(modelo: SingleTaskGP, est: Estandar, alias: list[str]) -> dict:
    """Escalas de longitud (cubo unitario del BO), amplitud y ruido (DE en mAh/g)."""
    ls = modelo.covar_module.base_kernel.lengthscale.detach().numpy().ravel()
    if ls.size == 1:
        ls = np.repeat(ls, len(alias))
    out = {f"ls_{a}": float(v) for a, v in zip(alias, ls)}
    out["amplitud_mAh_g"] = float(np.sqrt(modelo.covar_module.outputscale.item())) * est.de
    out["ruido_mAh_g"] = float(np.sqrt(modelo.likelihood.noise.item())) * est.de
    return out
